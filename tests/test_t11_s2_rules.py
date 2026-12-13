"""T11: S2 decision rules of scripts/kaggle_s2.py (LR choice, spike check, gates, S2-4 wiring)."""
import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from kaggle_s2 import (S2_4_QUEUES, S2_4_WAIT, Runner, Status, carry, chain_out, choose_lr, gate_g2a,  # noqa: E402
                       gate_g2b, gate_g2c, loss_at_step, s2_4_runs, sha256_of, spike_check)


def res(macro, step=1526, frac=0.0):
    return {"final_eval": {"macro": macro}, "final_eval_step": step, "skipped_frac": frac}


def ev(web, code, math, step=6638):
    return {"final_eval": {"web": web, "code": code, "math": math, "macro": (web + code + math) / 3},
            "final_eval_step": step}


def test_g2a_rule():
    base = ev(3.70, 2.00, 2.60)
    out = gate_g2a(base, ev(3.68, 1.99, 2.58), 6638)
    assert out["verdict"] == "continue to G2b" and not out["stop_reasons"] and not out["within_noise"]
    out = gate_g2a(base, ev(3.699, 1.999, 2.599), 6638)  # -0.005 < delta < 0: weak, still not a STOP
    assert out["verdict"] == "continue to G2b" and out["within_noise"]
    out = gate_g2a(base, ev(3.60, 1.90, 2.62), 6638)  # math +0.020 > +0.010 although the macro improves
    assert out["verdict"] == "STOP" and out["stop_reasons"] == ["math delta +0.0200 > +0.010"]
    assert gate_g2a(base, ev(3.71, 2.00, 2.60), 6638)["verdict"] == "STOP"  # delta_macro > 0
    assert gate_g2a(base, ev(3.6, 1.9, 2.5, step=5642), 6638)["verdict"] is None  # unfinished decay branch
    assert gate_g2a(base, ev(float("nan"), 1.9, 2.5), 6638)["verdict"] is None


def test_g2b_rule():
    base, sym = ev(3.65, 1.92, 2.62), ev(3.63, 1.90, 2.59)
    out = gate_g2b(base, sym, ev(3.64, 1.91, 2.60), ev(3.64, 1.91, 2.61), 6638)  # l helps in both settings
    assert out["verdict"] == "continue" and out["l_helps"] == {"without_rope": True, "with_rope": True}
    out = gate_g2b(base, sym, ev(3.62, 1.89, 2.58), ev(3.64, 1.91, 2.61), 6638)  # helps only with RoPE
    assert out["verdict"] == "continue" and out["l_helps"] == {"without_rope": False, "with_rope": True}
    out = gate_g2b(base, sym, ev(3.62, 1.89, 2.58), ev(3.66, 1.93, 2.63), 6638)  # helps in neither
    assert out["verdict"] == "STOP"
    assert gate_g2b(base, sym, ev(3.6, 1.9, 2.6, step=3000), ev(3.6, 1.9, 2.6), 6638)["verdict"] is None
    out = gate_g2b(base, sym, ev(3.64, 1.91, 2.60), ev(3.64, 1.91, 2.61), 6638, a2=ev(3.60, 1.88, 2.57))
    assert abs(out["A2_minus_symA"]["web"] + 0.03) < 1e-9


def test_carry_copies_listed_checkpoints_with_verification(tmp_path):
    prev, work = tmp_path / "prev", tmp_path / "work"
    for rel, data in {"s2/B_long_a/ckpt.pt": b"B" * 3_000_000, "s2/S_long_a/ckpt.pt": b"S" * 1000,
                      "s2/B_d435/ckpt.pt": b"x", "s2/B_long_a/metrics.jsonl": b"{}\n", "__output__.json": b"{}",
                      "status.json": b"{}", "palimpsa_chain.json": b"{}"}.items():
        (prev / rel).parent.mkdir(parents=True, exist_ok=True)
        (prev / rel).write_bytes(data)
    work.mkdir()
    good = sha256_of(prev / "s2/B_long_a/ckpt.pt")
    copied, pts = carry(prev, work, Status(work, "test"), keep_pt=("s2/B_long_a/ckpt.pt", "s2/S_long_a/ckpt.pt"),
                        prev_checks={"s2/B_long_a/ckpt.pt": good, "s2/S_long_a/ckpt.pt": "0" * 64})
    assert copied == ["s2/B_long_a/metrics.jsonl"]
    assert pts["s2/B_long_a/ckpt.pt"]["ok"] and sha256_of(work / "s2/B_long_a/ckpt.pt") == good
    assert not pts["s2/S_long_a/ckpt.pt"]["ok"] and not (work / "s2/S_long_a/ckpt.pt").exists()  # bad marker hash
    assert not (work / "s2/B_d435/ckpt.pt").exists() and not list(work.rglob("*.tmp"))
    marker = chain_out(work, 5, "test")
    assert marker["checks"]["s2/B_long_a/ckpt.pt"] == good  # the next hop can verify the checkpoint


def test_lr_tie_takes_smaller_and_edge_only_for_strict_optimum():
    out = choose_lr({"1.5e-3": res(4.30), "3e-3": res(4.200), "6e-3": res(4.196)}, 1526)
    assert out["choice"] == "3e-3" and out["argmin"] == "6e-3" and out["extra_point_needed"] is None
    out = choose_lr({"1.5e-3": res(4.30), "3e-3": res(4.25), "6e-3": res(4.20)}, 1526)
    assert out["choice"] == "6e-3" and out["extra_point_needed"] == "0.012"
    out = choose_lr({"1.5e-3": res(4.10), "3e-3": res(4.25), "6e-3": res(4.30)}, 1526)
    assert out["choice"] == "1.5e-3" and out["extra_point_needed"] == "0.00075"


def test_lr_exclusions():
    out = choose_lr({"1.5e-3": res(4.30), "3e-3": res(4.10, frac=0.02), "6e-3": res(4.0, step=900)}, 1526)
    assert out["choice"] == "1.5e-3" and set(out["excluded"]) == {"3e-3", "6e-3"}
    assert choose_lr({"3e-3": res(float("nan"))}, 1526)["choice"] is None


def test_spike_check():
    rows = [{"step": s, "loss": 5.0 - 0.001 * s, "tok_s": 1} for s in range(1, 400)]
    assert not spike_check(rows, warmup=200)["unrecovered_spike"]
    short = [dict(r, loss=r["loss"] + (0.5 if 250 <= r["step"] < 300 else 0)) for r in rows]
    out = spike_check(short, warmup=200)
    assert not out["unrecovered_spike"] and out["at_step"] == 250 and out["max_excess_over_running_min"] > 0.45
    long = [dict(r, loss=r["loss"] + (0.5 if r["step"] >= 250 else 0)) for r in rows]
    assert spike_check(long, warmup=200)["unrecovered_spike"]
    early = [dict(r, loss=r["loss"] + (1.0 if r["step"] < 150 else 0)) for r in rows]  # inside warmup: ignored
    assert spike_check(early, warmup=200)["max_excess_over_running_min"] < 0.01


def test_g2c_rule():
    d20 = {"macro": -0.0228, "web": -0.0195, "code": -0.0227, "math": -0.0263}
    base = ev(3.50, 1.80, 2.50, step=19836)
    out = gate_g2c(base, ev(3.485, 1.785, 2.48, step=19836), d20, 19836)  # delta60 macro -0.0167: r10 0.73
    assert out["verdict"] == "continue" and not out["stop_reasons"] and out["g3_e_10m_part"]
    assert abs(out["r10"] - (-0.05 / 3) / -0.0228) < 1e-9
    out = gate_g2c(base, ev(3.495, 1.795, 2.49, step=19836), d20, 19836)  # delta60 -0.0067: r10 0.29 < 0.4
    assert out["verdict"] == "STOP" and out["stop_reasons"][0].startswith("r10 0.29")
    out = gate_g2c(base, ev(3.52, 1.70, 2.40, step=19836), d20, 19836)  # macro better, web +0.020
    assert out["verdict"] == "STOP" and out["stop_reasons"] == ["web delta60 +0.0200 > +0.010"]
    assert gate_g2c(base, ev(3.4, 1.7, 2.4, step=19000), d20, 19836)["verdict"] is None  # unfinished long run
    assert gate_g2c(base, ev(3.4, 1.7, 2.4, step=19836), {"macro": 0.001}, 19836)["verdict"] is None
    out = gate_g2c(base, ev(3.485, 1.785, 2.48, step=19836), d20, 19836, base40=ev(3.6, 1.9, 2.6, step=13275),
                   sym40=ev(3.58, 1.88, 2.58, step=13275), steps40=13275)
    assert abs(out["delta40"]["macro"] + 0.02) < 1e-9 and abs(out["r40"] - 0.02 / 0.0228) < 1e-9


def test_loss_at_step():
    rows = [{"step": s, "loss": 3.0, "tok_s": 1} for s in range(11880, 12100)] + [{"step": 11989, "eval": {}}]
    rows[11989 - 11880] = {"step": 11989, "loss": 3.8, "tok_s": 1}
    out = loss_at_step(rows, 11989)
    assert out["loss"] == 3.8 and out["median_pm"] == 3.0 and out["excess_over_median"] == 0.8
    assert loss_at_step(rows, 5) is None


def test_s2_4_resumes_the_right_checkpoints():
    runs = s2_4_runs({"eta_B": "3e-3", "eta_S": "3e-3"})

    def resume(rid):
        a = runs[rid].argv("W/s2")
        return a[a.index("--resume") + 1]

    assert resume("S_long_b") == "W/s2/S_long_b/ckpt.pt"  # its own S2-3b checkpoint (step 12575), not S_long_a
    assert resume("B_long_b") == "W/s2/B_long_a/ckpt.pt"
    assert resume("S_d870") == "W/s2/S_long_b/stable_step11283.pt"
    assert resume("B_d870") == "W/s2/B_long_b/stable_step11283.pt"
    a = runs["B_long_b"].argv("W/s2")
    assert "11283" in a[a.index("--keep-steps") + 1].split(",") and a[a.index("--steps") + 1] == "19836"
    assert all(runs[r].lr == "3e-3" for q in S2_4_QUEUES.values() for r in q)
    assert S2_4_QUEUES == {0: ["B_long_b"], 1: ["S_long_b", "S_d870", "B_d870"]} and S2_4_WAIT == {"B_d870": "B_long_b"}


def runner(tmp_path, dry=True, hours=1.0):
    args = argparse.Namespace(max_hours=hours, work=str(tmp_path), dry_run=dry, inject_fail="")
    return Runner(args, Status(tmp_path, "test"), "")


def test_dry_run_maps_both_stable_points(tmp_path):
    a = runner(tmp_path).shrink(["--keep-steps", "5642,11283", "--resume", "x/S_long_b/stable_step11283.pt",
                                 "--stop-at", "5642", "--steps", "19836"])
    assert a[a.index("--keep-steps") + 1] == "4,6" and a[a.index("--resume") + 1] == "x/S_long_b/stable_step6.pt"
    assert a[a.index("--stop-at") + 1] == "4" and a[a.index("--steps") + 1] == "8"


def test_b_d870_waits_for_the_stable_checkpoint(tmp_path):
    r = runner(tmp_path)
    target = tmp_path / "s2" / "B_long_b" / "stable_step11283.pt"
    r.status.run("B_long_b", state="running")

    def produce():
        time.sleep(1.5)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"ckpt")

    threading.Thread(target=produce).start()
    t0 = time.time()
    assert r.await_resume("B_d870", target, "B_long_b", gpu=1) and time.time() - t0 >= 1.0
    missing = tmp_path / "s2" / "B_long_b" / "never.pt"
    r.status.run("B_long_b", state="failed rc=1")  # producer ended without the file: do not wait any longer
    t0 = time.time()
    assert not r.await_resume("B_d870", missing, "B_long_b", gpu=1) and time.time() - t0 < 5
