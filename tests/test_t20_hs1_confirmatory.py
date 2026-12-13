"""Tests for HS-1 confirmatory orchestration, aggregate() gates, and independent audit.

Kept separate from tests/test_t19_hybrid_h1b.py so the frozen protocol SHA-256
of test_t19_hybrid_h1b.py (95626004...) stays untouched. CPU only; no training.
"""
import ast
import hashlib
import json
import types
from pathlib import Path

import pytest

from scripts import hs1_audit, hs1_confirmatory_bundle, hs1_confirmatory_run, hs1_run


def _write_preds_and_eval(runs_dir: Path, arm: str, seed: int, task: str,
                          *, choice_upd_acc: float = 0.8, free_upd_acc: float = 0.7,
                          copy_acc: float = 1.0, n_pairs: int = 10,
                          placebo_eval: bool = False):
    suffix = "_placeboeval" if placebo_eval else ""
    tag = f"{arm}_s{seed}_{task}_confirmatory{suffix}"
    preds = []
    metrics = {}
    if task == "state":
        n_upd = n_pairs // 2
        n_ok = round(choice_upd_acc * (n_upd * 2))
        n_fok = round(free_upd_acc * (n_upd * 2))
        idx = 0
        for pid in range(n_pairs):
            upd = pid < n_upd
            for w in (0, 1):
                gold = 80 + ((pid * 2 + w) % 10)
                if upd:
                    c_ok = idx < n_ok
                    f_ok = idx < n_fok
                    idx += 1
                else:
                    c_ok = True
                    f_ok = True
                pred_c = gold if c_ok else (80 + ((gold - 80 + 1) % 10))
                pred_f = gold if f_ok else (80 + ((gold - 80 + 2) % 10))
                cands = sorted({gold, 80 + ((gold - 80 + 1) % 10), 80 + ((gold - 80 + 2) % 10)})
                preds.append({
                    "task": "state", "pair_id": pid, "world": w, "gold": gold,
                    "pred_free": pred_f, "pred_choice": pred_c,
                    "logit_gold": 1.0, "margin": 0.5,
                    "choice_correct": int(c_ok), "free_correct": int(f_ok),
                    "qkey_updated": upd, "k": 4, "filler": 8, "n_updates": 2,
                    "candidates": cands, "cell": "state_gated",
                })
        # Also include single-world OOD rows with pair_id=None and qkey_updated=True
        # (regression guard for aggregate() sorted(pair_id) TypeError bug).
        for ood_cell in ("state_k8", "state_filler64", "state_upd4", "state_upd6"):
            preds.append({
                "task": "state", "pair_id": None, "world": 0, "gold": 81,
                "pred_free": 81, "pred_choice": 81, "logit_gold": 1.0, "margin": 0.5,
                "choice_correct": 1, "free_correct": 1, "qkey_updated": True,
                "k": 8, "filler": 8, "n_updates": 2, "candidates": [81, 82], "cell": ood_cell,
            })
        upd_rows = [r for r in preds if r["cell"] == "state_gated" and r["qkey_updated"]]
        notupd_rows = [r for r in preds if r["cell"] == "state_gated" and not r["qkey_updated"]]
        by_pair = {}
        for r in upd_rows + notupd_rows:
            by_pair.setdefault(r["pair_id"], []).append(r["choice_correct"])
        metrics["state_gated"] = {
            "n_worlds": n_pairs * 2,
            "choice_acc": sum(r["choice_correct"] for r in upd_rows + notupd_rows) / (n_pairs * 2),
            "free_acc": sum(r["free_correct"] for r in upd_rows + notupd_rows) / (n_pairs * 2),
            "choice_acc_updated": sum(r["choice_correct"] for r in upd_rows) / len(upd_rows),
            "choice_acc_not_updated": sum(r["choice_correct"] for r in notupd_rows) / len(notupd_rows),
            "free_acc_updated": sum(r["free_correct"] for r in upd_rows) / len(upd_rows),
            "n_updated_worlds": len(upd_rows),
            "pair_choice_acc": sum(int(all(v)) for v in by_pair.values()) / len(by_pair),
            "n_pairs": n_pairs,
            "n_updated_pairs": n_upd,
        }
    elif task == "copy":
        n = 10
        n_ok = round(copy_acc * n)
        for i in range(n):
            gold = [80, 81, 82, 83]
            pred = list(gold) if i < n_ok else [80, 81, 82, 99]
            preds.append({
                "task": "copy", "gold_continuation": gold, "pred_free_seq": pred,
                "free_exact": int(pred == gold),
                "free_token_acc": sum(int(a == b) for a, b in zip(pred, gold)) / len(gold),
                "length": 8, "cell": "copy_L8",
            })
        metrics["copy_L8"] = {
            "n": n,
            "free_exact": sum(r["free_exact"] for r in preds) / n,
            "free_token_acc": sum(r["free_token_acc"] for r in preds) / n,
        }
    elif task == "vb":
        for i, ok in enumerate((1, 0)):
            preds.append({
                "task": "vb", "pair_id": 0, "world": i, "gold": 80,
                "pred_free": 80 if ok else 81, "pred_choice": 80 if ok else 81,
                "logit_gold": 1.0, "margin": 0.1,
                "choice_correct": ok, "free_correct": ok,
                "qkey_updated": False, "k": 4, "filler": 8, "n_updates": 0,
                "candidates": [80, 81], "cell": "vb_gated",
            })
        metrics["vb_gated"] = {
            "n_worlds": 2, "choice_acc": 0.5, "free_acc": 0.5,
            "choice_acc_updated": None, "choice_acc_not_updated": 0.5,
            "free_acc_updated": None, "n_updated_worlds": 0,
            "pair_choice_acc": 0.0, "n_pairs": 1, "n_updated_pairs": 0,
        }

    (runs_dir / f"{tag}_eval.json").write_text(json.dumps({
        "tag": tag, "arm": arm, "seed": seed, "placebo_eval": placebo_eval, "metrics": metrics
    }))
    (runs_dir / f"{tag}_preds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in preds))


def _write_run_json(runs_dir: Path, arm: str, seed: int, task: str,
                    *, status: str = "completed", steps: int = 3200, last_step: int | None = None):
    (runs_dir / f"{arm}_s{seed}_{task}.json").write_text(json.dumps({
        "tag": f"{arm}_s{seed}_{task}", "arm": arm, "seed": seed, "task": task,
        "status": status, "steps_planned": steps,
        "last_step": steps if last_step is None else last_step,
        "train_wall_s": 10.0,
    }))


def _populate_synthetic_confirmatory(base: Path, *, hb_state=0.8, tr4w_state=0.5,
                                     hbp_state=0.6, tr4f_state=0.6,
                                     hb_copy=1.0, tr4_copy=1.0,
                                     hb_free=0.7, tr4w_free=0.6):
    runs_dir = base / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for s in (1, 2, 3, 4, 5):
        for arm, acc, facc in (("HB", hb_state, hb_free), ("TR4W", tr4w_state, tr4w_free),
                               ("HB_P", hbp_state, 0.5), ("TR4F", tr4f_state, 0.5), ("TR4", 0.3, 0.3)):
            steps = 4775 if arm == "TR4F" else 3200
            _write_run_json(runs_dir, arm, s, "state", steps=steps)
            _write_preds_and_eval(runs_dir, arm, s, "state", choice_upd_acc=acc, free_upd_acc=facc)
        _write_preds_and_eval(runs_dir, "HB", s, "state", choice_upd_acc=0.4, free_upd_acc=0.3, placebo_eval=True)
        for arm, cacc in (("HB", hb_copy), ("TR4", tr4_copy), ("TR4W", 1.0), ("TR4F", 1.0)):
            steps = 1492 if arm == "TR4F" else 1000
            _write_run_json(runs_dir, arm, s, "copy", steps=steps)
            _write_preds_and_eval(runs_dir, arm, s, "copy", copy_acc=cacc)
    for s in (1, 2, 3):
        for arm in ("TR4", "HB"):
            _write_run_json(runs_dir, arm, s, "vb", steps=1600)
            _write_preds_and_eval(runs_dir, arm, s, "vb")
    # Also write a pilot eval in the same dir to prove pilot evals never leak into aggregate()
    (runs_dir / "HB_s1_state_pilot_eval.json").write_text(json.dumps({
        "tag": "HB_s1_state_pilot", "arm": "HB", "seed": 1, "placebo_eval": False,
        "metrics": {"state_gated": {"choice_acc_updated": 0.0, "free_acc_updated": 0.0, "n_updated_pairs": 1}},
    }))


def test_aggregate_merges_tasks_ignores_ood_none_pair_id_and_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(hs1_run, "OUT", tmp_path)
    _populate_synthetic_confirmatory(tmp_path)
    out = hs1_run.aggregate(None)
    assert out["verdict"] == "GO"
    assert all(out["gates"].values()), out["gates"]
    assert len(out["placebo_eval_HB_state_updated"]) == 5
    assert out["bootstrap_ci_HB_vs_TR4W_updated"][0] > 0


@pytest.mark.parametrize("kw,failed_gate", [
    ({"hb_copy": 0.9}, "2_copy_worst_ge_0.98"),
    ({"hbp_state": 0.78}, "3_mechanism_mean_ge_0.05"),
    ({"tr4f_state": 0.78}, "4_isoflop_mean_ge_0.05"),
    ({"hb_free": 0.5, "tr4w_free": 0.6}, "6_free_mean_ge_-0.02"),
    ({"hb_state": 0.5, "tr4w_state": 0.5}, "1_effect_mean_ge_0.10"),
])
def test_aggregate_gate_failures(tmp_path, monkeypatch, kw, failed_gate):
    monkeypatch.setattr(hs1_run, "OUT", tmp_path)
    _populate_synthetic_confirmatory(tmp_path, **kw)
    out = hs1_run.aggregate(None)
    assert out["verdict"] == "NO-GO"
    assert out["gates"][failed_gate] is False


def test_aggregate_handles_nonfinite_missing_eval_without_keyerror(tmp_path, monkeypatch):
    monkeypatch.setattr(hs1_run, "OUT", tmp_path)
    _populate_synthetic_confirmatory(tmp_path)
    # Simulate HB seed 3 copy failing with INVALID_NONFINITE and having no eval file
    _write_run_json(tmp_path / "runs", "HB", 3, "copy", status="INVALID_NONFINITE", steps=1000, last_step=400)
    (tmp_path / "runs" / "HB_s3_copy_confirmatory_eval.json").unlink()
    (tmp_path / "diagnostics").mkdir(parents=True, exist_ok=True)
    (tmp_path / "diagnostics" / "HB_s3_copy_nonfinite.json").write_text("{}")
    out = hs1_run.aggregate(None)
    assert out["verdict"] == "NO-GO"
    assert out["gates"]["5_stability_complete"] is False
    assert out["gates"]["2_copy_worst_ge_0.98"] is False


def test_aggregate_catches_tr4f_copy_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(hs1_run, "OUT", tmp_path)
    _populate_synthetic_confirmatory(tmp_path)
    _write_run_json(tmp_path / "runs", "TR4F", 2, "copy", status="completed", steps=1492, last_step=1400)
    out = hs1_run.aggregate(None)
    assert out["gates"]["5_stability_complete"] is False
    assert out["verdict"] == "NO-GO"


def test_confirmatory_run_arm_skips_eval_on_nonfinite_and_resumes_step_ckpt(tmp_path, monkeypatch):
    monkeypatch.setattr(hs1_confirmatory_run, "OUT", tmp_path)
    (tmp_path / "checkpoints").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)

    # 1) Nonfinite training must NOT call evaluate_one(ckpt=None)
    eval_calls = []
    monkeypatch.setattr(hs1_run, "train_one", lambda args: {"status": "INVALID_NONFINITE", "last_step": 10})
    monkeypatch.setattr(hs1_run, "evaluate_one", lambda args: eval_calls.append(args))
    rec = hs1_confirmatory_run.run_arm("HB", 1, "state", placebo_eval=True)
    assert rec["status"] == "INVALID_NONFINITE"
    assert eval_calls == []

    # 2) Highest step checkpoint is passed as resume=... when final.pt is missing
    (tmp_path / "checkpoints" / "HB_s2_state_step250.pt").write_bytes(b"a")
    (tmp_path / "checkpoints" / "HB_s2_state_step500.pt").write_bytes(b"b")
    seen_resume = []

    def fake_train(args):
        seen_resume.append(args.resume)
        (tmp_path / "checkpoints" / "HB_s2_state_final.pt").write_bytes(b"final")
        return {"status": "completed", "last_step": 3200, "train_wall_s": 50.0}

    monkeypatch.setattr(hs1_run, "train_one", fake_train)
    hs1_confirmatory_run.run_arm("HB", 2, "state", placebo_eval=True)
    assert seen_resume == [str(tmp_path / "checkpoints" / "HB_s2_state_step500.pt")]
    assert len(eval_calls) == 2 and eval_calls[0].placebo_eval is False and eval_calls[1].placebo_eval is True


def test_confirmatory_run_arm_completes_missing_placeboeval_without_retrain(tmp_path, monkeypatch):
    monkeypatch.setattr(hs1_confirmatory_run, "OUT", tmp_path)
    (tmp_path / "checkpoints").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)
    _write_run_json(tmp_path / "runs", "HB", 1, "state", steps=3200)
    (tmp_path / "checkpoints" / "HB_s1_state_final.pt").write_bytes(b"final")
    (tmp_path / "runs" / "HB_s1_state_confirmatory_eval.json").write_text("{}")

    train_calls, eval_calls = [], []
    monkeypatch.setattr(hs1_run, "train_one", lambda args: train_calls.append(args))
    monkeypatch.setattr(hs1_run, "evaluate_one", lambda args: eval_calls.append(args))
    hs1_confirmatory_run.run_arm("HB", 1, "state", placebo_eval=True)
    assert train_calls == []
    assert len(eval_calls) == 1 and eval_calls[0].placebo_eval is True


def test_confirmatory_wall_guard_stops_and_flag_continues(tmp_path, monkeypatch):
    monkeypatch.setattr(hs1_confirmatory_run, "OUT", tmp_path)
    monkeypatch.setattr(hs1_confirmatory_run.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hs1_confirmatory_run.torch.cuda, "get_device_name", lambda idx: "Tesla T4")
    monkeypatch.setattr(hs1_run, "pin_determinism", lambda: {"torch": "2.11.0+cu130", "cuda": "13.0", "cudnn": "91002"})
    monkeypatch.setattr(hs1_run, "probe", lambda args: 0.05)

    ran = []

    def fake_run_arm(arm, seed, task, placebo_eval=False):
        ran.append((arm, seed, task))
        return {"status": "completed", "train_wall_s": 1700.0}

    monkeypatch.setattr(hs1_confirmatory_run, "run_arm", fake_run_arm)
    monkeypatch.setattr(hs1_confirmatory_run, "stage_from_kaggle_input", lambda: 0)
    res = hs1_confirmatory_run.main([])
    assert res["status"] == "HB_WALL_GUARD_STOP"
    assert ran == [("HB", 1, "state")]

    ran.clear()
    monkeypatch.setattr(hs1_run, "aggregate", lambda _: {"verdict": "GO"})
    res2 = hs1_confirmatory_run.main(["--allow-hb-over-guard"])
    assert res2["status"] == "completed"
    assert len(ran) > 1


def test_stage_from_kaggle_input_copies_missing_only(tmp_path, monkeypatch):
    out_dir = tmp_path / "work"
    inp_dir = tmp_path / "kaggle_input"
    src_runs = inp_dir / "ds" / "palimpsa_code" / "runs" / "hs1" / "runs"
    src_runs.mkdir(parents=True)
    (src_runs / "HB_s1_state.json").write_text('{"from": "input"}')
    (out_dir / "runs").mkdir(parents=True)
    (out_dir / "runs" / "existing.json").write_text('{"keep": true}')
    monkeypatch.setattr(hs1_confirmatory_run, "OUT", out_dir)
    n = hs1_confirmatory_run.stage_from_kaggle_input(inp_dir)
    assert n == 1
    assert json.loads((out_dir / "runs" / "HB_s1_state.json").read_text())["from"] == "input"
    assert json.loads((out_dir / "runs" / "existing.json").read_text())["keep"] is True


def test_confirmatory_bundle_parses_and_unpacks_with_matching_hashes(tmp_path):
    import base64
    cell = Path("runs/hs1/kaggle/hs1_confirmatory_cell.py")
    assert cell.exists()
    src = cell.read_text()
    ast.parse(src)
    ns = {}
    prefix = src.split("\ntry:\n", 1)[0]
    exec(prefix, ns)
    files = ns["FILES"]
    assert "runs/hs1/protocol.json" in files
    assert files["runs/hs1/protocol.json"][0] == "8cd639c5745c6d4a9b86b35d57a62af3ca10427220c9640c1136e774fdaf1110"
    for rel, (digest, b64) in files.items():
        raw = base64.b64decode(b64)
        assert hashlib.sha256(raw).hexdigest() == digest, rel
        assert hashlib.sha256(Path(rel).read_bytes()).hexdigest() == digest, rel
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    assert (tmp_path / "scripts" / "hs1_confirmatory_run.py").exists()
    assert (tmp_path / "docs" / "architecture_discovery" / "hybrid_memory" / "HS1_AMENDMENT_2026-12-12.md").exists()


def test_hs1_audit_passes_on_v21_pilot_and_catches_tampering(tmp_path):
    res = hs1_audit.audit_directory(Path("runs/hs1/kaggle_v21"), mode="pilot")
    assert res["all_pass"], res
    assert res["n_eval_files"] == 6
    assert res["bad_flags"] == 0 and res["bad_h5_token_checks"] == 0

    # Tamper a recorded metric in a temp copy and verify the audit catches it
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)
    _write_preds_and_eval(runs_dir, "HB", 1, "state", choice_upd_acc=0.8)
    eval_path = runs_dir / "HB_s1_state_confirmatory_eval.json"
    bad = json.loads(eval_path.read_text())
    bad["metrics"]["state_gated"]["choice_acc_updated"] = 0.99
    eval_path.write_text(json.dumps(bad))
    res_bad = hs1_audit.audit_directory(tmp_path, mode="confirmatory")
    assert not res_bad["all_pass"]
    assert any("choice_acc_updated" in m for m in res_bad["mismatches"])


def test_hs1_audit_passes_full_synthetic_confirmatory(tmp_path, monkeypatch):
    # Ensure _check_pred_flags_and_h5 runs on synthetic rows without real-eval-set H5 comparison
    monkeypatch.setattr(hs1_run, "OUT", tmp_path)
    _populate_synthetic_confirmatory(tmp_path)
    hs1_run.aggregate(None)
    monkeypatch.setattr(hs1_audit.h1, "build_eval_sets_hs1", lambda: {})
    res = hs1_audit.audit_directory(tmp_path, mode="confirmatory")
    assert res["all_pass"], res
    assert res["gate_audit"]["summary_matches"] is True
    assert res["gate_audit"]["recomputed_verdict"] == "GO"


def test_train_one_resume_preserves_history_and_wall(tmp_path, monkeypatch):
    import torch
    from scripts import hs1_data as h1
    monkeypatch.setattr(hs1_run, "OUT", tmp_path)

    # First run 2 CPU smoke steps and save a resume checkpoint manually at step 2
    args1 = hs1_confirmatory_run.ns(arm="HB", seed=1, task="state", steps=4,
                                    allow_cpu_smoke=True, monitor_every=2, device="cpu")
    adapter = hs1_run.build_adapter("HB", 1, "cpu")
    opt = torch.optim.AdamW(adapter.module.parameters(), lr=hs1_run.LR,
                            betas=(0.9, 0.95), weight_decay=0.01, eps=1e-8)
    rng = h1.stream_rng_hs1("state", 1)
    ckpt = tmp_path / "checkpoints" / "HB_s1_state_step2.pt"
    hs1_run.save_ckpt(ckpt, adapter, opt, 2, rng, 128, "cpu", variant_tag="HB")
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / "HB_s1_state.json").write_text(json.dumps({
        "tag": "HB_s1_state", "status": "running", "train_wall_s": 12.5,
        "loss_history": [{"step": 2, "loss": 5.0}],
        "monitor_history": [{"step": 2, "monitor": []}],
        "dev_history": [],
    }))
    args_res = hs1_confirmatory_run.ns(arm="HB", seed=1, task="state", steps=4,
                                       resume=str(ckpt), allow_cpu_smoke=True,
                                       monitor_every=2, device="cpu")
    rec = hs1_run.train_one(args_res)
    assert rec["status"] == "completed" and rec["last_step"] == 4
    assert rec["train_wall_s"] >= 12.5
    assert [r["step"] for r in rec["loss_history"]] == [2, 4]
    assert [r["step"] for r in rec["monitor_history"]] == [2, 4]
