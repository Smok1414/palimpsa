"""HS-1 pilot driver (runs inside the single bundle cell on Kaggle T4).

Executes, in order:
  1. T4 smoke: throughput probe (20 steps, state) for every protocol arm
     (TR4, TR4W, HB, HB_P, TR4F, A4) + copy probes for TR4/HB.
  2. Checkpoint/resume exactness on GPU (HB, tiny): continuous 12 steps vs
     5 + resume + 7; compares final parameters exactly.
  3. Q4 pilot: A4 seeds 901-903, State 3200 steps on pilot streams;
     mean choice_updated on pilot-dev >= 0.80 (frozen protocol).
  4. Q5 pilot: TR4 seeds 901-903, same budget; mean choice_updated <= 0.90.
Resumable: completed pilot train/eval records are skipped, never repeated.
Writes runs/hs1/pilot_summary.json; prints PILOT_DONE. No confirmatory runs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

OUT = Path(__file__).resolve().parent.parent / "runs" / "hs1"


def ns(**kw):
    base = dict(arm=None, seed=1, task="state", steps=None, pilot=False, resume=None,
                allow_cpu_smoke=False, dev_eval=False, monitor_every=100,
                inject_nan_at_step=None, device="auto", ckpt=None,
                eval_set="confirmatory", placebo_eval=False)
    base.update(kw)
    return argparse.Namespace(**base)


def pilot_done(arm, seed):
    f = OUT / "runs" / f"{arm}_s{seed}_state_pilot_eval.json"
    return f.exists()


def run_pilot(arm, seed):
    from scripts.hs1_run import train_one, evaluate_one
    tag = f"{arm}_s{seed}_state_pilot"
    if pilot_done(arm, seed):
        print(f"skip completed {tag}", flush=True)
        return
    train_one(ns(arm=arm, seed=seed, task="state", pilot=True))
    ckpt = OUT / "checkpoints" / f"{tag}_final.pt"
    evaluate_one(ns(arm=arm, seed=seed, task="state", pilot=False, ckpt=str(ckpt),
                    eval_set="pilot"))


def pilot_metric(arm, seed):
    f = OUT / "runs" / f"{arm}_s{seed}_state_pilot_eval.json"
    m = json.loads(f.read_text())["metrics"]["state_gated"]
    return m["choice_acc_updated"], m["n_updated_pairs"]


def main():
    print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA'}", flush=True)
    assert torch.cuda.is_available(), "Kaggle GPU required; refusing CPU fallback"
    t_start = time.time()
    from scripts.hs1_run import probe
    probes = {}
    for arm in ("TR4", "TR4W", "HB", "HB_P", "TR4F", "A4"):
        probes[f"{arm}:state"] = probe(ns(arm=arm, seed=1, task="state"))
    for arm in ("TR4", "HB"):
        probes[f"{arm}:copy"] = probe(ns(arm=arm, seed=1, task="copy"))
    print("PROBES " + json.dumps(probes), flush=True)

    # --- checkpoint/resume exactness on GPU (manual loop, shared schedule total=12) ---
    from scripts.hs1_run import build_adapter, answer_loss, lr_at, save_ckpt, load_ckpt, pin_determinism
    from scripts import p1e_data as _p1e
    pin_determinism()
    dev = "cuda"
    TOTAL, SPLIT = 12, 5

    def manual_run(resume_at_split):
        adapter = build_adapter("HB", 77, dev)
        opt = torch.optim.AdamW(adapter.module.parameters(), lr=3e-3, betas=(0.9, 0.95),
                                weight_decay=0.01, eps=1e-8)
        rng = h1_stream(77)
        last = None
        for step in range(1, TOTAL + 1):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, TOTAL)
            adapter.module.train()
            exs = [train_ex(rng) for _ in range(64)]
            rows, targets, _l = _p1e.pack_batch(exs)
            loss, _ns = answer_loss(adapter, rows, targets)
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(adapter.module.parameters(), 1.0)
            from palimpsa.hybrid import check_finite_step
            check_finite_step(loss=float(loss.item()), grad_norm=float(gn),
                              params=adapter.module.parameters())
            opt.step()
            last = float(loss.item())
            if resume_at_split and step == SPLIT:
                save_ckpt(OUT / "checkpoints" / "HB_resume_smoke.pt", adapter, opt, step, rng, 0, dev, variant_tag="HB")
                # fresh adapter+optimizer, restore, continue manual loop by recursion guard:
                adapter2 = build_adapter("HB", 999, dev)
                opt2 = torch.optim.AdamW(adapter2.module.parameters(), lr=3e-3, betas=(0.9, 0.95),
                                         weight_decay=0.01, eps=1e-8)
                load_ckpt(OUT / "checkpoints" / "HB_resume_smoke.pt", adapter2, opt2, dev, expected_tag="HB", require_optimizer=True)
                adapter, opt = adapter2, opt2
                rng.setstate(torch.load(OUT / "checkpoints" / "HB_resume_smoke.pt", map_location="cpu", weights_only=False)["stream_rng_state"])
        return adapter, last

    def h1_stream(seed):
        from scripts import hs1_data as _h1
        return _h1.stream_rng_hs1("state", seed)

    def train_ex(rng):
        from scripts import hs1_data as _h1
        return _h1.train_example_hs1(rng, "state")

    torch.manual_seed(20261251)
    ad_full, loss_full = manual_run(False)
    torch.manual_seed(20261251)
    ad_res, loss_res = manual_run(True)
    maxdiff = max((v.detach().cpu() - ad_full.module.state_dict()[k].detach().cpu()).abs().max().item()
                  for k, v in ad_res.module.state_dict().items())
    resume_exact = (maxdiff == 0.0)
    print(f"RESUME exact={resume_exact} max_param_diff={maxdiff:.3e} loss_full={loss_full} loss_resumed={loss_res}", flush=True)

    # --- Q4 / Q5 pilots ---
    for s in (901, 902, 903):
        run_pilot("A4", s)
    q4_vals = [pilot_metric("A4", s)[0] for s in (901, 902, 903)]
    q4_mean = sum(q4_vals) / len(q4_vals)
    q4_pass = q4_mean >= 0.80
    print(f"Q4 A4 choice_updated per-seed={q4_vals} mean={q4_mean:.4f} pass={q4_pass}", flush=True)
    for s in (901, 902, 903):
        run_pilot("TR4", s)
    q5_vals = [pilot_metric("TR4", s)[0] for s in (901, 902, 903)]
    q5_mean = sum(q5_vals) / len(q5_vals)
    q5_pass = q5_mean <= 0.90
    print(f"Q5 TR4 choice_updated per-seed={q5_vals} mean={q5_mean:.4f} pass={q5_pass}", flush=True)

    summary = {
        "device": torch.cuda.get_device_name(0),
        "probes_sec_per_step": probes,
        "resume_exact_last_loss": bool(resume_exact),
        "Q4": {"arm": "A4", "per_seed": q4_vals, "mean": q4_mean, "pass": bool(q4_pass),
               "criterion": "mean choice_updated on pilot-dev >= 0.80"},
        "Q5": {"arm": "TR4", "per_seed": q5_vals, "mean": q5_mean, "pass": bool(q5_pass),
               "criterion": "mean choice_updated on pilot-dev <= 0.90"},
        "wall_s_total": time.time() - t_start,
    }
    (OUT / "pilot_summary.json").write_text(json.dumps(summary, indent=1))
    print("PILOT_SUMMARY " + json.dumps(summary), flush=True)
    print(f"PILOT_DONE wall_s={time.time()-t_start:.1f} Q4={q4_pass} Q5={q5_pass}", flush=True)


if __name__ == "__main__":
    main()
