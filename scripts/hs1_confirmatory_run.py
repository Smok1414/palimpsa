"""HS-1 confirmatory driver (inside the single bundle cell on Kaggle T4).

Frozen protocol: runs/hs1/protocol.json (SHA verified by the bundle cell);
dated amendment: docs/architecture_discovery/hybrid_memory/HS1_AMENDMENT_2026-12-12.md
(env cu130 accepted, cudnn logged, HB wall guard >1600s on seed 1 stops HB rest).
Order: probes -> HB State seed1 (guard) -> State arms/seeds -> Copy -> VB ->
placebo-at-eval for HB State seeds -> aggregate. Completed arm-seeds (final
checkpoint + eval record present) are skipped, never repeated.
Writes runs/hs1/confirmatory_summary.json; prints CONFIRMATORY_DONE.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

OUT = Path(__file__).resolve().parent.parent / "runs" / "hs1"
HB_WALL_GUARD_S = 1600.0


def ns(**kw):
    base = dict(arm=None, seed=1, task="state", steps=None, pilot=False, resume=None,
                allow_cpu_smoke=False, dev_eval=False, monitor_every=100,
                inject_nan_at_step=None, device="auto", ckpt=None,
                eval_set="confirmatory", placebo_eval=False)
    base.update(kw)
    return argparse.Namespace(**base)


def done_eval(arm, seed, task, placebo_eval=False):
    main_ok = (OUT / "runs" / f"{arm}_s{seed}_{task}_confirmatory_eval.json").exists()
    if not placebo_eval:
        return main_ok
    plac_ok = (OUT / "runs" / f"{arm}_s{seed}_{task}_confirmatory_placeboeval_eval.json").exists()
    return main_ok and plac_ok


def _latest_step_ckpt(tag):
    ckpt_dir = OUT / "checkpoints"
    if not ckpt_dir.exists():
        return None
    best_step, best_path = -1, None
    pat = re.compile(rf"^{re.escape(tag)}_step(\d+)\.pt$")
    for p in ckpt_dir.iterdir():
        m = pat.match(p.name)
        if m:
            step = int(m.group(1))
            if step > best_step:
                best_step, best_path = step, p
    return best_path


def stage_from_kaggle_input(input_root=Path("/kaggle/input")):
    """Stage prior hs1 runs/checkpoints/diagnostics from attached Kaggle input datasets."""
    if not input_root.exists():
        return 0
    copied = 0
    for sub in ("runs", "checkpoints", "diagnostics"):
        for src in input_root.rglob(f"runs/hs1/{sub}/*"):
            if not src.is_file():
                continue
            dst = OUT / sub / src.name
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(src, tmp)
            tmp.replace(dst)
            copied += 1
    if copied:
        print(f"staged {copied} prior hs1 files from {input_root}", flush=True)
    return copied


def run_arm(arm, seed, task, placebo_eval=False):
    from scripts.hs1_run import train_one, evaluate_one
    tag = f"{arm}_s{seed}_{task}"
    run_json = OUT / "runs" / f"{tag}.json"
    final_ckpt = OUT / "checkpoints" / f"{tag}_final.pt"

    if run_json.exists():
        prev_rec = json.loads(run_json.read_text())
        if prev_rec.get("status") == "INVALID_NONFINITE":
            print(f"skip INVALID_NONFINITE {tag} (not re-run or evaluated)", flush=True)
            return prev_rec
    else:
        prev_rec = None

    if done_eval(arm, seed, task, placebo_eval=placebo_eval):
        print(f"skip completed {tag}", flush=True)
        return prev_rec

    if not (final_ckpt.exists() and prev_rec and prev_rec.get("status") == "completed"):
        resume_ckpt = _latest_step_ckpt(tag)
        rec = train_one(ns(arm=arm, seed=seed, task=task,
                           resume=str(resume_ckpt) if resume_ckpt else None))
    else:
        rec = prev_rec

    if rec.get("status") != "completed" or not final_ckpt.exists():
        print(f"skip eval for non-completed {tag} (status={rec.get('status')})", flush=True)
        return rec

    if not (OUT / "runs" / f"{tag}_confirmatory_eval.json").exists():
        evaluate_one(ns(arm=arm, seed=seed, task=task, ckpt=str(final_ckpt)))
    if placebo_eval and not (OUT / "runs" / f"{tag}_confirmatory_placeboeval_eval.json").exists():
        evaluate_one(ns(arm=arm, seed=seed, task=task, ckpt=str(final_ckpt), placebo_eval=True))
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-hb-over-guard", action="store_true",
                    help="Continue past HB seed 1 > 1600s wall guard (requires separate owner ok)")
    cli = ap.parse_args(argv)

    print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA'}", flush=True)
    assert torch.cuda.is_available(), "Kaggle GPU required; refusing CPU fallback"
    t_start = time.time()
    stage_from_kaggle_input()
    from scripts.hs1_run import probe, aggregate, pin_determinism
    pins = pin_determinism()
    print("PINS " + json.dumps(pins), flush=True)
    probes = {}
    for arm in ("TR4", "TR4W", "HB", "HB_P", "TR4F", "A4"):
        probes[f"{arm}:state"] = probe(ns(arm=arm, seed=1, task="state"))
    for arm in ("TR4", "HB"):
        probes[f"{arm}:copy"] = probe(ns(arm=arm, seed=1, task="copy"))
    print("PROBES " + json.dumps(probes), flush=True)

    summary = {"device": torch.cuda.get_device_name(0), "determinism_pins": pins,
               "probes_sec_per_step": probes, "status": "running"}
    # HB wall guard: seed 1 State first
    rec_hb1 = run_arm("HB", 1, "state", placebo_eval=True)
    hb1_wall = rec_hb1.get("train_wall_s") if rec_hb1 is not None else None
    if hb1_wall is None:
        rj = OUT / "runs" / "HB_s1_state.json"
        hb1_wall = json.loads(rj.read_text()).get("train_wall_s") if rj.exists() else None
    summary["hb_seed1_wall_s"] = hb1_wall
    print(f"HB_SEED1_WALL {hb1_wall}", flush=True)
    if not cli.allow_hb_over_guard and hb1_wall is not None and hb1_wall > HB_WALL_GUARD_S:
        summary["status"] = "HB_WALL_GUARD_STOP"
        summary["wall_s_total"] = time.time() - t_start
        (OUT / "confirmatory_summary.json").write_text(json.dumps(summary, indent=1))
        print("CONFIRMATORY_DONE status=HB_WALL_GUARD_STOP", flush=True)
        return summary

    for seed in (1, 2, 3, 4, 5):
        for arm in ("TR4", "TR4W", "HB_P", "TR4F"):
            run_arm(arm, seed, "state")
        if seed != 1:
            run_arm("HB", seed, "state", placebo_eval=True)
    for seed in (1, 2, 3):
        run_arm("A4", seed, "state")
    for seed in (1, 2, 3, 4, 5):
        for arm in ("TR4", "TR4W", "HB", "TR4F"):
            run_arm(arm, seed, "copy")
    for seed in (1, 2, 3):
        for arm in ("TR4", "HB"):
            run_arm(arm, seed, "vb")
    agg = aggregate(None)
    summary["aggregate"] = agg
    if (OUT / "summary.json").exists():
        from scripts.hs1_audit import audit_directory
        aud = audit_directory(OUT, mode="confirmatory")
        (OUT / "scoring_audit_confirmatory.json").write_text(json.dumps(aud, indent=1))
        summary["scoring_audit_all_pass"] = aud["all_pass"]
    summary["status"] = "completed"
    summary["wall_s_total"] = time.time() - t_start
    (OUT / "confirmatory_summary.json").write_text(json.dumps(summary, indent=1))
    print("CONFIRMATORY_SUMMARY " + json.dumps(summary), flush=True)
    print(f"CONFIRMATORY_DONE wall_s={time.time()-t_start:.1f} verdict={agg.get('verdict')}", flush=True)
    return summary


if __name__ == "__main__":
    main()
