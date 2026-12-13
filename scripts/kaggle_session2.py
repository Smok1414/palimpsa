"""Second Kaggle session: rerun of the session-1 steps that hit CUDA OOM, after the chunked-loss fix.

Steps (each skipped if the remaining budget is smaller than its estimate):
  1. sha256 check of the attached dataset (abort on any mismatch);
  2a. CUDA unit tests (not slow), incl. T10: chunked loss vs full loss, and its memory use;
  2b. G0 on the real training loop, 100M Base and SymA at the same micro-batch 4 (global batch 8192 tokens,
      as in session 1), for tokens/s, the SymA/Base ratio and peak memory;
  4a. 10M SymA smoke: 25 steps, stop, resume to 50 (evaluation at 50);
  4r. resume check: the same 10M SymA run without interruption up to step 35; the per-step loss after the resume
      (steps 26-35) is compared with it (criterion: see resume_check; atomics are non-deterministic);
  4b. 10M Base smoke, 50 steps;
  4c. offline evaluation of the 4a checkpoint: validation, BLiMP, LAMBADA (subsets, internet is off).
Results: <out>/summary.json and per-step logs.

Usage: python -u scripts/kaggle_session2.py --max-minutes 30 [--out /kaggle/working/session2]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kaggle_session1 import last_rows, run, sha256_of  # noqa: E402
from palimpsa.loader import find_data_root  # noqa: E402

RESUME_AT, RESUME_CHECK_TO = 25, 35


def losses(metrics: Path) -> dict[int, float]:
    rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()] if metrics.exists() else []
    return {r["step"]: r["loss"] for r in rows if "tok_s" in r}


def resume_check(resumed: dict[int, float], straight: dict[int, float],
                 straight_repeat: dict[int, float] | None = None) -> dict:
    """CUDA resume criterion (agreed 2026-11-21, relative): on steps 26-35 the split run may differ from the
    uninterrupted run by no more than two identical uninterrupted runs differ from each other on the same steps.
    Without the repeat run the noise on those steps is unknown and the check stays undecided (ok = None).
    Session 2 ran without the repeat run and used a fixed 0.01 tolerance, which is below the CUDA noise."""
    def worst(a, b, steps):
        diffs = [abs(a[s] - b[s]) for s in steps if s in a and s in b]
        return (round(max(diffs), 5) if diffs else None), len(diffs)

    window = range(RESUME_AT + 1, RESUME_CHECK_TO + 1)
    before, n_before = worst(resumed, straight, range(1, RESUME_AT + 1))
    after, n_after = worst(resumed, straight, window)
    noise, n_noise = worst(straight_repeat, straight, window) if straight_repeat else (None, 0)
    complete = n_after == n_noise == len(window)
    return {"max_abs_dloss_steps_1_25_split_vs_straight": before, "steps_compared_before": n_before,
            "max_abs_dloss_steps_26_35_after_resume": after, "steps_compared_after": n_after,
            "max_abs_dloss_steps_26_35_noise_two_straight_runs": noise,
            "ok": (after <= noise) if complete else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--out", default="/kaggle/working/session2")
    ap.add_argument("--data", default="auto")
    ap.add_argument("--dry-run", action="store_true", help="local CPU check of the session logic: 1M model")
    args = ap.parse_args()
    dry = args.dry_run
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # inherited by every step
    g0_stage, g0_steps, smoke_stage, smoke_steps = ("1M", "4", "1M", "40") if dry else ("100M", "40", "10M", "50")
    extra = ["--device", "cpu", "--eval-windows", "2"] if dry else []
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    left = lambda: args.max_minutes * 60 - (time.time() - t0)  # noqa: E731
    py = sys.executable
    root = find_data_root(args.data)
    summary: dict = {"data_root": str(root), "alloc_conf": os.environ["PYTORCH_CUDA_ALLOC_CONF"], "steps": {}}

    def save() -> None:
        summary["minutes"] = round((time.time() - t0) / 60, 2)
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # 1. sha256
    print(f"== 1. sha256 check of {root}", flush=True)
    sums = [line.split() for line in (root / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines() if line]
    check = {name: (sha256_of(root / name) == want) if (root / name).exists() else False for want, name in sums}
    summary["steps"]["1_sha256"] = {"ok": all(check.values()), "files_checked": len(check),
                                    "mismatched": sorted(n for n, ok in check.items() if not ok)}
    print(json.dumps(summary["steps"]["1_sha256"]), flush=True)
    save()
    if not all(check.values()):
        raise SystemExit("dataset does not match SHA256SUMS.txt; stopping")

    # 2a. tests
    print("== 2a. unit tests on CUDA (not slow)", flush=True)
    summary["steps"]["2a_tests"] = run([py, "-m", "pytest", "-q", "-m", "not slow", "-p", "no:cacheprovider"],
                                       out / "tests.log", min(left(), 300))
    save()

    # 2b. G0 on the real loop at equal micro-batch 4
    micro = "2" if dry else "4"
    for variant in ("base", "symA"):
        if left() < 3 * 60:
            break
        print(f"== 2b. real training steps, {g0_stage} {variant}, micro-batch {micro}", flush=True)
        run_dir = out / f"g0_100M_{variant}_mb{micro}"
        res = run([py, "-u", "-m", "palimpsa.train", "--stage", g0_stage, "--variant", variant, "--data", str(root),
                   "--out", str(run_dir), "--steps", g0_steps, "--micro-batch", micro,
                   "--global-batch-tokens", str(2 * int(micro) * (64 if dry else 1024)), "--warmup", "10",
                   "--log-every", "1" if dry else "5", "--eval-every", "1000000", "--eval-windows", "8",
                   "--ckpt-minutes", "1000"] + (["--seq-len", "64"] if dry else []) + extra,
                  out / f"g0_{variant}_mb{micro}.log", min(left(), 300))
        res.update(last_rows(run_dir / "metrics.jsonl"))
        summary["steps"][f"2b_g0_100M_{variant}_mb{micro}"] = res
        save()
    b = summary["steps"].get(f"2b_g0_100M_base_mb{micro}", {}).get("tok_s_steady_median")
    s = summary["steps"].get(f"2b_g0_100M_symA_mb{micro}", {}).get("tok_s_steady_median")
    if b and s:
        summary["steps"]["2c_g0_ratio_symA_over_base_1xT4"] = round(s / b, 3)
    save()

    # 4. smoke on 10M with the resume check
    if left() < 6 * 60:
        summary["steps"]["4_smoke"] = "skipped: time budget"
        save()
        return
    smoke_micro, global_tokens = ("2", "256") if dry else ("16", "65536")
    common = ["--stage", smoke_stage, "--data", str(root), "--steps", smoke_steps, "--micro-batch", smoke_micro,
              "--global-batch-tokens", global_tokens, "--warmup", "10", "--log-every", "1",
              "--eval-every", smoke_steps, "--eval-windows", "50", "--ckpt-minutes", "1000"] + (
        ["--seq-len", "64"] if dry else []) + extra
    sym_dir, straight_dir, base_dir = out / "smoke_10M_symA", out / "smoke_10M_symA_straight", out / "smoke_10M_base"
    print(f"== 4a. smoke {smoke_stage} symA: {RESUME_AT} steps, stop, resume to {smoke_steps}", flush=True)
    r1 = run([py, "-u", "-m", "palimpsa.train", "--variant", "symA", "--out", str(sym_dir),
              "--stop-at", str(RESUME_AT)] + common, out / "smoke_symA_part1.log", min(left(), 300))
    r2 = run([py, "-u", "-m", "palimpsa.train", "--variant", "symA", "--out", str(sym_dir), "--resume", "auto"]
             + common, out / "smoke_symA_part2.log", min(left(), 300))
    summary["steps"]["4a_smoke_10M_symA"] = {"part1": r1, "part2": r2, **last_rows(sym_dir / "metrics.jsonl")}
    save()
    if left() > 3 * 60:
        print(f"== 4r. resume check: the same run without interruption to step {RESUME_CHECK_TO}", flush=True)
        r = run([py, "-u", "-m", "palimpsa.train", "--variant", "symA", "--out", str(straight_dir),
                 "--stop-at", str(RESUME_CHECK_TO)] + common, out / "smoke_symA_straight.log", min(left(), 300))
        r.update(resume_check(losses(sym_dir / "metrics.jsonl"), losses(straight_dir / "metrics.jsonl")))
        summary["steps"]["4r_resume_check"] = r
        save()
    if left() > 2.5 * 60:
        print("== 4b. smoke 10M base: 50 steps", flush=True)
        r3 = run([py, "-u", "-m", "palimpsa.train", "--variant", "base", "--out", str(base_dir)] + common,
                 out / "smoke_base.log", min(left(), 300))
        summary["steps"]["4b_smoke_10M_base"] = {"run": r3, **last_rows(base_dir / "metrics.jsonl")}
        save()
    if left() > 1.5 * 60 and (sym_dir / "ckpt.pt").exists():
        print("== 4c. offline evaluation of the smoke SymA checkpoint: validation, BLiMP, LAMBADA", flush=True)
        eval_json = out / "eval_smoke_symA.json"
        limits = ["--blimp-max-per-task", "20" if dry else "100", "--lambada-max", "50" if dry else "500"]
        r4 = run([py, "-u", "-m", "palimpsa.eval", "--ckpt", str(sym_dir / "ckpt.pt"), "--data", str(root),
                  "--max-windows", "50", "--blimp", str(root), "--lambada", str(root / "lambada_openai_en.parquet"),
                  "--out-json", str(eval_json)] + limits + (["--device", "cpu", "--seq-len", "64"] if dry else []),
                 out / "eval_smoke_symA.log", min(left(), 240),
                 env={"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        if eval_json.exists():
            ev = json.loads(eval_json.read_text(encoding="utf-8"))
            r4.update({k: ev[k] for k in ("web", "code", "math", "macro", "blimp_macro", "lambada_acc",
                                          "lambada_mean_logp") if k in ev})
            r4["blimp_tasks_scored"] = len(ev.get("blimp_tasks", {}))
        summary["steps"]["4c_offline_eval_smoke_symA"] = r4
    save()
    print("== summary", flush=True)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
