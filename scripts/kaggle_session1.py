"""First Kaggle session (short, time-limited). Run from the project root on a T4 machine with the dataset attached.

Steps (each skipped if the remaining budget is smaller than its estimate):
  1. sha256 check of the attached dataset against its SHA256SUMS.txt (abort on any mismatch);
  2. G0 on the real model code: CUDA unit tests (incl. fp16 SDPA bias path vs fp32 reference), then real
     training steps of the 100M Base and SymA models (AdamW + GradScaler, real data) for tokens/s and peak memory;
  3. candidate benchmarks: Gated Residual (A4) and attention output gate (A5), scripts/t4_gr_bench.py;
  4. smoke test: 50 training steps of the 10M SymA (25 + resume to 50) and Base on real data, with evaluation.
Results: <out>/summary.json and per-step logs.

Usage: python -u scripts/kaggle_session1.py --max-minutes 35 [--out /kaggle/working/session1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from palimpsa.loader import find_data_root  # noqa: E402


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 23), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(cmd: list[str], log: Path, timeout_s: float, env: dict | None = None) -> dict:
    """Run a command from the project root, streaming its output to the console and to a log file."""
    start = time.time()
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                env={**os.environ, **(env or {})})
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                fh.write(line)
                if time.time() - start > timeout_s:
                    proc.kill()
                    fh.write("KILLED: step timeout\n")
                    print("KILLED: step timeout", flush=True)
                    break
        finally:
            proc.wait()
    return {"cmd": " ".join(cmd[1:]), "returncode": proc.returncode, "seconds": round(time.time() - start, 1),
            "log": str(log)}


def last_rows(metrics: Path) -> dict:
    rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()] if metrics.exists() else []
    train = [r for r in rows if "tok_s" in r]
    evals = [r for r in rows if "eval" in r]
    steady = train[len(train) // 2:] or train
    return {"first_loss": train[0]["loss"] if train else None, "last_loss": train[-1]["loss"] if train else None,
            "tok_s_steady_median": sorted(r["tok_s"] for r in steady)[len(steady) // 2] if steady else None,
            "peak_gib": max((r.get("peak_gib", 0) for r in train), default=None),
            "skipped": train[-1]["skipped"] if train else None, "eval": evals[-1]["eval"] if evals else None,
            "end": next((r for r in reversed(rows) if r.get("event") == "end"), None)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=35.0)
    ap.add_argument("--out", default="/kaggle/working/session1")
    ap.add_argument("--data", default="auto")
    ap.add_argument("--dry-run", action="store_true", help="local CPU check of the session logic: 1M model, few steps")
    args = ap.parse_args()
    dry = args.dry_run
    g0_stage, g0_steps, smoke_stage = ("1M", "4", "1M") if dry else ("100M", "40", "10M")
    smoke_steps, smoke_stop = ("6", "3") if dry else ("50", "25")
    extra = ["--device", "cpu", "--eval-windows", "2"] if dry else []
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    left = lambda: args.max_minutes * 60 - (time.time() - t0)  # noqa: E731
    py = sys.executable
    root = find_data_root(args.data)
    summary: dict = {"data_root": str(root), "steps": {}}

    def save() -> None:
        summary["minutes"] = round((time.time() - t0) / 60, 2)
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # 1. sha256
    print(f"== 1. sha256 check of {root}", flush=True)
    sums = [line.split() for line in (root / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines() if line]
    check = {name: (sha256_of(root / name) == want) if (root / name).exists() else False for want, name in sums}
    summary["steps"]["1_sha256"] = {"ok": all(check.values()), "files": check}
    print(json.dumps(summary["steps"]["1_sha256"], indent=1), flush=True)
    save()
    if not all(check.values()):
        raise SystemExit("dataset does not match SHA256SUMS.txt; stopping")

    # 2. G0 on the real code
    if left() > 6 * 60:
        print("== 2a. unit tests on CUDA (not slow)", flush=True)
        summary["steps"]["2a_tests"] = run([py, "-m", "pytest", "-q", "-m", "not slow", "-p", "no:cacheprovider"],
                                           out / "tests.log", min(left(), 300))
        save()
        for variant, micro in (("base", 2 if dry else 8), ("symA", 2 if dry else 8)):
            if left() < 3 * 60:
                break
            print(f"== 2b. real training steps, {g0_stage} {variant}, micro-batch {micro}", flush=True)
            run_dir = out / f"g0_100M_{variant}"
            res = run([py, "-u", "-m", "palimpsa.train", "--stage", g0_stage, "--variant", variant, "--data", str(root),
                       "--out", str(run_dir), "--steps", g0_steps, "--micro-batch", str(micro),
                       "--global-batch-tokens", str(micro * 1024), "--warmup", "10", "--log-every", "1" if dry else "5",
                       "--eval-every", "1000000", "--eval-windows", "8", "--ckpt-minutes", "1000"] + extra,
                      out / f"g0_{variant}.log", min(left(), 360))
            res.update(last_rows(run_dir / "metrics.jsonl"))
            summary["steps"][f"2b_g0_100M_{variant}"] = res
            save()
        b = summary["steps"].get("2b_g0_100M_base", {}).get("tok_s_steady_median")
        s = summary["steps"].get("2b_g0_100M_symA", {}).get("tok_s_steady_median")
        if b and s:
            summary["steps"]["2c_g0_ratio_symA_over_base_1xT4"] = round(s / b, 3)
    else:
        summary["steps"]["2_g0"] = "skipped: time budget"
    save()

    # 3. GR (A4) and output gate (A5) benchmarks
    if left() > 12 * 60:
        print("== 3. candidate benchmarks (A4 GR, A5 output gate)", flush=True)
        bench = ["--smoke", "--device", "cpu"] if dry else ["--sec", "25"]
        summary["steps"]["3_bench"] = run([py, "-u", "scripts/t4_gr_bench.py"] + bench,
                                          out / "bench.log", min(left() - 5 * 60, 900))
    else:
        summary["steps"]["3_bench"] = "skipped: time budget"
    save()

    # 4. smoke: 50 steps on real data (SymA with a resume at 25, then Base)
    if left() > 4 * 60:
        micro, global_tokens = ("2", "2048") if dry else ("16", "65536")
        common = ["--stage", smoke_stage, "--data", str(root), "--steps", smoke_steps, "--micro-batch", micro,
                  "--global-batch-tokens", global_tokens, "--warmup", "10", "--log-every", "1" if dry else "5",
                  "--eval-every", smoke_steps, "--eval-windows", "50", "--ckpt-minutes", "1000"] + extra
        sym_dir, base_dir = out / "smoke_10M_symA", out / "smoke_10M_base"
        print(f"== 4a. smoke {smoke_stage} symA: {smoke_stop} steps, stop, resume to {smoke_steps}", flush=True)
        r1 = run([py, "-u", "-m", "palimpsa.train", "--variant", "symA", "--out", str(sym_dir), "--stop-at",
                  smoke_stop] + common, out / "smoke_symA_part1.log", min(left(), 300))
        r2 = run([py, "-u", "-m", "palimpsa.train", "--variant", "symA", "--out", str(sym_dir), "--resume", "auto"]
                 + common, out / "smoke_symA_part2.log", min(left(), 300))
        summary["steps"]["4a_smoke_10M_symA"] = {"part1": r1, "part2": r2, **last_rows(sym_dir / "metrics.jsonl")}
        save()
        if left() > 2 * 60:
            print("== 4b. smoke 10M base: 50 steps", flush=True)
            r3 = run([py, "-u", "-m", "palimpsa.train", "--variant", "base", "--out", str(base_dir)] + common,
                     out / "smoke_base.log", min(left(), 300))
            summary["steps"]["4b_smoke_10M_base"] = {"run": r3, **last_rows(base_dir / "metrics.jsonl")}
        save()
        if left() > 2 * 60 and (sym_dir / "ckpt.pt").exists():
            print("== 4c. offline evaluation of the smoke SymA checkpoint: validation, BLiMP, LAMBADA", flush=True)
            eval_json = out / "eval_smoke_symA.json"
            limits = ["--blimp-max-per-task", "20", "--lambada-max", "50", "--device", "cpu"] if dry else []
            r4 = run([py, "-u", "-m", "palimpsa.eval", "--ckpt", str(sym_dir / "ckpt.pt"), "--data", str(root),
                      "--max-windows", "50", "--blimp", str(root), "--lambada", str(root / "lambada_openai_en.parquet"),
                      "--out-json", str(eval_json)] + limits, out / "eval_smoke_symA.log", min(left(), 420),
                     env={"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
            if eval_json.exists():
                ev = json.loads(eval_json.read_text(encoding="utf-8"))
                r4.update({k: ev[k] for k in ("web", "code", "math", "macro", "blimp_macro", "lambada_acc",
                                              "lambada_mean_logp") if k in ev})
                r4["blimp_tasks_scored"] = len(ev.get("blimp_tasks", {}))
            summary["steps"]["4c_offline_eval_smoke_symA"] = r4
    else:
        summary["steps"]["4_smoke"] = "skipped: time budget"
    save()
    print("== summary", flush=True)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
