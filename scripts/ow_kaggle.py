"""Run the OW profiling gate and matched two-wave training on free Kaggle T4s."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gqa7_pair import (
    KAGGLE_MICRO, TARGET_TOKENS, TOKENS_PER_STEP, TRAIN_STEPS, kaggle_data, summarize, train_args,
)

WAVES = (("base", "ow_signed"), ("ow_symmetric",))
ARMS = tuple(arm for wave in WAVES for arm in wave)
PROFILE_STEPS = 24
DECAY_START = int(.85 * TRAIN_STEPS)
KEEP_STEPS = sorted({512, 2048, DECAY_START, *range(3072, DECAY_START, 1024)})
EVAL_RESERVE_H = .75


def manifest(arm, mode, data, out, deadline, stop_file):
    smoke = mode == "smoke"
    argv = train_args("base", mode, data, out, 1 if smoke else KAGGLE_MICRO,
                      "cpu" if smoke else "cuda")
    argv[argv.index("--variant") + 1] = arm
    if mode == "train":
        argv[argv.index("--keep-steps") + 1] = ",".join(map(str, KEEP_STEPS))
        argv.append("--profile-telemetry")
    argv.extend(("--ow-telemetry-every", str({"train": 250, "profile": 24, "smoke": 1}[mode]),
                 "--stop-file", str(stop_file), "--max-minutes",
                 str(max(0.01, (deadline - time.monotonic()) / 60 - .5))))
    return argv


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_wave(arms, mode, data, work, deadline, stop_file):
    active, results = {}, {}
    steps = {"smoke": 2, "profile": PROFILE_STEPS, "train": TRAIN_STEPS}[mode]
    work.mkdir(parents=True, exist_ok=True)
    try:
        for gpu, arm in enumerate(arms):
            argv = manifest(arm, mode, data, work / arm, deadline, stop_file)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "2",
                   "MKL_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"}
            started = time.monotonic()
            print(f"OW {mode} {arm}: {' '.join(argv)}", flush=True)
            with (work / f"{arm}.log").open("x", encoding="utf-8") as log:
                proc = subprocess.Popen([sys.executable, "-u", "-m", "palimpsa.train", *argv],
                                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            active[arm] = proc, started
        while active:
            for arm, (proc, started) in tuple(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                row = summarize(work / arm, rc, time.monotonic() - started, steps, mode)
                row["presented_targets"] = row["end"].get("step", 0) * (32 if mode == "smoke" else TOKENS_PER_STEP)
                results[arm] = row
                del active[arm]
                print(f"OW_WORKER {mode} {arm} {json.dumps(row)}", flush=True)
                if not row["ok"]:
                    stop_file.touch()
            if active and time.monotonic() >= deadline:
                raise TimeoutError(f"{mode} reached its hard deadline")
            if active:
                time.sleep(.5)
    finally:
        for proc, _ in active.values():
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return results


def estimate(profiles):
    for arm in ARMS:
        row = profiles[arm]
        if (not row["ok"] or row["nonfinite_grad_updates"] > 2 or row["peak_reserved_gib"] > 14.5
                or not row.get("steady_tok_s") or row["steady_tok_s"] < 20_000):
            raise RuntimeError(f"{arm} failed the T4 profile or budget floor")
    hours = {arm: TARGET_TOKENS / (3600 * profiles[arm]["steady_tok_s"]) for arm in ARMS}
    anticipated = 1.25 * sum(max(hours[a] for a in wave) for wave in WAVES) + EVAL_RESERVE_H
    return {"raw_gpu_hours_by_arm": hours, "headroom_fraction": .25,
            "eval_reserve_hours": EVAL_RESERVE_H, "remaining_session_hours_required": anticipated}


def equal_time_plan(metrics, train_root):
    """Select a common worker-clock budget and suitable stable checkpoints for terminal decays."""
    common_seconds = min(row["end"]["minutes"] * 60 for row in metrics.values())
    branches = {}
    for arm, row in metrics.items():
        curve = [json.loads(line) for line in (train_root / arm / "metrics.jsonl").read_text(
            encoding="utf-8").splitlines()]
        points = [(0, 0.0), *((r["step"], r["elapsed_min"] * 60) for r in curve if "elapsed_min" in r)]
        if row["end"]["minutes"] * 60 <= common_seconds:
            branches[arm] = {"endpoint": TRAIN_STEPS, "existing_terminal_decay": True}
            continue
        end_step = TRAIN_STEPS
        for (i, first), (j, last) in zip(points, points[1:]):
            if first <= common_seconds < last:
                end_step = min(TRAIN_STEPS, max(1, round(i + (j - i) * (common_seconds - first) / (last - first))))
                break
        decay = int(.85 * end_step)
        saved = max((s for s in KEEP_STEPS if s <= decay and
                    (train_root / arm / f"stable_step{s}.pt").is_file()), default=None)
        branches[arm] = {"endpoint": end_step, "targets": end_step * TOKENS_PER_STEP,
                         "decay_start": decay, "eligible_stable_step": saved, "existing_terminal_decay": False}
    return {"worker_clock_seconds": common_seconds, "branches": branches, "matching_is_projection": True,
            "note": "A separately decayed continuation and measured elapsed time are required."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("all", "profile", "smoke"), required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--bench", type=Path)
    p.add_argument("--max-hours", type=float, default=.25)
    p.add_argument("--quota-left-hours", type=float, default=0)
    args = p.parse_args()
    started = time.monotonic()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    stop_file = work / "STOP"
    deadline = started + args.max_hours * 3600
    report = {"mode": args.mode, "paid_usd": 0, "ok": False, "targets_per_arm": TARGET_TOKENS,
              "kept_stable_steps": KEEP_STEPS, "profile": {}, "training": {}}
    try:
        if args.mode == "smoke":
            data = work / "tiny_tokens"
            data.mkdir()
            import numpy as np
            for domain in ("web", "code", "math"):
                for split in ("train", "val"):
                    np.arange(257, dtype=np.uint16).tofile(data / f"{domain}_{split}.bin")
        else:
            max_cap = .25 if args.mode == "profile" else 11.75
            cost = 2 * args.max_hours
            if (not 0 < args.max_hours <= max_cap or not math.isfinite(args.quota_left_hours)
                    or args.quota_left_hours < cost):
                raise ValueError("the live free quota must cover the estimated quota cost (2× cap)")
            import torch
            names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if len(names) != 2 or any("T4" not in n for n in names):
                raise RuntimeError(f"expected two T4 devices, got {names}")
            report.update(devices=names, torch=torch.__version__, quota_before_hours=args.quota_left_hours,
                          quota_cap_reserved_hours=cost)
            data = kaggle_data(args.data)
            if args.mode == "all" and (args.bench is None or not args.bench.is_file()):
                raise ValueError("the frozen benchmark bundle is required")
        profile_deadline = min(deadline, time.monotonic() + 15 * 60)
        for wave in WAVES:
            report["profile"].update(run_wave(wave, "smoke" if args.mode == "smoke" else "profile",
                                              data, work / "profile", profile_deadline, stop_file))
            if not all(r["ok"] for r in report["profile"].values()):
                raise RuntimeError("a profiling worker failed; see its small log")
        if args.mode != "smoke":
            report["projection"] = estimate(report["profile"])
        write_json(work / "profile_summary.json", report)
        print("OW_PROFILE " + json.dumps(report["projection"] if args.mode != "smoke" else report["profile"]),
              flush=True)
        if args.mode == "all":
            if deadline - time.monotonic() < report["projection"]["remaining_session_hours_required"] * 3600:
                raise TimeoutError("profile projects training and evaluation beyond this free session cap")
            train_deadline = deadline - EVAL_RESERVE_H * 3600
            for wave in WAVES:
                report["training"].update(run_wave(wave, "train", data, work / "train", train_deadline, stop_file))
                write_json(work / "progress_summary.json", report)
                if not all(r["ok"] for r in report["training"].values()):
                    raise RuntimeError("a training worker failed; intermediate outputs are retained")
            report["equal_time_plan"] = equal_time_plan(report["training"], work / "train")
            subprocess.run([sys.executable, "-u", str(ROOT / "scripts/ow_kaggle_eval.py"),
                            "--data", str(data), "--train", str(work / "train"), "--bench", str(args.bench),
                            "--out", str(work / "eval_summary.json")], cwd=ROOT, check=True,
                           timeout=max(1., deadline - time.monotonic()))
            report["evaluation"] = json.loads((work / "eval_summary.json").read_text(encoding="utf-8"))
        report["ok"] = True
    except Exception as exc:
        report["error"] = repr(exc)
        print("OW_ERROR " + report["error"], flush=True)
    finally:
        report["wall_seconds"] = time.monotonic() - started
        write_json(work / "summary.json", report)
        print("OW_SUMMARY " + json.dumps(report, allow_nan=False), flush=True)
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
