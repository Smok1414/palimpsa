"""Build and run the matched plain Base/GQA-7 experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "10M", "gqa7": "gqa-7"}
TOKENS_PER_STEP = 32_768
TRAIN_STEPS = 13_276
TARGET_TOKENS = TRAIN_STEPS * TOKENS_PER_STEP
KAGGLE_MICRO = 16
TOKEN_HASHES = {
    "code_train.bin": "b0c22964fc2857a407fff544154d65c3afc24b1251596fc0cd0f96d48a2984cc",
    "code_val.bin": "c4619a3b316d4148ee739462ffa6596b2af427e9c8f610565db825a282069c89",
    "math_train.bin": "a0264d5bf3005dd1a342bc24366f9791563d3140688488fafab4e434deb106e5",
    "math_val.bin": "da76573ce25fadc8cb4b7b2b667fc26ff8d5e9ce1573655e9ab617f98b41223f",
    "web_train.bin": "55b2466c0ab14c674fb13830acafddbb681e7cc016ed52be8fff9682cfef3d13",
    "web_val.bin": "308d318edca79eccf4582307dc64123a5450ffa88c0125905006a1f2705ae70f",
}


def train_args(arm, mode, data, output, micro, device):
    seq_len, batch_tokens, steps = 1024, TOKENS_PER_STEP, TRAIN_STEPS
    eval_windows, log_every = 200, 10
    if mode == "profile":
        steps, eval_windows, log_every = 24, 8, 1
    if mode == "smoke":
        seq_len, batch_tokens, steps = 16, 32, 2
        eval_windows, log_every = 2, 1
    argv = [
        "--stage", STAGES[arm], "--variant", "base", "--seed", "1",
        "--steps", str(steps), "--seq-len", str(seq_len), "--micro-batch", str(micro),
        "--global-batch-tokens", str(batch_tokens), "--lr", "0.003", "--warmup", "200",
        "--decay-start", str(int(0.85 * TRAIN_STEPS)), "--weight-decay", "0.1",
        "--clip", "1.0", "--z-loss", "0.0001", "--eval-every", "250",
        "--eval-windows", str(eval_windows), "--log-every", str(log_every),
        "--device", device, "--data", str(data), "--out", str(output),
    ]
    if mode == "train":
        # Keep early diagnostics plus the profile-matched stable points needed
        # for a later equal-wall-time continuation with a terminal LR decay.
        argv += ["--keep-steps", "512,2048,10496,11284,12350"]
    if mode == "profile":
        argv.append("--profile-telemetry")
    return argv


def kaggle_data(source):
    roots = [Path(source)] if source else [
        manifest.parent for manifest in Path("/kaggle/input").glob("**/SHA256SUMS.txt")
    ]
    matched = []
    for root in roots:
        manifest = root / "SHA256SUMS.txt"
        if manifest.is_file():
            digests = dict(line.split(maxsplit=1)[::-1] for line in
                           manifest.read_text(encoding="utf-8").splitlines() if line.strip())
            if all(digests.get(name) == digest for name, digest in TOKEN_HASHES.items()):
                matched.append(root)
    if len(matched) != 1:
        raise ValueError("provide the unique pinned palimpsa-tokens-v1 input via --data")
    root, = matched
    for name, expected in TOKEN_HASHES.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"unexpected token file digest: {name}")
    return root


def summarize(path, rc, seconds, steps, mode):
    metrics = path / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()] if metrics.exists() else []
    start = next((r for r in rows if r.get("event") == "start"), {})
    end = next((r for r in reversed(rows) if r.get("event") == "end"), {})
    final_eval = next((r["eval"] for r in reversed(rows) if "eval" in r and r["step"] == steps), None)
    speed = [r["tok_s"] for r in rows if "tok_s" in r and (mode != "profile" or r["step"] > 8)]
    finite_eval = final_eval is not None and all(math.isfinite(final_eval[key]) for key in ("web", "code", "math", "macro"))
    result = {
        "ok": rc == 0 and end.get("reason") == "finished" and end.get("step") == steps and finite_eval,
        "returncode": rc, "seconds": round(seconds, 3), "end": end, "final_eval": final_eval,
        "config": start.get("config"), "parameters": start.get("params"),
        "tok_s_median": statistics.median(speed) if speed else None,
        "peak_allocated_gib": max((r.get("peak_gib", 0) for r in rows), default=0) or None,
    }
    if mode == "profile":
        updates = [r for r in rows if "grad_norm" in r]
        finite_norms = [r["grad_norm"] for r in updates if math.isfinite(r["grad_norm"])]
        times = {r["step"]: r["unix_time"] for r in updates if "unix_time" in r}
        result.update({
            "peak_reserved_gib": max((r.get("peak_reserved_gib", 0) for r in rows), default=0) or None,
            "grad_norm_min_max": [min(finite_norms), max(finite_norms)] if finite_norms else None,
            "nonfinite_grad_updates": len(updates) - len(finite_norms),
            "gradient_updates_logged": len(updates),
            "amp_scales": sorted({r["scale"] for r in updates}),
            "steady_unix_times": [times[8], times[steps]] if 8 in times and steps in times else None,
        })
        if result["steady_unix_times"] and times[steps] > times[8]:
            result["steady_tok_s"] = (steps - 8) * TOKENS_PER_STEP / (times[steps] - times[8])
    return result


def gpu_sample():
    fields = ("index", "name", "utilization.gpu", "utilization.memory", "memory.used", "memory.total")
    result = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=3)
    sampled = time.time()
    return [{"index": int(index), "name": name, "gpu_percent": int(gpu), "memory_percent": int(mem),
             "used_mib": int(used), "total_mib": int(total), "unix_time": sampled}
            for index, name, gpu, mem, used, total in csv.reader(result.stdout.splitlines(), skipinitialspace=True)]


def estimate(base_speed, gqa7_speed, hourly_usd, quota_multiplier):
    speeds = [base_speed, gqa7_speed]
    if any(not math.isfinite(speed) or speed <= 0 for speed in speeds):
        raise ValueError("provide two positive measured or scenario speeds")
    if not math.isfinite(hourly_usd) or hourly_usd < 0:
        raise ValueError("the hourly rate must be finite and nonnegative")
    hours = {arm: TARGET_TOKENS / (3600 * speed) for arm, speed in zip(STAGES, speeds)}
    session = 1.3 * max(hours.values())
    return {
        "tokens_per_arm": TARGET_TOKENS, "throughput_tokens_per_second": dict(zip(STAGES, speeds)),
        "raw_gpu_hours_by_arm": hours, "headroom_fraction": 0.30,
        "estimated_session_hours": session, "candidate_kaggle_time_cap_hours": 11.75,
        "fits_session_cap": session <= 11.75,
        "quota_hours_per_session_hour": quota_multiplier,
        "quota_left_required_hours": session * quota_multiplier,
        "paid_hourly_usd_per_worker": hourly_usd,
        "paid_estimate_usd_with_headroom": 1.3 * sum(hours.values()) * hourly_usd,
        "equal_training_time": {
            "budget_hours_at_base_435m": hours["base"],
            "gqa7_projected_tokens_at_base_budget": int(TARGET_TOKENS * gqa7_speed / base_speed),
            "gqa7_throughput_ratio": gqa7_speed / base_speed,
        },
    }


def equal_time_branch_args(data, checkpoint, output, micro=KAGGLE_MICRO):
    """Return the pre-registered GQA-7 terminal-decay continuation command."""
    argv = [
        "--stage", STAGES["gqa7"], "--variant", "base", "--seed", "1",
        "--steps", "12350", "--seq-len", "1024", "--micro-batch", str(micro),
        "--global-batch-tokens", str(TOKENS_PER_STEP), "--lr", "0.003", "--warmup", "200",
        "--decay-start", "10496", "--weight-decay", "0.1", "--clip", "1.0",
        "--z-loss", "0.0001", "--eval-every", "250", "--eval-windows", "200",
        "--log-every", "10", "--device", "cuda", "--data", str(data),
        "--out", str(output), "--resume", str(checkpoint),
    ]
    return argv


def run_pair(args):
    started = time.monotonic()
    work = Path(args.work).resolve()
    micro = args.micro_batch or (KAGGLE_MICRO if args.kaggle else 2)
    if micro <= 0 or 32 % micro:
        raise ValueError("micro-batch must be a positive divisor of 32")
    device = "cpu" if args.mode == "smoke" else "cuda"
    steps = {"smoke": 2, "profile": 24, "train": TRAIN_STEPS}[args.mode]
    if args.kaggle:
        if args.mode == "smoke" or micro != KAGGLE_MICRO:
            raise ValueError("the Kaggle GPU pair uses micro-batch 16")
        if not args.max_hours or not 0 < args.max_hours <= 11.75:
            raise ValueError("supply an approved --max-hours in (0, 11.75]")
        if args.mode == "profile" and args.max_hours > 0.25:
            raise ValueError("the profiling cap is 15 minutes")
        required = args.max_hours * args.quota_multiplier
        if not math.isfinite(args.quota_left_hours) or args.quota_left_hours < required:
            raise ValueError(f"confirmed remaining Kaggle quota must be at least {required:.3f} h")
        import torch
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if len(names) != 2 or any("T4" not in name for name in names):
            raise RuntimeError(f"expected T4 x2, found {names}")
        data = kaggle_data(args.data)
    else:
        if args.mode == "train":
            raise ValueError("use commands for the training manifest or build a Kaggle bundle")
        data = Path(args.data or ROOT / "data/tokens").resolve()
    if args.mode == "smoke":
        import numpy as np
        micro = 1
        data = work / "tiny_tokens"
    work.mkdir(parents=True, exist_ok=False)
    if args.mode == "smoke":
        data.mkdir()
        for domain in ("web", "code", "math"):
            for split in ("train", "val"):
                (np.arange(257, dtype=np.uint16) % 251).tofile(data / f"{domain}_{split}.bin")
    hard_deadline = started + 3600 * (args.max_hours or 0.25)
    stop_file = work / "STOP"
    summary = {"mode": args.mode, "micro_batch": micro, "device": device, "kaggle": args.kaggle,
               "planned_steps_per_arm": steps, "runs": {}}
    active = {}
    samples = []
    try:
        for gpu, arm in enumerate(STAGES):
            arm_started = time.monotonic()
            left_min = (hard_deadline - arm_started) / 60 - 1
            if left_min <= 0:
                raise TimeoutError("insufficient time for the pair")
            argv = train_args(arm, args.mode, data, work / arm, micro, device)
            argv += ["--stop-file", str(stop_file), "--max-minutes", str(left_min)]
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
                   "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
            if args.kaggle:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            print(f"{arm}: {' '.join(argv)}", flush=True)
            with (work / f"{arm}.log").open("w", encoding="utf-8") as log:
                proc = subprocess.Popen([sys.executable, "-u", "-m", "palimpsa.train", *argv], cwd=ROOT,
                                        env=env, stdout=log, stderr=subprocess.STDOUT)
            active[arm] = (proc, arm_started)
            if not args.kaggle:
                rc = proc.wait(timeout=max(0, hard_deadline - time.monotonic()))
                summary["runs"][arm] = summarize(work / arm, rc, time.monotonic() - arm_started, steps, args.mode)
                if not summary["runs"][arm]["ok"]:
                    break
        if args.kaggle:
            while active:
                for arm, (proc, arm_started) in tuple(active.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    run = summarize(work / arm, rc, time.monotonic() - arm_started, steps, args.mode)
                    summary["runs"][arm] = run
                    del active[arm]
                    if not run["ok"]:
                        stop_file.touch()
                if time.monotonic() >= hard_deadline and active:
                    raise TimeoutError("paired session reached its hard cap")
                if active:
                    if args.mode == "profile" and "gpu_telemetry_error" not in summary:
                        try:
                            samples.extend(gpu_sample())
                        except (OSError, subprocess.SubprocessError, ValueError) as exc:
                            summary["gpu_telemetry_error"] = str(exc)
                    time.sleep(1)
        if (args.mode == "train" and args.kaggle and len(summary["runs"]) == 2
                and all(run["ok"] for run in summary["runs"].values())):
            try:
                # Kaggle invokes this file by path, so only scripts/ is on sys.path.
                sys.path.insert(0, str(ROOT))
                from palimpsa.eval import load_checkpoint, val_loss
                full_validation = {}
                for gpu, arm in enumerate(STAGES):
                    import torch
                    torch.cuda.set_device(gpu)
                    model = load_checkpoint(work / arm / "ckpt.pt", "cuda").eval()
                    full_validation[arm] = val_loss(model, data, seq_len=1024, batch=KAGGLE_MICRO,
                                                    max_windows=None, device="cuda", amp=True)
                    del model
                    torch.cuda.empty_cache()
                summary["full_validation_nll"] = full_validation
                summary["full_validation_ok"] = True
                (work / "full_validation.json").write_text(json.dumps(full_validation, indent=2) + "\n",
                                                            encoding="utf-8")
            except Exception as exc:
                summary["full_validation_ok"] = False
                summary["full_validation_error"] = repr(exc)[:500]
    finally:
        for proc, _ in active.values():
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        summary["training_ok"] = len(summary["runs"]) == 2 and all(r["ok"] for r in summary["runs"].values())
        summary["ok"] = summary["training_ok"]
        if args.mode == "train" and args.kaggle:
            summary["ok"] = summary["training_ok"] and summary.get("full_validation_ok", False)
        if args.mode == "profile" and args.kaggle:
            summary["gpu_samples"] = samples
            runs = summary["runs"]
            if summary["ok"] and all("steady_tok_s" in run for run in runs.values()):
                summary["projection"] = estimate(runs["base"]["steady_tok_s"], runs["gqa7"]["steady_tok_s"],
                                                 0.0, args.quota_multiplier)
                intervals = [run["steady_unix_times"] for run in runs.values()]
                window_start, window_end = max(x[0] for x in intervals), min(x[1] for x in intervals)
                for index, arm in enumerate(STAGES):
                    steady = [s for s in samples if s["index"] == index and window_start <= s["unix_time"] <= window_end]
                    runs[arm]["gpu_utilization"] = {
                        "overlapping_steady_samples": len(steady),
                        "gpu_percent_median": statistics.median(s["gpu_percent"] for s in steady) if steady else None,
                        "device_memory_mib_max": max((s["used_mib"] for s in steady), default=None),
                    }
        summary["wall_seconds"] = round(time.monotonic() - started, 3)
        (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary), flush=True)
    return summary["ok"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["commands", "smoke", "profile", "train", "estimate"])
    parser.add_argument("--work", default="runs/gqa7_pair")
    parser.add_argument("--data", default="")
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--kaggle", action="store_true")
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--quota-left-hours", type=float, default=0.0)
    parser.add_argument("--quota-multiplier", type=int, choices=[1, 2], default=2,
                        help="quota consumed per session-hour; conservative until verified")
    parser.add_argument("--base-tok-s", type=float, default=0)
    parser.add_argument("--gqa7-tok-s", type=float, default=0)
    parser.add_argument("--hourly-usd", type=float, default=0.748656)
    args = parser.parse_args()
    if args.mode == "commands":
        for arm in STAGES:
            av = train_args(arm, "train", args.data or "data/tokens",
                            Path(args.work) / arm, KAGGLE_MICRO, "cuda")
            print(subprocess.list2cmdline(["python", "-m", "palimpsa.train", *av]))
    elif args.mode == "estimate":
        print(json.dumps(estimate(args.base_tok_s, args.gqa7_tok_s,
                                  args.hourly_usd, args.quota_multiplier), indent=2))
    elif not run_pair(args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
