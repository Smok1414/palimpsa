"""Palimpsa on Modal: A100-40GB speed probe and training with a spending limit.

The user runs every command (see docs/cloud_runbook.md); nothing here holds credentials. One-time setup by the user:
`modal setup`, then upload the dataset to the volume:
  modal volume put palimpsa data/kaggle_upload /data        (check the result with: modal volume ls palimpsa /data)

  modal run scripts/cloud/modal_app.py --task estimate --minutes 10           # prints the estimate, runs nothing
  modal run scripts/cloud/modal_app.py --task smoke --minutes 10              # Base and SymA, 5 min each
  modal run --detach scripts/cloud/modal_app.py --task train --gpu0 A2_long --max-hours 3 --budget-usd 8 --spent-usd 0.6
  modal run scripts/cloud/modal_app.py --task stop                            # clean stop (checkpoints are written)
  modal app list  ->  modal app stop <app id> -y                              # hard stop

Inside the container the dataset is copied from the volume to local disk (random window reads), the code runs
scripts/cloud/cloud_run.py (same runner and train.py as on Kaggle), and outputs go to /vol/runs/<name>/ (committed to
the volume in the background and at the end). Price per hour = GPU + requested CPU + requested memory (modal.com/pricing,
read 2026-11-23); the provider's billing page is authoritative.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
CODE = "/root/palimpsa_code"
GPU = "A100-40GB"
CPU_CORES, MEM_MIB = 4.0, 16384
GPU_USD_S, CPU_USD_CORE_S, MEM_USD_GIB_S = 0.000583, 0.0000131, 0.00000222
PRICE_PER_HOUR = 3600 * (GPU_USD_S + CPU_CORES * CPU_USD_CORE_S + MEM_MIB / 1024 * MEM_USD_GIB_S)  # ~ $2.42/h
STAGE1_BUDGET = 8.0  # the user's limit for the first Modal stage
STARTUP_H = 0.1  # container start, dataset copy, sha256 and unit tests (estimate, billed but not in the meter)

image = (
    modal.Image.debian_slim(python_version="3.13")  # Kaggle ran the same code on Python 3.13 with torch 2.11
    .pip_install("torch==2.11.0", "numpy", "tokenizers", "pytest")
    .add_local_dir(ROOT / "palimpsa", remote_path=f"{CODE}/palimpsa")
    .add_local_dir(ROOT / "scripts", remote_path=f"{CODE}/scripts")
    .add_local_dir(ROOT / "tests", remote_path=f"{CODE}/tests")
    .add_local_file(ROOT / "pyproject.toml", remote_path=f"{CODE}/pyproject.toml")
)
vol = modal.Volume.from_name("palimpsa", create_if_missing=True)
control = modal.Dict.from_name("palimpsa-control", create_if_missing=True)
app = modal.App("palimpsa", image=image)


def _watch_stop(out: Path, done: threading.Event) -> None:
    """Turns a stop request (modal run ... --task stop) into the STOP file that every train.py run checks."""
    while not done.wait(30):
        try:
            if control.get("stop", False):
                out.mkdir(parents=True, exist_ok=True)
                (out / "STOP").write_text("stop requested through modal.Dict palimpsa-control", encoding="utf-8")
        except Exception as exc:  # the watcher must never kill the run
            print(f"stop watcher: {exc!r}", flush=True)


def _run(args: list[str], name: str, result_file: str) -> dict:
    control["stop"] = False  # an old request must not stop the new run
    src, data = Path("/vol/data"), Path("/tmp/data")
    if not (src / "SHA256SUMS.txt").exists():
        raise RuntimeError("dataset missing on the volume: run `modal volume put palimpsa data/kaggle_upload /data`")
    if not (data / "SHA256SUMS.txt").exists():
        shutil.copytree(src, data)
    out = Path("/vol/runs") / name
    done = threading.Event()
    threading.Thread(target=_watch_stop, args=(out, done), daemon=True).start()
    cmd = [sys.executable, "-u", "scripts/cloud/cloud_run.py", *args, "--data", str(data), "--out", str(out),
           "--price-per-hour", f"{PRICE_PER_HOUR:.3f}", "--reserve-hours", "0.05"]
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=CODE).returncode
    done.set()
    vol.commit()
    res = out / result_file
    return {"rc": rc, **(json.loads(res.read_text(encoding="utf-8")) if res.exists() else {"error": "no result"})}


@app.function(gpu=GPU, cpu=CPU_CORES, memory=MEM_MIB, volumes={"/vol": vol}, timeout=30 * 60)
def smoke(minutes: float = 10.0, budget_usd: float = STAGE1_BUDGET, spent_usd: float = 0.0) -> dict:
    """Speed probe: Base then SymA on one A100, minutes/2 each, real 10M setting (micro-batch 16)."""
    return _run(["smoke", "--minutes", str(minutes), "--variants", "base,symA", "--budget-usd", str(budget_usd),
                 "--spent-usd", str(spent_usd), "--max-hours", "0.4"], "smoke_a100", "smoke_result.json")


@app.function(gpu=GPU, cpu=CPU_CORES, memory=MEM_MIB, volumes={"/vol": vol}, timeout=24 * 3600)
def train(gpu0: str, max_hours: float, budget_usd: float, spent_usd: float = 0.0) -> dict:
    """Named runs of cloud_run.py (A2_long, seed2_B, seed2_S) one after the other on one A100; resumes from
    /vol/runs/train_a100/s2/<run>/ckpt.pt if present. Hard limit = min(max_hours, budget left / price)."""
    return _run(["run", "--gpu0", gpu0, "--max-hours", str(max_hours), "--budget-usd", str(budget_usd),
                 "--spent-usd", str(spent_usd), "--resume"], "train_a100", "run_result.json")


@app.local_entrypoint()
def main(task: str = "estimate", minutes: float = 10.0, gpu0: str = "", max_hours: float = 1.0,
         budget_usd: float = STAGE1_BUDGET, spent_usd: float = 0.0) -> None:
    if task == "stop":
        control["stop"] = True
        print("stop requested: the runs stop cleanly within ~1 min and write their checkpoints")
        return
    hours = (minutes / 60 + 0.15) if task in ("smoke", "estimate") else min(max_hours, budget_usd / PRICE_PER_HOUR)
    est = (hours + STARTUP_H) * PRICE_PER_HOUR
    print(f"{GPU} + {CPU_CORES:g} CPU + {MEM_MIB // 1024} GiB: ${PRICE_PER_HOUR:.2f}/h; task {task}: about "
          f"{hours + STARTUP_H:.2f} h, ${est:.2f}; spent before ${spent_usd:.2f}, budget ${budget_usd:.2f}")
    if task == "estimate":
        return
    if spent_usd + est > budget_usd:
        raise SystemExit("the estimate exceeds the budget; lower --minutes / --max-hours")
    result = smoke.remote(minutes, budget_usd, spent_usd) if task == "smoke" else train.remote(
        gpu0, max_hours, budget_usd, spent_usd)
    print(json.dumps(result, indent=1))
