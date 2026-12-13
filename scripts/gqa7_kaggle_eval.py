"""Evaluate the committed v16 pair, using Kaggle inputs and no training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from palimpsa.eval import load_checkpoint, val_loss
from palimpsa.loader import DOMAINS, val_windows
from palimpsa.model import ladder_config
from scripts.gqa7_pair import STAGES, TOKEN_HASHES, TRAIN_STEPS


def unique(paths, description):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError(f"Expected one {description}; found {paths}")
    return paths[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A free Kaggle GPU is required")
    parent = unique((p.parent for p in args.input.rglob("gqa7_train/summary.json")), "v16 output")
    tokens = unique((p.parent for p in args.input.rglob("SHA256SUMS.txt")
                     if p.parent.name == "palimpsa-tokens-v1"), "validation token input")
    for domain in DOMAINS:
        name = f"{domain}_val.bin"
        with (tokens / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != TOKEN_HASHES[name]:
                raise ValueError(f"Unexpected validation digest: {name}")
    source = json.loads((parent / "summary.json").read_text(encoding="utf-8"))
    if not source.get("training_ok") or source.get("planned_steps_per_arm") != TRAIN_STEPS:
        raise ValueError("Expected completed v16 training")
    checkpoints = {arm: parent / arm / "ckpt.pt" for arm in STAGES}
    args.out.mkdir(parents=True, exist_ok=False)
    full = {"windows_per_domain": {d: len(val_windows(tokens, d, 1024)[0]) for d in DOMAINS},
            "validation_forward_dtype": "fp16", "cross_entropy_dtype": "fp32",
            "gpu": torch.cuda.get_device_name(0), "models": {}}
    for arm, path in checkpoints.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["step"] != TRAIN_STEPS or checkpoint["config"] != asdict(ladder_config(STAGES[arm], "base")):
            raise ValueError(f"Unexpected endpoint: {path}")
        del checkpoint
        model = load_checkpoint(path, "cuda")
        losses = val_loss(model, tokens, batch=16, device="cuda", amp=True)
        if not all(map(math.isfinite, losses.values())):
            raise ValueError(f"Nonfinite validation NLL: {arm}")
        full["models"][arm] = losses
        del model
        torch.cuda.empty_cache()
    full["gqa7_minus_base"] = {d: full["models"]["gqa7"][d] - full["models"]["base"][d]
                             for d in (*DOMAINS, "macro")}
    (args.out / "full_validation.json").write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(full), flush=True)
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts/gqa7_bench.py"),
                    "--a", str(checkpoints["base"]), "--b", str(checkpoints["gqa7"]),
                    "--out", str(args.out / "benchmark"), "--split", "heldout", "--device", "cuda"],
                   cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, check=True)
    benchmark = json.loads((args.out / "benchmark/summary.json").read_text(encoding="utf-8"))
    for dataset in benchmark["datasets"].values():
        dataset["examples"] = len(dataset.pop("indices"))
    (args.out / "summary.json").write_text(json.dumps({"validation": full, "benchmark": benchmark},
                                                     indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"validation": full, "benchmark": benchmark}), flush=True)


if __name__ == "__main__":
    main()
