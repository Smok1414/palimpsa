"""Offline Base/GQA-7 benchmark calibration on the project's cached task bytes."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from palimpsa.eval import load_checkpoint, val_loss
from scripts.bench_1300_short import evaluate, make_cases

TASKS = ("arc_easy", "hellaswag", "mathqa", "sciq")
DEV_COUNT = 256
SEED = 20261130
CACHE = ROOT / "runs/local_10m/benchmark_cache"


def task_cases(task, split):
    raw = (CACHE / f"1300_{task}.parquet").read_bytes()
    rows = pq.read_table(io.BytesIO(raw)).to_pylist()
    order = list(range(len(rows)))
    random.Random(f"{SEED}:{task}").shuffle(order)
    indices = order[:DEV_COUNT] if split == "dev" else order[DEV_COUNT:]
    cases = make_cases(task, [rows[i] for i in indices])
    trials = {task: cases}
    if task == "sciq":
        trials["sciq_without_support"] = make_cases(task, [{**rows[i], "support": ""} for i in indices])
    return trials, {"indices": indices, "dataset_sha256": hashlib.sha256(raw).hexdigest(),
                    "uniform_choice_accuracy": sum(1 / len(c["choices"]) for c in cases) / len(cases)}


def contrast(a, b):
    assert len(a) == len(b) and all(x["gold"] == y["gold"] for x, y in zip(a, b))
    b_only = sum(not x["correct_norm"] and y["correct_norm"] for x, y in zip(a, b))
    a_only = sum(x["correct_norm"] and not y["correct_norm"] for x, y in zip(a, b))
    n = len(a)
    return {"n": n, "b_only": b_only, "a_only": a_only, "delta_pp": 100 * (b_only - a_only) / n,
            "iid_mde_pp_approx": 280 * math.sqrt(a_only + b_only) / n}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="reference checkpoint")
    parser.add_argument("--b", required=True, help="candidate checkpoint")
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    tokenizer_path = ROOT / "data/tokenizer/tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.encode_special_tokens = True
    trials, provenance = {}, {}
    for task in TASKS:
        cases, provenance[task] = task_cases(task, args.split)
        trials.update(cases)
    summary = {"split": args.split, "split_seed": SEED,
               "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
               "dtype": "float32", "datasets": provenance, "models": {},
               "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()}
    predictions = {}
    for label, checkpoint in (("a", args.a), ("b", args.b)):
        model = load_checkpoint(checkpoint, args.device).eval()
        row = {"checkpoint": checkpoint, "tasks": {}}
        if args.split == "dev":
            row["validation_nll_32_windows_per_domain"] = val_loss(
                model, ROOT / "data/tokens", 1024, batch=2, max_windows=32, device=args.device, amp=False)
        predictions[label] = {}
        for name, cases in trials.items():
            metrics, detail = evaluate(model, tok, name.removesuffix("_without_support"), cases,
                                       args.device, batch=args.batch)
            row["tasks"][name] = metrics
            predictions[label][name] = detail
            print(label, name, metrics["acc_norm_correct"], metrics["examples"], flush=True)
        row["model_config"] = vars(model.cfg)
        del model
        summary["models"][label] = row
    summary["b_minus_a"] = {name: contrast(predictions["a"][name], predictions["b"][name]) for name in trials}
    summary["sciq_support_minus_no_support"] = {
        label: contrast(trials["sciq_without_support"], trials["sciq"]) for label, trials in predictions.items()
    }
    (out / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
