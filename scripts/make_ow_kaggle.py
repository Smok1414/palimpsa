"""Freeze and package the one-cell OW Kaggle study with a compact offline suite."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tokenizers import Tokenizer

from palimpsa.eval import _encode
from scripts.gqa7_bench import SEED, task_cases

TASKS = ("arc_easy", "sciq", "mathqa")
TAKE = 512


def benchmark():
    token_path = ROOT / "data/tokenizer/tokenizer.json"
    tok = Tokenizer.from_file(str(token_path))
    tok.encode_special_tokens = True
    provenance = {"choice_split_seed": SEED, "tokenizer_sha256": hashlib.sha256(token_path.read_bytes()).hexdigest(),
                  "normalization": "choice characters", "tasks": {}}
    frozen = {}
    for name in TASKS:
        sets, source = task_cases(name, "heldout")
        provenance["tasks"][name] = {**source, "indices": source["indices"][:TAKE]}
        for key, group in sets.items():
            frozen[key] = []
            for case in group[:TAKE]:
                base = case["prompt"] + case["delimiter"]
                prefix = _encode(tok, base)
                packed, starts = [], []
                for choice in case["choices"]:
                    full = _encode(tok, base + choice)
                    match = next((i for i, (a, b) in enumerate(zip(prefix, full)) if a != b),
                                 min(len(prefix), len(full)))
                    score_from = min(match, len(full) - 1) + 1
                    trim = max(0, len(full) + 1 - 1024)
                    packed.append([0] + full[trim:])
                    starts.append(max(1, score_from - trim))
                frozen[key].append({"ids": packed, "starts": starts, "gold": case["gold"],
                                    "lengths": [max(1, len(x)) for x in case["choices"]]})
    raw = json.dumps({"tasks": frozen, "provenance": provenance}, separators=(",", ":")).encode()
    return gzip.compress(raw, mtime=0)


def build(mode, cap, quota):
    sources = {p.relative_to(ROOT).as_posix(): base64.b64encode(p.read_bytes()).decode()
               for p in sorted((ROOT / "palimpsa").glob("*.py"))}
    files = ("gqa7_pair.py", "ow_kaggle.py", "ow_kaggle_eval.py", "ow_profile.py")
    sources.update({f"scripts/{name}": base64.b64encode((ROOT / "scripts" / name).read_bytes()).decode()
                    for name in files})
    frozen = benchmark() if mode == "all" else None
    if frozen is not None:
        sources["ow_choices.json.gz"] = base64.b64encode(frozen).decode()
    zipped = gzip.compress(json.dumps(sources, separators=(",", ":")).encode(), mtime=0)
    digest = hashlib.sha256(zipped).hexdigest()
    b64 = base64.b64encode(zipped).decode()
    lines = "\n".join(b64[i:i + 96] for i in range(0, len(b64), 96))
    script = f'''# Palimpsa Ordered Windows — {mode}. Free private Kaggle T4 x2 only.
import base64, gzip, hashlib, json, pathlib, subprocess, sys
MODE = {mode!r}
MAX_HOURS = {cap!r}
QUOTA_LEFT_HOURS = {quota!r}
assert QUOTA_LEFT_HOURS >= 2 * MAX_HOURS, "Free weekly quota guard"
blob = base64.b64decode("""{lines}""")
assert hashlib.sha256(blob).hexdigest() == {digest!r}, "Bundle checksum"
code = pathlib.Path("/kaggle/working/ow_code")
for relative, value in json.loads(gzip.decompress(blob)).items():
    path = code / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(value))
cmd = [sys.executable, "-u", "scripts/ow_kaggle.py", "--mode", MODE,
       "--max-hours", str(MAX_HOURS), "--quota-left-hours", str(QUOTA_LEFT_HOURS),
       "--work", "/kaggle/working/ow_study"]
if MODE == "all":
    cmd += ["--bench", str(code / "ow_choices.json.gz")]
result = subprocess.run(cmd, cwd=code)
print("OW_EXIT", result.returncode, flush=True)
'''
    return script, frozen, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("all", "profile"), required=True)
    p.add_argument("--quota-left-hours", type=float, required=True)
    p.add_argument("--max-hours", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    max_cap = .25 if args.mode == "profile" else 11.75
    if (not math.isfinite(args.quota_left_hours) or not 0 < args.max_hours <= max_cap
            or args.quota_left_hours < 2 * args.max_hours):
        p.error("invalid cap or insufficient confirmed free weekly quota")
    script, frozen, payload_hash = build(args.mode, args.max_hours, args.quota_left_hours)
    compile(script, "<ow-kaggle>", "exec")
    args.out.mkdir(parents=True, exist_ok=False)
    cell = args.out / "ow_cell.py"
    cell.write_bytes(script.encode())
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "cells": [{"cell_type": "code", "id": "ow-study", "metadata": {}, "execution_count": None,
                     "source": script.splitlines(keepends=True), "outputs": []}]}
    (args.out / "ow_study.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    if frozen is not None:
        (args.out / "ow_choices.json.gz").write_bytes(frozen)
    record = {"mode": args.mode, "cap_hours": args.max_hours, "live_quota_left_hours": args.quota_left_hours,
              "conservative_quota_required_hours": 2 * args.max_hours, "paid_usd": 0,
              "cell_bytes": cell.stat().st_size, "cell_sha256": hashlib.sha256(cell.read_bytes()).hexdigest(),
              "encoded_payload_sha256": payload_hash, "max_examples_per_task": TAKE if frozen else 0}
    (args.out / "preflight.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
