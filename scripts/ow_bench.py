"""Calibrate Ordered Windows evals on existing local checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import operator
import random
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

from gqa7_bench import ROOT, evaluate, task_cases
from dialog_sft_data import code_score, fmt_prompt
from paired_dialog_sft import greedy_batch
from generate import load_model
from palimpsa.eval import val_loss

SEED = 20261130
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "%": operator.mod, "//": operator.floordiv}
DEV_FAMILIES = (("+", "*"), ("-", "*"), ("%", "+"), ("+", "-"))
HOLDOUT_FAMILIES = (("%", "*"), ("-", "%"), ("%", "%"), ("*", "*"),
                    ("+", "//"), ("-", "//"), ("*", "//"), ("//", "%"))
ARCHIVES = (
    ("base_native", "runs/local_10m/B_1300/ckpt.pt", False),
    ("syma_native", "runs/local_10m/S_1300/ckpt.pt", False),
    ("base_sft", "runs/local_10m/paired_dialog_sft/full/base_sft.pt", True),
    ("syma_sft", "runs/local_10m/paired_dialog_sft/full/syma_sft.pt", True),
)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prompts(split):
    """Return fixed counterfactual pairs. Ideal answers come from separate arithmetic functions."""
    rng = random.Random(f"{SEED}:{split}")
    families = DEV_FAMILIES if split == "dev" else HOLDOUT_FAMILIES
    math, code = [], []
    for first, second in families:
        family = first + second
        seen = set()
        while len(seen) < 8:
            a, b, c = (rng.randint(2, 9) for _ in range(3))
            out = OPS[second](OPS[first](a, b), c), OPS[first](OPS[second](a, c), b)
            neutral = first == second == "*" or family == "+-"
            if (a, b, c) in seen or (out[0] == out[1]) != neutral:
                continue
            seen.add((a, b, c))
            pair = len(math) // 2
            for j, (op1, op2, p, q) in enumerate(((first, second, b, c), (second, first, c, b))):
                expression = f"({a} {op1} {p}) {op2} {q}"
                prompt = (f"Start with {a}. Apply operator {op1} with {p}, then operator {op2} with {q}."
                          "\nFinal integer:" if split == "holdout" else expression + " =")
                math.append({"pair": pair, "family": family, "neutral": neutral, "prompt": prompt,
                             "oracle": str(out[j])})
        # Hidden edge cases differ from the worked examples and include negative inputs.
        c = 3 if split == "dev" else 5
        inputs = [(-5, -2), (-1, 8), (0, 1), (1, 5), (5, 3), (8, 2), (11, -3), (19, 9)]
        if "%" in family or "//" in family:
            inputs = [(a, abs(b)) for a, b in inputs]
        for flipped, (op1, op2, p, q) in enumerate(
                ((first, second, "b", str(c)), (second, first, str(c), "b"))):
            expression = f"(a {op1} {p}) {op2} {q}"
            tests = [[a, b, OPS[op2](OPS[op1](a, b if p == "b" else c), b if q == "b" else c)]
                     for a, b in inputs]
            instruction = f"Take a, apply {op1} with {p}, then apply {op2} with {q}."
            code.append({"pair": len(code) // 2, "family": family, "flipped": flipped,
                         "prompt": f"# {instruction}\ndef f(a, b):\n    return",
                         "instruction": f"Implement f(a, b) in Python with a single return. {instruction}",
                         "oracle": "def f(a, b):\n    return " + expression, "tests": tests})
    return {"one_step_math": [{"prompt": f"{a} + {b} =", "oracle": str(a + b)}
                              for a in range(1, 5) for b in range(1, 5)],
            "composed_math": math, "restricted_program": code}


def completion(text):
    return text.splitlines()[0].strip() if text.splitlines() else ""


def generation(model, tok, suites, chat):
    result = {}
    for name, cases in suites.items():
        code = name == "restricted_program"
        buffers = [fmt_prompt(case["instruction"] if code else
                              f"Give the final integer only. {case['prompt']}")
                   if chat else case["prompt"] for case in cases]
        enc = [tok.encode(t).ids for t in buffers]
        predictions = []
        for start in range(0, len(enc), 12):
            predictions.extend(greedy_batch(model, enc[start:start + 12], 32 if code else 8))
        rows = []
        for case, tokens in zip(cases, predictions):
            text = tok.decode(tokens, skip_special_tokens=False)
            if code:
                output = text if chat else "def f(a, b):\n    return " + completion(text)
                ok = code_score(output, case["tests"])
            else:
                answer = completion(text)
                ok = bool(re.fullmatch(r"-?\d+", answer) and int(answer) == int(case["oracle"]))
            rows.append(dict(text=text, correct=ok))
        result[name] = {"n": len(rows), "correct": sum(r["correct"] for r in rows), "rows": rows}
        if name != "one_step_math":
            result[name]["pair_n"] = len(rows) // 2
            result[name]["pair_correct"] = sum(a["correct"] and b["correct"] for a, b in zip(rows[::2], rows[1::2]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoint", action="append", type=Path,
                   help="repeat for additional native checkpoints; default: local archive")
    p.add_argument("--split", choices=("dev", "heldout"), default="dev")
    p.add_argument("--calibration", type=Path, help="dev benchmark.json that fixes the held-out task list")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    if args.split == "heldout" and (not args.checkpoint or not args.calibration):
        p.error("heldout requires explicitly supplied study checkpoints and a frozen dev calibration")
    calibration = None
    if args.split == "heldout":
        calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
        if calibration["split"] != "dev" or calibration["synthetic_seed"] != SEED:
            p.error("expected dev calibration from this benchmark version")
    args.out.mkdir(parents=True, exist_ok=False)
    tok_path = ROOT / "data/tokenizer/tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    tok.encode_special_tokens = True
    dataset = prompts("dev" if args.split == "dev" else "holdout")
    assert all(code_score(case["oracle"], case["tests"]) for case in dataset["restricted_program"])
    if calibration is not None:
        dataset = {name: cases for name, cases in dataset.items() if calibration["eligible_generated"][name]}
    freeze = json.dumps(dataset, indent=2) + "\n"
    (args.out / "generated_cases.json").write_bytes(freeze.encode("utf-8"))
    tasks, provenance = {}, {}
    for name in ("arc_easy", "sciq", "mathqa"):
        selected, provenance[name] = task_cases(name, args.split)
        if calibration is not None:
            prior = calibration["choice_provenance"][name]["dataset_sha256"]
            if provenance[name]["dataset_sha256"] != prior:
                raise ValueError(f"{name} dataset differs from the calibration")
            selected = {key: cases for key, cases in selected.items() if calibration["eligible_choice"][key]}
        tasks.update(selected)
    summary = {"device": args.device, "split": args.split, "tokenizer_sha256": digest(tok_path),
               "synthetic_seed": SEED, "synthetic_source_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
               "choice_provenance": provenance, "predictions": {}}
    if calibration is not None:
        if calibration["tokenizer_sha256"] != summary["tokenizer_sha256"]:
            raise ValueError("tokenizer differs from the calibration")
        summary["calibration_sha256"] = digest(args.calibration)
    checkpoints = ([(str(path), path, False) for path in args.checkpoint] if args.checkpoint else ARCHIVES)
    for label, path, chat in checkpoints:
        path = ROOT / path
        model, info = load_model(str(path), args.device)
        row = {"checkpoint": str(path.relative_to(ROOT)), "sha256": digest(path), "config": info,
               "contract": "chat" if chat else "native completion"}
        row["generated"] = generation(model, tok, dataset, chat)
        if not chat:
            row["likelihood"] = {name: evaluate(model, tok, name.removesuffix("_without_support"),
                                               cases, args.device, batch=8)[0] for name, cases in tasks.items()}
            row["validation_nll_16_windows_per_domain"] = val_loss(
                model, ROOT / "data/tokens", seq_len=1024, batch=2, max_windows=16, device=args.device, amp=False)
        summary["predictions"][label] = row
        print(label, {name: metrics["correct"] for name, metrics in row["generated"].items()}, flush=True)
        del model
    if args.split == "dev":
        # Apply one fixed gate by metric. Formatting diagnostics remain visible when ineligible.
        summary["eligible_generated"] = {}
        for name in dataset:
            outcomes = [r["generated"][name] for r in summary["predictions"].values()]
            key = "correct" if name == "one_step_math" else "pair_correct"
            n = "n" if name == "one_step_math" else "pair_n"
            threshold = 0.30 if name == "one_step_math" else 0.10
            summary["eligible_generated"][name] = max(v[key] / v[n] for v in outcomes) >= threshold
        summary["eligible_choice"] = {
            task: max(r["likelihood"][task]["acc_norm"] for r in summary["predictions"].values()
                      if "likelihood" in r) >= provenance[task.removesuffix("_without_support")][
                          "uniform_choice_accuracy"] + 0.05
            for task in tasks}
    (args.out / "benchmark.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
