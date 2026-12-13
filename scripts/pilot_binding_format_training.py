"""Local paired pilot for independent binding delimiters."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

import bench_binding as bench
import bench_binding_formats as formats
from palimpsa.eval import load_checkpoint
from palimpsa.symbolic import match_len

ROOT = bench.ROOT
CHECKPOINT = ROOT / "runs/local_10m/A3_ell_rope/ckpt.pt"
OUT = ROOT / "runs/local_10m/binding_bench/format_training_pilot.json"
TRAIN_SEED, TEST_SEED = 481902, 781609
STEPS, PAIRS_PER_STEP, LR = 256, 16, 3e-4


def heldout(pair, name, tok):
    ex = formats.make_case(pair, "new", "==", tok)
    key = formats.NEW_KEYS[bench.KEYS.index(pair["target_key"])]
    query = (" The value associated with " + key + " is" if name == "statement"
             else " What value is assigned to " + key + "?")
    for side in "ab":
        records, _ = ex[f"prompt_{side}"].rsplit(";", 1)
        ex[f"prompt_{side}"] = records + ";" + query
    ex["prompt_control"] = query
    ex.update(bench.tokenize_example(tok, ex))
    return ex


def check_zero(examples):
    buckets = {}
    for ex in examples:
        for side in "ab":
            ids = ex[f"prompt_ids_{side}"]
            buckets.setdefault(len(ids), []).append(ids)
    for rows in buckets.values():
        for start in range(0, len(rows), 64):
            assert not match_len(torch.tensor(rows[start:start + 64]), None)[:, -1].any()


def evaluate(model, datasets, device):
    result = {}
    for name, examples in datasets.items():
        ids = np.array([ex["cand_ids"] for ex in examples])
        matches = []
        for side in "ab":
            scores = bench.candidate_scores(model, [ex[f"prompt_ids_{side}"] for ex in examples], ids, device)
            matches.append(ids[np.arange(len(ids)), scores.argmax(axis=1)] ==
                           [ex[f"gold_id_{side}"] for ex in examples])
        result[name] = ((matches[0] & matches[1]), np.mean(matches).item())
    return result


def train(model, tok, device, varied, *, balanced=False):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    tokens = 0
    losses = []
    counts = dict.fromkeys(formats.FORMATS, 0)
    gold_counts = {fmt: {side: Counter() for side in "ab"} for fmt in formats.FORMATS}
    for step in range(STEPS):
        groups = {}
        for slot in range(PAIRS_PER_STEP):
            pid = step * PAIRS_PER_STEP + slot
            pair = bench.make_pair(TRAIN_SEED, pid)
            format_slot = (slot + step) % 4 if balanced else slot % 4
            record = "=" if format_slot < 2 else ":"
            query = ("=" if format_slot % 2 == 0 else ":") if varied else record
            fmt = record + query
            counts[fmt] += 1
            ex = formats.make_case(pair, "old", fmt, tok)
            for side in "ab":
                gold_counts[fmt][side][ex[f"gold_{side}"]] += 1
                ids = ex[f"prompt_ids_{side}"]
                groups.setdefault(len(ids), []).append((ids, ex[f"gold_id_{side}"]))
                tokens += len(ids) + 1

        opt.zero_grad(set_to_none=True)
        total = 0.0
        for rows in groups.values():
            inputs, labels = zip(*rows)
            logits = model(torch.tensor(inputs, device=device), last_only=True)[:, 0].float()
            loss = F.cross_entropy(logits, torch.tensor(labels, device=device), reduction="sum")
            loss = loss / (2 * PAIRS_PER_STEP)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(total)
        if (step + 1) % 64 == 0:
            print(varied, step + 1, np.mean(losses[-64:]), flush=True)
    return dict(tokens=tokens, supervised=STEPS * PAIRS_PER_STEP * 2, formats=counts,
                gold_counts=gold_counts, losses=losses)


def main():
    torch.manual_seed(123)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    tok = Tokenizer.from_file(str(ROOT / "data/tokenizer/tokenizer.json"))
    test = [bench.make_pair(TEST_SEED, i) for i in range(1000)]
    datasets = {name: [heldout(pair, name, tok) for pair in test] for name in ("statement", "question")}
    for examples in datasets.values():
        check_zero(examples)
    for fmt in formats.FORMATS:
        datasets[fmt] = [formats.make_case(pair, "new", fmt, tok) for pair in test]
    result = {}
    for label in ("initial", "matched", "independent"):
        model = load_checkpoint(CHECKPOINT, device)
        meta = {} if label == "initial" else train(model, tok, device, label == "independent")
        result[label] = (meta, evaluate(model.eval(), datasets, device))
        print(label, {k: (v[0].mean(), v[1]) for k, v in result[label][1].items()}, flush=True)
        del model
    assert result["matched"][0]["tokens"] == result["independent"][0]["tokens"]
    rng = np.random.default_rng(TEST_SEED)
    indices = rng.integers(len(test), size=(4000, len(test)))
    deltas = {}
    for name in datasets:
        a, b = (result[label][1][name][0] for label in ("matched", "independent"))
        delta = b.astype(int) - a
        deltas[name] = dict(delta=float(delta.mean()), gains=int((delta>0).sum()),
                            losses=int((delta<0).sum()), ci95=np.quantile(delta[indices].mean(1), [.025,.975]).tolist())
    joint = np.mean([result["independent"][1][n][0].astype(int) - result["matched"][1][n][0]
                     for n in ("statement", "question")], axis=0)
    report = dict(device=device, steps=STEPS, lr=LR, seeds=[TRAIN_SEED, TEST_SEED],
                  primary=dict(delta=float(joint.mean()), ci95=np.quantile(joint[indices].mean(1), [.025,.975]).tolist()),
                  delta=deltas, branches={label: dict(training=meta, evaluation={
                      name: dict(pair=float(v[0].mean()), individual=v[1]) for name, v in scores.items()})
                      for label, (meta, scores) in result.items()})
    OUT.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
