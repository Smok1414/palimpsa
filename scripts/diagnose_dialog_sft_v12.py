"""Audit the frozen dialogue objective and run a paired memorization check."""
import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch

import dialog_sft_data as data
import kaggle_dialog_sft_v12 as v12
import paired_dialog_sft as sft
from palimpsa.eval import load_checkpoint
from palimpsa.loader import EOS_ID
from palimpsa.sampling import generate


SEED = 886719
OUTPUT = v12.OUT / "diagnostics"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")


def audit(rows, tok, context):
    order, packed = sft.batches(rows, tok, context=context)
    targets = Counter()
    examples = Counter()
    eos = Counter()
    for start, (inputs, labels, docs) in zip(range(0, len(order), 16), packed):
        for row_index, source in enumerate(order[start:start + inputs.size(0)]):
            row = rows[source]
            prompt = data.fmt_prompt(row["prompt"])
            prefix = tok.encode(prompt).ids
            combined = tok.encode(prompt + " " + row["answer"].strip()).ids
            assert combined[:len(prefix)] == prefix and EOS_ID not in combined
            answer = combined[len(prefix):]
            position = len(prefix)
            end = position + len(answer) + 1
            assert inputs[row_index, :end].tolist() == [EOS_ID, *combined]
            assert labels[row_index, :position].eq(-100).all()
            assert labels[row_index, position:end].tolist() == [*answer, EOS_ID]
            assert labels[row_index, end:].eq(-100).all()
            assert docs[row_index, :end].tolist() == [0] + [1] * len(combined)
            kind = row["kind"]
            examples[kind] += 1
            targets[kind] += len(answer) + 1
            eos[kind] += labels[row_index].eq(EOS_ID).sum().item()
    return {"examples": dict(examples), "assistant_and_eos_targets": dict(targets),
            "eos_targets": dict(eos), "padded_positions": sum(x.numel() for x, _, _ in packed)}


@torch.inference_mode()
def generation_probe(model, rows, tok):
    scores = {}
    parity_checks = 0
    for kind in v12.CATEGORIES:
        examples = []
        for row in rows:
            if row["kind"] != kind:
                continue
            full, prefix_len = data.tokenize(tok, row, 512)
            examples.append((full[1:prefix_len + 1], full[prefix_len + 1:-1]))
        examples.sort(key=lambda item: len(item[1]))
        counts = Counter(count=len(examples))
        for start in range(0, len(examples), 8):
            group = examples[start:start + 8]
            prompts = [prompt for prompt, _ in group]
            limit = max(len(answer) for _, answer in group) + 1
            predictions = sft.greedy_batch(model, prompts, limit)
            # A shorter result proves that EOS was generated before the cap.
            for (_, answer), actual in zip(group, predictions):
                counts["first_token_correct"] += bool(actual and actual[0] == answer[0])
                counts["exact_tokens"] += actual == answer
                counts["exact_tokens_and_eos"] += actual == answer and len(actual) < limit
                counts["eos_before_cap"] += len(actual) < limit
                counts["empty"] += not actual
            if start == 0:
                probe_length = min(8, limit)
                for index in range(2):
                    single = generate(model, [prompts[index]], max_new=probe_length, temperature=0)[0]
                    assert predictions[index][:probe_length] == single, (kind, index)
                    parity_checks += 1
        scores[kind] = dict(counts)
    return {"scores": scores, "batched_vs_single_checks": parity_checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    tok = v12.tokenizer(v12.data.ROOT / "data/tokenizer/tokenizer.json")
    splits = {name: v12.read_split(v12.PAYLOAD / f"{name}.jsonl")
              for name in ("train", "validation", "test")}
    old_train = json.loads((data.OUT / "full/splits.json").read_text("utf8"))["train"]
    production_train = splits["train"].copy()
    random.Random(v12.SEED).shuffle(production_train)
    audit_report = {"v1_train": audit(old_train, tok, data.CONTEXT),
                    "v12_train": audit(production_train, tok, 512),
                    **{f"v12_{name}": audit(splits[name], tok, 512) for name in ("validation", "test")}}
    frozen = json.loads((v12.PAYLOAD / "design.json").read_text("utf8"))
    assert audit_report["v12_train"]["padded_positions"] == frozen["padded_positions"]
    assert audit_report["v12_train"]["assistant_and_eos_targets"] == frozen["assistant_targets"]
    write_json(out / "objective_audit.json", audit_report)
    print("EOS and mask audit passed", flush=True)
    rng = random.Random(SEED)
    selected = [row for kind in v12.CATEGORIES for row in rng.sample(
        [item for item in splits["train"] if item["kind"] == kind], 32)]
    rng.shuffle(selected)
    selected_ids = [row["id"] for row in selected]
    design = {"seed": SEED, "epochs": args.epochs, "rows": selected_ids}
    design_sha = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
    write_json(out / "design.json", design)
    _, batches = sft.batches(selected, tok, context=512)
    for name, parent in sft.PARENTS.items():
        start = time.monotonic()
        arm = out / name
        arm.mkdir(exist_ok=True)
        print(name, "measuring initial train and validation NLL", flush=True)
        model = load_checkpoint(parent, args.device).eval()
        before = {"train": v12.assistant_nll(model, tok, selected, args.device),
                  "validation": v12.assistant_nll(model, tok, splits["validation"], args.device)}
        del model
        info = sft.fit(name, arm / "overfit.pt", batches * args.epochs, design_sha, args.device)
        model = load_checkpoint(arm / "overfit.pt", args.device).eval()
        after = {"train": v12.assistant_nll(model, tok, selected, args.device),
                 "validation": v12.assistant_nll(model, tok, splits["validation"], args.device)}
        write_json(arm / "loss.json", {"before": before, "after": after, "training": info})
        print(name, "scoring greedy exact matches and EOS", flush=True)
        write_json(arm / "greedy.json", generation_probe(model, selected, tok))
        del model
        print(name, f"diagnostic complete in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
