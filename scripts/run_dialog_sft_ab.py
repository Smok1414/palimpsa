"""Run the local SymA v1 replication and budget-matched v1.2 comparison."""
import argparse
import ast
import json
import random
import re
from pathlib import Path

import torch
import dialog_sft_data as data
import kaggle_dialog_sft_v12 as v12
import paired_dialog_sft as sft
import pilot_lm_mix5 as pilot
from palimpsa.eval import load_checkpoint

CATEGORY_WEIGHTS = {"instruction_following": 1.95733413, "mathematics": 1.03064359,
                    "programming": 0.49800782, "text_understanding": 3.55809205}


def code_fields(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S | re.I)
    source = blocks[0].strip() if len(blocks) == 1 else None
    if not blocks and "```" not in text and text.lstrip().startswith(("def ", "from ", "import ", "#")):
        source = text.strip()
    syntax = False
    if source is not None:
        try:
            ast.parse(source)
            syntax = True
        except (SyntaxError, ValueError, RecursionError):
            pass
    return {"source": source, "extracted": source is not None, "syntax": syntax}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("A", "B", "E"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = v12.OUT / "controlled_ab" / args.branch
    out.mkdir(parents=True, exist_ok=True)
    tok = v12.tokenizer(data.ROOT / "data/tokenizer/tokenizer.json")
    original = json.loads((data.OUT / "full/splits.json").read_text("utf8"))
    target = 80903
    batch_size = 16 if args.branch == "A" else 28
    if args.branch == "A":
        selected = original["train"]
    else:
        rng = random.Random(v12.SEED)
        pool = []
        for row in v12.read_split(v12.PAYLOAD / "train.jsonl"):
            encoded = data.tokenize(tok, row, 256)
            if encoded is not None:
                seq, prefix = encoded
                pool.append((row, len(seq) - prefix - 1))
        rng.shuffle(pool)
        size = batch_size * 96
        active = pool[:size]
        count = sum(n for _, n in active)
        # Deterministic swaps match the target count with the same number of updates as v1.
        outside = pool[size:]
        while abs(count - target) > 0:
            diff = target - count
            positions = {n: i for i, (_, n) in enumerate(active)}
            available = {n: j for j, (_, n) in reversed(list(enumerate(outside)))}
            best = min(((abs(diff - (new - old)), i, j) for old, i in positions.items()
                        for new, j in available.items()), default=(abs(diff), 0, 0))
            if best[0] >= abs(diff):
                break
            _, i, j = best
            count += outside[j][1] - active[i][1]
            active[i], outside[j] = outside[j], active[i]
        selected = [row for row, _ in active]
    order, batches = sft.batches(selected, tok, 256, batch_size=batch_size)
    if args.branch == "A":
        assert order == original["train_order"]
    n = sum(y.ne(-100).sum().item() for _, y, _ in batches)
    assert len(batches) == 96 and abs(n - target) <= 1, (len(batches), n)
    suites = data.lines(v12.PAYLOAD / "external.jsonl")
    suites += [dict(row, suite="family_held_out") for row in v12.read_split(v12.PAYLOAD / "test.jsonl")
               if row["kind"] != "programming"]
    locked = dict(branch=args.branch, ids=[selected[i]["id"] for i in order],
                  evaluation_ids=[r["id"] for r in suites], updates=len(batches), targets=n,
                  padded_positions=sum(x.numel() for x, _, _ in batches), context=256)
    row_weights = None
    if args.branch == "E":
        baseline = json.loads((out.parent / "B/design.json").read_text("utf8"))
        assert {**locked, "branch": "B"} == baseline
        locked["category_weights"] = CATEGORY_WEIGHTS
        row_weights = torch.tensor([CATEGORY_WEIGHTS[selected[i]["kind"]] for i in order]).split(batch_size)
    sft.freeze(out / "design.json", locked)
    print({k: locked[k] for k in ("updates", "targets", "padded_positions")}, flush=True)
    model_path = out / "syma.pt"
    sft.fit("syma", model_path, batches, pilot.file_hash(out / "design.json"), args.device,
            row_weights=row_weights)
    model = load_checkpoint(model_path, args.device).eval()
    grouped = {}
    for row in suites:
        grouped.setdefault(row["kind"], []).append(row)
    with (out / "generations.jsonl").open("w", encoding="utf8") as dest:
        for kind, rows in grouped.items():
            for start in range(0, len(rows), 8):
                chunk = rows[start:start + 8]
                prompts = [tok.encode(data.fmt_prompt(r["prompt"])).ids for r in chunk]
                for row, tokens in zip(chunk, sft.greedy_batch(model, prompts, v12.LIMITS[kind])):
                    raw = tok.decode(tokens)
                    item = dict(id=row["id"], suite=row["suite"], kind=kind, raw=raw, tokens=tokens,
                                capped=len(tokens) == v12.LIMITS[kind], original_score=v12.grade(row, raw))
                    if kind in ("code", "mbpp"):
                        item.update(code_fields(raw))
                    dest.write(json.dumps(item, ensure_ascii=False) + "\n")
                dest.flush()
    losses = {"validation": v12.assistant_nll(model, tok, v12.read_split(v12.PAYLOAD / "validation.jsonl"), args.device),
              "family_heldout": v12.assistant_nll(model, tok, v12.read_split(v12.PAYLOAD / "test.jsonl"), args.device)}
    pilot.write_json(out / "assistant_nll.json", losses)


if __name__ == "__main__":
    main()
