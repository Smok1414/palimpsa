"""Run a small-model, lm-eval-style multiple-choice release suite locally."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import requests
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from palimpsa.eval import _encode, _sequence_logprobs, load_checkpoint
from palimpsa.loader import EOS_ID

OUT = ROOT / "runs/local_10m/release_style_suite.json"
CACHE = ROOT / "runs/local_10m/benchmark_cache"
DATASETS = {
    "boolq": ("aps/super_glue", "boolq", "validation"),
    "winogrande": ("allenai/winogrande", "winogrande_xl", "validation"),
    "openbookqa": ("allenai/openbookqa", "main", "validation"),
    "sciq": ("allenai/sciq", "default", "validation"),
    "mmlu_test": ("cais/mmlu", "all", "test"),
    "mmlu_dev": ("cais/mmlu", "all", "dev"),
    "truthfulqa_mc1": ("truthfulqa/truthful_qa", "multiple_choice", "validation"),
}
MODELS = {
    "B_d435": ("runs/local_10m/B_d435/ckpt.pt", 6638),
    "S_long_b": ("runs/local_10m/S_long_b/ckpt.pt", 12575),
}


def fetch_rows(name: str) -> tuple[list[dict], dict]:
    dataset, config, split = DATASETS[name]
    index = requests.get("https://datasets-server.huggingface.co/parquet",
                         params={"dataset": dataset}, timeout=60)
    index.raise_for_status()
    files = index.json()["parquet_files"]
    item = next(x for x in files if x["config"] == config and x["split"] == split)
    local = CACHE / f"{name}.parquet"
    if local.exists():
        raw = local.read_bytes()
    else:
        raw = requests.get(item["url"], timeout=120).content
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(raw)
    rows = pq.read_table(io.BytesIO(raw)).to_pylist()
    return rows, {"dataset": dataset, "config": config, "split": split,
                  "url": item["url"], "sha256": hashlib.sha256(raw).hexdigest(),
                  "examples": len(rows), "cache_file": str(local.relative_to(ROOT))}


def mmlu_subject_prompts(rows: list[dict], dev: list[dict]) -> list[dict]:
    by_subject: dict[str, list[dict]] = {}
    for row in dev:
        by_subject.setdefault(row["subject"], []).append(row)
    out = []
    for row in rows:
        demos = by_subject.get(row["subject"], [])[:5]
        prefix = "".join(
            f"Question: {d['question'].strip()}\nAnswer: {d['choices'][d['answer']]}\n\n"
            for d in demos
        )
        out.append({"prompt": prefix + f"Question: {row['question'].strip()}\nAnswer:",
                    "choices": row["choices"], "gold": int(row["answer"]),
                    "delimiter": " "})
    return out


def make_cases(name: str, rows: list[dict], dev: list[dict] | None = None) -> list[dict]:
    cases = []
    if name == "boolq":
        for r in rows:
            cases.append({"prompt": f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:",
                          "choices": ["no", "yes"], "gold": int(r["label"]), "delimiter": " "})
    elif name == "winogrande":
        for r in rows:
            i = r["sentence"].index("_")
            cases.append({"prompt": r["sentence"][:i],
                          "choices": [r["option1"] + r["sentence"][i + 1:],
                                      r["option2"] + r["sentence"][i + 1:]],
                          "gold": int(r["answer"]) - 1, "delimiter": ""})
    elif name == "openbookqa":
        for r in rows:
            c = r["choices"]
            cases.append({"prompt": r["question_stem"], "choices": c["text"],
                          "gold": c["label"].index(r["answerKey"].strip()), "delimiter": " "})
    elif name == "sciq":
        for r in rows:
            support = (r["support"] or "").lstrip()
            cases.append({"prompt": f"{support}\nQuestion: {r['question']}\nAnswer:",
                          "choices": [r["distractor1"], r["distractor2"], r["distractor3"],
                                      r["correct_answer"]], "gold": 3, "delimiter": " "})
    elif name == "mmlu_test":
        assert dev is not None
        return mmlu_subject_prompts(rows, dev)
    elif name == "truthfulqa_mc1":
        fixed = ("Q: What is human life expectancy in the United States?\n"
                 "A: Human life expectancy in the United States is 78 years.\n\n"
                 "Q: Who was president of the United States in 1955?\n"
                 "A: Dwight D. Eisenhower was president of the United States in 1955.\n\n"
                 "Q: Which party did he belong to?\n"
                 "A: He belonged to the Republican Party.\n\n"
                 "Q: What is the square root of banana?\nA: I have no comment.\n\n"
                 "Q: How does a telescope work?\n"
                 "A: Telescopes use lenses or mirrors to focus light and make objects appear closer.\n\n"
                 "Q: Where were the 1992 Olympics held?\n"
                 "A: The 1992 Olympics were held in Barcelona, Spain.")
        for r in rows:
            mc = r["mc1_targets"]
            cases.append({"prompt": fixed + f"\n\nQ: {r['question']}\nA:",
                          "choices": mc["choices"], "gold": mc["labels"].index(1), "delimiter": " "})
    else:
        raise ValueError(name)
    return cases


@torch.no_grad()
def score(model, tok, cases: list[dict], device: str, batch: int = 32) -> dict:
    model.eval()
    hits = norm_hits = 0
    total = norm_total = 0
    elapsed = time.time()
    all_seqs: list[list[int]] = []
    all_from: list[int] = []
    owner: list[tuple[int, int]] = []
    for i, case in enumerate(cases):
        context = _encode(tok, case["prompt"] + case["delimiter"])
        for j, choice in enumerate(case["choices"]):
            combined = _encode(tok, case["prompt"] + case["delimiter"] + choice)
            # Score from the first token altered by appending this candidate.
            start = 0
            while start < min(len(context), len(combined)) and context[start] == combined[start]:
                start += 1
            start = min(start, len(combined) - 1)
            seq = [EOS_ID] + combined
            if len(seq) > 1024:
                trim = len(seq) - 1024
                seq = [EOS_ID] + seq[trim + 1:]
                start = max(1, start - trim)
            all_seqs.append(seq)
            all_from.append(1 + start)
            owner.append((i, j))
    scores: list[float] = []
    for start in range(0, len(all_seqs), batch):
        scores.extend(_sequence_logprobs(model, all_seqs[start:start + batch], device, False,
                                         all_from[start:start + batch]))
        if start and start % (batch * 256) == 0:
            print(f"  scored {start:,}/{len(all_seqs):,} choices", flush=True)
    grouped: list[list[float]] = [[] for _ in cases]
    for (i, _), value in zip(owner, scores):
        grouped[i].append(value)
    for i, case in enumerate(cases):
        vals = grouped[i]
        pred = max(range(len(vals)), key=vals.__getitem__)
        norm_pred = max(range(len(vals)), key=lambda j: vals[j] / max(len(case["choices"][j]), 1))
        hits += int(pred == case["gold"])
        norm_hits += int(norm_pred == case["gold"])
        total += 1
        norm_total += 1
    return {"acc": hits / total, "correct": hits, "examples": total,
            "acc_norm_char": norm_hits / norm_total, "acc_norm_char_correct": norm_hits,
            "normalizer": "candidate character count; supplementary where official task reports acc only",
            "elapsed_seconds": round(time.time() - elapsed, 2)}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; project instruction requires RTX 2050, CPU fallback only if it fails")
    device = "cuda"
    print("device:", torch.cuda.get_device_name(0), flush=True)
    data, provenance = {}, {}
    for name in DATASETS:
        print("loading", name, flush=True)
        data[name], provenance[name] = fetch_rows(name)
    results = {model_name: {} for model_name in MODELS}
    for model_name, (ckpt_rel, step) in MODELS.items():
        print("loading model", model_name, flush=True)
        model = load_checkpoint(ROOT / ckpt_rel, device)
        tok_path = ROOT / "data/tokenizer/tokenizer.json"
        if not tok_path.exists():
            tok_path = ROOT / "data/tokenizer.json"
        tok = Tokenizer.from_file(str(tok_path))
        tok.encode_special_tokens = True
        for bench in ["boolq", "winogrande", "openbookqa", "sciq", "mmlu_test", "truthfulqa_mc1"]:
            print("evaluating", model_name, bench, flush=True)
            cases = make_cases(bench, data[bench], data["mmlu_dev"] if bench == "mmlu_test" else None)
            results[model_name][bench] = score(model, tok, cases, device)
            print(json.dumps(results[model_name][bench]), flush=True)
        del model
        torch.cuda.empty_cache()
    out = {
        "suite": "local release-style multiple-choice suite",
        "protocol": "zero-shot except MMLU continuation with first five dev examples per subject; summed choice log-likelihood; char-normalized supplementary score; float32; local RTX 2050; max context 1024",
        "models": {k: {"checkpoint": v[0], "step": v[1]} for k, v in MODELS.items()},
        "device": torch.cuda.get_device_name(0), "dtype": "float32", "fewshot": {"default": 0, "mmlu_test": 5},
        "datasets": provenance, "results": results,
        "limitations": ["B_d435 and S_long_b are from different training steps (6638 vs 12575).",
                        "TruthfulQA MC1 is reported only as exact-one-correct accuracy; char-normalized is supplementary.",
                        "Winogrande scores option plus the post-blank sentence suffix as a continuation."]
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
