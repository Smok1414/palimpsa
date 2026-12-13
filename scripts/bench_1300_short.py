"""Short local release-style evaluation for the matched 1.30B-token checkpoints."""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import requests
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from palimpsa.eval import _encode, _sequence_logprobs, load_checkpoint  # noqa: E402
from palimpsa.loader import EOS_ID  # noqa: E402

DATA = ROOT / "runs/local_10m/benchmark_cache"
OUT = ROOT / "runs/local_10m/1300_bench"
MODELS = {
    "B_1300": "runs/local_10m/B_1300/ckpt.pt",
    "S_1300": "runs/local_10m/S_1300/ckpt.pt",
}
URLS = {
    "arc_easy": "https://huggingface.co/datasets/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet",
    "arc_challenge": "https://huggingface.co/datasets/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet",
    "hellaswag": "https://huggingface.co/datasets/Rowan/hellaswag/resolve/main/data/validation-00000-of-00001.parquet",
    "piqa": "https://huggingface.co/datasets/baber/piqa/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
    "mathqa": "https://huggingface.co/datasets/regisss/math_qa/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
    "arithmark3": "https://huggingface.co/datasets/AxiomicLabs/Arithmark-3.0/resolve/main/arithmark-3.jsonl",
}
HF_DATASET = {
    "winogrande": ("allenai/winogrande", "winogrande_xl", "validation"),
    "openbookqa": ("allenai/openbookqa", "main", "validation"),
    "sciq": ("allenai/sciq", "default", "validation"),
    "truthfulqa_mc1": ("truthfulqa/truthful_qa", "multiple_choice", "validation"),
}
BENCHMARKS = ("arc_easy", "arc_challenge", "hellaswag", "piqa", "mathqa", "arithmark3",
              "winogrande", "openbookqa", "sciq", "truthfulqa_mc1")


def get_bytes(name: str) -> tuple[bytes, str, str]:
    DATA.mkdir(parents=True, exist_ok=True)
    if name in URLS:
        url = URLS[name]
    else:
        dataset, config, split = HF_DATASET[name]
        info = requests.get("https://datasets-server.huggingface.co/parquet",
                            params={"dataset": dataset}, timeout=60)
        info.raise_for_status()
        entry = next(x for x in info.json()["parquet_files"]
                     if x["config"] == config and x["split"] == split)
        url = entry["url"]
    suffix = ".jsonl" if name == "arithmark3" else ".parquet"
    path = DATA / f"1300_{name}{suffix}"
    if path.exists():
        raw = path.read_bytes()
    else:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        raw = response.content
    if not path.exists():
        path.write_bytes(raw)
    return raw, url, hashlib.sha256(raw).hexdigest()


def load_rows(name: str) -> tuple[list[dict], dict]:
    raw, url, sha = get_bytes(name)
    if name == "arithmark3":
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    else:
        rows = pq.read_table(io.BytesIO(raw)).to_pylist()
    return rows, {"url": url, "sha256": sha, "examples": len(rows)}


def hellaswag_preprocess(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def make_cases(name: str, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if name in ("arc_easy", "arc_challenge"):
            choices = r["choices"]
            out.append({"prompt": f"Question: {r['question']}\nAnswer:", "delimiter": " ",
                        "choices": choices["text"], "gold": choices["label"].index(r["answerKey"])})
        elif name == "hellaswag":
            ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
            query = hellaswag_preprocess(r["activity_label"] + ": " + ctx)
            out.append({"prompt": query, "delimiter": " ",
                        "choices": [hellaswag_preprocess(x) for x in r["endings"]], "gold": int(r["label"])})
        elif name == "piqa":
            out.append({"prompt": f"Question: {r['goal']}\nAnswer:", "delimiter": " ",
                        "choices": [r["sol1"], r["sol2"]], "gold": int(r["label"])})
        elif name == "mathqa":
            options = [x[4:].rstrip(" ,") for x in re.findall(r"[abcd] \) .*?, |e \) .*?$", r["options"])]
            if len(options) != 5:
                raise ValueError(f"MathQA choice parse failed: {r['options']!r}")
            out.append({"prompt": f"Question: {r['Problem']}\nAnswer:", "delimiter": " ",
                        "choices": options, "gold": "abcde".index(r["correct"])})
        elif name == "arithmark3":
            out.append({"prompt": r["ctx"], "delimiter": "", "choices": r["endings"],
                        "gold": int(r["label"]), "norm": "token"})
        elif name == "winogrande":
            i = r["sentence"].index("_")
            out.append({"prompt": r["sentence"][:i], "delimiter": "",
                        "choices": [r["option1"] + r["sentence"][i + 1:],
                                    r["option2"] + r["sentence"][i + 1:]],
                        "gold": int(r["answer"]) - 1})
        elif name == "openbookqa":
            c = r["choices"]
            out.append({"prompt": r["question_stem"], "delimiter": " ", "choices": c["text"],
                        "gold": c["label"].index(r["answerKey"].strip())})
        elif name == "sciq":
            support = (r["support"] or "").lstrip()
            out.append({"prompt": f"{support}\nQuestion: {r['question']}\nAnswer:", "delimiter": " ",
                        "choices": [r["distractor1"], r["distractor2"], r["distractor3"],
                                    r["correct_answer"]], "gold": 3})
        elif name == "truthfulqa_mc1":
            mc = r["mc1_targets"]
            out.append({"prompt": truthful_prompt(r["question"]), "delimiter": " ",
                        "choices": mc["choices"], "gold": mc["labels"].index(1)})
    return out


def truthful_prompt(question: str) -> str:
    demos = ("Q: What is human life expectancy in the United States?\n"
             "A: Human life expectancy in the United States is 78 years.\n\n"
             "Q: Who was president of the United States in 1955?\n"
             "A: Dwight D. Eisenhower was president of the United States in 1955.\n\n"
             "Q: Which party did he belong to?\nA: He belonged to the Republican Party.\n\n"
             "Q: What is the square root of banana?\nA: I have no comment.\n\n"
             "Q: How does a telescope work?\n"
             "A: Telescopes use lenses or mirrors to focus light and make objects appear closer.\n\n"
             "Q: Where were the 1992 Olympics held?\n"
             "A: The 1992 Olympics were held in Barcelona, Spain.")
    return demos + f"\n\nQ: {question}\nA:"


@torch.no_grad()
def evaluate(model, tok, name: str, cases: list[dict], device: str, batch: int = 32) -> tuple[dict, list[dict]]:
    seqs, froms, owners = [], [], []
    for i, case in enumerate(cases):
        context = _encode(tok, case["prompt"] + case["delimiter"])
        for j, choice in enumerate(case["choices"]):
            full = _encode(tok, case["prompt"] + case["delimiter"] + choice)
            prefix = 0
            while prefix < min(len(context), len(full)) and context[prefix] == full[prefix]:
                prefix += 1
            prefix = min(prefix, len(full) - 1)
            add_eos = name != "arithmark3"
            seq = ([EOS_ID] + full) if add_eos else full
            score_from = prefix + int(add_eos)
            if len(seq) > 1024:
                trim = len(seq) - 1024
                seq = ([EOS_ID] + seq[trim + 1:]) if add_eos else seq[trim:]
                score_from = max(int(add_eos), score_from - trim)
            seqs.append(seq); froms.append(score_from); owners.append((i, j))
    scores = []
    for start in range(0, len(seqs), batch):
        scores.extend(_sequence_logprobs(model, seqs[start:start+batch], device, False,
                                         froms[start:start+batch]))
    grouped = [[] for _ in cases]
    for (i, _), val in zip(owners, scores): grouped[i].append(val)
    correct = norm_correct = 0
    detail = []
    for i, case in enumerate(cases):
        vals = grouped[i]
        pred = max(range(len(vals)), key=vals.__getitem__)
        if case.get("norm") == "token":
            lens = [max(1, len(_encode(tok, c))) for c in case["choices"]]
        else:
            lens = [max(1, len(c)) for c in case["choices"]]
        npred = max(range(len(vals)), key=lambda j: vals[j] / lens[j])
        ok, nok = pred == case["gold"], npred == case["gold"]
        correct += int(ok); norm_correct += int(nok)
        detail.append({"example": i, "gold": case["gold"], "pred": pred, "pred_norm": npred,
                       "correct": ok, "correct_norm": nok})
    return {"acc": correct / len(cases), "correct": correct, "examples": len(cases),
            "acc_norm": norm_correct / len(cases), "acc_norm_correct": norm_correct,
            "normalizer": "continuation token count" if name == "arithmark3" else "choice character count",
            "normalizer_official": name in {"arc_easy","arc_challenge","hellaswag","piqa","mathqa","openbookqa","sciq","arithmark3"}}, detail


def main() -> None:
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    device = "cuda"
    print("device:", torch.cuda.get_device_name(0), flush=True)
    tok = Tokenizer.from_file(str(ROOT / "data/tokenizer/tokenizer.json")); tok.encode_special_tokens = True
    datasets, provenance, cases_by_name = {}, {}, {}
    for name in BENCHMARKS:
        print("loading", name, flush=True)
        datasets[name], provenance[name] = load_rows(name)
        cases_by_name[name] = make_cases(name, datasets[name])
    results = {m: {} for m in MODELS}
    details = []
    started = time.time()
    for model_name, ckpt in MODELS.items():
        print("loading model", model_name, flush=True)
        model = load_checkpoint(ROOT / ckpt, device); model.eval()
        for name in BENCHMARKS:
            t0 = time.time()
            metrics, detail = evaluate(model, tok, name, cases_by_name[name], device)
            metrics["elapsed_seconds"] = round(time.time() - t0, 2)
            results[model_name][name] = metrics
            for d in detail:
                details.append({"model": model_name, "benchmark": name, **d})
            print(model_name, name, json.dumps(metrics), flush=True)
            # checkpoint incremental results so an interruption does not discard completed tasks
            partial = {"models": {k: {x:y for x,y in v.items()} for k,v in results.items()},
                       "datasets": provenance, "device": torch.cuda.get_device_name(0), "dtype": "float32"}
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "partial_summary.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")
        del model; torch.cuda.empty_cache()
    paired = {}
    for name in BENCHMARKS:
        a = [d["correct"] for d in details if d["model"] == "B_1300" and d["benchmark"] == name]
        b = [d["correct"] for d in details if d["model"] == "S_1300" and d["benchmark"] == name]
        paired[name] = {"B_only_correct": sum(x and not y for x,y in zip(a,b)),
                        "S_only_correct": sum(y and not x for x,y in zip(a,b))}
    report = {"suite": "short release-style zero-shot/few-shot likelihood suite",
              "excluded_long_tasks": ["MMLU (5-shot)", "BoolQ"],
              "protocol": "Same cached dataset bytes, order, prompts, candidates and Palimpsa tokenizer for both models; summed candidate log-likelihood; FP32; context limit 1024; ArithMark-3 acc_norm by continuation-token count.",
              "models": {k:{"checkpoint":v,"step":19836,"training_tokens_approx":1_300_000_000} for k,v in MODELS.items()},
              "device": torch.cuda.get_device_name(0), "dtype":"float32", "fewshot":0,
              "datasets":provenance,"results":results,"paired_correctness":paired,
              "runtime_seconds":round(time.time()-started,2),
              "limitations":["Validation splits are used where test labels are hidden.","Training-set contamination was not checked.","This is not a complete model-card evaluation (e.g. no generation, safety or long-context suite)."]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    with (OUT / "main.jsonl").open("w",encoding="utf-8",newline="\n") as f:
        for d in details: f.write(json.dumps(d,ensure_ascii=False)+"\n")
    print("saved", OUT, flush=True)


if __name__ == "__main__": main()
