"""Paired binding-swap benchmark: does the model use the one fact that decides the answer?

Every pair shows the same eight keys, the same eight values, the same record order, the same query and the same
candidate list in two versions. Version B swaps the values of exactly two records: the queried (target) record and
one other (partner) record. The gold answer of A is therefore the value that B gives to the partner, and vice versa:

    A: cedar = lime; birch = gold; maple = blue; oak = pink; ...; birch =      -> gold
    B: cedar = lime; birch = blue; maple = gold; oak = pink; ...; birch =      -> blue

Two query modes are scored separately:
    exact       the query repeats the key and the separator of the record ("birch ="); the SymA match-length
                channel sees a long common suffix with the record and can in principle copy the value;
    paraphrase  "The value stored under birch is"; the suffix match with the record is broken.

All eight candidate values are scored directly from the logits at the answer position (no sampling). Values are
verified to be one token with a leading space for this tokenizer, and every candidate is checked at the exact
"query + answer" token boundary. Gold values, their position in the candidate list, the target record position and
therefore the distance to the query are balanced by construction.

Usage:
    python scripts/bench_binding.py --pairs 32   --out runs/local_10m/binding_bench/smoke
    python scripts/bench_binding.py --pairs 1000 --out runs/local_10m/binding_bench/main

Writes <out>.jsonl (one line per pair and mode: contexts, candidates, labels, per-model predictions and scores) and
<out>_summary.json (settings, invariant checks, metrics, bootstrap intervals). Prints the tables.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from palimpsa.eval import load_checkpoint  # noqa: E402
from palimpsa.loader import EOS_ID  # noqa: E402

N_RECORDS = 8

# 16 keys and 16 values; every value must be exactly one token when prefixed by a space (checked at load time).
KEYS = ("cedar", "birch", "maple", "oak", "ash", "pine", "elm", "willow",
        "beech", "aspen", "larch", "alder", "hazel", "rowan", "yew", "spruce")
VALUES = ("lime", "gold", "blue", "pink", "red", "green", "coral", "cream",
          "sand", "moss", "rust", "tan", "gray", "brown", "black", "white")

MODES = ("exact", "paraphrase")
DEFAULT_SEED = 20261123
MODELS = {  # name: (checkpoint, training step, training tokens for the report)
    "B_d435": ("runs/local_10m/B_d435/ckpt.pt", 6638, 0.435e9),
    "A1_fox": ("runs/local_10m/A1_fox/ckpt.pt", 6638, 0.435e9),
    "S_d435": ("runs/local_10m/S_d435/ckpt.pt", 6638, 0.435e9),
    "S_long_b": ("runs/local_10m/S_long_b/ckpt.pt", 12575, 0.824e9),
}
COMPARISONS = (("S_d435", "B_d435"), ("S_d435", "A1_fox"), ("A1_fox", "B_d435"))


def make_pair(seed: int, pair_id: int) -> dict:
    """Deterministic pair: pair_id alone fixes every word, position, candidate order and label.

    Balance: within every block of eight pairs the target record position and the gold position in the candidate
    list each cover 0..7 exactly once (independent shuffled cycles). The gold value rotates through VALUES.
    """
    block, slot = divmod(pair_id, N_RECORDS)
    tpos = int(np.random.default_rng([seed, block, 1]).permutation(N_RECORDS)[slot])
    gold_pos = int(np.random.default_rng([seed, block, 2]).permutation(N_RECORDS)[slot])
    rng = np.random.default_rng([seed, pair_id])

    keys = [KEYS[i] for i in rng.choice(len(KEYS), N_RECORDS, replace=False)]
    gold_value = VALUES[pair_id % len(VALUES)]
    rest_values = [v for v in VALUES if v != gold_value]
    others = [rest_values[i] for i in rng.choice(len(rest_values), N_RECORDS - 1, replace=False)]
    ppos = int(rng.choice([p for p in range(N_RECORDS) if p != tpos]))

    values_a: list[str] = [""] * N_RECORDS
    values_a[tpos] = gold_value
    free = [p for p in range(N_RECORDS) if p != tpos]
    for p, v in zip(rng.permutation(free), others):
        values_a[int(p)] = v
    values_b = list(values_a)
    values_b[tpos], values_b[ppos] = values_b[ppos], values_b[tpos]

    candidates: list[str] = [""] * N_RECORDS
    candidates[gold_pos] = gold_value
    fill = [p for p in range(N_RECORDS) if p != gold_pos]
    for p, v in zip(fill, rng.permutation(N_RECORDS - 1)):
        candidates[p] = others[int(v)]
    return {
        "pair_id": pair_id, "pair_seed": seed,
        "keys": keys, "values_a": values_a, "values_b": values_b, "candidates": candidates,
        "target_pos": tpos, "partner_pos": ppos, "distance": N_RECORDS - 1 - tpos,
        "target_key": keys[tpos], "partner_key": keys[ppos],
        "gold_a": values_a[tpos], "gold_b": values_b[tpos], "gold_pos": gold_pos,
    }


def query_text(mode: str, target_key: str) -> str:
    if mode == "exact":
        return f"{target_key} ="
    if mode == "paraphrase":
        return f"The value stored under {target_key} is"
    raise ValueError(f"unknown mode {mode!r}")


def render_context(keys: list[str], values: list[str], query: str) -> str:
    """Records in the user's form (" key = value;") followed by the query."""
    return "".join(f" {k} = {v};" for k, v in zip(keys, values)) + " " + query


def make_example(pair: dict, mode: str) -> dict:
    target_key = pair["target_key"]
    q = query_text(mode, target_key)
    return {
        "pair_id": pair["pair_id"], "pair_seed": pair["pair_seed"], "mode": mode,
        "target_key": target_key, "partner_key": pair["partner_key"],
        "target_pos": pair["target_pos"], "partner_pos": pair["partner_pos"], "distance": pair["distance"],
        "gold_pos": pair["gold_pos"], "candidates": list(pair["candidates"]),
        "gold_a": pair["gold_a"], "gold_b": pair["gold_b"],
        "query": q,
        "prompt_a": render_context(pair["keys"], pair["values_a"], q),
        "prompt_b": render_context(pair["keys"], pair["values_b"], q),
        "prompt_control": " " + q,
    }


# ---------------------------------------------------------------- invariant checks over generated text


def structural_checks(pair: dict) -> None:
    """Generator invariants that must hold without a tokenizer."""
    assert len(set(pair["keys"])) == N_RECORDS
    assert len(set(pair["values_a"])) == N_RECORDS and len(set(pair["values_b"])) == N_RECORDS
    assert len(set(pair["candidates"])) == N_RECORDS
    assert pair["gold_a"] != pair["gold_b"]
    assert pair["gold_a"] in pair["candidates"] and pair["gold_b"] in pair["candidates"]
    assert pair["values_b"][pair["partner_pos"]] == pair["gold_a"]
    assert pair["values_a"][pair["partner_pos"]] == pair["gold_b"]
    changed = sorted(p for p in range(N_RECORDS) if pair["values_a"][p] != pair["values_b"][p])
    assert changed == sorted([pair["target_pos"], pair["partner_pos"]]), changed
    assert pair["target_pos"] != pair["partner_pos"]


def text_checks(ex: dict, pair: dict) -> None:
    """No extra occurrences and the same shape in both versions."""
    for side, values in (("a", pair["values_a"]), ("b", pair["values_b"])):
        prompt = ex[f"prompt_{side}"]
        records = parse_records(prompt)
        assert [k for k, _ in records] == pair["keys"]
        assert [v for _, v in records] == values
        for v in values:
            assert prompt.count(" " + v) == 1, (prompt, v)
        for k in pair["keys"]:
            assert prompt.count(" " + k) == (2 if k == ex["target_key"] else 1), (prompt, k)
    assert len(ex["prompt_a"]) == len(ex["prompt_b"])


def parse_records(context: str) -> list[tuple[str, str]]:
    """Records parsed back from the rendered context (used by the table-lookup and last-record strategies)."""
    head = context[: context.rindex(";") + 1]
    return [tuple(part.strip().split(" = ")) for part in head.split(";") if part.strip()]


# ---------------------------------------------------------------- tokenization


def tokenize_example(tok: Tokenizer, ex: dict) -> dict:
    """Prompts and candidate ids plus the boundary check prompt + value == prompt_tokens + [value_token]."""
    cand_ids = []
    for value in ex["candidates"]:
        ids = tok.encode(" " + value).ids
        if len(ids) != 1:
            raise AssertionError(f"value {value!r} is not one token with a leading space: {ids}")
        cand_ids.append(ids[0])
    out: dict = {"cand_ids": cand_ids}
    for side in ("a", "b", "control"):
        prompt = ex[f"prompt_{side}"]
        base = tok.encode(prompt).ids
        for value, vid in zip(ex["candidates"], cand_ids):
            if tok.encode(prompt + " " + value).ids != base + [vid]:
                raise AssertionError(f"token boundary violated for {prompt!r} + {value!r}")
        if len(base) + 1 > 1024:
            raise AssertionError(f"prompt longer than one context: {len(base) + 1}")
        out[f"prompt_ids_{side}"] = [EOS_ID] + base
    gold_ids = {v: i for v, i in zip(ex["candidates"], cand_ids)}
    out["gold_id_a"] = gold_ids[ex["gold_a"]]
    out["gold_id_b"] = gold_ids[ex["gold_b"]]
    return out


# ---------------------------------------------------------------- model scoring and metrics


@torch.no_grad()
def candidate_scores(model, prompts: list[list[int]], cand_rows: np.ndarray, device: str,
                     batch: int = 64) -> np.ndarray:
    """Logits of the candidate tokens at the last position of every prompt, grouped by exact length (no padding)."""
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, p in enumerate(prompts):
        by_len[len(p)].append(i)
    out = np.empty((len(prompts), cand_rows.shape[1]), dtype=np.float32)
    for idx in by_len.values():
        for start in range(0, len(idx), batch):
            sel = idx[start:start + batch]
            x = torch.tensor([prompts[i] for i in sel], dtype=torch.long, device=device)
            logits = model(x, None, last_only=True)[:, 0].float()
            out[sel] = logits.gather(1, torch.from_numpy(cand_rows[sel]).to(device)).cpu().numpy()
    return out


def pick_first(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Greedy prediction; a tie goes to the first candidate in the stored order (label-independent). Returns
    (prediction index, is_tie). Ties are counted before the rule is applied."""
    best = scores.max(axis=1, keepdims=True)
    tied = scores == best
    return tied.argmax(axis=1), tied.sum(axis=1) > 1


def pair_metrics(scores_a: np.ndarray, scores_b: np.ndarray, exs: list[dict]) -> dict:
    """Per-model metrics for one mode over all pairs."""
    pred_a, tie_a = pick_first(scores_a)
    pred_b, tie_b = pick_first(scores_b)
    gold_a = np.array([ex["candidates"].index(ex["gold_a"]) for ex in exs])
    gold_b = np.array([ex["candidates"].index(ex["gold_b"]) for ex in exs])
    corr_a = pred_a == gold_a
    corr_b = pred_b == gold_b
    pair = corr_a & corr_b
    rows = np.arange(len(exs))
    # The two affected values are gold_a (A gold, also the partner's value in A) and gold_b (B gold).
    a_prefers_gold = scores_a[rows, gold_a] > scores_a[rows, gold_b]
    b_prefers_gold = scores_b[rows, gold_b] > scores_b[rows, gold_a]
    return {
        "n_pairs": len(exs),
        "pair_acc": float(pair.mean()), "pair_correct": int(pair.sum()),
        "acc_a": float(corr_a.mean()), "acc_b": float(corr_b.mean()),
        "acc": float((corr_a.sum() + corr_b.sum()) / (2 * len(exs))),
        "correct_a": int(corr_a.sum()), "correct_b": int(corr_b.sum()),
        "ties_a": int(tie_a.sum()), "ties_b": int(tie_b.sum()),
        "swap_dir": float((a_prefers_gold & b_prefers_gold).mean()),
        "a_prefers_target_value": float(a_prefers_gold.mean()),
        "b_prefers_target_value": float(b_prefers_gold.mean()),
        "_pair": pair, "_corr_a": corr_a, "_corr_b": corr_b,
    }


def by_distance(pair: np.ndarray, exs: list[dict]) -> dict:
    dist = np.array([e["distance"] for e in exs])
    return {str(d): {"n": int((dist == d).sum()), "pair_acc": float(pair[dist == d].mean())}
            for d in sorted(set(dist.tolist()))}


def bootstrap_delta(a: np.ndarray, b: np.ndarray, reps: int, seed: int) -> list[float]:
    """95% percentile interval for mean(a) - mean(b) in percentage points, resampling whole pairs."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(reps, len(a)))
    delta = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100
    return [float(np.percentile(delta, 2.5)), float(np.percentile(delta, 97.5))]


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--modes", default="exact,paraphrase")
    ap.add_argument("--models", default="B_d435,A1_fox,S_d435,S_long_b")
    ap.add_argument("--out", default="runs/local_10m/binding_bench/main")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    modes = [m for m in args.modes.split(",") if m]
    model_names = [m for m in args.models.split(",") if m]
    if not 0 < args.pairs <= 10_000:
        raise SystemExit("--pairs must be in 1..10000")
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    tok = Tokenizer.from_file(str(ROOT / "data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens = True

    # ---- examples, tokenization, invariant checks
    examples: dict[str, list[dict]] = defaultdict(list)
    pairs: list[dict] = []
    checked = 0
    for pair_id in range(args.pairs):
        pair = make_pair(args.seed, pair_id)
        structural_checks(pair)
        pairs.append(pair)
        for mode in modes:
            ex = make_example(pair, mode)
            text_checks(ex, pair)
            ex.update(tokenize_example(tok, ex))
            examples[mode].append(ex)
            checked += 1
    all_ex = examples[modes[0]]
    checks = {
        "examples": checked,
        "pairs_per_mode": args.pairs,
        "structural": "bijection, exactly two swapped records, identical candidates, gold in candidates",
        "text": "each value occurs once, target key twice, other keys once, identical length in A and B",
        "tokenizer": "value with leading space is one token; prompt + value == prompt tokens + [value token]",
        "max_prompt_tokens": max(max(len(ex["prompt_ids_a"]), len(ex["prompt_ids_b"]),
                                     len(ex["prompt_ids_control"])) for ex in all_ex),
        "prompt_token_lengths": sorted({len(ex["prompt_ids_a"]) for ex in all_ex}),
        "gold_position_counts": {str(k): v for k, v in sorted(Counter(int(ex["gold_pos"]) for ex in all_ex).items())},
        "target_position_counts": {str(k): v for k, v in sorted(
            Counter(int(ex["target_pos"]) for ex in all_ex).items())},
        "partner_position_counts": {str(k): v for k, v in sorted(
            Counter(int(ex["partner_pos"]) for ex in all_ex).items())},
        "gold_value_counts_a": dict(Counter(ex["gold_a"] for ex in all_ex).most_common()),
        "gold_value_counts_b": dict(Counter(ex["gold_b"] for ex in all_ex).most_common()),
        "answer_token_ids": sorted({int(v) for ex in all_ex for v in ex["cand_ids"]}),
        "example_token_tail": {
            "prompt_tail_ids": all_ex[0]["prompt_ids_a"][-6:],
            "candidate_ids": all_ex[0]["cand_ids"],
            "gold_id_a": all_ex[0]["gold_id_a"],
            "gold_id_b": all_ex[0]["gold_id_b"],
        },
    }
    print(f"tokenization and invariants: {checked} examples checked, max prompt "
          f"{checks['max_prompt_tokens']} tokens", flush=True)

    # ---- table lookup / last-record / random baselines (model independent)
    controls = {}
    for mode in modes:
        exs = examples[mode]
        lookup_a, lookup_b, last_a, last_b, rand_a, rand_b = [], [], [], [], [], []
        rng = np.random.default_rng([args.seed, 17])
        for ex in exs:
            rec_a = parse_records(ex["prompt_a"])
            rec_b = parse_records(ex["prompt_b"])
            lookup_a.append(dict(rec_a)[ex["target_key"]] == ex["gold_a"])
            lookup_b.append(dict(rec_b)[ex["target_key"]] == ex["gold_b"])
            # "last record" always answers the value of the record nearest the query in both versions
            last_a.append(rec_a[-1][1] == ex["gold_a"])
            last_b.append(rec_b[-1][1] == ex["gold_b"])
            ra, rb = rng.integers(0, N_RECORDS, 2)
            rand_a.append(ex["candidates"][int(ra)] == ex["gold_a"])
            rand_b.append(ex["candidates"][int(rb)] == ex["gold_b"])
        n = len(exs)

        def pack(a: list[bool], b: list[bool], note: str) -> dict:
            a_arr, b_arr = np.array(a), np.array(b)
            return {"acc_a": float(a_arr.mean()), "acc_b": float(b_arr.mean()),
                    "acc": float((a_arr.sum() + b_arr.sum()) / (2 * n)),
                    "pair_acc": float((a_arr & b_arr).mean()), "note": note}

        controls[mode] = {
            "lookup": pack(lookup_a, lookup_b, "exact table lookup parsed from the context; generator check, 100%"),
            "last_record": pack(last_a, last_b, "always answer the value of the record nearest the query"),
            "random": pack(rand_a, rand_b, "uniform over the eight candidates"),
        }
        if controls[mode]["lookup"]["pair_acc"] != 1.0:
            raise AssertionError(f"table lookup is not 100% in mode {mode}")

    # ---- models
    results: dict = {}
    model_meta = {}
    for name in model_names:
        ckpt_rel, step, tokens = MODELS[name]
        print(f"loading {name} ({ckpt_rel})", flush=True)
        model = load_checkpoint(ROOT / ckpt_rel, args.device)
        model.eval()
        model_meta[name] = {"checkpoint": ckpt_rel, "step": step, "training_tokens": tokens,
                            "variant": model.cfg.variant}
        results[name] = {}
        for mode in modes:
            exs = examples[mode]
            cand_rows = np.array([ex["cand_ids"] for ex in exs], dtype=np.int64)
            scores_a = candidate_scores(model, [ex["prompt_ids_a"] for ex in exs], cand_rows,
                                        args.device, args.batch)
            scores_b = candidate_scores(model, [ex["prompt_ids_b"] for ex in exs], cand_rows,
                                        args.device, args.batch)
            scores_c = candidate_scores(model, [ex["prompt_ids_control"] for ex in exs], cand_rows,
                                        args.device, args.batch)
            res = pair_metrics(scores_a, scores_b, exs)
            res["by_distance"] = by_distance(res["_pair"], exs)

            # No-record control: only the query and the candidates. The prompt is the same in A and B, so a
            # constant answer cannot be correct in both halves; individual accuracy is the informative number.
            pred_c, tie_c = pick_first(scores_c)
            gold_a = np.array([ex["candidates"].index(ex["gold_a"]) for ex in exs])
            gold_b = np.array([ex["candidates"].index(ex["gold_b"]) for ex in exs])
            corr_ca, corr_cb = pred_c == gold_a, pred_c == gold_b
            res["no_records"] = {
                "acc_a": float(corr_ca.mean()), "acc_b": float(corr_cb.mean()),
                "acc": float((corr_ca.sum() + corr_cb.sum()) / (2 * len(exs))),
                "pair_acc": float((corr_ca & corr_cb).mean()), "ties": int(tie_c.sum()),
                "note": "query without records; identical prompt for A and B",
            }
            res["_scores"] = {"a": scores_a, "b": scores_b, "control": scores_c}
            results[name][mode] = res
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    # ---- summary and JSONL
    summary = {
        "benchmark": "paired binding swap (eight keys, eight values, one target swap)",
        "question": "does the prediction change when exactly the binding that determines the answer changes?",
        "settings": {
            "pairs_per_mode": args.pairs, "pair_seed": args.seed, "modes": modes,
            "n_records": N_RECORDS, "keys": list(KEYS), "values": list(VALUES),
            "candidate_scoring": "direct logits of the eight candidate tokens at the answer position; no sampling",
            "tie_rule": "first candidate in the stored (randomised) order; ties counted separately",
            "gold_position_balance": "each of 0..7 exactly once per block of eight pairs",
            "target_position_balance": "same",
            "distance": "number of records between the target record and the query (0 = target is last)",
            "modes_share_pairs": True,
            "device": args.device, "dtype": "float32",
            "bootstrap": {"reps": args.bootstrap, "unit": "whole pair", "interval": "95% percentile",
                          "metric": "accuracy difference in percentage points"},
            "chance_levels": {"single_example": 0.125, "pair_uniform_random": 1 / 64},
        },
        "models": model_meta,
        "checks": checks,
        "controls": controls,
        "modes": {},
    }
    lines = []
    for mode in modes:
        exs = examples[mode]
        for i, ex in enumerate(exs):
            row = {
                "example_id": f"{mode}-{ex['pair_id']}", "pair_id": ex["pair_id"], "pair_seed": ex["pair_seed"],
                "mode": mode, "target_key": ex["target_key"], "partner_key": ex["partner_key"],
                "target_pos": ex["target_pos"], "partner_pos": ex["partner_pos"], "distance": ex["distance"],
                "context_a": ex["prompt_a"], "context_b": ex["prompt_b"], "query_control": ex["prompt_control"],
                "candidates": ex["candidates"], "gold_a": ex["gold_a"], "gold_b": ex["gold_b"],
                "gold_pos": ex["gold_pos"], "gold_id_a": ex["gold_id_a"], "gold_id_b": ex["gold_id_b"],
                "cand_ids": ex["cand_ids"], "prompt_ids_tail_a": ex["prompt_ids_a"][-8:],
                "models": {},
            }
            for name in model_names:
                sc = results[name][mode]["_scores"]
                p_a, t_a = pick_first(sc["a"][i:i + 1])
                p_b, t_b = pick_first(sc["b"][i:i + 1])
                p_c, t_c = pick_first(sc["control"][i:i + 1])
                row["models"][name] = {
                    "scores_a": [round(float(v), 6) for v in sc["a"][i]],
                    "scores_b": [round(float(v), 6) for v in sc["b"][i]],
                    "scores_control": [round(float(v), 6) for v in sc["control"][i]],
                    "pred_a": ex["candidates"][int(p_a[0])], "pred_b": ex["candidates"][int(p_b[0])],
                    "pred_control": ex["candidates"][int(p_c[0])],
                    "correct_a": bool(int(p_a[0]) == ex["candidates"].index(ex["gold_a"])),
                    "correct_b": bool(int(p_b[0]) == ex["candidates"].index(ex["gold_b"])),
                    "ties_a": bool(t_a[0]), "ties_b": bool(t_b[0]), "ties_control": bool(t_c[0]),
                }
            lines.append(json.dumps(row, ensure_ascii=False))

        mode_summary = {"n_pairs": len(exs), "models": {}, "controls": controls[mode], "bootstrap": {}}
        for name in model_names:
            res = results[name][mode]
            mode_summary["models"][name] = {k: v for k, v in res.items() if not k.startswith("_")}
        for hi, lo in COMPARISONS:
            if hi not in model_names or lo not in model_names:
                continue
            h, l = results[hi][mode], results[lo][mode]
            mode_summary["bootstrap"][f"{hi}_minus_{lo}"] = {
                "pair_acc_pp": (h["pair_acc"] - l["pair_acc"]) * 100,
                "pair_acc_ci95": bootstrap_delta(h["_pair"], l["_pair"], args.bootstrap, args.seed),
                "individual_acc_pp": (h["acc"] - l["acc"]) * 100,
                "individual_acc_ci95": bootstrap_delta(
                    (h["_corr_a"].astype(float) + h["_corr_b"]) / 2,
                    (l["_corr_a"].astype(float) + l["_corr_b"]) / 2, args.bootstrap, args.seed),
            }
        summary["modes"][mode] = mode_summary

    jsonl_path = out.with_suffix(".jsonl")
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    summary["runtime_seconds"] = round(time.time() - t_start, 1)
    summary_path = out.parent / (out.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # ---- tables
    def pct(x: float | None) -> str:
        return "  -  " if x is None else f"{100 * x:5.1f}"

    print("\nmain results (%, pair accuracy = both A and B correct)")
    for mode in modes:
        print(f"\n[{mode}]")
        print(f"{'model':10s} {'pair':>6s} {'A':>6s} {'B':>6s} {'all':>6s} {'swap-dir':>9s} {'ties':>6s}")
        for name in model_names:
            m = summary["modes"][mode]["models"][name]
            print(f"{name:10s} {pct(m['pair_acc'])} {pct(m['acc_a'])} {pct(m['acc_b'])} {pct(m['acc'])} "
                  f"{pct(m['swap_dir']):>9s} {m['ties_a'] + m['ties_b']:>6d}")
        print("controls (model independent):")
        for cname in ("lookup", "last_record", "random"):
            c = summary["modes"][mode]["controls"][cname]
            print(f"  {cname:10s} pair {pct(c['pair_acc'])} A {pct(c['acc_a'])} B {pct(c['acc_b'])}")
        for name in model_names:
            c = summary["modes"][mode]["models"][name]["no_records"]
            print(f"  no-record {name:9s} pair {pct(c['pair_acc'])} A {pct(c['acc_a'])} B {pct(c['acc_b'])}")
        for hi_name, lo_name in COMPARISONS:
            b = summary["modes"][mode]["bootstrap"].get(f"{hi_name}_minus_{lo_name}")
            if b:
                lo, hi = b["pair_acc_ci95"]
                print(f"  {hi_name} - {lo_name} pair accuracy: {b['pair_acc_pp']:+.2f} pp, "
                      f"95% CI [{lo:+.2f}, {hi:+.2f}]")
        print(f"{'distance':>8s} " + " ".join(f"{n:>9s}" for n in model_names))
        dists = summary["modes"][mode]["models"][model_names[0]]["by_distance"]
        for d in sorted(dists, key=int):
            print(f"{d:>8s} " + " ".join(
                f"{pct(summary['modes'][mode]['models'][n]['by_distance'][d]['pair_acc']):>9s}"
                for n in model_names) + f"   n={dists[d]['n']}")
    print(f"\nwrote {jsonl_path}\nwrote {summary_path}\nruntime {summary['runtime_seconds']} s")


if __name__ == "__main__":
    main()
