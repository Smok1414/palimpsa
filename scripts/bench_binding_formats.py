"""Paired delimiter and vocabulary transfer at fixed weights. Run from the project root."""
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

import bench_binding as bench
from palimpsa.eval import load_checkpoint
from palimpsa.symbolic import match_len

ROOT = bench.ROOT
BENCH = ROOT / "runs/local_10m/binding_bench"
SEED = 417539
NEW_KEYS = ("poplar", "acacia", "chestnut", "fir", "cherry", "palm", "cypress", "walnut",
            "teak", "locust", "holly", "redwood", "magnolia", "cottonwood", "dogwood", "peach")
NEW_VALUES = ("orange", "yellow", "purple", "silver", "copper", "navy", "plum", "rose",
              "olive", "cyan", "bronze", "mint", "lemon", "honey", "coal", "clay")
LEXICONS = {"old": (bench.KEYS, bench.VALUES), "new": (NEW_KEYS, NEW_VALUES)}
FORMATS = ("==", "=:", ":=", "::")  # record sign first, query sign second
MODELS = {"Base": "B_d435", "A3": "A3_ell_rope", "A2": "A2_symA_rope",
          "SymA824": "S_long_b", "SymA1300": "S_1300", "SymA25": "S_1300_early_ell_layers_2_5"}
CONTRASTS = (("A3", "Base"), ("A3", "A3_off"), ("A3", "A3_query_off"), ("A3_off", "Base"))


def make_case(pair, vocab, fmt, tok):
    keys, values = LEXICONS[vocab]
    key_map = dict(zip(bench.KEYS, keys, strict=True))
    value_map = dict(zip(bench.VALUES, values, strict=True))
    names = [key_map[k] for k in pair["keys"]]
    target = pair["target_pos"]
    query = f" {names[target]} {fmt[1]}"
    ex = dict(pair_id=pair["pair_id"], prompt_control=query,
              candidates=[value_map[v] for v in pair["candidates"]],
              target_pos=target, partner_pos=pair["partner_pos"])
    for side in ("a", "b"):
        assigned = [value_map[v] for v in pair[f"values_{side}"]]
        records = [f" {k} {fmt[0]} {v};" for k, v in zip(names, assigned)]
        prompt = "".join(records) + query
        ex[f"prompt_{side}"] = prompt
        gold = ex[f"gold_{side}"] = value_map[pair[f"gold_{side}"]]
        parsed = [s.strip().split(f" {fmt[0]} ") for s in prompt.split(";")[:-1]]
        assert dict(parsed)[names[target]] == gold and prompt.split(";")[-1] == query
        ex[f"last_{side}"] = parsed[-1][1] == gold
        enc = tok.encode(prompt)
        char = sum(map(len, records[:target])) + records[target].index(f" {fmt[0]} ") + 3
        value_index = enc.char_to_token(char)
        assert enc.ids[value_index] == tok.encode(" " + gold).ids[0]
        ex[f"value_pos_{side}"] = value_index + 1  # tokenize_example prepends EOS
    ex.update(bench.tokenize_example(tok, ex))
    assert len(ex["prompt_ids_a"]) == len(ex["prompt_ids_b"])
    assert ex["value_pos_a"] == ex["value_pos_b"]
    return ex


def measure_matches(exs):
    # Use exactly the same match function as model.forward; all sequences in a batch are unpadded.
    by_length = defaultdict(list)
    for ex in exs:
        for side in ("a", "b"):
            by_length[len(ex[f"prompt_ids_{side}"])].append((ex, side))
    for group in by_length.values():
        for start in range(0, len(group), 64):
            rows = group[start:start + 64]
            ids = torch.tensor([ex[f"prompt_ids_{s}"] for ex, s in rows])
            last = match_len(ids, None)[:, -1]
            for (ex, s), seq, row in zip(rows, ids.tolist(), last.tolist()):
                pos = ex[f"value_pos_{s}"]
                assert seq[pos] == ex[f"gold_id_{s}"]
                ex[f"ell_gold_{s}"] = row[pos]
                ex[f"ell_row_max_{s}"] = max(row)
    return {field: dict(sorted(Counter(ex[f"{field}_{s}"] for ex in exs for s in ("a", "b")).items()))
            for field in ("ell_gold", "ell_row_max")}


def no_query_ell(model, ids, doc, last_only):
    # All layers share one index; only the last query's matches change. No padding or KV cache.
    ell = match_len(ids, doc, model.cfg.n_match)
    ell[:, -1, :] = 0
    return model(ids, doc, ell=ell, last_only=last_only)


def score(model, exs, device):
    candidates = np.array([ex["cand_ids"] for ex in exs], dtype=np.int64)
    return {side: bench.candidate_scores(model, [ex[f"prompt_ids_{side}"] for ex in exs], candidates, device)
            for side in ("a", "b", "control")}


def contrast(x, y):
    return {"delta_pp": float(100 * (x.mean() - y.mean())),
            "ci95_pp": bench.bootstrap_delta(x, y, 5000, SEED + 1)}


def reference_check(name, model, tok, device):
    exs = [make_case(bench.make_pair(bench.DEFAULT_SEED, i), "old", "==", tok) for i in range(32)]
    actual = score(model, exs, device)
    with (BENCH / "rope_ell.jsonl").open(encoding="utf8") as f:
        rows = [r for line in f if (r := json.loads(line))["mode"] == "exact" and r["pair_id"] < len(exs)]
    rows.sort(key=lambda r: r["pair_id"])
    assert [r["pair_id"] for r in rows] == list(range(len(exs)))
    max_diff = 0.0
    for ex, row in zip(exs, rows):
        assert ex["candidates"] == row["candidates"] and ex["cand_ids"] == row["cand_ids"]
        assert all(ex[f"prompt_{s}"] == row[f"context_{s}"] for s in ("a", "b"))
    for side in ("a", "b"):
        stored = np.array([r["models"][MODELS[name]][f"scores_{side}"] for r in rows])
        np.testing.assert_array_equal(stored.argmax(1), actual[side].argmax(1))
        max_diff = max(max_diff, float(np.abs(stored - actual[side]).max()))
    assert max_diff < 2e-4
    return {"pairs": len(rows), "max_abs_logit_diff": max_diff}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=BENCH / "format_transfer")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.pairs <= 0:
        parser.error("--pairs must be positive")
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = Tokenizer.from_file(str(ROOT / "data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens = True
    assert set(NEW_KEYS + NEW_VALUES).isdisjoint(bench.KEYS + bench.VALUES)
    assert len(set(NEW_KEYS + NEW_VALUES)) == 32
    assert all(len(tok.encode(" " + k).ids) == len(tok.encode(" " + n).ids)
               for k, n in zip(bench.KEYS, NEW_KEYS))
    assert all(len(tok.encode(" " + v).ids) == 1 for v in NEW_VALUES + bench.VALUES)
    pairs = [bench.make_pair(SEED, i) for i in range(args.pairs)]
    for pair in pairs:
        bench.structural_checks(pair)
    device = args.device
    report = dict(seed=SEED, pairs=args.pairs, dtype="float32", device=device,
                  hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                  models=MODELS, lexicons=LEXICONS, formats="record sign followed by query sign",
                  bootstrap="5000 resamples of layout ID, keeping all formats paired",
                  primary="A3 minus Base, both halves correct, mean of =: and := on new vocabulary",
                  gate="delta >= 5 pp, CI lower > 0 and A3 above simple non-oracle controls",
                  separators={c: tok.encode(" " + c).ids for c in "=:"}, cells={}, reference={})
    cases = {}
    raw_scores = {}
    correct = {}
    for vocab in LEXICONS:
        for fmt in FORMATS:
            cell = f"{vocab}_{fmt}"
            exs = cases[cell] = [make_case(p, vocab, fmt, tok) for p in pairs]
            matches = measure_matches(exs)
            last = np.array([[e["last_a"], e["last_b"]] for e in exs])
            report["cells"][cell] = dict(**matches, controls={"lookup_pair": 1.0,
                                          "last_record_pair": float(last.all(1).mean())}, models={}, contrasts={})
    original = cases["old_=="]
    for exs in cases.values():
        for ref, ex in zip(original, exs):
            assert ex["value_pos_a"] == ref["value_pos_a"] and len(ex["prompt_ids_a"]) == len(ref["prompt_ids_a"])
            for side in ("a", "b"):
                assert ex["candidates"].index(ex[f"gold_{side}"]) == ref["candidates"].index(ref[f"gold_{side}"])
    print(f"Verified tokenization, layouts, lookup and actual match lengths for {len(cases)} cells.", flush=True)
    for name, path in MODELS.items():
        model = load_checkpoint(ROOT / "runs/local_10m" / path / "ckpt.pt", device).eval()
        if name in ("Base", "A3"):
            report["reference"][name] = reference_check(name, model, tok, device)
        conditions = ("A3", "A3_off", "A3_query_off") if name == "A3" else (name,)
        for cond in conditions:
            model.cfg.ell_scale = 0.0 if cond == "A3_off" else 1.0
            predictor = (lambda ids, doc, last_only: no_query_ell(model, ids, doc, last_only)) if cond == "A3_query_off" else model
            for cell, exs in cases.items():
                sc = score(predictor, exs, device)
                raw_scores[f"{cell}_{cond}"] = np.stack([sc[s] for s in ("a", "b", "control")], axis=1)
                m = bench.pair_metrics(sc["a"], sc["b"], exs)
                correct[cell, cond] = m["_pair"]
                metrics = {k: v for k, v in m.items() if not k.startswith("_")}
                pred = sc["control"].argmax(axis=1)
                ga, gb = (np.array([e["candidates"].index(e[f"gold_{s}"]) for e in exs]) for s in ("a", "b"))
                metrics["no_record_acc"] = float(((pred == ga).mean() + (pred == gb).mean()) / 2)
                metrics["no_record_pair"] = float(((pred == ga) & (pred == gb)).mean())
                report["cells"][cell]["models"][cond] = metrics
            print(f"Scored {cond} ({time.monotonic()-start:.1f} s).", flush=True)
        if name == "A3":
            for cell, data in report["cells"].items():
                if set(data["ell_row_max"]) == {0}:
                    # Sides A/B share the all-zero final query row. The no-record control has its own row.
                    np.testing.assert_array_equal(raw_scores[f"{cell}_A3"][:, :2], raw_scores[f"{cell}_A3_query_off"][:, :2])
        del model, predictor
    for cell, data in report["cells"].items():
        for a, b in CONTRASTS:
            data["contrasts"][f"{a}-{b}"] = contrast(correct[cell, a], correct[cell, b])
    report["mismatched"] = {}
    for vocab in LEXICONS:
        avg = {m: (correct[f"{vocab}_=:", m].astype(float) + correct[f"{vocab}_:=", m]) / 2
               for m in report["cells"]["old_=="]["models"]}
        report["mismatched"][vocab] = {"pair_acc": {m: float(v.mean()) for m, v in avg.items()},
                                       "contrasts": {f"{a}-{b}": contrast(avg[a], avg[b]) for a, b in CONTRASTS}}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "layouts.jsonl").open("w", encoding="utf8") as f:
        for cell, exs in cases.items():
            for ex in exs:
                row = {k: v for k, v in ex.items() if not k.startswith("prompt_ids_")}
                f.write(json.dumps({"cell": cell, **row}) + "\n")
    archive = {k.replace("=", "E").replace(":", "C"): v for k, v in raw_scores.items()}
    np.savez_compressed(args.out / "scores.npz", **archive)
    report["score_keys"] = "vocabulary_format_condition (E = equals, C = colon)"
    report["A3_interventions"] = {"A3_off": "ell_scale=0 on all rows and layers",
                                  "A3_query_off": "zero final query row in match_len at all layers"}
    report["score_axes"] = ["layout_id", "side (a, b, no records)", "candidate index in layouts.jsonl"]
    report["runtime_seconds"] = time.monotonic() - start
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["mismatched"], flush=True)


if __name__ == "__main__":
    main()
