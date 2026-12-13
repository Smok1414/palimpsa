"""RoPE and ℓ ablation on the paired binding-swap benchmark (diagnostic, no retraining).

Reuses the pairs, candidate order and tokenization of runs/local_10m/binding_bench/main.jsonl and scores the same
1000 pairs in both modes for five trained checkpoints (all step 6638, seed 1, 435M tokens) plus a weight-level
intervention on SymA:

    B_d435          base       RoPE, no forget gates, no match table
    A1_fox          fox        no RoPE, forget gates, no match table
    A3_ell_rope     ell_rope   RoPE, no forget gates, match table      -> isolates ℓ under RoPE vs B_d435
    S_d435          symA       no RoPE, forget gates, match table      -> isolates ℓ without RoPE vs A1_fox
    S_d435 α=1/α=0  symA with the ℓ table scaled by cfg.ell_scale (1 = trained weights, 0 = ℓ channel off)


Usage:
    python scripts/bench_binding_rope_ell.py --pairs 1000 --out runs/local_10m/binding_bench/rope_ell
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from palimpsa.eval import load_checkpoint  # noqa: E402
from scripts.bench_binding import (  # noqa: E402
    DEFAULT_SEED, MODES, bootstrap_delta, by_distance, candidate_scores, make_example, make_pair, pair_metrics,
    pick_first, tokenize_example,
)

REFERENCE = ROOT / "runs/local_10m/binding_bench/main.jsonl"

# condition: (checkpoint, ell_scale); ell_scale None = trained configuration (1.0)
CONDITIONS = {
    "A2_symA_rope": ("runs/local_10m/A2_symA_rope/ckpt.pt", None),
    "B_d435": ("runs/local_10m/B_d435/ckpt.pt", None),
    "A1_fox": ("runs/local_10m/A1_fox/ckpt.pt", None),
    "A3_ell_rope": ("runs/local_10m/A3_ell_rope/ckpt.pt", None),
    "S_d435_alpha1": ("runs/local_10m/S_d435/ckpt.pt", 1.0),
    "S_d435_alpha0": ("runs/local_10m/S_d435/ckpt.pt", 0.0),
}
COMPARISONS = (  # (high, low, what it isolates)
    ("A2_symA_rope", "S_d435_alpha1", "RoPE with forget and ell"),
    ("A2_symA_rope", "A3_ell_rope", "forget gates with RoPE and ell"),
    ("A3_ell_rope", "B_d435", "ell table under RoPE (same RoPE, same absence of forget gates)"),
    ("S_d435_alpha1", "A1_fox", "ell table without RoPE (same absence of RoPE, same forget gates)"),
    ("S_d435_alpha0", "S_d435_alpha1", "ell channel switched off on the trained SymA weights"),
)
SCORE_TOL = 1e-4  # logits at the answer position, float32, no padding


def load_reference(path: Path) -> tuple[dict[tuple[str, int], dict], int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {(r["mode"], int(r["pair_id"])): r for r in rows}, len(rows)


def rebuild_examples(tok: Tokenizer, pairs: int, seed: int,
                     ref: dict[tuple[str, int], dict]) -> dict[str, list[dict]]:
    """Regenerate every pair and assert it matches the stored main.jsonl row (pairs, candidates, tokenization)."""
    examples: dict[str, list[dict]] = {m: [] for m in MODES}
    for pair_id in range(pairs):
        pair = make_pair(seed, pair_id)
        for mode in MODES:
            ex = make_example(pair, mode)
            ex.update(tokenize_example(tok, ex))
            row = ref[(mode, pair_id)]
            if row["context_a"] != ex["prompt_a"] or row["context_b"] != ex["prompt_b"]:
                raise AssertionError(f"{mode} pair {pair_id}: context differs from main.jsonl")
            if row["candidates"] != ex["candidates"] or row["gold_a"] != ex["gold_a"] \
                    or row["gold_b"] != ex["gold_b"] or row["target_pos"] != ex["target_pos"] \
                    or row["partner_pos"] != ex["partner_pos"] or row["gold_pos"] != ex["gold_pos"] \
                    or row["cand_ids"] != ex["cand_ids"] or row["gold_id_a"] != ex["gold_id_a"] \
                    or row["gold_id_b"] != ex["gold_id_b"]:
                raise AssertionError(f"{mode} pair {pair_id}: candidates or labels differ from main.jsonl")
            if row["prompt_ids_tail_a"] != ex["prompt_ids_a"][-8:]:
                raise AssertionError(f"{mode} pair {pair_id}: prompt token ids differ from main.jsonl")
            examples[mode].append(ex)
    return examples


def check_against_reference(examples: dict[str, list[dict]], scores: dict,
                            ref_by_id: dict[tuple[str, int], dict], n: int, model: str,
                            tol: float) -> dict:
    """Compare recomputed α=1 scores with the stored main.jsonl scores for the first n pairs of each mode."""
    stats = {}
    for mode in MODES:
        diffs, agree, total = [], 0, 0
        for i in range(n):
            ex = examples[mode][i]
            row = ref_by_id[(mode, ex["pair_id"])]
            for side in ("a", "b"):
                s = scores[mode][side][i]
                r = np.array(row["models"][model][f"scores_{side}"], dtype=np.float32)
                diffs.append(float(np.abs(s - r).max()))
                agree += int(int(s.argmax()) == int(r.argmax()))
                total += 1
        stats[mode] = {"pairs": n, "vectors": total, "max_abs_logit_diff": max(diffs),
                       "prediction_agreement": agree / total}
        if max(diffs) > tol or agree != total:
            raise AssertionError(f"alpha=1 does not reproduce main.jsonl in mode {mode}: {stats[mode]}")
    return stats


def score_condition(model, examples: dict[str, list[dict]], device: str, batch: int, pairs: int) -> dict:
    out = {}
    for mode in MODES:
        exs = examples[mode][:pairs]
        cand_rows = np.array([ex["cand_ids"] for ex in exs], dtype=np.int64)
        out[mode] = {
            "a": candidate_scores(model, [ex["prompt_ids_a"] for ex in exs], cand_rows, device, batch),
            "b": candidate_scores(model, [ex["prompt_ids_b"] for ex in exs], cand_rows, device, batch),
            "examples": exs,
        }
    return out


def param_checksum(model) -> float:
    return float(sum(float(p.detach().double().sum()) for p in model.parameters()))


def transition_counts(pair_a: np.ndarray, pair_b: np.ndarray) -> dict:
    """Pair-level movement between two conditions: a = before, b = after."""
    return {
        "pairs": int(len(pair_a)),
        "error_to_success": int((~pair_a & pair_b).sum()),
        "success_to_error": int((pair_a & ~pair_b).sum()),
        "both_wrong": int((~pair_a & ~pair_b).sum()),
        "both_right": int((pair_a & pair_b).sum()),
    }


def half_transitions(corr_a: np.ndarray, corr_b: np.ndarray) -> dict:
    return {"halves": int(len(corr_a) * 2), "error_to_success": int((~corr_a & corr_b).sum()),
            "success_to_error": int((corr_a & ~corr_b).sum())}


def single_half_analysis(scores_a: np.ndarray, scores_b: np.ndarray, exs: list[dict], mode: str,
                         examples_out: list[dict]) -> dict:
    """Pairs where exactly one half is correct: what the wrong half answered."""
    pred_a, _ = pick_first(scores_a)
    pred_b, _ = pick_first(scores_b)
    same_answer = third_value = n = 0
    for i, ex in enumerate(exs):
        gold_a = ex["candidates"].index(ex["gold_a"])
        gold_b = ex["candidates"].index(ex["gold_b"])
        corr_a, corr_b = pred_a[i] == gold_a, pred_b[i] == gold_b
        if corr_a == corr_b:
            continue
        n += 1
        correct_pred = pred_a[i] if corr_a else pred_b[i]
        wrong_pred = pred_b[i] if corr_a else pred_a[i]
        if wrong_pred == correct_pred:
            same_answer += 1
            category = "same_answer"
        else:
            assert wrong_pred not in (gold_a, gold_b), (mode, ex["pair_id"], wrong_pred)
            third_value += 1
            category = "third_value"
        if category not in {e["category"] for e in examples_out}:
            examples_out.append({
                "category": category, "mode": mode, "pair_id": ex["pair_id"],
                "correct_half": "A" if corr_a else "B",
                "target_key": ex["target_key"], "target_pos": ex["target_pos"], "distance": ex["distance"],
                "gold_a": ex["gold_a"], "gold_b": ex["gold_b"],
                "context_a": ex["prompt_a"], "context_b": ex["prompt_b"],
                "candidates": ex["candidates"],
                "scores_a": [round(float(v), 4) for v in scores_a[i]],
                "scores_b": [round(float(v), 4) for v in scores_b[i]],
                "pred_a": ex["candidates"][int(pred_a[i])], "pred_b": ex["candidates"][int(pred_b[i])],
            })
    return {"pairs_one_half_correct": n,
            "wrong_half_same_answer_as_correct_half": same_answer,
            "share_same_answer": same_answer / n if n else None,
            "wrong_half_third_value": third_value,
            "share_third_value": third_value / n if n else None,
            "note": "same_answer = the wrong half returned the value the model gave in the correct half (it did "
                    "not update); third_value = a candidate that is neither A's nor B's gold"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--reference", default=str(REFERENCE))
    ap.add_argument("--out", default="runs/local_10m/binding_bench/rope_ell")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--repro-pairs", type=int, default=32)
    args = ap.parse_args()
    if not 0 < args.pairs <= 10_000:
        raise SystemExit("--pairs must be in 1..10000")
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = Tokenizer.from_file(str(ROOT / "data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens = True
    ref_by_id, n_ref_rows = load_reference(Path(args.reference))
    examples = rebuild_examples(tok, args.pairs, args.seed, ref_by_id)
    print(f"rebuilt {args.pairs} pairs from {Path(args.reference).name} "
          f"({n_ref_rows} rows); all contexts, candidates, labels and token ids match", flush=True)

    # ---- scoring
    results: dict[str, dict] = {}
    meta: dict[str, dict] = {}
    reproduction: dict = {}
    state = {}
    scores_all: dict[str, dict] = {}
    loaded: dict[str, object] = {}
    ckpt_meta: dict[str, dict] = {}
    for name, (ckpt_rel, ell_scale) in CONDITIONS.items():
        if ckpt_rel not in loaded:
            ck = torch.load(ROOT / ckpt_rel, map_location="cpu", weights_only=True)
            if int(ck["step"]) != 6638:
                raise AssertionError(f"{ckpt_rel}: step {ck['step']}, expected 6638")
            ckpt_meta[ckpt_rel] = {"step": int(ck["step"]), "variant": ck["config"]["variant"],
                                   "tokens": int(ck["args"]["steps"]) * int(ck["args"]["global_batch_tokens"])}
            print(f"loading {ckpt_rel} (variant {ck['config']['variant']}, step {ck['step']})", flush=True)
            loaded[ckpt_rel] = load_checkpoint(ROOT / ckpt_rel, args.device)
            loaded[ckpt_rel].eval()
        model = loaded[ckpt_rel]
        if ell_scale is not None:
            model.cfg.ell_scale = float(ell_scale)
        checksum_before = param_checksum(model)
        scores_all[name] = score_condition(model, examples, args.device, args.batch, args.pairs)
        checksum_after = param_checksum(model)
        if checksum_after != checksum_before:
            raise AssertionError(f"{name}: parameters changed during scoring")
        state[name] = {"ell_scale": float(model.cfg.ell_scale), "param_checksum": checksum_before}
        meta[name] = {"checkpoint": ckpt_rel, "variant": model.cfg.variant,
                      "ell_scale": float(model.cfg.ell_scale), **ckpt_meta[ckpt_rel]}
        results[name] = {}
        for mode in MODES:
            sc = scores_all[name][mode]
            res = pair_metrics(sc["a"], sc["b"], sc["examples"])
            res["by_distance"] = by_distance(res["_pair"], sc["examples"])
            res["_scores"] = sc
            results[name][mode] = res
        print(f"scored {name} (ell_scale={model.cfg.ell_scale})", flush=True)

    # α=1 reproduces the stored SymA scores and predictions (smoke gate, then all pairs)
    sig = scores_all["S_d435_alpha1"]
    reproduction["smoke"] = check_against_reference(examples, sig, ref_by_id, args.repro_pairs,
                                                    "S_d435", SCORE_TOL)
    reproduction["all_pairs"] = check_against_reference(examples, sig, ref_by_id, args.pairs,
                                                        "S_d435", SCORE_TOL)
    # restoring α=1 after α=0 must give the same logits and predictions (no parameter drift)
    sym_model = loaded[CONDITIONS["S_d435_alpha1"][0]]
    sym_model.cfg.ell_scale = 1.0
    if param_checksum(sym_model) != state["S_d435_alpha1"]["param_checksum"]:
        raise AssertionError("SymA parameters changed between the α=1 and α=0 passes")
    restored = score_condition(sym_model, examples, args.device, args.batch, args.repro_pairs)
    restore_diff = max(float(np.abs(scores_all["S_d435_alpha1"][m]["a"][:args.repro_pairs]
                                    - restored[m]["a"]).max()) for m in MODES)
    restore_diff = max(restore_diff, max(float(np.abs(scores_all["S_d435_alpha1"][m]["b"][:args.repro_pairs]
                                                - restored[m]["b"]).max()) for m in MODES))
    if restore_diff > SCORE_TOL:
        raise AssertionError(f"alpha=1 after alpha=0 differs from alpha=1 before: {restore_diff}")
    reproduction["restored_alpha1_max_abs_diff"] = restore_diff
    print(f"alpha=1 reproduction: smoke max |Δlogit| = {reproduction['smoke']['exact']['max_abs_logit_diff']:.2e}"
          f", predictions identical; α=1 after α=0 max |Δlogit| = {restore_diff:.2e}", flush=True)

    # ---- summary
    summary = {
        "benchmark": "RoPE / ell ablation on the paired binding-swap benchmark (diagnostic, no retraining)",
        "reference_rows": str(Path(args.reference).relative_to(ROOT)),
        "settings": {
            "pairs_per_mode": args.pairs, "pair_seed": args.seed, "modes": list(MODES),
            "same_pairs_as_reference": True, "candidate_scoring": "direct logits of the eight candidates",
            "device": args.device, "dtype": "float32", "step": 6638, "training_tokens": 0.435e9,
            "bootstrap": {"reps": args.bootstrap, "unit": "whole pair", "interval": "95% percentile"},
            "intervention": "cfg.ell_scale multiplies only the ℓ table before it is added to the attention "
                            "logits; forget gates, masks, RoPE and all weights are untouched",
        },
        "models": meta,
        "intervention_state": state,
        "reproduction": reproduction,
        "modes": {},
    }
    lines = []
    for mode in MODES:
        exs = examples[mode]
        mode_summary = {"n_pairs": len(exs), "models": {}, "bootstrap": {}, "alpha_transitions": {},
                        "single_half": {}}
        for name in CONDITIONS:
            res = results[name][mode]
            mode_summary["models"][name] = {k: v for k, v in res.items() if not k.startswith("_")}
        for hi, lo, what in COMPARISONS:
            h, l = results[hi][mode], results[lo][mode]
            mode_summary["bootstrap"][f"{hi}_minus_{lo}"] = {
                "isolates": what,
                "pair_acc_pp": (h["pair_acc"] - l["pair_acc"]) * 100,
                "pair_acc_ci95": bootstrap_delta(h["_pair"], l["_pair"], args.bootstrap, args.seed),
                "individual_acc_pp": (h["acc"] - l["acc"]) * 100,
                "individual_acc_ci95": bootstrap_delta(
                    (h["_corr_a"].astype(float) + h["_corr_b"]) / 2,
                    (l["_corr_a"].astype(float) + l["_corr_b"]) / 2, args.bootstrap, args.seed),
            }
        a1, a0 = results["S_d435_alpha1"][mode], results["S_d435_alpha0"][mode]
        mode_summary["alpha_transitions"]["pairs"] = transition_counts(a1["_pair"], a0["_pair"])
        mode_summary["alpha_transitions"]["halves"] = half_transitions(
            np.concatenate([a1["_corr_a"], a1["_corr_b"]]), np.concatenate([a0["_corr_a"], a0["_corr_b"]]))
        mode_summary["alpha_transitions"]["note"] = "α=1 -> α=0: a pair counts as correct when both halves are"
        single_examples: list[dict] = []
        mode_summary["single_half"]["S_d435_alpha1"] = single_half_analysis(
            a1["_scores"]["a"], a1["_scores"]["b"], exs, mode, single_examples)
        mode_summary["single_half"]["examples"] = single_examples
        summary["modes"][mode] = mode_summary

        for i, ex in enumerate(exs):
            row = {
                "example_id": f"{mode}-{ex['pair_id']}", "pair_id": ex["pair_id"], "pair_seed": ex["pair_seed"],
                "mode": mode, "target_key": ex["target_key"], "target_pos": ex["target_pos"],
                "partner_pos": ex["partner_pos"], "distance": ex["distance"],
                "context_a": ex["prompt_a"], "context_b": ex["prompt_b"],
                "candidates": ex["candidates"], "gold_a": ex["gold_a"], "gold_b": ex["gold_b"],
                "cand_ids": ex["cand_ids"], "models": {},
            }
            for name in CONDITIONS:
                sc = scores_all[name][mode]
                p_a, t_a = pick_first(sc["a"][i:i + 1])
                p_b, t_b = pick_first(sc["b"][i:i + 1])
                row["models"][name] = {
                    "scores_a": [round(float(v), 6) for v in sc["a"][i]],
                    "scores_b": [round(float(v), 6) for v in sc["b"][i]],
                    "pred_a": ex["candidates"][int(p_a[0])], "pred_b": ex["candidates"][int(p_b[0])],
                    "correct_a": bool(int(p_a[0]) == ex["candidates"].index(ex["gold_a"])),
                    "correct_b": bool(int(p_b[0]) == ex["candidates"].index(ex["gold_b"])),
                    "ell_scale": meta[name]["ell_scale"],
                }
            lines.append(json.dumps(row, ensure_ascii=False))

    jsonl_path = out.with_suffix(".jsonl")
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    summary["runtime_seconds"] = round(time.time() - t0, 1)
    summary_path = out.parent / (out.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # ---- console tables
    def pct(x):
        return "  -  " if x is None else f"{100 * x:5.1f}"

    print("\nresults (%, pair = both A and B correct; chance 12.5 / 1.56)")
    for mode in MODES:
        print(f"\n[{mode}]")
        print(f"{'condition':16s} {'pair':>6s} {'A':>6s} {'B':>6s} {'all':>6s} {'swap-dir':>9s}")
        for name in CONDITIONS:
            m = summary["modes"][mode]["models"][name]
            print(f"{name:16s} {pct(m['pair_acc'])} {pct(m['acc_a'])} {pct(m['acc_b'])} {pct(m['acc'])} "
                  f"{pct(m['swap_dir']):>9s}")
        print("paired bootstrap (whole pairs, 95% CI):")
        for hi, lo, _ in COMPARISONS:
            b = summary["modes"][mode]["bootstrap"][f"{hi}_minus_{lo}"]
            plo, phi = b["pair_acc_ci95"]
            ilo, ihi = b["individual_acc_ci95"]
            print(f"  {hi} - {lo}: pair {b['pair_acc_pp']:+.2f} pp [{plo:+.2f}, {phi:+.2f}], "
                  f"individual {b['individual_acc_pp']:+.2f} pp [{ilo:+.2f}, {ihi:+.2f}]")
        tr = summary["modes"][mode]["alpha_transitions"]["pairs"]
        print(f"  α=1 -> α=0 pairs: error->success {tr['error_to_success']}, success->error "
              f"{tr['success_to_error']}, both right {tr['both_right']}, both wrong {tr['both_wrong']}")
        sh = summary["modes"][mode]["single_half"]["S_d435_alpha1"]
        if sh["pairs_one_half_correct"]:
            print(f"  SymA pairs with one half correct: n={sh['pairs_one_half_correct']}, wrong half repeated the "
                  f"correct answer {sh['share_same_answer']:.1%}, third value {sh['share_third_value']:.1%}")
        print(f"{'distance':>8s} " + " ".join(f"{n:>16s}" for n in CONDITIONS))
        dists = summary["modes"][mode]["models"]["S_d435_alpha1"]["by_distance"]
        for d in sorted(dists, key=int):
            print(f"{d:>8s} " + " ".join(
                f"{pct(summary['modes'][mode]['models'][n]['by_distance'][d]['pair_acc']):>16s}"
                for n in CONDITIONS) + f"   n={dists[d]['n']}")
    print(f"\nwrote {jsonl_path}\nwrote {summary_path}\nruntime {summary['runtime_seconds']} s")


if __name__ == "__main__":
    main()
