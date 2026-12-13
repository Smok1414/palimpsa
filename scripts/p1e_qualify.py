"""P1-E Stage 0 data qualification (CPU, pure stdlib).

Checks over the frozen eval sets and large train-stream samples:
oracle==100%, train/eval contamination==0 (hash intersection), balanced
query-position and answer distributions, trivial frequency/position
baselines at chance, causal-shift/padding alignment. Writes
runs/p1e/data_qualification.json. No training, no GPU.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.p1e_data import (
    binding_baseline_predictions, binding_baselines, build_eval_sets,
    chance_summary, copy_baselines, eval_set_hash, example_hash, gen_copy,
    oracle_binding, oracle_copy_continuation, pack_batch, stream_rng,
    supervised_positions, train_example,
)

OUT = Path(__file__).resolve().parent.parent / "runs" / "p1e"
TRAIN_SAMPLE_PER_SEED = 20000
TRAIN_SEEDS = [1, 2, 3]


def flatten(cell):
    return [w for it in cell["items"] for w in (it if cell["kind"] == "pair" else [it])]


def oracle_ok(ex):
    if ex["task"] == "copy":
        return oracle_copy_continuation(ex["x"][:ex["prefix_len"]]) == ex["gold_continuation"]
    return oracle_binding(ex["x"][:-1]) == ex["gold"]


def main():
    t0 = time.time()
    sets = build_eval_sets()
    report = {"eval_set_sha256": eval_set_hash(sets), "cells": {}}
    eval_hashes = set()
    all_ok = True
    for name, cell in sorted(sets.items()):
        flat = flatten(cell)
        eval_hashes.update(example_hash(e) for e in flat)
        nok = sum(oracle_ok(e) for e in flat)
        task = flat[0]["task"]
        entry = {"kind": cell["kind"], "n_worlds": len(flat),
                 "n_items": len(cell["items"]), "oracle_acc": nok / len(flat)}
        if nok != len(flat):
            all_ok = False
        if task == "copy":
            entry["baselines"] = copy_baselines(flat)
        else:
            entry["baselines"] = binding_baselines(flat, task)
            qp = Counter(e["qpos"] for e in flat)
            entry["qpos_counts"] = {str(k): v for k, v in sorted(qp.items())}
            goldc = Counter(e["gold"] for e in flat)
            entry["gold_distinct"] = len(goldc)
            entry["gold_max_freq_frac"] = max(goldc.values()) / len(flat)
            if cell["kind"] == "pair":
                pair_base = {}
                names = list(binding_baseline_predictions(flat[0]).keys())
                for nm in names:
                    ok = []
                    for pair in cell["items"]:
                        ok.append(all(binding_baseline_predictions(w)[nm] == w["gold"] for w in pair))
                    pair_base[nm] = sum(ok) / len(ok)
                entry["baselines_pair"] = pair_base
            # shortcut flag: any baseline reaching the 0.80 gate level (partial
            # heuristics below gate, e.g. first_occurrence on state, are reported
            # transparently and handled by updated/not stratification at eval)
            bc = entry["baselines"]
            # first_occurrence_qkey is the VB task rule itself under unique keys
            # (score 1.0 by construction) — a flagged shortcut only for state,
            # where ignoring overwrites is a partial heuristic.
            excl = {"chance_choice", "chance_free_range", "chance_free_vocab", "chance_pair"}
            if task == "vb":
                excl.add("first_occurrence_qkey")
            entry["shortcut_flag"] = any(bc[k] >= 0.80 for k in bc if k not in excl)
            if entry["shortcut_flag"]:
                all_ok = False
        report["cells"][name] = entry
    report["chance"] = chance_summary(sets)

    # contamination: eval hashes vs the EXACT planned train-stream draws
    # (steps*batch per seed from probe sizing, seeds 1..3 incl. confirmatory)
    draws = {t: TRAIN_SAMPLE_PER_SEED for t in ("copy", "vb", "state")}
    probe_path = OUT / "probe.json"
    if probe_path.exists():
        from scripts.p1e_run import BATCH, choose_steps
        st = choose_steps(json.loads(probe_path.read_text()))
        draws = {t: st[t] * BATCH for t in draws}
        report["planned_steps"] = st
        report["planned_draws_per_seed"] = draws
    contam = {}
    sup_stats = {}
    for task in ("copy", "vb", "state"):
        th = set()
        n_sup = 0
        n_ex = 0
        for seed in TRAIN_SEEDS:
            rng = stream_rng(task, seed)
            for _ in range(draws[task]):
                ex = train_example(rng, task)
                th.add(example_hash(ex))
                n_sup += len(supervised_positions(ex))
                n_ex += 1
        inter = len(th & eval_hashes)
        contam[task] = {"train_hashes": len(th), "overlap_with_eval": inter}
        sup_stats[task] = {"examples_sampled": n_ex, "mean_supervised_tokens": n_sup / n_ex}
        if inter:
            all_ok = False
    report["contamination"] = contam
    report["train_supervised_stats"] = sup_stats

    # padding / causal alignment on random mixed batches per task
    rng = random.Random(42)
    align_ok = True
    for task in ("copy", "vb", "state"):
        exs = [train_example(rng, task) for _ in range(64)]
        rows, targets, lengths = pack_batch(exs)
        for row, tgt, ex in zip(rows, targets, exs):
            if row[:len(ex["x"])] != ex["x"]:
                align_ok = False
            for pos, gold in tgt:
                if row[pos + 1] != gold:
                    align_ok = False
    report["padding_causal_alignment_ok"] = align_ok
    if not align_ok:
        all_ok = False

    report["all_checks_pass"] = bool(all_ok)
    report["elapsed_s"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_qualification.json").write_text(json.dumps(report, indent=1))
    print(f"oracle/contamination/baselines pass={all_ok} sha={report['eval_set_sha256'][:12]} "
          f"elapsed={report['elapsed_s']:.1f}s")
    for name in sorted(report["cells"]):
        c = report["cells"][name]
        print(f"  {name}: oracle={c['oracle_acc']:.3f} n={c['n_worlds']}"
              + (f" shortcut={c.get('shortcut_flag')}" if "shortcut_flag" in c else ""))


if __name__ == "__main__":
    main()
