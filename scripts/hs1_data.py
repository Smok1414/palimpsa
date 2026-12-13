"""HS-1 generators: fresh master seeds disjoint from P1-E, stale distractors
in State candidates. Wraps scripts/p1e_data.py primitives unchanged.

P1-E bases (do not reuse): STREAM_BASE 2026121200/1300/1400, EVAL_BASE 2026122000.
HS-1 bases chosen in disjoint ranges and frozen by the HS-1 protocol.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter

from scripts import p1e_data as p1e

VOCAB = p1e.VOCAB
STREAM_BASE_HS1 = {"copy": 2026125100, "vb": 2026125200, "state": 2026125300}
EVAL_BASE_HS1 = 2026126000
# Pilot (Q4/Q5) and dev (checkpoint-eval) worlds: disjoint seed ranges (B3 fix).
PILOT_STREAM_BASE_HS1 = {"copy": 2026127100, "vb": 2026127200, "state": 2026127300}
PILOT_EVAL_BASE_HS1 = 2026128000
DEV_EVAL_BASE_HS1 = 2026129000
PILOT_TRAIN_SEEDS = [901, 902, 903]


def _with_stale_candidates(ex: dict) -> dict:
    """Candidates = latest values UNION superseded (stale) assignment values."""
    latest = {}
    stale = set()
    seen = {}
    for kk, vv in ex["assignments"]:
        if kk in seen and seen[kk] != vv:
            stale.add(seen[kk])
        seen[kk] = vv
        latest[kk] = vv
    ex = dict(ex)
    ex["candidates"] = sorted(set(latest.values()) | stale)
    ex["latest_values"] = sorted(set(latest.values()))
    ex["stale_values"] = sorted(stale)
    # exact updated flag: last assignment index of qkey differs from first
    idxs = [i for i, (kk, _vv) in enumerate(ex["assignments"]) if kk == ex["qkey"]]
    ex["qkey_updated"] = len(idxs) > 1 and idxs[-1] != idxs[0]
    return ex


def oracle_binding_hs1(prefix_tokens):
    return p1e.oracle_binding(prefix_tokens)


def binding_baseline_predictions(ex):
    return p1e.binding_baseline_predictions(ex)


def gen_state_hs1(rng: random.Random, k: int = 4, n_updates: int = 2, filler: int = 8) -> dict:
    return _with_stale_candidates(p1e.gen_state(rng, k=k, n_updates=n_updates, filler=filler))


def gen_state_pair_hs1(rng: random.Random, k: int = 4, n_updates: int = 2, filler: int = 8):
    w0, w1 = p1e.gen_state_pair(rng, k=k, n_updates=n_updates, filler=filler)
    return _with_stale_candidates(w0), _with_stale_candidates(w1)


def stream_rng_hs1(task: str, train_seed: int) -> random.Random:
    return random.Random(STREAM_BASE_HS1[task] + 100003 * train_seed)


def train_example_hs1(rng: random.Random, task: str) -> dict:
    if task == "state":
        return gen_state_hs1(rng, k=rng.choice(p1e.STATE_TRAIN_K),
                             n_updates=rng.choice(p1e.STATE_TRAIN_UPDATES),
                             filler=rng.choice(p1e.STATE_TRAIN_FILLER))
    return p1e.train_example(rng, task)


def _ev_rng(cell_idx: int, i: int) -> random.Random:
    assert i < 1000
    return random.Random(EVAL_BASE_HS1 + 1000 * cell_idx + i)


def build_eval_sets_hs1() -> dict:
    """HS-1 eval cells. Gated State: 500 pairs. Copy L8: 500. OOD cells labelled."""
    sets = {}
    ci = 0

    def add(name, kind, items, ood=False):
        nonlocal ci
        sets[name] = {"kind": kind, "items": items, "cell_idx": ci, "ood": ood}
        ci += 1

    for L in (4, 8, 16, 32):
        n = 500 if L == 8 else 250
        add(f"copy_L{L}", "single", [p1e.gen_copy(_ev_rng(ci, i), length=L) for i in range(n)])
    add("copy_L48", "single", [p1e.gen_copy(_ev_rng(ci, i), length=48) for i in range(250)], ood=True)
    add("vb_gated", "pair", [list(p1e.gen_vb_pair(_ev_rng(ci, i), k=4, filler=8)) for i in range(250)])
    add("vb_k8", "single", [p1e.gen_vb(_ev_rng(ci, i), k=8, filler=8) for i in range(250)])
    add("vb_k16", "single", [p1e.gen_vb(_ev_rng(ci, i), k=16, filler=8) for i in range(250)], ood=True)
    add("vb_filler64", "single", [p1e.gen_vb(_ev_rng(ci, i), k=4, filler=64) for i in range(250)])
    add("state_gated", "pair",
        [list(gen_state_pair_hs1(_ev_rng(ci, i), k=4, n_updates=2, filler=8)) for i in range(500)])
    add("state_k8", "single", [gen_state_hs1(_ev_rng(ci, i), k=8, n_updates=2, filler=8) for i in range(250)])
    add("state_filler64", "single", [gen_state_hs1(_ev_rng(ci, i), k=4, n_updates=2, filler=64) for i in range(250)])
    add("state_upd4", "single", [gen_state_hs1(_ev_rng(ci, i), k=4, n_updates=4, filler=8) for i in range(250)])
    add("state_upd6", "single", [gen_state_hs1(_ev_rng(ci, i), k=4, n_updates=6, filler=8) for i in range(250)], ood=True)
    return sets


def parse_candidates_hs1(prefix_tokens):
    """Derive (candidates, gold, qkey_updated) from tokens alone (no internals):
    latest values UNION superseded values over key=eq=value triples before SEP."""
    sep = prefix_tokens.index(p1e.SEP)
    seen = {}
    latest = {}
    stale = set()
    i = 2
    first_idx = {}
    last_idx = {}
    pos = 0
    while i < sep and p1e.KEY0 <= prefix_tokens[i] < p1e.KEY0 + p1e.N_KEY:
        kk, eq, vv = prefix_tokens[i], prefix_tokens[i + 1], prefix_tokens[i + 2]
        assert eq == p1e.EQ
        if kk in seen and seen[kk] != vv:
            stale.add(seen[kk])
        if kk not in first_idx:
            first_idx[kk] = pos
        last_idx[kk] = pos
        seen[kk] = vv
        latest[kk] = vv
        pos += 1
        i += 3
    qkey = prefix_tokens[sep + 1]
    return sorted(set(latest.values()) | stale), latest[qkey], last_idx[qkey] != first_idx[qkey]


def _example_payload(ex: dict) -> dict:
    payload = {"x": ex["x"], "task": ex["task"]}
    if "candidates" in ex:
        payload["candidates"] = list(ex["candidates"])
    if "qkey_updated" in ex:
        payload["qkey_updated"] = bool(ex["qkey_updated"])
    if ex["task"] == "copy":
        payload["gold_continuation"] = list(ex["gold_continuation"])
    elif "gold" in ex:
        payload["gold"] = ex["gold"]
    return payload


def eval_set_hash_hs1(sets: dict) -> str:
    """Hash over x AND scoring metadata (gold/candidates/updated flag) — H5 fix:
    the token-only hash would not pin the stored scoring fields."""
    h = hashlib.sha256()
    for name in sorted(sets):
        cell = sets[name]
        items = cell["items"]
        flat = [w for it in items for w in (it if cell["kind"] == "pair" else [it])]
        for ex in flat:
            h.update(json.dumps(_example_payload(ex), sort_keys=True).encode())
            h.update(b";")
    return h.hexdigest()


def _ev_rng_base(base: int, cell_idx: int, i: int) -> random.Random:
    assert i < 1000
    return random.Random(base + 1000 * cell_idx + i)


def build_pilot_eval_sets_hs1() -> dict:
    """Pilot-dev worlds for Q4/Q5 (disjoint bases from confirmatory eval)."""
    sets = {}
    sets["state_gated"] = {"kind": "pair", "cell_idx": 0, "ood": False, "items": [
        list(gen_state_pair_hs1(_ev_rng_base(PILOT_EVAL_BASE_HS1, 0, i), k=4, n_updates=2, filler=8))
        for i in range(250)]}
    sets["copy_L8"] = {"kind": "single", "cell_idx": 1, "ood": False, "items": [
        p1e.gen_copy(_ev_rng_base(PILOT_EVAL_BASE_HS1, 1, i), length=8) for i in range(250)]}
    return sets


def build_dev_eval_sets_hs1() -> dict:
    """Dev worlds for checkpoint-eval during training (diagnostic only, sec.7)."""
    sets = {}
    sets["state_gated"] = {"kind": "pair", "cell_idx": 0, "ood": False, "items": [
        list(gen_state_pair_hs1(_ev_rng_base(DEV_EVAL_BASE_HS1, 0, i), k=4, n_updates=2, filler=8))
        for i in range(100)]}
    sets["copy_L8"] = {"kind": "single", "cell_idx": 1, "ood": False, "items": [
        p1e.gen_copy(_ev_rng_base(DEV_EVAL_BASE_HS1, 1, i), length=8) for i in range(100)]}
    return sets


def pilot_stream_rng_hs1(task: str, train_seed: int) -> random.Random:
    return random.Random(PILOT_STREAM_BASE_HS1[task] + 100003 * train_seed)


def updated_fraction(sets: dict, cell: str = "state_gated") -> float:
    items = sets[cell]["items"]
    flat = [w for it in items for w in (it if sets[cell]["kind"] == "pair" else [it])]
    return sum(1 for ex in flat if ex["qkey_updated"]) / len(flat)
