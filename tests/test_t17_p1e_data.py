"""P1-E Stage 0 data tests: generators, token-parsing oracles, packing, baselines.

Example-based suite (runs in the main torch env, no hypothesis import). The
property-based counterpart lives in scripts/p1e_hypothesis_tests.py and runs
in the dedicated hypothesis venv (pure-stdlib generators only).
"""
import random
from collections import Counter

import pytest

from scripts.p1e_data import (
    EQ, FILL0, KEY0, N_KEY, PAD, SEP, VAL0, N_VAL,
    binding_baselines, copy_baselines, example_hash,
    gen_copy, gen_state, gen_state_pair, gen_vb, gen_vb_pair,
    oracle_binding, oracle_copy_continuation, pack_batch, supervised_positions,
)


def _rng(seed):
    return random.Random(seed)


# ---------------------------------------------------------------- copy
@pytest.mark.parametrize("length", [4, 8, 16, 32])
def test_copy_oracle_and_targets(length):
    for s in range(20):
        ex = gen_copy(_rng(1000 * length + s), length=length)
        assert len(ex["source"]) == length
        assert oracle_copy_continuation(ex["x"][:ex["prefix_len"]]) == ex["gold_continuation"]
        for pos, gold in supervised_positions(ex):
            assert ex["x"][pos + 1] == gold
        assert len(supervised_positions(ex)) == length
        assert all(VAL0 <= v < VAL0 + N_VAL for v in ex["source"])


def test_copy_determinism():
    a = gen_copy(_rng(7), length=8)
    b = gen_copy(_rng(7), length=8)
    assert a == b
    assert a != gen_copy(_rng(8), length=8)


# ---------------------------------------------------------------- vb
@pytest.mark.parametrize("k,filler", [(4, 8), (8, 8), (16, 8), (4, 64), (4, 0)])
def test_vb_oracle_gold_and_uniqueness(k, filler):
    positions = Counter()
    for s in range(60):
        ex = gen_vb(_rng(5000 * k + 100 * filler + s), k=k, filler=filler)
        prefix = ex["x"][:-1]
        assert oracle_binding(prefix) == ex["gold"]
        assert ex["x"][ex["pos"] + 1] == ex["gold"]
        keys = [kk for kk, _ in ex["assignments"]]
        vals = [vv for _, vv in ex["assignments"]]
        assert len(set(keys)) == k and len(set(vals)) == k
        assert all(KEY0 <= kk < KEY0 + N_KEY for kk in keys)
        assert all(VAL0 <= v < VAL0 + N_VAL for v in vals)
        assert ex["x"][ex["sep_pos"] + 1] == ex["qkey"]
        assert ex["qpos"] in range(k)
        positions[ex["qpos"]] += 1
    if k == 4:
        assert set(positions) == {0, 1, 2, 3}  # queried position support is full


def test_vb_pair_counterfactual():
    for s in range(30):
        w0, w1 = gen_vb_pair(_rng(9000 + s), k=4, filler=8)
        assert oracle_binding(w0["x"][:-1]) == w0["gold"]
        assert oracle_binding(w1["x"][:-1]) == w1["gold"]
        assert w0["gold"] == w1["partner_gold"] and w1["gold"] == w0["partner_gold"]
        diff = [i for i, (a, b) in enumerate(zip(w0["x"][:-1], w1["x"][:-1])) if a != b]
        assert len(diff) == 2  # prefixes differ only at the two swapped value tokens
        assert w0["qkey"] == w1["qkey"]


# ---------------------------------------------------------------- state
@pytest.mark.parametrize("k,upd,filler", [(4, 2, 8), (8, 2, 8), (4, 4, 8), (4, 2, 64)])
def test_state_oracle_last_wins(k, upd, filler):
    seen_update = False
    for s in range(60):
        ex = gen_state(_rng(3000 * k + 77 * upd + s), k=k, n_updates=upd, filler=filler)
        assert oracle_binding(ex["x"][:-1]) == ex["gold"]
        assert ex["x"][ex["pos"] + 1] == ex["gold"]
        latest = {}
        for kk, vv in ex["assignments"]:
            latest[kk] = vv
        assert latest[ex["qkey"]] == ex["gold"]
        if sum(1 for kk, _ in ex["assignments"] if kk == ex["qkey"]) > 1:
            seen_update = True
        # all assigned values distinct (candidates unambiguous)
        assert len({v for _, v in ex["assignments"]}) == len(ex["assignments"])
    assert seen_update  # queried key is sometimes the updated one


def test_state_handcrafted_semantics():
    # tokens only: BOS TASK k1=v1 k2=v2 k1=v3 SEP k1 EQ -> gold v3 (last wins)
    x = [1, 5, 16, EQ, 80, 17, EQ, 81, 16, EQ, 82, SEP, 16, EQ]
    assert oracle_binding(x) == 82
    x2 = [1, 5, 16, EQ, 80, 17, EQ, 81, 16, EQ, 82, SEP, 17, EQ]
    assert oracle_binding(x2) == 81


def test_state_pair_swaps_latest_values():
    for s in range(30):
        w0, w1 = gen_state_pair(_rng(7000 + s), k=4, n_updates=2, filler=8)
        assert oracle_binding(w0["x"][:-1]) == w0["gold"]
        assert oracle_binding(w1["x"][:-1]) == w1["gold"]
        assert w0["gold"] == w1["partner_gold"] and w1["gold"] == w0["partner_gold"]
        diff = [i for i, (a, b) in enumerate(zip(w0["x"][:-1], w1["x"][:-1])) if a != b]
        assert len(diff) == 2
        assert w0["qkey"] == w1["qkey"]


# ---------------------------------------------------------------- packing / hashes / baselines
def test_pack_batch_padding_and_targets():
    exs = [gen_copy(_rng(1), length=4), gen_vb(_rng(2), k=4, filler=8),
           gen_state(_rng(3), k=4, n_updates=2, filler=8)]
    rows, targets, lengths = pack_batch(exs)
    assert all(len(r) == max(lengths) for r in rows)
    for row, tgt, ex in zip(rows, targets, exs):
        for pos, gold in tgt:
            assert row[pos + 1] == gold
        assert all(t == PAD for t in row[len(ex["x"]):])
    assert example_hash(exs[0]) != example_hash(exs[1])
    assert example_hash(gen_copy(_rng(1), length=4)) == example_hash(exs[0])


def test_baselines_shapes():
    vb = [gen_vb(_rng(100 + s), k=4, filler=8) for s in range(50)]
    b = binding_baselines(vb, task="vb")
    assert set(b) >= {"first_record", "last_record", "smallest_value", "chance_choice"}
    assert all(0.0 <= v <= 1.0 for v in b.values())
    assert b["chance_choice"] == pytest.approx(0.25)
    cp = [gen_copy(_rng(200 + s), length=8) for s in range(50)]
    c = copy_baselines(cp)
    assert set(c) >= {"repeat_first_exact", "repeat_last_exact", "mode_exact",
                      "repeat_first_token_acc"}
    assert all(0.0 <= v <= 1.0 for v in c.values())


def test_filler_vocab_disjoint():
    for s in range(20):
        ex = gen_vb(_rng(4000 + s), k=8, filler=32)
        fill = ex["x"][2 + 24:ex["sep_pos"]]
        assert all(FILL0 <= t < 256 for t in fill)
        assert SEP not in ex["x"][2:ex["sep_pos"]]
