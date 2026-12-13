"""P1-E property-based tests (Hypothesis 6.172.0, .venv-p1e-hypothesis).

Run: .venv-p1e-hypothesis\\Scripts\\python.exe -m pytest scripts/p1e_hypothesis_tests.py -q
Properties are strongest-form oracle checks over the full generator domain:
token-parsing oracle == generator gold, uniqueness invariants, packing.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hypothesis import given, settings
import hypothesis.strategies as st

from scripts.p1e_data import (
    COPY_LENGTHS, KEY0, N_KEY, VAL0, N_VAL,
    gen_copy, gen_state, gen_state_pair, gen_vb, gen_vb_pair,
    oracle_binding, oracle_copy_continuation, pack_batch, supervised_positions,
)

SEED = st.integers(min_value=0, max_value=2**31 - 1)


@settings(max_examples=400, deadline=None)
@given(seed=SEED, length=st.sampled_from(COPY_LENGTHS))
def test_prop_copy_oracle(seed, length):
    ex = gen_copy(random.Random(seed), length=length)
    assert oracle_copy_continuation(ex["x"][:ex["prefix_len"]]) == ex["gold_continuation"]
    assert all(ex["x"][p + 1] == g for p, g in supervised_positions(ex))
    assert all(VAL0 <= v < VAL0 + N_VAL for v in ex["source"])


@settings(max_examples=400, deadline=None)
@given(seed=SEED, k=st.integers(min_value=2, max_value=16),
       filler=st.sampled_from([0, 8, 32, 64]))
def test_prop_vb_oracle_uniqueness(seed, k, filler):
    ex = gen_vb(random.Random(seed), k=k, filler=filler)
    assert oracle_binding(ex["x"][:-1]) == ex["gold"]
    keys = [a for a, _ in ex["assignments"]]
    vals = [v for _, v in ex["assignments"]]
    assert len(set(keys)) == k and len(set(vals)) == k
    assert ex["qkey"] in keys and ex["gold"] in ex["candidates"]
    assert len(ex["candidates"]) == k


@settings(max_examples=300, deadline=None)
@given(seed=SEED, k=st.integers(min_value=2, max_value=8),
       upd=st.integers(min_value=0, max_value=5))
def test_prop_state_last_wins(seed, k, upd):
    ex = gen_state(random.Random(seed), k=k, n_updates=upd, filler=8)
    assert oracle_binding(ex["x"][:-1]) == ex["gold"]
    latest = {}
    for kk, vv in ex["assignments"]:
        latest[kk] = vv
    assert latest[ex["qkey"]] == ex["gold"]
    assert len({v for _, v in ex["assignments"]}) == len(ex["assignments"])


@settings(max_examples=300, deadline=None)
@given(seed1=SEED, seed2=SEED)
def test_prop_vb_pair_counterfactual(seed1, seed2):
    w0, w1 = gen_vb_pair(random.Random(seed1), k=4, filler=8)
    assert oracle_binding(w0["x"][:-1]) == w0["gold"]
    assert oracle_binding(w1["x"][:-1]) == w1["gold"]
    assert w0["gold"] != w1["gold"] and w0["qkey"] == w1["qkey"]
    diff = [i for i, (a, b) in enumerate(zip(w0["x"][:-1], w1["x"][:-1])) if a != b]
    assert len(diff) == 2
    # seed2 unused for generation; determinism property on seed1:
    w0b, w1b = gen_vb_pair(random.Random(seed1), k=4, filler=8)
    assert w0 == w0b and w1 == w1b


@settings(max_examples=300, deadline=None)
@given(seed=SEED)
def test_prop_state_pair_counterfactual(seed):
    w0, w1 = gen_state_pair(random.Random(seed), k=4, n_updates=2, filler=8)
    assert oracle_binding(w0["x"][:-1]) == w0["gold"]
    assert oracle_binding(w1["x"][:-1]) == w1["gold"]
    assert w0["gold"] != w1["gold"]
    diff = [i for i, (a, b) in enumerate(zip(w0["x"][:-1], w1["x"][:-1])) if a != b]
    assert len(diff) == 2


@settings(max_examples=200, deadline=None)
@given(seed=SEED)
def test_prop_packing_alignment(seed):
    rng = random.Random(seed)
    exs = [gen_copy(rng, length=short) for short in (4, 8)] + \
          [gen_vb(rng, k=4, filler=8), gen_state(rng, k=4, n_updates=2, filler=8)]
    rows, targets, lengths = pack_batch(exs)
    for row, tgt, ex in zip(rows, targets, exs):
        assert row[:len(ex["x"])] == ex["x"]
        assert all(t == 0 for t in row[len(ex["x"]):])
        for pos, gold in tgt:
            assert row[pos + 1] == gold == ex["x"][pos + 1]
