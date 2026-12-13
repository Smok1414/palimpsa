"""Hypothesis property tests for HS-1 generators (N12).

Run with the project venv that has hypothesis installed:
  .venv-p1e-hypothesis/Scripts/python.exe scripts/hs1_hypothesis_tests.py
Plain asserts + hypothesis @given; exits nonzero on any failure.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hypothesis import given, settings
from hypothesis import strategies as st

from scripts import hs1_data as h1
from scripts import p1e_data as p1e


@settings(max_examples=200, deadline=None)
@given(seed=st.integers(0, 10**9), k=st.integers(2, 8), upd=st.integers(0, 4),
       filler=st.sampled_from([0, 8, 32]))
def test_oracle_state_all_domain(seed, k, upd, filler):
    rng = random.Random(seed)
    ex = h1.gen_state_hs1(rng, k=k, n_updates=upd, filler=filler)
    assert h1.oracle_binding_hs1(ex["x"][:-1]) == ex["gold"]
    assert set(ex["latest_values"]) <= set(ex["candidates"])
    if upd > 0:
        # stale distractors present iff some key was overwritten with a new value
        assert isinstance(ex["stale_values"], list)


@settings(max_examples=200, deadline=None)
@given(seed=st.integers(0, 10**9), k=st.integers(2, 8), filler=st.sampled_from([0, 8, 32]))
def test_oracle_vb_all_domain(seed, k, filler):
    rng = random.Random(seed)
    ex = p1e.gen_vb(rng, k=k, filler=filler)
    assert p1e.oracle_binding(ex["x"][:-1]) == ex["gold"]


@settings(max_examples=200, deadline=None)
@given(seed=st.integers(0, 10**9), length=st.sampled_from([4, 8, 16, 32, 48]))
def test_oracle_copy_all_lengths(seed, length):
    rng = random.Random(seed)
    ex = p1e.gen_copy(rng, length=length)
    assert p1e.oracle_copy_continuation(ex["x"][:ex["prefix_len"]]) == ex["gold_continuation"]


@settings(max_examples=200, deadline=None)
@given(seed=st.integers(0, 10**9), k=st.integers(2, 6), upd=st.integers(1, 3),
       filler=st.sampled_from([0, 8]))
def test_state_pair_differs_in_exactly_two_positions(seed, k, upd, filler):
    rng = random.Random(seed)
    w0, w1 = h1.gen_state_pair_hs1(rng, k=k, n_updates=upd, filler=filler)
    assert len(w0["x"]) == len(w1["x"])
    diffs = [i for i, (a, b) in enumerate(zip(w0["x"], w1["x"])) if a != b]
    # exactly 3: the two swapped latest-assignment values + the final gold token
    # (found by Hypothesis minimisation seed=0,k=2,upd=1: diffs [4,10,14])
    assert len(diffs) == 3, diffs
    assert diffs[-1] == len(w0["x"]) - 1
    assert w0["candidates"] == w1["candidates"]
    assert h1.oracle_binding_hs1(w0["x"][:-1]) == w0["gold"]
    assert h1.oracle_binding_hs1(w1["x"][:-1]) == w1["gold"]


def deterministic_checks():
    sets = h1.build_eval_sets_hs1()
    # oracle on every cell (flattened), updated fraction, contamination vs train streams
    n_oracle = 0
    for name, cell in sets.items():
        items = cell["items"]
        flat = [w for it in items for w in (it if cell["kind"] == "pair" else [it])]
        for ex in flat:
            if ex["task"] == "copy":
                assert p1e.oracle_copy_continuation(ex["x"][:ex["prefix_len"]]) == ex["gold_continuation"]
            else:
                assert h1.oracle_binding_hs1(ex["x"][:-1]) == ex["gold"], name
            n_oracle += 1
    frac = h1.updated_fraction(sets, "state_gated")
    assert 0.3 <= frac <= 0.7, frac
    eval_hashes = set()
    for cell in sets.values():
        flat = [w for it in cell["items"] for w in (it if cell["kind"] == "pair" else [it])]
        eval_hashes.update(p1e.example_hash(ex) for ex in flat)
    train_hashes = set()
    for task in ("copy", "vb", "state"):
        rng = h1.stream_rng_hs1(task, 1)
        for _ in range(2000):
            train_hashes.add(p1e.example_hash(h1.train_example_hs1(rng, task)))
    overlap = eval_hashes & train_hashes
    assert not overlap, f"contamination {len(overlap)}"
    return {"oracle_checked": n_oracle, "updated_fraction_gated": frac,
            "contamination_overlap": len(overlap), "eval_hash": h1.eval_set_hash_hs1(sets)}


if __name__ == "__main__":
    test_oracle_state_all_domain()
    test_oracle_vb_all_domain()
    test_oracle_copy_all_lengths()
    test_state_pair_differs_in_exactly_two_positions()
    res = deterministic_checks()
    print("HYPOTHESIS HS1 PASS", res)
