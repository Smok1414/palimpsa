"""T13: paired binding-swap benchmark generator and metrics. CPU only, no tokenizer, no checkpoints."""
import numpy as np

from scripts.bench_binding import (N_RECORDS, VALUES, bootstrap_delta, make_example, make_pair, pair_metrics,
                                   parse_records, pick_first, query_text)


def test_pairs_are_bijective_swaps_with_balanced_design():
    for pair_id in range(64):
        pair = make_pair(20261123, pair_id)
        assert len(set(pair["keys"])) == N_RECORDS
        assert len(set(pair["values_a"])) == N_RECORDS == len(set(pair["values_b"]))
        assert len(set(pair["candidates"])) == N_RECORDS
        assert sorted(pair["candidates"]) == sorted(pair["values_a"])
        assert pair["values_a"][pair["target_pos"]] == pair["gold_a"]
        assert pair["values_b"][pair["target_pos"]] == pair["gold_b"] == pair["values_a"][pair["partner_pos"]]
        changed = {i for i in range(N_RECORDS) if pair["values_a"][i] != pair["values_b"][i]}
        assert changed == {pair["target_pos"], pair["partner_pos"]}
        assert pair["target_key"] == pair["keys"][pair["target_pos"]]
        assert pair["distance"] == N_RECORDS - 1 - pair["target_pos"]
    # balance by construction: in every block of eight pairs every target and gold position appears once
    pairs = [make_pair(7, i) for i in range(8)]
    assert sorted(p["target_pos"] for p in pairs) == list(range(N_RECORDS))
    assert sorted(p["gold_pos"] for p in pairs) == list(range(N_RECORDS))
    assert sorted(p["gold_a"] for p in pairs) == sorted(VALUES[:N_RECORDS])


def test_render_and_reparse():
    pair = make_pair(11, 3)
    for mode in ("exact", "paraphrase"):
        ex = make_example(pair, mode)
        assert ex["query"] == query_text(mode, pair["target_key"])
        for side, values in (("a", pair["values_a"]), ("b", pair["values_b"])):
            records = parse_records(ex[f"prompt_{side}"])
            assert [k for k, _ in records] == pair["keys"]
            assert [v for _, v in records] == values
            assert ex[f"prompt_{side}"].count(" " + ex["target_key"]) == 2
        assert len(ex["prompt_a"]) == len(ex["prompt_b"])
        assert ex["gold_a"] != ex["gold_b"]


def test_tie_rule_is_first_in_stored_order():
    scores = np.array([[0.1, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    pred, tie = pick_first(scores)
    assert pred.tolist() == [1, 3] and tie.tolist() == [True, False]


def test_pair_metrics_counts_pairs_not_examples():
    pairs = [make_pair(5, i) for i in range(4)]
    exs = [make_example(p, "exact") for p in pairs]
    # three correct pairs, one where only A is right: pair accuracy 0.75, individual accuracy 0.875
    scores_a = np.zeros((4, N_RECORDS), dtype=np.float32)
    scores_b = np.zeros((4, N_RECORDS), dtype=np.float32)
    for i, ex in enumerate(exs):
        ga = ex["candidates"].index(ex["gold_a"])
        gb = ex["candidates"].index(ex["gold_b"])
        scores_a[i, ga] = 1.0
        scores_b[i, gb] = 1.0
        if i == 3:  # B answers A's gold value: A is right, B is wrong, the pair fails
            scores_b[i, gb] = 0.0
            scores_b[i, ga] = 1.0
    res = pair_metrics(scores_a, scores_b, exs)
    assert res["pair_correct"] == 3 and abs(res["pair_acc"] - 0.75) < 1e-9
    assert abs(res["acc"] - 0.875) < 1e-9
    assert res["ties_a"] + res["ties_b"] == 0
    assert res["swap_dir"] == 0.75  # the last pair keeps A's value, so B does not follow the swap


def test_bootstrap_of_a_clear_difference():
    a = np.r_[np.ones(50), np.zeros(50)]
    b = np.zeros(100)
    lo, hi = bootstrap_delta(a, b, 500, 0)
    assert 25 <= lo <= 50 and 50 <= hi <= 75
