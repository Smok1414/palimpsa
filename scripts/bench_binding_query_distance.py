"""Measure query-ending and key-distance effects on the fixed-table binding test."""
import json

import numpy as np
import torch
from tokenizers import Tokenizer

import bench_binding_query_switch as switch

bench = switch.pilot.bench
TEMPLATES = {
    "short_is": " The value associated with {key} is",
    "near_is": " The value in this table associated with {key} is",
    "near_equals": " The value in this table associated with {key} equals",
    "far_is": " The value associated with {key} in this table is",
    "far_equals": " The value associated with {key} in this table equals",
}


def experiments(tok):
    datasets = {name: [] for name in TEMPLATES}
    for i in range(switch.N):
        pair = bench.make_pair(switch.SEED, i)
        original = switch.make_case(pair, "statement", tok)
        records = original["prompt_a"].rsplit(";", 1)[0] + ";"
        keys = [key for key, _ in bench.parse_records(original["prompt_a"])]
        lengths = {side: set() for side in "ab"}
        for name, template in TEMPLATES.items():
            case = original.copy()
            for side in "ab":
                prefix, suffix = template.split("{key}")
                key = keys[case[f"target_{side}"]]
                through_key = records + prefix + key
                prompt = through_key + suffix
                key_ids = tok.encode(through_key).ids
                ids = tok.encode(prompt).ids
                assert ids[:len(key_ids)] == key_ids
                assert len(ids) - len(key_ids) == (4 if name.startswith("far") else 1)
                if name != "short_is":
                    lengths[side].add(len(ids))
                case[f"prompt_{side}"] = prompt
            case.update(bench.tokenize_example(tok, case))
            assert case["cand_ids"] == original["cand_ids"]
            datasets[name].append(case)
        assert all(len(sizes) == 1 for sizes in lengths.values())
    return datasets


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(str(switch.ROOT / "data/tokenizer/tokenizer.json"))
    datasets = experiments(tok)
    report = dict(seed=switch.SEED, pairs=switch.N, device=device, templates=TEMPLATES,
                  ell_row_max={name: switch.ell_counts(rows) for name, rows in datasets.items()}, models={})
    indices = np.random.default_rng(switch.SEED).integers(switch.N, size=(4000, switch.N))
    for model_name, filename in switch.CHECKPOINTS.items():
        model = switch.pilot.load_checkpoint(switch.DIR / filename, device).eval()
        measurements, outcomes = {}, {}
        for name, rows in datasets.items():
            measurements[name], flags = switch.metrics(model, rows, device)
            outcomes[name] = flags.astype(int)

        comparisons = {}
        for high, low in (("near_is", "short_is"), ("near_is", "far_is"),
                          ("near_equals", "far_equals"), ("near_is", "near_equals"),
                          ("far_is", "far_equals")):
            delta = outcomes[high] - outcomes[low]
            comparisons[f"{high}_minus_{low}"] = {
                "delta": float(delta.mean()),
                "ci95": np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist(),
            }
        report["models"][model_name] = dict(metrics=measurements, comparisons=comparisons)
        print(model_name, {name: row["pair"] for name, row in measurements.items()}, flush=True)
    reference = json.loads((switch.DIR / "query_switch_summary.json").read_text(encoding="utf8"))
    for name, result in report["models"].items():
        assert result["metrics"]["short_is"] == reference["models"][name]["statement"]
    (switch.DIR / "query_distance_ending_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
