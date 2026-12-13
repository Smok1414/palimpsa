"""Summarize paired greedy and functional scores without dropping failed cases."""
import json
from collections import defaultdict

import kaggle_dialog_sft_v12 as v12
from compare_dialog_sft_v12 import contrast
from score_dialog_python import rows


def main():
    root = v12.OUT / "controlled_ab"
    arms = {}
    results = {}
    for arm in ("A", "B", "E"):
        path = root / arm
        generation = defaultdict(dict)
        for row in rows(path / "generations.jsonl"):
            generation[f"{row['suite']}/{row['kind']}"][row["id"]] = row["original_score"]
        python = json.loads((path / "python_metrics.json").read_text("utf8"))
        for row in python["results"]:
            generation[f"{row['suite']}/functional"][row["id"]] = row["functional"]
        design = json.loads((path / "design.json").read_text("utf8"))
        assert sum(len(items) for key, items in generation.items() if not key.endswith("/functional")) == len(design["evaluation_ids"])
        arms[arm] = generation
        results[arm] = {"python": python["counts"], "generation": {
            key: [sum(items.values()), len(items)] for key, items in generation.items()},
            "design": {k: design[k] for k in ("updates", "targets", "padded_positions", "context")}}
    results["contrasts"] = {
        f"{branch}-{reference}": {key: contrast(arms[branch][key], arms[reference][key])
                                   for key in arms[reference]}
        for branch, reference in (("B", "A"), ("E", "B"))}
    (root / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
