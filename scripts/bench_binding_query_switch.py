"""Evaluate paired query changes with identical records and balanced target positions."""
import json
from collections import Counter, defaultdict

import numpy as np
import torch
from tokenizers import Tokenizer

import pilot_binding_format_training as pilot

ROOT = pilot.ROOT
DIR = pilot.OUT.parent / "format_training_factorial"
SEED, N = 761893, 1000
FORMATS = ("statement", "question", "statement_answer", "question_answer")
CHECKPOINTS = {
    f"{architecture}_{branch}": f"{source}_{branch}.pt"
    for architecture, source in (("Base", "B_d435"), ("A3", "A3_ell_rope"))
    for branch in ("matched", "independent")
}


def make_case(pair, query_style, tok):
    case = pilot.formats.make_case(pair, "new", "==", tok)
    records = case["prompt_a"].rsplit(";", 1)[0] + ";"
    target_a = pair["target_pos"]
    target_b = (target_a + 1 + (pair["pair_id"] // 8) % 7) % 8
    for side, target in zip("ab", (target_a, target_b)):
        key = pilot.formats.NEW_KEYS[pilot.bench.KEYS.index(pair["keys"][target])]
        value = pilot.formats.NEW_VALUES[pilot.bench.VALUES.index(pair["values_a"][target])]
        query = (f" The value associated with {key} is" if query_style.startswith("statement")
                 else f" What value is assigned to {key}?")
        if query_style.endswith("_answer"):
            query += "\nAnswer:"
        case[f"prompt_{side}"] = records + query
        case[f"gold_{side}"] = value
        case[f"target_{side}"] = target
        assert pilot.bench.parse_records(records + query)[target] == (key, value)
    case["prompt_control"] = query
    assert case["gold_a"] != case["gold_b"]
    case.update(pilot.bench.tokenize_example(tok, case))
    return case


def ell_counts(examples):
    groups = defaultdict(list)
    for ex in examples:
        for side in "ab":
            prompt = ex[f"prompt_ids_{side}"]
            groups[len(prompt)].append(prompt)
    counts = Counter()
    for group in groups.values():
        for start in range(0, len(group), 64):
            ell = pilot.match_len(torch.tensor(group[start:start + 64]), None)[:, -1]
            counts.update(ell.amax(dim=-1).tolist())
    return counts


def metrics(model, cases, device):
    ids = np.array([case["cand_ids"] for case in cases])
    gold = np.array([[case[f"gold_id_{side}"] for side in "ab"] for case in cases])
    pred = np.column_stack([
        ids[np.arange(len(ids)), pilot.bench.candidate_scores(
            model, [case[f"prompt_ids_{side}"] for case in cases], ids, device
        ).argmax(axis=1)] for side in "ab"
    ])
    correct = pred == gold
    result = dict(pair=float(correct.all(axis=1).mean()), individual=float(correct.mean()),
                  same_answer=float((pred[:, 0] == pred[:, 1]).mean()))
    return result, correct.all(axis=1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(str(ROOT / "data/tokenizer/tokenizer.json"))
    pairs = [pilot.bench.make_pair(SEED, i) for i in range(N)]
    cases = {fmt: [make_case(pair, fmt, tok) for pair in pairs] for fmt in FORMATS}
    for rows in cases.values():
        for side in "ab":
            assert Counter(ex[f"target_{side}"] for ex in rows) == {i: N // 8 for i in range(8)}
    report = dict(device=device, seed=SEED, pairs=N,
                  ell_row_max={fmt: ell_counts(rows) for fmt, rows in cases.items()}, models={})
    outcomes = {}
    for name, filename in CHECKPOINTS.items():
        model = pilot.load_checkpoint(DIR / filename, device).eval()
        report["models"][name] = {}
        outcomes[name] = {}
        for fmt, rows in cases.items():
            result, correct = metrics(model, rows, device)
            report["models"][name][fmt] = result
            outcomes[name][fmt] = correct.astype(int)
        del model
    indices = np.random.default_rng(SEED).integers(N, size=(4000, N))

    def paired(delta):
        return dict(delta=float(delta.mean()), ci95=np.quantile(delta[indices].mean(1), [.025, .975]).tolist())

    report["base_minus_a3"] = {
        branch: {fmt: paired(outcomes[f"Base_{branch}"][fmt] - outcomes[f"A3_{branch}"][fmt])
                 for fmt in FORMATS}
        for branch in ("matched", "independent")
    }
    report["statement_minus_question_gap_change"] = {
        name: paired((rows["statement_answer"] - rows["question_answer"]) -
                     (rows["statement"] - rows["question"]))
        for name, rows in outcomes.items()
    }
    (DIR / "query_switch_summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
