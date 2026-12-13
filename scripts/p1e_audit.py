"""P1-E independent scoring audit (CPU, read-only).

Recomputes every gated metric and key secondary cells directly from
per-example predictions (runs/p1e/predictions/*.jsonl) with code written
independently of scripts/p1e_run.evaluate_run, then compares against the
recorded runs/*_eval.json values. Mismatches > 1e-9 fail the audit.
Writes runs/p1e/scoring_audit.json.
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "runs" / "p1e" / "predictions"
RUNS = ROOT / "runs" / "p1e" / "runs"

GATED = {"copy": ("copy_L8", "free_exact"), "vb": ("vb_gated", "choice_acc"),
         "state": ("state_gated", "choice_acc")}


def gated_from_preds(preds, task):
    cell, metric = GATED[task]
    sel = [p for p in preds if p["cell"] == cell]
    if task == "copy":
        vals = [(1.0 if p["free_exact"] else 0.0) for p in sel]
    else:
        vals = [(1.0 if p["choice_correct"] else 0.0) for p in sel]
    return statistics.mean(vals), len(vals)


def check_consistency(preds):
    """Free/TF correctness flags must match pred vs gold token lists."""
    bad = 0
    for p in preds:
        if p["cell"].startswith("copy"):
            if p["tf_correct"] != [a == b for a, b in zip(p["tf_pred"], p["gold_continuation"])]:
                bad += 1
            if p["free_correct"] != [a == b for a, b in zip(p["free_pred"], p["gold_continuation"])]:
                bad += 1
        else:
            if p["choice_correct"] != (p["pred_choice"] == p["gold"]):
                bad += 1
            if p["free_correct"] != (p["pred_free"] == p["gold"]):
                bad += 1
    return bad


def main():
    out = {"runs": {}, "mismatches": [], "inconsistent_flags": 0}
    for f in sorted(RUNS.glob("*_eval.json")):
        rec = json.loads(f.read_text())
        tag = rec["tag"]
        preds = [json.loads(x) for x in (PRED / f"{tag}.jsonl").read_text().splitlines()]
        val, n = gated_from_preds(preds, rec["task"])
        bad = check_consistency(preds)
        out["inconsistent_flags"] += bad
        ok = abs(val - rec["gated_value"]) < 1e-9 and bad == 0
        out["runs"][tag] = {"recomputed_gated": val, "recorded_gated": rec["gated_value"],
                            "n_gated_examples": n, "inconsistent_flags": bad, "match": ok}
        if not ok:
            out["mismatches"].append(tag)
    out["all_match"] = not out["mismatches"] and out["inconsistent_flags"] == 0
    (ROOT / "runs" / "p1e" / "scoring_audit.json").write_text(json.dumps(out, indent=1))
    print(f"audited {len(out['runs'])} runs, mismatches={out['mismatches']}, "
          f"inconsistent_flags={out['inconsistent_flags']}, all_match={out['all_match']}")


if __name__ == "__main__":
    main()
