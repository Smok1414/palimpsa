"""Independent HS-1 scoring, H5 token-oracle & gate audit (CPU, read-only).

Recomputes every cell metric directly from *_preds.jsonl independently of
scripts/hs1_run.py, verifies H5 consistency (gold/candidates/qkey_updated match
tokens-only parse_candidates_hs1 on the underlying eval worlds), checks run
finiteness/completeness, and in confirmatory mode recomputes Gates 1-6.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import hs1_data as h1


def _verify_sha256_manifest(manifest_path: Path, base_dir: Path) -> list[str]:
    bad = []
    manifest = json.loads(manifest_path.read_text())
    for rel, expected in manifest.items():
        p = base_dir / rel.replace("\\", "/")
        if not p.exists():
            bad.append(f"missing:{rel}")
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != expected:
            bad.append(f"hash_mismatch:{rel}")
    return bad


def _recompute_cell_from_preds(cell_preds: list[dict], kind: str) -> dict:
    if not cell_preds:
        return {}
    if cell_preds[0]["task"] == "copy":
        n = len(cell_preds)
        return {
            "n": n,
            "free_exact": sum(int(r["pred_free_seq"] == r["gold_continuation"]) for r in cell_preds) / n,
            "free_token_acc": sum(
                sum(int(a == b) for a, b in zip(r["pred_free_seq"], r["gold_continuation"])) / len(r["gold_continuation"])
                for r in cell_preds
            ) / n,
        }
    n = len(cell_preds)
    upd = [r for r in cell_preds if r["qkey_updated"]]
    notupd = [r for r in cell_preds if not r["qkey_updated"]]
    out = {
        "n_worlds": n,
        "choice_acc": sum(int(r["pred_choice"] == r["gold"]) for r in cell_preds) / n,
        "free_acc": sum(int(r["pred_free"] == r["gold"]) for r in cell_preds) / n,
        "choice_acc_updated": (sum(int(r["pred_choice"] == r["gold"]) for r in upd) / len(upd)) if upd else None,
        "choice_acc_not_updated": (sum(int(r["pred_choice"] == r["gold"]) for r in notupd) / len(notupd)) if notupd else None,
        "free_acc_updated": (sum(int(r["pred_free"] == r["gold"]) for r in upd) / len(upd)) if upd else None,
        "n_updated_worlds": len(upd),
    }
    if kind == "pair":
        by_pair = {}
        for r in cell_preds:
            by_pair.setdefault(r["pair_id"], []).append(int(r["pred_choice"] == r["gold"]))
        out["pair_choice_acc"] = sum(int(all(v)) for v in by_pair.values()) / len(by_pair)
        out["n_pairs"] = len(by_pair)
        out["n_updated_pairs"] = len({r["pair_id"] for r in upd})
    return out


def _check_pred_flags_and_h5(cell_preds: list[dict], cell_spec: dict | None) -> tuple[int, int]:
    bad_flags = 0
    bad_h5 = 0
    if not cell_preds:
        return 0, 0
    if cell_preds[0]["task"] == "copy":
        expected = None
        if cell_spec is not None:
            expected = cell_spec["items"]
        for i, r in enumerate(cell_preds):
            fe = int(r["pred_free_seq"] == r["gold_continuation"])
            ft = sum(int(a == b) for a, b in zip(r["pred_free_seq"], r["gold_continuation"])) / len(r["gold_continuation"])
            if r["free_exact"] != fe or abs(r["free_token_acc"] - ft) > 1e-12:
                bad_flags += 1
            if expected is not None:
                if i >= len(expected) or r["gold_continuation"] != expected[i]["gold_continuation"]:
                    bad_h5 += 1
        return bad_flags, bad_h5

    expected_flat = None
    if cell_spec is not None:
        kind = cell_spec["kind"]
        items = cell_spec["items"]
        expected_flat = [w for it in items for w in (it if kind == "pair" else [it])]
    for i, r in enumerate(cell_preds):
        if r["pred_choice"] not in r["candidates"]:
            bad_flags += 1
        if r["choice_correct"] != int(r["pred_choice"] == r["gold"]):
            bad_flags += 1
        if r["free_correct"] != int(r["pred_free"] == r["gold"]):
            bad_flags += 1
        if not (math.isfinite(r["logit_gold"]) and math.isfinite(r["margin"])):
            bad_flags += 1
        if expected_flat is not None:
            if i >= len(expected_flat):
                bad_h5 += 1
            else:
                ex = expected_flat[i]
                cand, gold, upd = h1.parse_candidates_hs1(ex["x"][:-1])
                if (list(r["candidates"]) != cand or r["gold"] != gold
                        or bool(r["qkey_updated"]) != bool(upd)):
                    bad_h5 += 1
    return bad_flags, bad_h5


def audit_directory(base_dir: Path, mode: str = "pilot") -> dict:
    if (base_dir / "runs" / "hs1" / "runs").exists():
        runs_dir = base_dir / "runs" / "hs1" / "runs"
    else:
        runs_dir = base_dir / "runs"
    eval_sets = h1.build_pilot_eval_sets_hs1() if mode == "pilot" else h1.build_eval_sets_hs1()
    pattern = "*_pilot_eval.json" if mode == "pilot" else "*_confirmatory*_eval.json"
    eval_files = sorted(runs_dir.glob(pattern))
    run_results = {}
    mismatches = []
    bad_flags_total = 0
    bad_h5_total = 0

    for ef in eval_files:
        rec = json.loads(ef.read_text())
        tag = rec["tag"]
        pf = runs_dir / f"{tag}_preds.jsonl"
        if not pf.exists():
            mismatches.append(f"missing_preds:{tag}")
            continue
        preds = [json.loads(line) for line in pf.read_text().splitlines() if line.strip()]
        by_cell = {}
        for r in preds:
            by_cell.setdefault(r["cell"], []).append(r)

        cell_diffs = {}
        for cell_name, recorded in rec["metrics"].items():
            cpreds = by_cell.get(cell_name, [])
            spec = eval_sets.get(cell_name)
            kind = spec["kind"] if spec is not None else ("pair" if cpreds and cpreds[0].get("pair_id") is not None else "single")
            bf, bh5 = _check_pred_flags_and_h5(cpreds, spec)
            bad_flags_total += bf
            bad_h5_total += bh5
            recomp = _recompute_cell_from_preds(cpreds, kind)
            for k, v_rec in recorded.items():
                v_got = recomp.get(k)
                if v_rec is None and v_got is None:
                    continue
                if v_rec is None or v_got is None or abs(float(v_rec) - float(v_got)) > 1e-9:
                    cell_diffs[f"{cell_name}.{k}"] = {"recorded": v_rec, "recomputed": v_got}
                    mismatches.append(f"{tag}:{cell_name}.{k}")
        run_results[tag] = {
            "n_preds": len(preds),
            "cells": sorted(rec["metrics"].keys()),
            "cell_diffs": cell_diffs,
            "match": len(cell_diffs) == 0,
        }

    manifest_bad = []
    manifest_file = base_dir / "SHA256SUMS.json"
    if manifest_file.exists():
        manifest_bad = _verify_sha256_manifest(manifest_file, base_dir)

    gate_audit = None
    if mode == "confirmatory":
        gate_audit = _audit_confirmatory_gates(runs_dir.parent, runs_dir)

    out = {
        "mode": mode,
        "base_dir": str(base_dir),
        "n_eval_files": len(eval_files),
        "mismatches": mismatches,
        "bad_flags": bad_flags_total,
        "bad_h5_token_checks": bad_h5_total,
        "manifest_bad": manifest_bad,
        "gate_audit": gate_audit,
        "runs": run_results,
        "all_pass": (
            len(eval_files) > 0
            and not mismatches
            and bad_flags_total == 0
            and bad_h5_total == 0
            and not manifest_bad
            and (gate_audit is None or gate_audit["summary_matches"])
        ),
    }
    return out


def _audit_confirmatory_gates(hs1_dir: Path, runs_dir: Path) -> dict:
    summary_path = hs1_dir / "summary.json"
    if not summary_path.exists():
        return {"summary_matches": False, "reason": "missing summary.json"}
    summary = json.loads(summary_path.read_text())
    seeds = [1, 2, 3, 4, 5]

    def state_from_preds(arm, seed):
        pf = runs_dir / f"{arm}_s{seed}_state_confirmatory_preds.jsonl"
        if not pf.exists():
            return None, None, None
        rows = [json.loads(l) for l in pf.read_text().splitlines() if l.strip()]
        upd = [r for r in rows if r.get("cell") == "state_gated" and r.get("qkey_updated") and r.get("pair_id") is not None]
        if not upd:
            return None, None, None
        by_pair = {}
        for r in upd:
            by_pair.setdefault(r["pair_id"], []).append(int(r["pred_choice"] == r["gold"]))
        return (
            sum(int(r["pred_choice"] == r["gold"]) for r in upd) / len(upd),
            sum(int(r["pred_free"] == r["gold"]) for r in upd) / len(upd),
            {pid: sum(v) / len(v) for pid, v in sorted(by_pair.items())},
        )

    def copy_from_preds(arm, seed):
        pf = runs_dir / f"{arm}_s{seed}_copy_confirmatory_preds.jsonl"
        if not pf.exists():
            return None
        rows = [json.loads(l) for l in pf.read_text().splitlines() if l.strip()]
        l8 = [r for r in rows if r.get("cell") == "copy_L8"]
        if not l8:
            return None
        return sum(int(r["pred_free_seq"] == r["gold_continuation"]) for r in l8) / len(l8)

    hb_s = {s: state_from_preds("HB", s) for s in seeds}
    tr4w_s = {s: state_from_preds("TR4W", s) for s in seeds}
    hbp_s = {s: state_from_preds("HB_P", s) for s in seeds}
    tr4f_s = {s: state_from_preds("TR4F", s) for s in seeds}

    def p_diff(a_map, b_map, idx=0):
        out = []
        for s in seeds:
            va, vb = a_map[s][idx], b_map[s][idx]
            out.append((va - vb) if (va is not None and vb is not None) else None)
        return out

    diffs_main = p_diff(hb_s, tr4w_s, 0)
    diffs_mech = p_diff(hb_s, hbp_s, 0)
    diffs_flop = p_diff(hb_s, tr4f_s, 0)
    diffs_free = p_diff(hb_s, tr4w_s, 1)
    copy_hb = [copy_from_preds("HB", s) for s in seeds]
    copy_tr4 = [copy_from_preds("TR4", s) for s in seeds]

    boot_ci = None
    if all(hb_s[s][2] and tr4w_s[s][2] and set(hb_s[s][2]) == set(tr4w_s[s][2]) for s in seeds):
        rng = random.Random(2026125111)
        ests = []
        for _ in range(10000):
            ds = []
            for s in seeds:
                ids = sorted(hb_s[s][2].keys())
                samp = [ids[rng.randrange(len(ids))] for _ in ids]
                ds.append(sum(hb_s[s][2][i] - tr4w_s[s][2][i] for i in samp) / len(samp))
            ests.append(sum(ds) / len(ds))
        ests.sort()
        boot_ci = [ests[int(0.025 * len(ests))], ests[int(0.975 * len(ests)) - 1]]

    diag_dir = hs1_dir / "diagnostics"
    gate5 = True
    for arm, s, task in (
        [(a, s, "state") for a in ("TR4", "TR4W", "HB", "HB_P", "TR4F") for s in seeds]
        + [(a, s, "copy") for a in ("TR4", "TR4W", "HB", "TR4F") for s in seeds]
        + [(a, s, "vb") for a in ("TR4", "HB") for s in (1, 2, 3)]
    ):
        rj = runs_dir / f"{arm}_s{s}_{task}.json"
        if not rj.exists():
            gate5 = False
            continue
        rec = json.loads(rj.read_text())
        if rec.get("status") != "completed" or rec.get("last_step") != rec.get("steps_planned"):
            gate5 = False
        if (diag_dir / f"{arm}_s{s}_{task}_nonfinite.json").exists():
            gate5 = False

    def ok_num(xs):
        return bool(xs) and all(v is not None for v in xs)

    gates = {
        "1_effect_mean_ge_0.10": ok_num(diffs_main) and (sum(diffs_main) / len(diffs_main) >= 0.10),
        "1_effect_min_ge_0": ok_num(diffs_main) and (min(diffs_main) >= 0.0),
        "2_copy_worst_ge_0.98": ok_num(copy_hb) and (min(copy_hb) >= 0.98),
        "2_copy_mean_ge_TR4m0.02": ok_num(copy_hb) and ok_num(copy_tr4) and (
            sum(copy_hb) / len(copy_hb) >= sum(copy_tr4) / len(copy_tr4) - 0.02
        ),
        "3_mechanism_mean_ge_0.05": ok_num(diffs_mech) and (sum(diffs_mech) / len(diffs_mech) >= 0.05),
        "3_mechanism_min_ge_0": ok_num(diffs_mech) and (min(diffs_mech) >= 0.0),
        "4_isoflop_mean_ge_0.05": ok_num(diffs_flop) and (sum(diffs_flop) / len(diffs_flop) >= 0.05),
        "4_isoflop_min_ge_0": ok_num(diffs_flop) and (min(diffs_flop) >= 0.0),
        "6_free_mean_ge_-0.02": ok_num(diffs_free) and (sum(diffs_free) / len(diffs_free) >= -0.02),
        "1_bootstrap_CI_excludes_0": bool(boot_ci and boot_ci[0] > 0),
        "5_stability_complete": gate5,
    }
    verdict = "GO" if all(gates.values()) else "NO-GO"

    def list_eq(a, b):
        return len(a) == len(b) and all(
            (x is None and y is None) or (x is not None and y is not None and abs(x - y) < 1e-9)
            for x, y in zip(a, b)
        )

    matches = (
        list_eq(diffs_main, summary.get("per_seed_diff_HB_TR4W", []))
        and list_eq(diffs_mech, summary.get("per_seed_diff_HB_HBP", []))
        and list_eq(diffs_flop, summary.get("per_seed_diff_HB_TR4F", []))
        and list_eq(diffs_free, summary.get("per_seed_diff_free", []))
        and list_eq(copy_hb, summary.get("copy_HB", []))
        and list_eq(copy_tr4, summary.get("copy_TR4", []))
        and (boot_ci == summary.get("bootstrap_ci_HB_vs_TR4W_updated") or (
            boot_ci is not None and summary.get("bootstrap_ci_HB_vs_TR4W_updated") is not None
            and list_eq(boot_ci, summary["bootstrap_ci_HB_vs_TR4W_updated"])
        ))
        and gates == summary.get("gates")
        and verdict == summary.get("verdict")
    )
    return {
        "summary_matches": matches,
        "recomputed_verdict": verdict,
        "recorded_verdict": summary.get("verdict"),
        "recomputed_gates": gates,
        "recomputed_diff_HB_TR4W": diffs_main,
        "recomputed_boot_ci": boot_ci,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "confirmatory"], default="pilot")
    ap.add_argument("--dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    base = args.dir or (ROOT / "runs" / "hs1" / ("kaggle_v21" if args.mode == "pilot" else ""))
    out_path = args.out or (base / f"scoring_audit_{args.mode}.json")
    res = audit_directory(base, mode=args.mode)
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
    if not res["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
