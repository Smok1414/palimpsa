"""P1 analysis from saved checkpoints/evals (no retraining).

Fixes two recording bugs from the first stats pass (T9 cells lost to an indentation
error; stats crashed on T1 groups) by recomputing T9 and T1-individual accuracy from
the saved checkpoints, then computes the pre-registered paired stratified bootstrap
+ Holm claims over {T1,T3,T9,T10} x {A,B} and per-candidate verdicts.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from scripts.p1_synthetic import (DEVICE, OUT, SEEDS, build_testsets, build_tiny,
                                  eval_t9, hidden_logits_at)

HEADER = json.loads((OUT / "header.json").read_text())
SETS = build_testsets()
DFFS = HEADER["d_ff"]


def load_eval(arm, seed):
    return json.loads((OUT / f"eval_{arm}_s{seed}.json").read_text())


def recompute_t9_and_t1ind(arm, seed):
    m = build_tiny(arm, DFFS[arm], seed).to(DEVICE)
    m.load_state_dict(torch.load(OUT / f"ckpt_{arm}_s{seed}.pt"))
    nan_params = sum(1 for p in m.parameters() if not torch.isfinite(p).all())
    t9 = eval_t9(m, SETS["T9"])
    # T1 individual (both worlds) on primary pairs
    pairs = SETS["T1"]["primary_pairs"]
    seqs, poss, cands, golds = [], [], [], []
    for pair in pairs:
        for w in pair:
            seqs.append(w["x"][:w["pos"] + 1])
            poss.append(w["pos"])
            cands.append(w["candidates"])
            golds.append(w["gold"])
    logits = hidden_logits_at(m, seqs, poss)
    ind = []
    preds = []
    for j in range(len(seqs)):
        cand = cands[j]
        pred = cand[int(torch.argmax(logits[j, cand]))]
        preds.append(pred)
        ind.append(bool(pred == golds[j]))
    examples = []
    for pi in range(5):
        examples.append({"pair": pi, "gold_worlds": golds[2 * pi:2 * pi + 2],
                         "pred_worlds": preds[2 * pi:2 * pi + 2],
                         "correct_worlds": ind[2 * pi:2 * pi + 2]})
    del m
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return t9, ind, examples, nan_params


def raw_vec(rec_raw, task):
    r = rec_raw
    if task == "T1":
        return r["T1_primary"], list(range(len(r["T1_primary"])))
    if task == "T10":
        vec, grp = [], []
        for mi, m in enumerate((1, 2, 4)):
            v = r["T10"][f"m{m}"]
            vec += v
            grp += [mi * 100000 + i for i in range(len(v))]
        return vec, grp
    if task == "T3":
        vec, grp = [], []
        for ci, cell in enumerate(r["T3"].values()):
            vec += cell["choice"]
            grp += [ci * 100000 + g for g in cell["groups"]]
        return vec, grp
    # T9 from recomputed cells stored under _t9fix
    vec, grp = [], []
    for ci, cell in enumerate(rec_raw["_t9fix"].values()):
        vec += cell["exact_per_seq"]
        grp += [ci * 100000 + i for i in range(len(cell["exact_per_seq"]))]
    return vec, grp


def primary_from_summary(s, task):
    return {"T1": s["T1_primary_pair_acc"], "T3": s["T3_choice_mean"],
            "T9": s["T9_exact_mean"], "T10": s["T10_mean_m1234"]}[task]


def main():
    allres = {}
    extra = {}
    for arm in ("A", "B", "C0"):
        for seed in SEEDS:
            rec = load_eval(arm, seed)
            t9, ind, examples, nanp = recompute_t9_and_t1ind(arm, seed)
            rec["raw"]["_t9fix"] = t9
            rec["summary"]["T9_exact_mean_fixed"] = statistics.mean(
                [statistics.mean(v["exact_per_seq"]) for v in t9.values()])
            rec["summary"]["T9_cells_fixed"] = {
                k: {"exact": statistics.mean(v["exact_per_seq"]),
                    "tokacc": statistics.mean(v["tokacc_per_seq"])} for k, v in t9.items()}
            rec["summary"]["T1_individual_acc"] = statistics.mean(ind)
            rec["summary"]["T9_exact_mean"] = rec["summary"]["T9_exact_mean_fixed"]
            extra[f"{arm}_s{seed}"] = {"nan_param_tensors": nanp, "examples_T1": examples,
                                       "T1_individual": rec["summary"]["T1_individual_acc"]}
            allres[f"{arm}_s{seed}"] = rec
            print(f"{arm}_s{seed}: T9fix exact={rec['summary']['T9_exact_mean_fixed']:.3f} "
                  f"T1ind={rec['summary']['T1_individual_acc']:.3f} nan_tensors={nanp}", flush=True)
    rng = random.Random(20261210)
    claims = {}
    for arm in ("A", "B"):
        for task in ("T1", "T3", "T9", "T10"):
            per_seed = []
            for seed in SEEDS:
                a, _ = raw_vec(allres[f"{arm}_s{seed}"]["raw"], task)
                c, grp = raw_vec(allres[f"C0_s{seed}"]["raw"], task)
                per_seed.append((a, c, grp))
            diffs = []
            for _ in range(10000):
                ds = []
                for a, c, grp in per_seed:
                    idx_by_grp = {}
                    for i, g in enumerate(grp):
                        idx_by_grp.setdefault(g, []).append(i)
                    glist = list(idx_by_grp)
                    sa = sc = 0.0
                    for g in glist:
                        ii = idx_by_grp[g]
                        pick = ii[rng.randrange(len(ii))]
                        sa += a[pick]
                        sc += c[pick]
                    ds.append((sa - sc) / len(glist))
                diffs.append(sum(ds) / len(ds))
            diffs.sort()
            lo, hi = diffs[250], diffs[9750]
            p = min(1.0, 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / len(diffs))
            pdiff = [primary_from_summary(allres[f"{arm}_s{s}"]["summary"], task) -
                     primary_from_summary(allres[f"C0_s{s}"]["summary"], task) for s in SEEDS]
            claims[f"{arm}:{task}"] = {"mean_diff": statistics.mean(pdiff),
                                       "seed_sd_of_diff": statistics.pstdev(pdiff),
                                       "boot_ci95": [lo, hi], "p_raw": p, "per_seed_diff": pdiff}
    order = sorted(claims, key=lambda k: claims[k]["p_raw"])
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, claims[k]["p_raw"] * (len(order) - i))
        claims[k]["p_holm"] = min(1.0, running)
    verdict = {}
    for arm in ("A", "B"):
        dec = [claims[f"{arm}:T3"], claims[f"{arm}:T10"]]
        verdict[arm] = "GO" if any(c["mean_diff"] > 0 and c["p_holm"] < 0.05 and c["boot_ci95"][0] > 0
                                   for c in dec) else "NO-GO"
    out = {"header": HEADER, "claims": claims, "verdict_advance_rule": verdict, "extra": extra,
           "per_run": {tag: {"summary": r["summary"], "train": r["train"], "wall_s": r["wall_s"]}
                       for tag, r in allres.items()}}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    (OUT / "examples_and_nan.json").write_text(json.dumps(extra, indent=1))
    print(json.dumps({"verdict_advance_rule": verdict}, indent=1))
    for k, v in claims.items():
        print(k, f"diff={v['mean_diff']:+.4f} CI[{v['boot_ci95'][0]:+.4f},{v['boot_ci95'][1]:+.4f}] "
                 f"p_holm={v['p_holm']:.3g} per_seed={[round(x,3) for x in v['per_seed_diff']]}")


if __name__ == "__main__":
    main()
