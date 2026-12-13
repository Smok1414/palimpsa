"""HS-1 Q1/Q2 data qualification artifacts (04 sec.4 / 05 sec.4).

- Oracle (tokens-only) checked on EVERY world of confirmatory + pilot + dev sets.
- Shortcut table on the updated stratum of state_gated (first-occurrence must be 0).
- Contamination: scoped exact check -- eval/pilot/dev x-hashes vs the first
  20000 confirmatory stream draws per seed (State, seeds 1-5) and first 5000
  (Copy/VB, seeds 1-5), plus pilot streams seeds 901-903 first 20000 (State).
  Full-stream (204800/seed) enumeration is NOT claimed; world-space argument and
  disjoint seed bases are recorded as the residual evidence (auditor H4).
Writes runs/hs1_qual/data_qualification.json.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import hs1_data as h1
from scripts import p1e_data as p1e


def xhash(ex):
    return hashlib.sha256(json.dumps(ex["x"]).encode()).hexdigest()


def all_worlds(sets):
    for name, cell in sets.items():
        for it in cell["items"]:
            for ex in (it if cell["kind"] == "pair" else [it]):
                yield name, ex


def main():
    conf = h1.build_eval_sets_hs1()
    pilot = h1.build_pilot_eval_sets_hs1()
    dev = h1.build_dev_eval_sets_hs1()
    oracle_checked = 0
    for sets in (conf, pilot, dev):
        for _name, ex in all_worlds(sets):
            if ex["task"] == "copy":
                assert p1e.oracle_copy_continuation(ex["x"][:ex["prefix_len"]]) == ex["gold_continuation"]
            else:
                assert h1.oracle_binding_hs1(ex["x"][:-1]) == ex["gold"]
                if ex["task"] == "state":
                    cand, gold, upd = h1.parse_candidates_hs1(ex["x"][:-1])
                    assert cand == ex["candidates"] and gold == ex["gold"] and upd == ex["qkey_updated"]
            oracle_checked += 1
    # shortcut table on updated stratum (state_gated worlds with qkey_updated)
    upd_exs = [ex for _n, ex in all_worlds(conf) if _n == "state_gated" and ex.get("qkey_updated")]
    strategies = {}
    names = list(p1e.binding_baseline_predictions(upd_exs[0]).keys())
    for nm in names:
        strategies[nm] = sum(p1e.binding_baseline_predictions(ex)[nm] == ex["gold"] for ex in upd_exs) / len(upd_exs)
    # contamination (scoped, see docstring)
    eval_hashes = {xhash(ex) for sets in (conf, pilot, dev) for _n, ex in all_worlds(sets)}
    overlap = 0
    checked = 0
    for seed in (1, 2, 3, 4, 5):
        for task, ndraw in (("state", 20000), ("copy", 5000), ("vb", 5000)):
            rng = h1.stream_rng_hs1(task, seed)
            for _ in range(ndraw):
                ex = h1.train_example_hs1(rng, task)
                checked += 1
                if xhash(ex) in eval_hashes:
                    overlap += 1
    for seed in (901, 902, 903):
        rng = h1.pilot_stream_rng_hs1("state", seed)
        for _ in range(20000):
            ex = h1.gen_state_hs1(rng, k=rng.choice(p1e.STATE_TRAIN_K),
                                  n_updates=rng.choice(p1e.STATE_TRAIN_UPDATES),
                                  filler=rng.choice(p1e.STATE_TRAIN_FILLER))
            checked += 1
            if xhash(ex) in eval_hashes:
                overlap += 1
    # pilot/dev/confirmatory pairwise disjointness of eval world sets
    def hashes(sets):
        return {xhash(ex) for _n, ex in all_worlds(sets)}
    hc, hp, hd = hashes(conf), hashes(pilot), hashes(dev)
    res = {
        "oracle_checked_worlds": oracle_checked,
        "oracle_all_pass": True,
        "updated_worlds_in_gated": len(upd_exs),
        "shortcut_table_updated_stratum": strategies,
        "first_occurrence_updated": strategies.get("first_occurrence_qkey"),
        "contamination_overlap_scoped": overlap,
        "contamination_draws_checked": checked,
        "contamination_scope": "confirmatory seeds1-5: state first20000/seed, copy/vb first5000/seed; pilot seeds901-903 state first20000/seed; vs confirmatory+pilot+dev eval hashes. Full 204800/seed enumeration NOT performed (scoped claim).",
        "eval_disjoint_conf_pilot": len(hc & hp),
        "eval_disjoint_conf_dev": len(hc & hd),
        "eval_disjoint_pilot_dev": len(hp & hd),
        "eval_hash_confirmatory_metadata_v2": h1.eval_set_hash_hs1(conf),
        "updated_fraction_gated": h1.updated_fraction(conf, "state_gated"),
    }
    out = Path("runs/hs1_qual/data_qualification.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
