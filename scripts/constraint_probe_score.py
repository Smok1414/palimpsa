"""Pair-preserving analysis for the CPU gate. No model fitting or endpoint tuning."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

ARMS = ("query","trim","huber","source")
SEEDS = (201,302,403)


def read(path):
    return [json.loads(line) for line in path.read_text("utf8").splitlines()]


def mean(numbers):
    return float(np.mean(numbers))


def joint(rows, metric="exact"):
    pairs=defaultdict(dict)
    for r in rows:
        pairs[r["family"],r["pair"],r["world"]][r["task"]]=r[metric]
    assert all(set(v)=={0,1} for v in pairs.values())
    return {k:int(all(v.values())) for k,v in pairs.items()}


def detail(rows):
    return dict(n_questions=len(rows),first_token=mean([r["first"] for r in rows]),
                tf_token_acc=mean([v for r in rows for v in (r["first"],r["eos"])]),
                tf_nll=mean([r["nll"] for r in rows]),forced=mean([r["forced"] for r in rows]),
                free=mean([r["exact"] for r in rows]),joint=mean(list(joint(rows).values())),
                forced_joint=mean(list(joint(rows,"forced").values())))


def paired_gate(joints,families):
    # Resample families, then two-world dossiers; retain seeds and arms together.
    matrices=[]
    family_delta={}
    by_seed={}
    for family in families:
        keys=sorted(joints[family,201,"source"])
        cube=np.array([[ [joints[family,seed,arm][k] for k in keys]
                          for arm in ARMS] for seed in SEEDS])
        assert len(keys)%2==0 and all(k[:2]==p[:2] and (k[2],p[2])==(0,1)
                                      for k,p in zip(keys[::2],keys[1::2]))
        mats=cube.reshape(3,4,-1,2).mean(-1)
        matrices.append(mats)
        score=mats.mean(axis=(0,2))
        family_delta[family]=float(score[-1]-score[:-1].max())
        seed_scores=mats.mean(-1)
        by_seed[family]=(seed_scores[:,-1]-seed_scores[:,:-1].max(1)).tolist()
    rng=np.random.default_rng(43802)
    boots=[]
    for _ in range(2000):
        gaps=[]
        for f in rng.integers(len(families),size=len(families)):
            m=matrices[f]
            scores=m[:,:,rng.integers(m.shape[-1],size=m.shape[-1])].mean(axis=(0,2))
            gaps.append(scores[-1]-scores[:-1].max())
        boots.append(mean(gaps))
    return dict(family_delta=family_delta,seed_delta_by_family=by_seed,
                macro_delta=mean(list(family_delta.values())),
                paired_95_interval=np.quantile(boots,[.025,.975]).tolist(),
                leave_one_family_out={family:mean([v for k,v in family_delta.items() if k!=family])
                                      for family in families})


def analyze(out):
    metrics={}
    gates={}
    diagnoses={}
    for split in ("dev","endpoint"):
        for budget in ("primary","time"):
            joints={}
            store={}
            for seed in SEEDS:
                for arm in ARMS:
                    rows=read(out/f"{split}_{arm}_{seed}_{budget}.jsonl")
                    for fam in sorted({r["family"] for r in rows}):
                        family=[r for r in rows if r["family"]==fam]
                        for condition in ("one","clean","ambiguous","double","replace","all"):
                            part=[r for r in family if condition=="all" or r["scenario"]==condition]
                            store[f"{fam}/{seed}/{arm}/{condition}"]=detail(part)
                        unique=[r for r in family if r["scenario"]=="one"]
                        joints[fam,seed,arm]=joint(unique)
                        if arm=="source" and budget=="primary":
                            cnt=Counter(r["state"] for r in unique)
                            hits=sum(r["witness_hit"] for r in unique)
                            diagnoses[f"{split}/{fam}/{seed}"]=dict(n=len(unique),consistent=cnt[0],
                                repaired=cnt[1],fallback=cnt[2],source_span_hits=hits,
                                mean_displacement=mean([r["displacement"] for r in unique]),
                                single_field_joint=detail([r for r in unique if not r["multi"]])["joint"],
                                padded_field_joint=detail([r for r in unique if r["multi"]])["joint"])
            key=f"{split}/{budget}"
            metrics[key]=store
            families=sorted({k[0] for k in joints})
            gates[key]=paired_gate(joints,families)
    # Calibration compares each family-average seed-pooled strongest control to chance/ceiling.
    qualified={}
    for fam in ("ledger","messages"):
        s=metrics["dev/primary"]
        ctrl=max(mean([s[f"{fam}/{seed}/{arm}/one"]["joint"] for seed in SEEDS]) for arm in ARMS[:-1])
        dev=read(out/"dev_query_201_primary.jsonl")
        gold=defaultdict(dict)
        for r in dev:
            if r["family"]==fam and r["scenario"]=="one":
                gold[r["pair"],r["world"]][r["task"]]=r["gold"]
        fixed=Counter((d[0],d[1]) for d in gold.values()).most_common(1)[0][1]/len(gold)
        qualified[fam]=dict(strongest_control=ctrl,best_constant_pair=fixed,
                            in_range=.0625<ctrl<.95)
    clean={}
    for fam in ("register","scope"):
        s=metrics["endpoint/primary"]
        scores=[mean([s[f"{fam}/{seed}/{arm}/clean"]["joint"] for seed in SEEDS]) for arm in ARMS]
        clean[fam]=scores[-1]-max(scores[:-1])
    g=gates["endpoint/primary"]
    time_g=gates["endpoint/time"]
    checks=dict(dev=all(x["in_range"] for x in qualified.values()),
                family_margin=sum(x>=.05 for x in g["family_delta"].values())>=2,
                interval=g["paired_95_interval"][0]>0,
                seed_sign=all(x>0 for a in g["seed_delta_by_family"].values() for x in a),
                clean=min(clean.values())>=-.02,
                time_transfer=min(time_g["family_delta"].values())>0)
    interventions={}
    for seed in SEEDS:
        rows=read(out/f"endpoint_source_{seed}_primary.jsonl")
        orig={r["i"]:r for r in rows}
        other=read(out/f"swap_{seed}.jsonl")
        table={}
        for family in ("register","scope"):
            for cond in ("clean","one"):
                for task in (0,1):
                    part=[r for r in other if r["family"]==family and r["scenario"]==cond and r["task"]==task]
                    normal=[orig[r["i"]] for r in part]
                    table[f"{family}/{cond}/{task}"]={}
                    for state,subset in (("native",normal),("swapped",part)):
                        n=len(subset)
                        table[f"{family}/{cond}/{task}"][state]=dict(n=n,raw_correct=sum(r["raw"]==r["gold"] for r in subset),
                            wrong_to_right=sum(r["raw"]!=r["gold"] and r["first"] for r in subset),
                            right_to_wrong=sum(r["raw"]==r["gold"] and not r["first"] for r in subset),
                            free_correct=sum(r["exact"] for r in subset))
                    table[f"{family}/{cond}/{task}"]["verified_query_flip"]=sum(
                        x["raw"]==x["gold"] and y["raw"]!=y["gold"] for x,y in zip(normal,part))
        interventions[str(seed)]=table
    ev=read(out/"events.jsonl")
    summary=dict(verdict="GO for consideration" if all(checks.values()) else
                 ("INCONCLUSIVE: development floor or ceiling; stop" if not checks["dev"] else "STOP"),
                 checks=checks,dev_qualification=qualified,clean_delta=clean,gates=gates,
                 oracle=[r for r in ev if r["event"]=="oracle"],fits=[r for r in ev if r["event"]=="fit"],
                 duration_seconds=ev[-1]["elapsed_s"],device="CPU",gpu_hours=0,paid_usd=0,
                 temporal_diagnostics=diagnoses,interventions=interventions)
    for filename,obj in (("summary.json",summary),("metrics.json",metrics)):
        (out/filename).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")
