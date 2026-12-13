"""Compare verified v1.2 Kaggle results with prior checkpoints by fixed item ID."""
import argparse
import json
from pathlib import Path

import numpy as np

from kaggle_dialog_sft_v12 import OUT, PARENTS, SEED, data, pilot


def read(path):
    return json.loads(path.read_text("utf8"))


def contrast(a,b):
    if set(a)!=set(b):
        raise ValueError("Evaluation IDs differ")
    d=np.array([int(a[k])-int(b[k]) for k in sorted(a)])
    ix=np.random.default_rng(SEED).integers(len(d),size=(5000,len(d)))
    lo,hi=np.quantile(d[ix].mean(axis=1),[.025,.975])
    return {"n":len(d),"pp":100*float(d.mean()),"ci95_pp":[100*float(lo),100*float(hi)]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kaggle_summary",type=Path)
    p.add_argument("--reference",type=Path,default=OUT/"reference/summary.json")
    args=p.parse_args()
    kaggle=read(args.kaggle_summary)
    reference=read(args.reference) if args.reference.is_file() else {}
    original=read(data.OUT/"full/summary.json")
    output={}
    for arch,(_,sha) in PARENTS.items():
        source=kaggle[arch]
        assert source["native"]["checkpoint_sha256"]==sha
        previous=reference.get(arch,{}).get("v1",{})
        prev_predictions=original["checkpoints"][arch+"_sft"]["generation"]
        previous_generation=previous.get("generation",{}).copy()
        previous_generation["v1_external"]={
            category:{"results":{r["id"]:r["correct"] for r in prev_predictions if r["kind"]==category}}
            for category in ("instruction","math","code")
        }
        new=source["v12"]["generation"]
        report=output[arch]={"v12_minus_native":{},"v12_minus_v1":{},
                             "language_nll":{tag:s["language_nll"] for tag,s in source.items()},
                             "heldout_assistant_nll":{tag:s["heldout_assistant_nll"] for tag,s in source.items()}}
        if previous:
            report["language_nll"]["v1"]=previous["language_nll"]
            report["heldout_assistant_nll"]["v1"]=previous["heldout_assistant_nll"]
        for tag,comparison in (("native",source["native"]["generation"]),("v1",previous_generation)):
            for suite,rows in new.items():
                if suite not in comparison:
                    continue
                report[f"v12_minus_{tag}"][suite]={kind:contrast(row["results"],comparison[suite][kind]["results"])
                                                   for kind,row in rows.items()}
    output["syma_v12_minus_base_v12"]={
        suite:{kind:contrast(row["results"],kaggle["base"]["v12"]["generation"][suite][kind]["results"])
               for kind,row in rows.items()} for suite,rows in kaggle["syma"]["v12"]["generation"].items()}
    pilot.write_json(OUT/"paired_comparison.json",output)
    print(OUT/"paired_comparison.json")


if __name__=="__main__":
    main()
