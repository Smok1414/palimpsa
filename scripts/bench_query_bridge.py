"""Test literal repeat-key cueing on fresh fixed-table layouts."""
import json
from collections import Counter, defaultdict

import numpy as np
import torch
from tokenizers import Tokenizer

import probe_query_suffix as probe
from palimpsa.loader import EOS_ID
from palimpsa.symbolic import match_len

pilot = probe.pilot
bench = pilot.bench
OUT = pilot.ROOT / "runs/local_10m/query_bridge"
SEED, PAIRS = 720481, 1000
PATHS = {"native":pilot.PARENT, "early_ell_2_5":pilot.PARENT.parent.parent/"S_1300_early_ell_layers_2_5/ckpt.pt",
         "base":pilot.PARENT.parent.parent/"B_1300/ckpt.pt"}
CUES = ("none","right_equals","wrong_equals","right_colon")


def make_cases(tok):
    cases = defaultdict(list)
    for i in range(PAIRS):
        pair = bench.make_pair(SEED,i)
        ref = pilot.switch.make_case(pair,"statement",tok)
        records = ref["prompt_a"].rsplit(";",1)[0]+";"
        parsed = bench.parse_records(ref["prompt_a"])
        keys = {side:parsed[ref[f"target_{side}"]][0] for side in "ab"}
        lengths = {key:len(tok.encode("\n"+key).ids) for key in keys.values()}
        if len(set(lengths.values())) != 1:
            continue
        for form,template in probe.FRESH_FORMS.items():
            for cue in CUES:
                item = ref.copy()
                for side,other in ("ab","ba"):
                    query = template.format(key=keys[side])
                    if cue != "none":
                        key = keys[other if cue == "wrong_equals" else side]
                        sign = ":" if cue=="right_colon" else "="
                        query += f"\n{key} {sign}"
                    item[f"prompt_{side}"] = records+query
                item["prompt_control"] = item["prompt_a"][len(records):]
                item.update(bench.tokenize_example(tok,item))
                for side,other in ("ab","ba"):
                    enc = tok.encode(item[f"prompt_{side}"])
                    for holder,which in (("target",side),("foil",other)):
                        pos = ref[f"target_{which}"]
                        pieces = records.split(";")
                        begin = sum(len(piece)+1 for piece in pieces[:pos])
                        char = begin + pieces[pos].rfind(" "+ref[f"gold_{which}"])+1
                        value = enc.char_to_token(char)+1
                        assert item[f"prompt_ids_{side}"][value] == ref[f"gold_id_{which}"]
                        item[f"{holder}_value_pos_{side}"] = value
                cases[form,cue].append(item)
    return cases


def ell_audit(rows,device):
    groups = defaultdict(list)
    for row in rows:
        for side in "ab":
            groups[len(row[f"prompt_ids_{side}"])].append((row,side))
    metrics = {k:Counter() for k in ("row_max","target","foil","tail_tokens")}
    for group in groups.values():
        for start in range(0,len(group),64):
            chunk = group[start:start+64]
            ids = torch.tensor([r[f"prompt_ids_{s}"] for r,s in chunk],device=device)
            for (row,side),last in zip(chunk,match_len(ids,None)[:,-1].tolist()):
                metrics["row_max"][max(last)] += 1
                metrics["target"][last[row[f"target_value_pos_{side}"]]] += 1
                metrics["foil"][last[row[f"foil_value_pos_{side}"]]] += 1
                metrics["tail_tokens"][str(row[f"prompt_ids_{side}"][-3:])] += 1
    return {k:dict(v) for k,v in metrics.items()}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(str(pilot.ROOT/"data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens = True
    cases = make_cases(tok)
    old_tables = {json.loads(line)["prompt_a"].rsplit(";",1)[0]
                  for line in (probe.SOURCE/"fresh.jsonl").read_text(encoding="utf8").splitlines()}
    new_tables = {x["prompt_a"].rsplit(";",1)[0] for x in cases["statement","none"]}
    n = len(new_tables)
    assert n == len(cases["statement","none"]) and old_tables.isdisjoint(new_tables)
    for form in probe.FRESH_FORMS:
        for right,wrong,colon in zip(*(cases[form,cue] for cue in CUES[1:])):
            for side in "ab":
                sizes = {len(row[f"prompt_ids_{side}"]) for row in (right,wrong,colon)}
                assert len(sizes)==1
    report = dict(device=device,pairs=n,generated=PAIRS,seed=SEED,forms=probe.FRESH_FORMS,
                  caveat="Experimenter supplies the lookup key; the initial question determines gold.",
                  ell={f"{form}_{cue}":ell_audit(rows,device) for (form,cue),rows in cases.items()},models={})
    with (OUT/"layouts.jsonl").open("w",encoding="utf8") as f:
        for (form,cue),rows in cases.items():
            for row in rows:
                fields = ("pair_id","candidates","cand_ids","gold_a","gold_b","prompt_a","prompt_b",
                          "target_value_pos_a","target_value_pos_b","foil_value_pos_a","foil_value_pos_b")
                f.write(json.dumps(dict(form=form,cue=cue,**{k:row[k] for k in fields}))+"\n")
    data, outcomes = {}, {}
    indices = np.random.default_rng(SEED+1).integers(n,size=(5000,n))
    for name,path in PATHS.items():
        model = pilot.load_checkpoint(path,device).eval()
        outcomes[name] = {}
        result = report["models"][name] = dict(checkpoint_sha256=pilot.file_hash(path),metrics={})
        for (form,cue),rows in cases.items():
            cand = np.array([row["cand_ids"] for row in rows])
            logits = np.stack([bench.candidate_scores(model,[row[f"prompt_ids_{s}"] for row in rows],cand,device,batch=32)
                               for s in "ab"],axis=1)
            assert np.isfinite(logits).all()
            data[f"{name}_{form}_{cue}"] = logits
            label = np.array([[row["candidates"].index(row[f"gold_{s}"]) for s in "ab"] for row in rows])
            pred = logits.argmax(axis=2)
            hits = pred==label
            foil = pred==label[:,::-1]
            outcomes[name][form,cue] = hits.all(axis=1)
            result["metrics"][f"{form}_{cue}"] = dict(pair=float(hits.all(1).mean()),individual=float(hits.mean()),
                                                       wrong_key_pair=float(foil.all(1).mean()))
        result["paired"] = {
            form:{v:probe.paired_mean(outcomes[name][form,"right_equals"].astype(int)-outcomes[name][form,v],indices)
                  for v in ("none","wrong_equals","right_colon")} for form in probe.FRESH_FORMS}
        del model
        print(f"Scored {name}",flush=True)
    report["models_pairwise_right_equals"] = {
        form:{name:probe.paired_mean(outcomes[name][form,"right_equals"].astype(int)-
                                     outcomes["native"][form,"right_equals"],indices)
              for name in ("early_ell_2_5","base")} for form in probe.FRESH_FORMS}
    np.savez_compressed(OUT/"logits.npz",**data)
    pilot.write_json(OUT/"summary.json",report)


if __name__ == "__main__":
    main()
