"""Probe eight fixed candidate IDs along complete causal query-switch forwards."""
import json
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from tokenizers import Tokenizer

import pilot_lm_mix5 as pilot
from pilot_lm_mix5_answer8 import FRESH_FORMS
from palimpsa.loader import EOS_ID
from palimpsa.symbolic import match_len

SOURCE = pilot.ROOT / "runs/local_10m/lm_mix5_answer8/full"
OUT = pilot.ROOT / "runs/local_10m/query_suffix_probe"
FORMS = {**FRESH_FORMS, "short_is": " The value associated with {key} is",
         "exact": " {key} ="}
PATHS = {"native": pilot.PARENT, "control": pilot.OUT / "full/control.pt",
         "answer8": SOURCE / "answer8.pt"}


def make_inputs(tok, source, form, with_records):
    before_key, suffix = FORMS[form].split("{key}")
    items, metadata = [], []
    for row in source:
        for side in "ab":
            original, _, _ = row[f"prompt_{side}"].rpartition(";")
            name, gold = original.split(";")[row[f"target_{side}"]].strip().split(" = ")
            assert gold == row[f"gold_{side}"]
            prefix = original + ";" if with_records else ""
            key_prefix = prefix + before_key + name
            prompt = key_prefix + suffix
            if with_records and form in FRESH_FORMS:
                assert prompt == row[f"prompt_{side}"]
            key_ids, full = tok.encode(key_prefix).ids, tok.encode(prompt)
            assert full.ids[:len(key_ids)] == key_ids
            if form in FRESH_FORMS:
                assert len(full.ids) - len(key_ids) == row[f"distance_{side}"]
            if form == "short_is":
                assert full.ids[len(key_ids):] == tok.encode(" is").ids and len(full.ids) == len(key_ids) + 1
            boundaries = []
            for i in range(len(key_ids)-1, len(full.ids)):
                text_prefix = prompt[:full.offsets[i][1]]
                candidate_enc = tok.encode_batch([text_prefix + " " + c for c in row["candidates"]])
                boundaries.append(all(enc.ids == full.ids[:i+1] + [candidate]
                                      for enc,candidate in zip(candidate_enc, row["cand_ids"])))
            assert boundaries[-1]
            value_index = None
            if with_records:
                target_record = original.split(";")[row[f"target_{side}"]]
                # Character start is found inside the addressed record, even if another key shares text.
                prior = original.split(";")[:row[f"target_{side}"]]
                char_start = sum(len(r) + 1 for r in prior) + target_record.rfind(" " + gold) + 1
                pos = full.char_to_token(char_start)
                assert full.ids[pos] == row["cand_ids"][row["candidates"].index(gold)]
                value_index = pos + 1  # BOS/EOS sentinel
            items.append(([EOS_ID] + full.ids, len(key_ids), row["cand_ids"], value_index))
            metadata.append((full.tokens[len(key_ids):], boundaries))
    suffixes = {tuple(tokens) for tokens, _ in metadata}
    assert len(suffixes) == 1
    steps = ["key", *next(iter(suffixes))]
    return items, steps, np.array([b for _, b in metadata])


@torch.no_grad()
def score(model, items, device, steps):
    groups = defaultdict(list)
    for i,(ids, _, _, _) in enumerate(items):
        groups[len(ids)].append(i)
    scores = np.empty((len(items), steps, 8), dtype=np.float32)
    ell_max = np.empty((len(items),steps), dtype=np.int8)
    gold_ell = np.full_like(ell_max,-1)
    for group in groups.values():
        for begin in range(0, len(group), 16):
            selection = group[begin:begin+16]
            ids, key_end, candidates, value = zip(*(items[i] for i in selection))
            x = torch.tensor(ids,device=device)
            ix = torch.arange(len(selection),device=device)
            positions = torch.tensor(key_end,device=device)[:,None] + torch.arange(steps,device=device)
            chosen = torch.tensor(candidates,device=device)
            ell = match_len(x, None, model.cfg.n_match)
            rows = ell[ix[:,None], positions]
            ell_max[selection] = rows.amax(-1).cpu().numpy()
            if value[0] is not None:
                target = torch.tensor(value,device=device)[:,None,None].expand(-1,steps,1)
                gold_ell[selection] = rows.gather(2,target).squeeze(-1).cpu().numpy()
            full = model(x, None, ell=ell, last_only=False)
            scores[selection] = full[ix[:,None], positions].gather(2,chosen[:,None,:].expand(-1,steps,-1)).cpu().numpy()
    assert np.isfinite(scores).all()
    n = len(items)//2
    return scores.reshape(n,2,steps,8), ell_max, gold_ell


def verify_causal_probe(model, items, scores, device):
    indices = np.linspace(0, len(items)-1, 8, dtype=int)
    flattened = scores.reshape(len(items), scores.shape[2], 8)
    max_diff = 0.0
    for step in range(scores.shape[2]):
        prompts = [items[i][0][:items[i][1]+step+1] for i in indices]
        candidates = np.array([items[i][2] for i in indices])
        sliced = pilot.bench.candidate_scores(model,prompts,candidates,device)
        old = flattened[indices,step]
        np.testing.assert_allclose(sliced, old, rtol=0, atol=8e-5)
        max_diff = max(max_diff,float(np.abs(sliced-old).max()))
    return max_diff


def metrics(scores, labels):
    top = scores.argmax(-1)
    hit = top == labels[:,:,None]
    ids = np.arange(len(scores))
    d = (scores[ids,:,:,labels[:,0]] - scores[ids,:,:,labels[:,1]]).astype(np.float64)
    signal = (d[:,0]-d[:,1])/2
    common = (d[:,0]+d[:,1])/2
    steps = []
    for j in range(scores.shape[2]):
        by_query = top[:,:,j]
        steps.append(dict(pair=float(hit[:,:,j].all(1).mean()), individual=float(hit[:,:,j].mean()),
                          changed_between_keys=float((by_query[:,0]!=by_query[:,1]).mean()),
                          changed_since_key=float((by_query!=top[:,:,0]).mean()),
                          changed_since_previous=float((by_query!=top[:,:,max(0,j-1)]).mean()),
                          both_correct_among_two=float(((d[:,0,j]>0)&(d[:,1,j]<0)).mean()),
                          signal_positive=float((signal[:,j]>0).mean()), signal_mean=float(signal[:,j].mean()),
                          signal_median=float(np.median(signal[:,j])), common_mean=float(common[:,j].mean()),
                          common_abs_median=float(np.median(np.abs(common[:,j])))))
    return steps, signal


def paired_mean(delta, indices):
    lo, hi = np.quantile(delta[indices].mean(axis=1),[.025,.975])
    return dict(mean=float(delta.mean()), ci95=[float(lo),float(hi)])


def main():
    begin = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    ref = json.loads((SOURCE/"summary.json").read_text(encoding="utf8"))
    assert pilot.file_hash(SOURCE/"fresh.jsonl") == ref["holdouts"]["fresh"]["sha256"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4 if device == "cpu" else 2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = Tokenizer.from_file(str(pilot.ROOT/"data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens = True
    rows = defaultdict(list)
    with (SOURCE/"fresh.jsonl").open(encoding="utf8") as f:
        for line in f:
            ex = json.loads(line)
            rows[ex["form"]].append(ex)
    n = ref["n"]
    for form, values in rows.items():
        assert [v["pair_id"] for v in values] == list(range(n))
    for a,b in zip(rows["statement"],rows["question"]):
        for k in ("candidates","cand_ids","target_a","target_b","gold_a","gold_b"):
            assert a[k] == b[k]
    base = rows["statement"]
    labels = np.array([[r["candidates"].index(r[f"gold_{s}"]) for s in "ab"] for r in base])
    inputs = {(form, context):make_inputs(tok,rows.get(form,base),form,context=="table")
              for form in FORMS for context in ("table","no_table")}
    report = dict(device=device, pairs=n, source_holdout_sha256=pilot.file_hash(SOURCE/"fresh.jsonl"),
                  templates=FORMS, models={}, columns=["pair_id","query A/B","token position","candidate index"],
                  positions={}, final_reference_max_diff={}, causal_prefix_max_diff={})
    report["positions"] = {form:{ctx:dict(labels=steps,boundary_ok=b.sum(0).tolist(),total=len(b))
                                 for (f,ctx),(_,steps,b) in inputs.items() if f==form} for form in FORMS}
    indices = np.random.default_rng(840927).integers(n,size=(4000,n))
    raw = {}
    with np.load(SOURCE/"logits.npz") as prior:
        for model_name,path in PATHS.items():
            assert pilot.file_hash(path)==ref["measurements"][model_name]["checkpoint_sha256"]
            model = pilot.load_checkpoint(path,device).eval()
            model_report = report["models"][model_name] = {}
            for form in FORMS:
                results, signals = {}, {}
                for ctx in ("table","no_table"):
                    items,steps,_ = inputs[form,ctx]
                    scores,ell_max,gold_ell = score(model,items,device,len(steps))
                    raw[f"{model_name}_{form}_{ctx}"] = scores
                    results[ctx],signals[ctx] = metrics(scores,labels)
                    for j,row in enumerate(results[ctx]):
                        row["ell_row_max"] = dict(Counter(map(int,ell_max[:,j])))
                        if ctx == "table":
                            row["gold_value_ell"] = dict(Counter(map(int,gold_ell[:,j])))
                    if ctx == "table" and form in FRESH_FORMS:
                        old = prior[f"{model_name}_fresh_{form}"]
                        np.testing.assert_allclose(scores[:,:,-1],old,rtol=0,atol=8e-5)
                        np.testing.assert_array_equal(scores[:,:,-1].argmax(-1),old.argmax(-1))
                        report["final_reference_max_diff"][f"{model_name}_{form}"] = float(np.abs(scores[:,:,-1]-old).max())
                    if form in FRESH_FORMS or form=="short_is":
                        report["causal_prefix_max_diff"][f"{model_name}_{form}_{ctx}"] = verify_causal_probe(
                            model,items,scores,device)
                excess = signals["table"] - signals["no_table"]
                model_report[form] = {**results, "table_minus_no_table_signal":
                    [paired_mean(excess[:,j],indices) for j in range(len(steps))],
                    "table_signal_end_minus_key":paired_mean(signals["table"][:,-1]-signals["table"][:,0],indices),
                    "excess_end_minus_key":paired_mean(excess[:,-1]-excess[:,0],indices)}
            del model
            print(f"Scored and verified {model_name}",flush=True)
    np.savez_compressed(OUT/"logits.npz",**raw)
    report["seconds"] = time.monotonic()-begin
    pilot.write_json(OUT/"summary.json",report)


if __name__ == "__main__":
    main()
