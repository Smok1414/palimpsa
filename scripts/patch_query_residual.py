"""Swap post-block residuals at aligned key and final query positions in native SymA."""
import argparse
import json
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from tokenizers import Tokenizer

import probe_query_suffix as probe
from palimpsa.loader import EOS_ID
from palimpsa.symbolic import match_len

pilot = probe.pilot
OUT = pilot.ROOT / "runs/local_10m/query_residual_patch"
FORMS = ("statement", "question", "exact")
SITES = ("key", "answer")
GROUP_SITES = (*SITES, "suffix", "query")
CONDITIONS = ("table", "no_table", "same_key")
BOOTSTRAP_SEED = 690143


def input_groups(tok, rows, form):
    table, _, _ = probe.make_inputs(tok, rows, form, True)
    no_table, _, _ = probe.make_inputs(tok, rows, form, False)
    table_tokens = []
    for i, row in enumerate(rows):
        a, b = (row[f"prompt_{s}"].rsplit(";",1)[0] for s in "ab")
        assert a == b and row["gold_a"] != row["gold_b"]
        prefix = [EOS_ID] + tok.encode(a+";").ids
        table_tokens.append(len(prefix))
        for side, item in enumerate(table[2*i:2*i+2]):
            assert item[0][:table_tokens[i]] == prefix
            assert item[2] == row["cand_ids"]
            # The query token sequence is unchanged by removing records.
            assert item[0][table_tokens[i]:] == no_table[2*i+side][0][1:]
    swapped = []
    for i in range(0,len(table),2):
        a,b = table[i:i+2]
        x,y = a[0][a[3]], b[0][b[3]]
        assert a[3] != b[3] and x != y
        for ids,key,cand,gold_pos in (a,b):
            donor = ids.copy()
            donor[a[3]], donor[b[3]] = y,x
            assert all(pos < key for pos in (a[3],b[3]))
            swapped.append((donor,key,cand,gold_pos))
    for i,((ida,*_), (idb,*_)) in enumerate(zip(table[::2],table[1::2])):
        assert ida[:table_tokens[i]] == idb[:table_tokens[i]]
    return {"table":table,"no_table":no_table,"same_key":swapped}


def score_candidates(model, x, ell, candidates):
    return model(x,None,ell=ell,last_only=True)[:,0].gather(1,candidates)


def patch_hook(positions, source_rows, recipient_n):
    def patch(_block, _inputs, output):
        indices = torch.arange(recipient_n,device=output.device)
        values = output[source_rows[:, None], positions]
        patched = output.clone()
        patched[indices[:, None], positions] = values
        return patched
    return patch


@torch.no_grad()
def run_group(model, items, swapped, device, sites):
    # A and B are adjacent and both positions align within every pair.
    x = torch.tensor([item[0] for item in items],device=device)
    n, length = x.shape
    keys = torch.tensor([item[1] for item in items],device=device)
    candidates = torch.tensor([item[2] for item in items],device=device)
    assert (keys == keys[0]).all()
    timeline = torch.arange(length,device=device).expand(n,-1)
    # Find the query start from the length of the corresponding no-table prompt.
    query_start = length - items[0][4] + 1
    assert all(length - item[4] + 1 == query_start for item in items)
    assert 0 < query_start <= keys[0]
    key_locs = {"key":keys[:,None],"answer":timeline[:,-1:],
                "suffix":timeline[:,int(keys[0])+1:],"query":timeline[:,query_start:]}
    rows = torch.arange(n,device=device)
    ell = match_len(x,None,model.cfg.n_match)
    base = score_candidates(model,x,ell,candidates)
    run_input = x
    donors = rows ^ 1
    if swapped is not None:
        # Same queried key in the donor. Only the two record value tokens are swapped.
        alt = torch.tensor([item[0] for item in swapped],device=device)
        assert ((alt!=x).sum(dim=1)==2).all()
        run_input = torch.cat((x,alt),dim=0)
        donors = rows+n
    run_ell = ell if swapped is None else match_len(run_input,None,model.cfg.n_match)
    run_candidates = candidates if swapped is None else candidates.repeat(2,1)
    combined = base if swapped is None else score_candidates(model,run_input,run_ell,run_candidates)
    torch.testing.assert_close(combined[:n],base,rtol=0,atol=8e-5)
    effects, sham_max = [], 0.
    for block in model.blocks:
        layer = []
        for site in sites:
            positions = key_locs[site]
            # Sham copies the exact recipient vector with identical batching and hooks.
            for mode in ("sham","donor"):
                handle = block.register_forward_hook(patch_hook(positions,rows if mode=="sham" else donors,n))
                try:
                    output = score_candidates(model,run_input,run_ell,run_candidates)[:n]
                finally:
                    handle.remove()
                if mode=="sham":
                    sham_max = max(sham_max,float((base-output).abs().max()))
                    torch.testing.assert_close(output,base,rtol=0,atol=8e-5)
                    assert torch.equal(output.argmax(-1),base.argmax(-1))
            layer.append(output.cpu().numpy())
        effects.append(layer)
    # At the final answer position in the last block only the output head remains.
    np.testing.assert_allclose(effects[-1][SITES.index("answer")],combined[donors].cpu().numpy(),rtol=0,atol=8e-5)
    if "query" in sites:
        for site in ("query","suffix"):
            np.testing.assert_array_equal(effects[-1][sites.index(site)],effects[-1][sites.index("answer")])
    final_ell = ell[:,-1].amax(1)
    assert torch.isfinite(base).all()
    return base.cpu().numpy(), np.asarray(effects), final_ell.cpu().numpy(), sham_max


def score(model, data, keep, context, device, batch, sites=SITES):
    plain = data["table" if context=="same_key" else context]
    items = [(*item,len(short[0])) for item,short in zip(plain,data["no_table"])]
    n, layers = 2*len(keep), len(model.blocks)
    unpatched = np.empty((n,8),dtype=np.float32)
    patched = np.empty((layers,len(sites),n,8),dtype=np.float32)
    old_indices = np.array([[2*i,2*i+1] for i in keep]).ravel()
    where = defaultdict(list)
    for local, source in enumerate(old_indices):
        where[len(items[source][0]),items[source][1],items[source][4]].append(local)
    ell_out = np.empty(n,dtype=np.int8)
    worst_sham = 0.
    for group in where.values():
        assert len(group)%2==0
        for begin in range(0,len(group),batch):
            local = group[begin:begin+batch]
            assert all(a%2==0 and b==a+1 for a,b in zip(local[::2],local[1::2]))
            source_ix = old_indices[local]
            swapped = [data["same_key"][i] for i in source_ix] if context=="same_key" else None
            base, swaps, final_ell, sham = run_group(model,[items[i] for i in source_ix],swapped,device,sites)
            unpatched[local], patched[:,:,local], ell_out[local] = base,swaps,final_ell
            worst_sham = max(worst_sham,sham)
    assert np.isfinite(patched).all()
    return unpatched.reshape(-1,2,8),patched.reshape(layers,len(sites),-1,2,8),dict(Counter(map(int,ell_out))),worst_sham


def shift(base, new, labels):
    take = np.arange(len(labels))
    contrast = new.astype(np.float64) - base
    # Swap A toward v and B toward u, where u/v are A/B recipient gold values.
    a = contrast[take,0,labels[:,1]] - contrast[take,0,labels[:,0]]
    b = contrast[take,1,labels[:,0]] - contrast[take,1,labels[:,1]]
    return (a+b)/2


def interval(x, indices):
    return probe.paired_mean(x, indices)


def prediction_report(old,new,labels,indices):
    base,patched = old.argmax(-1),new.argmax(-1)
    ret_old,ret_new = (base==labels), (patched==labels)
    donor_old,donor_new = (base==labels[:,::-1]), (patched==labels[:,::-1])
    return dict(recipient_pair=float(ret_new.all(1).mean()), donor_pair=float(donor_new.all(1).mean()),
                recipient_top1=float(ret_new.mean()), donor_top1=float(donor_new.mean()),
                top1_changed=float((base!=patched).mean()),
                changed_to_donor=int((~donor_old & donor_new).sum()),
                old_recipient_became_donor=int((ret_old & donor_new).sum()),
                recipient_pair_delta=interval(ret_new.all(1).astype(int)-ret_old.all(1),indices),
                donor_pair_delta=interval(donor_new.all(1).astype(int)-donor_old.all(1),indices),
                donor_top1_delta=interval(donor_new.mean(1)-donor_old.mean(1),indices))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--grouped",action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    tag = "smoke" if args.smoke else "full"
    out = (OUT.with_name("query_residual_group_patch") if args.grouped else OUT) / tag
    patch_sites = GROUP_SITES if args.grouped else SITES
    contexts = ("same_key",) if args.grouped else CONDITIONS
    out.mkdir(parents=True,exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4 if device=="cpu" else 2)
    tok = Tokenizer.from_file(str(pilot.ROOT/"data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens = True
    source_summary = json.loads((probe.SOURCE/"summary.json").read_text(encoding="utf8"))
    assert pilot.file_hash(pilot.PARENT) == source_summary["parent_sha256"]
    assert pilot.file_hash(probe.SOURCE/"fresh.jsonl") == source_summary["holdouts"]["fresh"]["sha256"]
    rows = defaultdict(list)
    with (probe.SOURCE/"fresh.jsonl").open(encoding="utf8") as f:
        for line in f:
            obj = json.loads(line)
            rows[obj["form"]].append(obj)
    rows["exact"] = rows["statement"]
    data = {form:input_groups(tok,rows[form],form) for form in FORMS}
    lengths = []
    for i,row in enumerate(rows["statement"]):
        records = row["prompt_a"].rsplit(";",1)[0].split(";")
        keys = [records[row[f"target_{side}"]].strip().split(" = ")[0] for side in "ab"]
        lengths.append(tuple(len(tok.encode(" "+key).ids) for key in keys))
        for form,sets in data.items():
            for key,items in sets.items():
                a,b = items[2*i:2*i+2]
                assert (len(a[0]) == len(b[0]) and a[1]==b[1]) == (lengths[-1][0]==lengths[-1][1])
                assert a[2]==b[2]
    keep = [i for i,(a,b) in enumerate(lengths) if a==b]
    if args.smoke:
        keep = [keep[i] for i in np.linspace(0,len(keep)-1,8,dtype=int)]
    ids = np.array([rows["statement"][i]["pair_id"] for i in keep])
    np.testing.assert_array_equal(ids,keep)
    labels = np.array([[row["candidates"].index(row[f"gold_{s}"]) for s in "ab"]
                       for row in (rows["statement"][i] for i in keep)])
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(len(keep),size=(5000,len(keep)))
    n = len(keep)
    report = dict(device=device, seed=BOOTSTRAP_SEED, smoke=args.smoke, n=n,
                  source_pairs=len(lengths), key_bpe_lengths=dict(Counter(a for a,_ in (lengths[i] for i in keep))),
                  source_holdout_sha256=source_summary["holdouts"]["fresh"]["sha256"],
                  checkpoint_sha256=source_summary["parent_sha256"],forms={})
    archive = {"pair_ids":ids,"gold_candidate_indices":labels}
    reference_swaps = None
    if args.grouped:
        with np.load(OUT/tag/"logits.npz") as prior:
            np.testing.assert_array_equal(ids,prior["pair_ids"])
            reference_swaps = {form:prior[f"{form}_same_key_patched"] for form in FORMS}
    model = pilot.load_checkpoint(pilot.PARENT,device).eval()
    with np.load(probe.OUT/"logits.npz") as original:
        for form in FORMS:
            entry = report["forms"][form] = {}
            effects = {}
            for context in contexts:
                old,new,final_ell,sham = score(model,data[form],keep,context,device,32,patch_sites)
                if reference_swaps is not None:
                    np.testing.assert_allclose(new[:,:2],reference_swaps[form],rtol=0,atol=8e-5)
                    np.testing.assert_array_equal(new[:,:2].argmax(-1),reference_swaps[form].argmax(-1))
                    entry["single_site_max_diff"] = float(np.abs(new[:,:2]-reference_swaps[form]).max())
                assert form=="exact" or final_ell=={0:2*n}
                shadow = "table" if context=="same_key" else context
                ref = original[f"native_{form}_{shadow}"][keep,:,-1]
                np.testing.assert_allclose(old,ref,rtol=0,atol=8e-5)
                np.testing.assert_array_equal(old.argmax(-1),ref.argmax(-1))
                archive[f"{form}_{context}_unpatched"] = old
                archive[f"{form}_{context}_patched"] = new
                sites = {}
                for j,site in enumerate(patch_sites):
                    sites[site] = []
                    for i in range(len(model.blocks)):
                        patched = new[i,j]
                        gain = effects[context,site,i] = shift(old,patched,labels)
                        if site=="key" and i==len(model.blocks)-1:
                            np.testing.assert_allclose(patched,old,rtol=0,atol=8e-5)
                        sites[site].append(dict(layer=i+1,donor_logit_shift=interval(gain,indices),
                                                **prediction_report(old,patched,labels,indices)))
                entry[context] = dict(sham_max_abs_logit_diff=sham,
                                      baseline_max_abs_logit_diff=float(np.abs(old-ref).max()),
                                      final_ell_max=final_ell,
                                      baseline_recipient_pair=float((old.argmax(-1)==labels).all(1).mean()),
                                      baseline_donor_pair=float((old.argmax(-1)==labels[:,::-1]).all(1).mean()),
                                      layers=sites)
            if args.grouped:
                entry["query_minus_answer"] = [interval(effects["same_key","query",i]-effects["same_key","answer",i],indices)
                                               for i in range(len(model.blocks))]
            else:
                entry["table_minus_no_table"] = {
                    site:[interval(effects["table",site,i]-effects["no_table",site,i],indices)
                          for i in range(len(model.blocks))] for site in SITES}
            print(f"{form}: measured all sites, layers and controls",flush=True)
    report["seconds"] = time.monotonic()-start
    report["array_order"] = ["1-based layer (axis index + 1)",patch_sites,"table index","query A / B","candidate"]
    np.savez_compressed(out/"logits.npz",**archive)
    pilot.write_json(out/"summary.json",report)


if __name__ == "__main__":
    main()
