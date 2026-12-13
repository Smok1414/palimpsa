"""Run and evaluate paired native Base and SymA dialogue fine-tuning."""
import argparse
import io
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

import bench_1300_short as suite
import bench_binding_formats as formats
import dialog_sft_data as data
import pilot_lm_mix5 as pilot
from palimpsa.eval import load_checkpoint, val_loss
from palimpsa.model import lm_loss
from palimpsa.sampling import generate, repeated_tail
from palimpsa.train import param_groups

PARENTS={"base":data.ROOT/"runs/local_10m/B_1300/ckpt.pt","syma":pilot.PARENT}
LIMITS={"instruction":48,"math":192,"code":80}


def freeze(path,content):
    payload=(json.dumps(content,ensure_ascii=False,separators=(",",":"))+"\n").encode("utf8")
    if path.exists():
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)


def batches(rows,tok,context=data.CONTEXT,batch_size=16):
    encoded=[data.tokenize(tok,row,context=context) for row in rows]
    if any(row is None for row in encoded):
        raise ValueError("A training example does not fit the tokenization or context constraints")
    order=[]
    for start in range(0,len(encoded),64):
        order.extend(sorted(range(start,min(start+64,len(encoded))),key=lambda i:len(encoded[i][0])))
    result=[]
    for i in range(0,len(order),batch_size):
        group=[encoded[j] for j in order[i:i+batch_size]]
        length=8*math.ceil(max(len(seq)-1 for seq,_ in group)/8)
        x=torch.zeros((len(group),length),dtype=torch.int64)
        y=torch.full_like(x,-100)
        docs=torch.zeros_like(x)
        for j,(seq,prefix) in enumerate(group):
            x[j,:len(seq)-1]=torch.tensor(seq[:-1])
            docs[j,:len(seq)-1]=1
            docs[j,0]=0
            y[j,prefix:len(seq)-1]=torch.tensor(seq[prefix+1:])
            assert y[j,prefix:].ne(-100).any() and y[j,len(seq)-2]==0
        assert x.size(1)<=context
        result.append((x,y,docs))
    return order,result


def fit(arch,path,packed,design_sha,device,*,parent_path=None,row_weights=None):
    parent_path = PARENTS[arch] if parent_path is None else parent_path
    if path.exists():
        prior=torch.load(path,map_location="cpu",weights_only=True,mmap=True)["sft"]
        assert prior["design_sha256"]==design_sha and prior["parent_sha256"]==pilot.file_hash(parent_path)
        return prior
    t=time.monotonic()
    torch.manual_seed(data.SEED)
    model=load_checkpoint(parent_path,device).train()
    amp=device=="cuda"
    opt=torch.optim.AdamW(param_groups(model,.1),lr=1e-4,betas=(.9,.95))
    scale=torch.amp.GradScaler("cuda",init_scale=256.,enabled=amp)
    history=[]
    for step,(x,y,doc) in enumerate(packed):
        progress=max(0,step-7)/max(1,len(packed)-8)
        rate=1e-4*(step+1)/8 if step<8 else 1e-5+9e-5*(1+math.cos(math.pi*progress))/2
        for group in opt.param_groups:
            group["lr"]=rate
        weights = None if row_weights is None else row_weights[step]
        num = int(y.ne(-100).sum()) if weights is None else float((y.ne(-100).sum(1) * weights).sum())
        for attempt in range(6):
            opt.zero_grad(set_to_none=True)
            total=torch.zeros((),device=device)
            for micro,(inp,lab,ids) in enumerate(zip(x.split(4),y.split(4),doc.split(4))):
                weight=int(lab.ne(-100).sum())/num
                tensors=[z.to(device) for z in (inp,lab,ids)]
                with torch.autocast("cuda",dtype=torch.float16,enabled=amp):
                    logits=model(tensors[0],tensors[2])
                if weights is None:
                    loss=lm_loss(logits,tensors[1],z_loss=0)*weight
                else:
                    micro_weights = weights[micro*4:micro*4+len(inp)]
                    loss = sum(lm_loss(logits[mask], tensors[1][mask], z_loss=0)
                               * (float(category_weight) * int(lab[mask].ne(-100).sum()) / num)
                               for category_weight in micro_weights.unique()
                               for mask in [micro_weights == category_weight])
                scale.scale(loss).backward()
                total+=loss.detach()
                del logits,loss
            scale.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite loss on update {step+1}")
            if torch.isfinite(norm):
                scale.step(opt)
                scale.update()
                break
            if not amp or attempt==5:
                raise FloatingPointError(f"Invalid gradients on update {step+1}")
            scale.update(new_scale=scale.get_scale()/2)
        history.append(dict(step=step+1,loss=total.item(),lr=rate,overflow_retries=attempt))
        if step==0 or (step+1)%24==0 or step+1==len(packed):
            print(arch,history[-1],f"elapsed {time.monotonic()-t:.1f}s",flush=True)
    info=dict(design_sha256=design_sha,parent_sha256=pilot.file_hash(parent_path),training=history,
              train_seconds=time.monotonic()-t,peak_allocated=torch.cuda.max_memory_allocated() if amp else None)
    parent=torch.load(parent_path,map_location="cpu",weights_only=True,mmap=True)
    tmp=path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),config=parent["config"],step=parent["step"],sft=info),tmp)
    tmp.replace(path)
    return info


@torch.no_grad()
def greedy_batch(model, prompts, limit):
    """Batch unequal lengths without shifting the real context or its answer position."""
    device=next(model.parameters()).device
    positions=torch.tensor([len(p) for p in prompts],device=device)
    prompts_max=max(map(len,prompts))
    tokens=torch.zeros((len(prompts),prompts_max+limit+1),device=device,dtype=torch.long)
    row=torch.arange(len(prompts),device=device)
    for i,prompt in enumerate(prompts):
        tokens[i,1:len(prompt)+1]=torch.tensor(prompt,device=device)
    done=torch.zeros(len(prompts),device=device,dtype=torch.bool)
    sampled=[]
    def select_position(_module,_inputs,output):
        return output[row,positions,None]
    hook=model.norm_f.register_forward_hook(select_position)
    try:
        for t in range(limit):
            inputs=tokens[:,:prompts_max+t+1]
            docs=torch.zeros_like(inputs)
            docs[:,1:]=(inputs[:,:-1]==0).long().cumsum(1)
            with torch.autocast("cuda",dtype=torch.float16,enabled=device.type=="cuda"):
                logits=model(inputs,docs,last_only=True)[:,0]
            nxt=torch.where(done,0,logits.argmax(-1))
            sampled.append(nxt)
            positions+=1
            tokens[row,positions]=nxt
            done|=nxt==0
            if bool(done.all()):
                break
    finally:
        hook.remove()
    return [p[:p.index(0)] if 0 in p else p for p in torch.stack(sampled,dim=1).tolist()]


def generation(model,tok,rows,smoke):
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        prompt=tok.encode(data.fmt_prompt(row["prompt"])).ids
        groups[row["kind"]].append((i,prompt))
    results={}
    for kind,group in groups.items():
        group.sort(key=lambda item:len(item[1]))
        check=[p for _,p in group[:2]]
        for i,prompt in enumerate(check):
            assert greedy_batch(model,check,8)[i]==generate(model,[prompt],max_new=8,temperature=0)[0]
        for start in range(0,len(group),16):
            mini=group[start:start+16]
            limit=6 if smoke else LIMITS[kind]
            for (i,_),response in zip(mini,greedy_batch(model,[p for _,p in mini],limit)):
                output=tok.decode(response)
                results[i]=dict(id=rows[i]["id"],kind=kind,text=output,tokens=response,correct=data.score(rows[i],output),
                                tail_repeat=repeated_tail(response),hit_token_limit=len(response)==limit)
    return [results[i] for i in range(len(rows))]


def common_data(smoke):
    old=json.loads((suite.OUT/"summary.json").read_text("utf8"))
    data_by_task,manifest={},{}
    for name in suite.BENCHMARKS:
        suffix="jsonl" if name=="arithmark3" else "parquet"
        raw=(suite.DATA/f"1300_{name}.{suffix}").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==old["datasets"][name]["sha256"]
        rows=[json.loads(line) for line in raw.splitlines()] if suffix=="jsonl" else pq.read_table(io.BytesIO(raw)).to_pylist()
        ids=sorted(random.Random(f"{data.SEED}-{name}").sample(range(len(rows)),4 if smoke else min(128,len(rows))))
        data_by_task[name]=suite.make_cases(name,[rows[i] for i in ids])
        manifest[name]=dict(source_sha256=old["datasets"][name]["sha256"],source_indices=ids)
    return data_by_task,manifest


def collect(out,paths,refs,test,tok,common,binding,device,smoke):
    report=dict(checkpoints={},summary={},contrasts={})
    for label,path in paths.items():
        measures=out/f"{label}_eval.json"
        sha=pilot.file_hash(path)
        if measures.exists():
            m=json.loads(measures.read_text("utf8"))
            assert m["sha256"]==sha and m["design_sha256"]==refs
        else:
            m=dict(sha256=sha,design_sha256=refs,broad={})
        model=load_checkpoint(path,device).eval()
        if "generation" not in m:
            m["generation"]=generation(model,tok,test,smoke)
            pilot.write_json(measures,m)
        print(label,"generation",Counter((r["kind"],r["correct"]) for r in m["generation"]),flush=True)
        if "validation" not in m:
            m["validation"]=val_loss(model,data.ROOT/"data/tokens",batch=2,max_windows=2 if smoke else 256,
                                      device=device,amp=device=="cuda")
            pilot.write_json(measures,m)
        for name,cases in common.items():
            if name not in m["broad"]:
                metrics,rows=suite.evaluate(model,tok,name,cases,device,batch=8)
                m["broad"][name]=dict(metrics=metrics,outcomes=rows)
                pilot.write_json(measures,m)
        if "binding" not in m:
            rows=binding
            ids=np.array([r["cand_ids"] for r in rows])
            a,b=[formats.bench.candidate_scores(model,[r[f"prompt_ids_{s}"] for r in rows],ids,device)
                 for s in "ab"]
            m["binding"]={k:v for k,v in formats.bench.pair_metrics(a,b,rows).items() if not k.startswith("_")}
            pilot.write_json(measures,m)
        del model
        if device=="cuda":
            torch.cuda.empty_cache()
        report["checkpoints"][label]=m
        report["summary"][label]=dict(generation={kind:dict(n=len(v),correct=sum(x["correct"] for x in v),
                                    accuracy=float(np.mean([x["correct"] for x in v])),
                                    mean_repeat=float(np.mean([x["tail_repeat"] for x in v])))
                                    for kind in LIMITS
                                    for v in [[x for x in m["generation"] if x["kind"]==kind]]},
                       validation=m["validation"],broad={k:v["metrics"] for k,v in m["broad"].items()},
                       binding=m["binding"])
        stats=report["summary"][label]["generation"]
        report["summary"][label]["generation_macro"]=sum(row["accuracy"] for row in stats.values())/len(stats)
        pilot.write_json(out/"summary.json",report)
        print(label,"all evaluations finished",flush=True)
    for a,b in (("base_sft","base_native"),("syma_sft","syma_native"),("syma_sft","base_sft")):
        compare={}
        boot=[]
        rng=np.random.default_rng(data.SEED)
        for kind in LIMITS:
            x,y=[[r for r in report["checkpoints"][name]["generation"] if r["kind"]==kind] for name in (a,b)]
            assert [r["id"] for r in x]==[r["id"] for r in y]
            delta=np.array([int(u["correct"])-int(v["correct"]) for u,v in zip(x,y)])
            ix=rng.integers(len(delta),size=(5000,len(delta)))
            sampled=100*delta[ix].mean(1)
            boot.append(sampled)
            compare[kind]=dict(pp=100*float(delta.mean()),ci95_pp=np.quantile(sampled,[.025,.975]).tolist())
        compare["macro"]=dict(pp=float(np.mean([row["pp"] for row in compare.values()])),
                              ci95_pp=np.quantile(np.mean(boot,axis=0),[.025,.975]).tolist())
        report["contrasts"][f"{a}-{b}"]=compare
    pilot.write_json(out/"summary.json",report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--prepare",action="store_true")
    args=p.parse_args()
    out=data.OUT/("smoke" if args.smoke else "full")
    out.mkdir(parents=True,exist_ok=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    tok=Tokenizer.from_file(str(data.ROOT/"data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens=True
    train,test=data.build(tok)
    if args.smoke:
        train=train[:32]
        test=[next(r for r in test if r["kind"]==kind) for kind in LIMITS]
    order,packed=batches(train,tok)
    common,manifest=common_data(args.smoke)
    binding=[formats.make_case(formats.bench.make_pair(157631,i),"new","==",tok)
             for i in range(16 if args.smoke else 128)]
    assert data.code_score("def f(a, b):\n    return a + b",[[1,2,3]])
    for invalid in ("import os","def f(a, b):\n    return abs(a)", "def f(a, b):\n    return a if 1 else a.__class__"):
        assert not data.code_score(invalid,[[1,2,1]])
    roles=dict(train=train,test=test,train_order=order)
    freeze(out/"splits.json",roles)
    design=dict(smoke=args.smoke,seed=data.SEED,device=device,
                hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU",
                parent_sha256={k:pilot.file_hash(v) for k,v in PARENTS.items()},
                protocol_sha256=pilot.file_hash(data.OUT/"protocol.md"),
                splits_sha256=pilot.file_hash(out/"splits.json"),
                source_sha256={p.name:pilot.file_hash(p) for p in sorted(data.SOURCE.iterdir()) if p.is_file()},
                source_revisions={"oasst1":"fdf72ae0827c1cda404aff25b6603abec9e3399b",
                                  "gsm8k":"3101c7d5072418e28b9008a6636bde82a006892c"},
                train_counts=dict(Counter(r["kind"] for r in train)),test_counts=dict(Counter(r["kind"] for r in test)),
                padded_tokens=sum(x.numel() for x,_,_ in packed),
                assistant_tokens=sum(int(y.ne(-100).sum()) for _,y,_ in packed),steps=len(packed),broad=manifest)
    freeze(out/"design.json",design)
    print(out.name, {k:design[k] for k in ("hardware","steps","padded_tokens","assistant_tokens","train_counts","test_counts")},flush=True)
    if args.prepare:
        return
    paths={}
    for a in PARENTS:
        paths[f"{a}_native"]=PARENTS[a]
        paths[f"{a}_sft"]=out/f"{a}_sft.pt"
    design_sha=pilot.file_hash(out/"design.json")
    train_results={a:fit(a,paths[f"{a}_sft"],packed,design_sha,device) for a in PARENTS}
    pilot.write_json(out/"training.json",train_results)
    collect(out,paths,design_sha,test,tok,common,binding,device,args.smoke)
    assert all(pilot.file_hash(PARENTS[k])==v for k,v in design["parent_sha256"].items())


if __name__=="__main__":
    main()
