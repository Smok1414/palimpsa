"""Frozen CPU gate for the Single-Source Constraint Repair reader."""
import argparse
import hashlib
import io
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from palimpsa.eval import load_checkpoint
from scripts.constraint_probe_data import FAMILIES, make_data
from scripts.constraint_probe_model import ARMS, Encoder, Examples, Reader

CHECKPOINT = ROOT / "runs/local_10m/B_d435/ckpt.pt"
TOKENIZER = ROOT / "data/tokenizer/tokenizer.json"
PLAN = ROOT / "docs/architecture_discovery/11_EXPERIMENT_PLAN.md"
SEEDS = (201,302,403)
SIZES = {"train":512, "dev":64, "endpoint":256}
BATCH = 32
UPDATES = 256


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def save(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def iso_log(out,event,**fields):
    rec=dict(event=event, **fields)
    print(json.dumps(rec),flush=True)
    with (out/"events.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(rec)+"\n")


def freeze(out):
    out.mkdir(parents=True,exist_ok=False)
    artifacts=[PLAN,CHECKPOINT,TOKENIZER,*sorted((ROOT/"scripts").glob("constraint_probe_*.py"))]
    sets={}
    for i,(split,families) in enumerate(FAMILIES.items()):
        rows=[]
        for j,family in enumerate(families):
            rows+=make_data(split,family,SIZES[split],65021+100*i+j)
        sets[split]=rows
        path=out/(split+".jsonl")
        path.write_text("".join(json.dumps(row)+"\n" for row in rows),encoding="utf8")
        artifacts.append(path)
    for a,b in (("train","dev"),("train","endpoint"),("dev","endpoint")):
        assert not {r["text"] for r in sets[a]} & {r["text"] for r in sets[b]}
    cfg=dict(device="cpu",threads=4,torch=torch.__version__,python=platform.python_version(),
             checkpoint=str(CHECKPOINT.relative_to(ROOT)),block="1 of 6",features="token RMS epsilon 1e-6, fp16 cache, fp32 fit",
             window="all visible prefix tokens",arms=ARMS,dimensions=8,seeds=SEEDS,
             lr=.008,optimizer="AdamW, weight decay 0.01",batch=BATCH,steps=UPDATES,
             max_fit_wall_s=600,max_fit_process_cpu_s=600,stop="EOS",greedy_cap=8,
             pairs_per_family=SIZES,templates=FAMILIES,choices="0,1,2,3 on unique/clean, ? also permitted on ambiguous/double",
             timing="save every 4 updates; use last checkpoint within shortest actual fit wall time per seed",
             tuning="fixed before any scores; no dev sweeps",
             development="joint answer+source per world, unique cases; random independent four-way joint 1/16; constant-pair sensitivity also reported",
             fingerprint={str(path.relative_to(ROOT)):digest(path) for path in artifacts})
    save(out/"freeze.json",cfg)
    return sets


def oracle_check(rows):
    correct=total=0
    for row in rows:
        if row["scenario"]!="one" or row["task"]!=0:
            continue
        # Oracle intervals are singletons supplied only to this reference.
        values=row["values"]
        repairs=[]
        for i in range(len(values)):
            keep={v for k,v in enumerate(values) if k!=i}
            if len(keep)==1:
                repairs.append((i,keep.pop()))
        correct+=repairs==[(row["culprit"],int(row["answer"]))]
        total+=1
    return dict(n=total,correct=correct)


def fit(out,arm,seed,data,vocab):
    torch.manual_seed(seed)
    model=Reader(arm)
    opt=torch.optim.AdamW(model.parameters(),lr=.008)
    rng=torch.Generator().manual_seed(seed+9701)
    start=time.monotonic()
    cpu=time.process_time()
    snapshots=[]
    for step in range(1,UPDATES+1):
        idx=torch.randint(len(data.rows),(BATCH,),generator=rng)
        suffix=torch.randint(2,(BATCH,),generator=rng)
        x,ln=data.batch(idx,suffix)
        target=torch.where(suffix.bool(),0,data.y[idx])
        h,_,_,_=model(x,ln)
        loss=F.cross_entropy(model.logits(h,vocab),target)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite probe loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        elapsed=time.monotonic()-start
        cpu_used=time.process_time()-cpu
        limit=(elapsed>=600 or cpu_used>=600)
        if step%4==0 or limit or step==1:
            snapshots.append(dict(step=step,seconds=elapsed,cpu=cpu_used,loss=loss.item(),
                                  model={k:v.detach().clone() for k,v in model.state_dict().items()}))
        if limit:
            break
    path=out/f"{arm}_{seed}.pt"
    tmp=path.with_suffix(".pt.tmp")
    torch.save(snapshots,tmp)
    tmp.replace(path)
    last=snapshots[-1]
    iso_log(out,"fit",arm=arm,seed=seed,**{k:v for k,v in last.items() if k!="model"},
            examples_s=BATCH*step/elapsed,parameters=sum(p.numel() for p in model.parameters()))
    return snapshots


@torch.no_grad()
def extend(encoder,data,indices,histories,cache):
    # All cached suffix vectors come from a causal Base prefix ending at that
    # emitted token. Gold continuations are never used to choose a token.
    missing=[]
    for i,hist in zip(indices,histories):
        key=(i,tuple(hist))
        if key not in cache:
            missing.append((key,data.ids[i]+hist))
    if missing:
        x=encoder.features([seq for _,seq in missing])
        for j,(key,seq) in enumerate(missing):
            cache[key]=x[j,len(seq)-1].clone()
    lengths=torch.tensor([len(data.ids[i])+len(hist) for i,hist in zip(indices,histories)])
    x=torch.zeros(len(indices),int(lengths.max()),data.x.shape[-1],dtype=torch.float16)
    for j,(i,hist) in enumerate(zip(indices,histories)):
        n=len(data.ids[i])
        x[j,:n]=data.x[i,:n]
        for t in range(1,len(hist)+1):
            x[j,n+t-1]=cache[(i,tuple(hist[:t]))]
    return x.float(),lengths


@torch.no_grad()
def evaluate(encoder,data,vocab,model,indexes,swap=False):
    head=vocab @ model.out.weight
    choices=[encoder.tok.encode(str(i),add_special_tokens=False).ids[0] for i in range(4)]
    unsure=encoder.tok.encode("?",add_special_tokens=False).ids[0]
    cache={}
    records=[]
    t0=time.monotonic()
    for start in range(0,len(indexes),48):
        batch=indexes[start:start+48]
        idx=torch.tensor(batch)
        x,ln=data.batch(idx,0)
        override=None
        if swap:
            # Each group is [world0 answer, world0 source, world1 answer, world1 source].
            peer=idx ^ 2
            other,plen=data.batch(peer,0)
            override=model.writer(other[torch.arange(len(peer)),plen-1])[:,16:].tanh()
        h,q,source,status=model(x,ln,override)
        raw=model.logits(q,vocab,head).argmax(-1)
        logits=model.logits(h,vocab,head)
        first=logits.argmax(-1)
        targets=data.y[idx]
        ce=F.cross_entropy(logits,targets,reduction="none")
        ranked=logits[:,choices].argmax(-1)
        mixed=logits[:,choices+[unsure]].argmax(-1)
        xs,lens=data.batch(idx,1)
        hs,*_=model(xs,lens)
        stop_logits=model.logits(hs,vocab,head)
        stop_correct=stop_logits.argmax(-1)==0
        stop_loss=-stop_logits.log_softmax(-1)[:,0]
        outputs=[[v] for v in first.tolist()]
        for _ in range(1,8):
            active=[j for j,history in enumerate(outputs) if history[-1]!=0]
            if not active:
                break
            selected=[batch[j] for j in active]
            xx,ll=extend(encoder,data,selected,[outputs[j] for j in active],cache)
            next_h,*_=model(xx,ll)
            nxt=model.logits(next_h,vocab,head).argmax(-1).tolist()
            for j,v in zip(active,nxt):
                outputs[j].append(v)
        for j,i in enumerate(batch):
            row=data.rows[i]
            options=choices
            rank=ranked[j].item()
            if row["scenario"] in ("ambiguous","double"):
                options=choices+[unsure]
                rank=mixed[j].item()
            target=targets[j].item()
            src=source[j].item()
            lo,hi=data.spans[i]
            records.append(dict(i=i,scenario=row["scenario"],family=row["family"],pair=row["pair"],
                                group=row["group"],world=row["world"],task=row["task"],multi=row["multi"],
                                gold=target,forced=options[rank]==target,first=outputs[j][0]==target,
                                eos=stop_correct[j].item(),exact=outputs[j]==[target,0],tokens=outputs[j],
                                raw=raw[j].item(),state=status[j].item(),witness=src,witness_hit=lo<=src<=hi,
                                displacement=(h[j]-q[j]).abs().mean().item(),
                                nll=(ce[j]+stop_loss[j]).item()/2))
    return records,time.monotonic()-t0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=args.out.resolve()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    sets=freeze(out)
    iso_log(out,"frozen",sha256=digest(out/"freeze.json"))
    encoder=Encoder(load_checkpoint(CHECKPOINT,"cpu"),Tokenizer.from_file(str(TOKENIZER)))
    assert encoder.model.cfg.variant=="base"
    vocab=encoder.model.embed.weight.detach()
    train=Examples(encoder,sets["train"])
    iso_log(out,"features",split="train",n=len(train.rows),seconds=time.monotonic()-start)
    jobs={}
    for seed in SEEDS:
        fits={arm:fit(out,arm,seed,train,vocab) for arm in ARMS}
        shared=min(v[-1]["seconds"] for v in fits.values())
        for arm,ss in fits.items():
            equal=max((s for s in ss if s["seconds"]<=shared),key=lambda s:s["step"])
            jobs[seed,arm]=[(tag,s["step"],s["model"]) for tag,s in (("primary",ss[-1]),("time",equal))]
    del train
    from scripts.constraint_probe_score import analyze
    for split in ("dev","endpoint"):
        rows=sets[split]
        data=Examples(encoder,rows)
        oracle=oracle_check(rows)
        iso_log(out,"oracle",split=split,**oracle)
        assert oracle["correct"]/oracle["n"]>=.95
        for (seed,arm),states in jobs.items():
            scores={}
            model=Reader(arm)
            for budget,step,state in states:
                key=(step,False)
                model.load_state_dict(state)
                if key not in scores:
                    scores[key]=evaluate(encoder,data,vocab,model,list(range(len(rows))))
                rec,secs=scores[key]
                path=out/f"{split}_{arm}_{seed}_{budget}.jsonl"
                path.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rec),encoding="utf8")
                iso_log(out,"scored",split=split,arm=arm,seed=seed,budget=budget,step=step,
                        seconds=secs,generated_tokens=sum(len(r["tokens"]) for r in rec))
                if split=="endpoint" and arm=="source" and budget=="primary":
                    indices=[i for i,r in enumerate(rows) if r["pair"]%8 in (0,1,2,3)]
                    rec2,secs2=evaluate(encoder,data,vocab,model,indices,swap=True)
                    (out/f"swap_{seed}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rec2),encoding="utf8")
                    iso_log(out,"intervention",seed=seed,seconds=secs2,n=len(rec2))
        del data
    iso_log(out,"evaluations_complete",elapsed_s=time.monotonic()-start)
    analyze(out)
    paths=sorted(f for f in out.iterdir() if f.is_file() and f.name not in {"SHA256SUMS.txt","console.log"})
    (out/"SHA256SUMS.txt").write_text("".join(f"{digest(f)}  {f.name}\n" for f in paths),encoding="ascii")
    print("RESULT",digest(out/"summary.json"),flush=True)


if __name__=="__main__":
    main()
