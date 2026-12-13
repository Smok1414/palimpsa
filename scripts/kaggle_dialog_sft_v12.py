"""Prepare fixed datasets and evaluate the paired v1.2 Kaggle SFT."""
import argparse
import ast
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

import dialog_sft_data as data
import paired_dialog_sft as sft
import pilot_lm_mix5 as pilot
from palimpsa.eval import load_checkpoint, val_loss
from palimpsa.model import lm_loss

OUT = data.ROOT / "runs/local_10m/paired_dialog_sft_v12"
PAYLOAD = OUT / "payload"
SEED = 775093
REV = "f82046ba5aabbbb427dbfd38a254d26bff08b533"
ARCHIVE_SHA = "8504ffd90a54ffc550c5260efa154196a4439b48ee2ed81145adfa166a1fd480"
TOKEN_SHA = "cbc1e52e96a180103432fa174ba10965cdf2cdcd0d9862c8adaf0f61f4c5870a"
PARENTS = {
 "base":("s2/B_long_b/ckpt.pt","3ae3cddb5d5f15c61ff02c8cabef783d05dc39349188f32ab2f1d7d69348094c"),
 "syma":("s2/S_long_b/ckpt.pt","8fdeef879a65a99d7d380d1214b02c2adbd403a53608de29864396a6feeadc11"),
}
CATEGORIES = ("instruction_following","mathematics","programming","text_understanding")
LIMITS = {"instruction":48,"math":192,"code":80,"boolq":16,"mbpp":100,
          "instruction_following":96,"mathematics":192,"text_understanding":48}


def write_rows(path,rows):
    raw = b"".join((json.dumps(row,ensure_ascii=False)+"\n").encode("utf8") for row in rows)
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)


def tokenizer(path):
    assert pilot.file_hash(path) == TOKEN_SHA
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    return tok


def mbpp_cases(path):
    """Select bounded one/two-int function tasks with only literal, exact-int official assertions."""
    result = []
    for row in json.loads(path.read_text("utf8")):
        if not 11 <= row["task_id"] <= 510 or row.get("test_imports") or row.get("test_setup_code"):
            continue
        try:
            assertions = [ast.parse(t).body[0] for t in row["test_list"]]
            tests, functions, arities = [],set(),set()
            for assertion in assertions:
                if not isinstance(assertion,ast.Assert) or not isinstance(assertion.test,ast.Compare):
                    raise ValueError
                cmp = assertion.test
                if len(cmp.ops)!=1 or not isinstance(cmp.ops[0],ast.Eq) or not isinstance(cmp.left,ast.Call):
                    raise ValueError
                call = cmp.left
                if not isinstance(call.func,ast.Name) or call.keywords or len(call.args) not in (1,2):
                    raise ValueError
                args = [ast.literal_eval(x) for x in call.args]
                gold = ast.literal_eval(cmp.comparators[0])
                if any(type(x) is not int or abs(x)>10000 for x in [*args,gold]):
                    raise ValueError
                functions.add(call.func.id); arities.add(len(args))
                tests.append((args+[0,0])[:2]+[gold])
            if len(functions)!=1 or len(arities)!=1 or len(tests)<2:
                continue
            fn,arity = next(iter(functions)),next(iter(arities))
            if not score_mbpp(row["code"],fn,arity,tests):
                continue
            result.append(dict(id=f"mbpp-{row['task_id']}",kind="mbpp",
                               prompt=row["prompt"].strip()+f"\nDefine {fn} with {arity} positional integer arguments and one return expression. Return Python code only.",
                               function=fn,arity=arity,tests=tests))
        except (AttributeError,KeyError,SyntaxError,ValueError):
            continue
    return result


def score_mbpp(output,fn,arity,tests):
    text=output.strip()
    wrapped=re.fullmatch(r"\x60{3}(?:python)?\s*\n(.*?)\n\x60{3}",text,flags=re.S)
    try:
        if len(text)>600:
            return False
        tree=ast.parse(wrapped[1] if wrapped else text)
        if len(tree.body)!=1 or sum(1 for _ in ast.walk(tree))>65:
            return False
        node=tree.body[0]
        if not isinstance(node,ast.FunctionDef) or node.name!=fn or len(node.args.args)!=arity:
            return False
        names={a.arg:x for a,x in zip(node.args.args,"ab")}
        node.name="f"
        for arg in node.args.args:
            arg.arg=names[arg.arg]
        if arity==1:
            node.args.args.append(ast.arg(arg="b"))
        for item in ast.walk(node):
            if isinstance(item,ast.Name):
                item.id=names.get(item.id,"__unsupported")
        return data.code_score(ast.unparse(tree),tests)
    except (ValueError,SyntaxError,RecursionError,TypeError):
        return False


def canonical(s):
    return " ".join(s.split())


def prepare(archive):
    import pyarrow.parquet as pq
    assert pilot.file_hash(archive)==ARCHIVE_SHA
    PAYLOAD.mkdir(parents=True,exist_ok=True)
    audit=json.loads((OUT/"archive_audit.json").read_text("utf8"))
    tok=tokenizer(data.ROOT/"data/tokenizer/tokenizer.json")
    families, seen, ids, rows_out = {},set(),set(),{}
    with zipfile.ZipFile(archive) as z:
        for split in ("train","validation","test"):
            raw=z.read(f"Palimpsa-SFT-v1.2/{split}.jsonl")
            assert hashlib.sha256(raw).hexdigest()==audit["splits"][split]["sha256"]
            rows = [json.loads(l) for l in raw.splitlines()]
            normalized=[]
            for r in rows:
                user,assistant = r["messages"]
                assert [user["role"],assistant["role"]]==["user","assistant"]
                key=canonical(user["content"])
                assert key not in seen and r["id"] not in ids
                seen.add(key);ids.add(r["id"])
                normalized.append(dict(id=r["id"],kind=r["category"],family=r["family"],
                                       prompt=user["content"],answer=assistant["content"]))
            assert set(r["kind"] for r in normalized)==set(CATEGORIES)
            families[split]={(r["kind"],r["family"]) for r in normalized}
            rows_out[split]=normalized
            if (PAYLOAD/f"{split}.jsonl").exists():
                assert (PAYLOAD/f"{split}.jsonl").read_bytes()==raw
            else:
                (PAYLOAD/f"{split}.jsonl").write_bytes(raw)
    assert not families["test"] & (families["train"]|families["validation"])
    previous = json.loads((data.OUT/"full/splits.json").read_text("utf8"))
    external = [dict(r,suite="v1_external") for r in previous["test"]]
    gsm=[]
    for i,r in enumerate(data.lines(data.SOURCE/"gsm_test.jsonl")):
        prompt=r["question"].strip()+"\nSolve the problem and end with Answer: followed by the number."
        expected=r["answer"].rsplit("#### ",1)[1].strip().replace(",","")
        if canonical(prompt) not in seen and len(tok.encode(data.fmt_prompt(prompt)).ids)<=240:
            gsm.append(dict(id=f"gsm-test-{i}",kind="math",suite="gsm8k_fresh",prompt=prompt,expected=expected))
    rng=random.Random(SEED)
    old_ids={r["id"] for r in external}
    gsm=[r for r in gsm if r["id"] not in old_ids]
    rng.shuffle(gsm)
    external.extend(data.take_unique(gsm,64,set(),set()))
    boolq=data.ROOT/"runs/local_10m/benchmark_cache/boolq.parquet"
    bool_rows=pq.read_table(boolq).to_pylist()
    for answer in (True,False):
        candidates=[dict(id=f"boolq-{i}",suite="boolq",kind="boolq",
                         prompt=f'{r["passage"]}\nQuestion: {r["question"]}?\nAnswer only yes or no.',
                         expected="yes" if answer else "no") for i,r in enumerate(bool_rows) if r["label"]==int(answer)]
        candidates=[r for r in candidates if len(tok.encode(data.fmt_prompt(r["prompt"])).ids)<=320]
        rng.shuffle(candidates)
        external.extend(data.take_unique(candidates,32,set(),set()))
    mbpp=OUT/"mbpp_sanitized-mbpp.json"
    external.extend(dict(row,suite="mbpp_restricted") for row in mbpp_cases(mbpp)
                    if canonical(row["prompt"]) not in seen)
    assert any(row["kind"]=="mbpp" for row in external)
    assert len({r["id"] for r in external})==len(external)
    assert not any(canonical(r["prompt"]) in seen for r in external)
    # Save only the examples, not the zip scripts, raw evaluation data, or private metadata.
    write_rows(PAYLOAD/"external.jsonl",external)
    train=rows_out["train"].copy()
    random.Random(SEED).shuffle(train)
    order, packed=sft.batches(train,tok,context=512)
    counts=Counter()
    for row in train:
        tokens,prefix=data.tokenize(tok,row,context=512)
        counts[row["kind"]]+=len(tokens)-1-prefix
    assert sum(counts.values())==121341
    design=dict(seed=SEED,steps=len(packed),example_order=[train[i]["id"] for i in order],
                assistant_targets=dict(counts),padded_positions=sum(x.numel() for x,_,_ in packed),
                prompt_overlap_check="exact after whitespace normalization with punctuation preserved",
                split_counts={k:dict(Counter(r["kind"] for r in x)) for k,x in rows_out.items()},
                family_counts={k:len(x) for k,x in families.items()},external_counts=dict(Counter(r["suite"] for r in external)),
                mbpp_source_revision=REV,mbpp_source_sha256=pilot.file_hash(mbpp),
                boolq_source_sha256=pilot.file_hash(boolq),data_hashes={f.name:pilot.file_hash(f) for f in PAYLOAD.glob("*.jsonl")})
    sft.freeze(PAYLOAD/"design.json",design)
    print({k:v for k,v in design.items() if k!="example_order"},flush=True)


def read_split(path):
    return [dict(id=r["id"],kind=r["category"],family=r["family"],
                 prompt=r["messages"][0]["content"],answer=r["messages"][1]["content"])
            for r in data.lines(path)]


@torch.no_grad()
def assistant_nll(model,tok,rows,device):
    result={}
    for k in CATEGORIES:
        _,batches=sft.batches([r for r in rows if r["kind"]==k],tok,context=512)
        count=0;total=0.
        for x,y,docs in batches:
            for inp,lab,doc in zip(x.split(4),y.split(4),docs.split(4)):
                n=int(lab.ne(-100).sum())
                with torch.autocast("cuda",dtype=torch.float16,enabled=device=="cuda"):
                    logits=model(inp.to(device),doc.to(device))
                total+=float(lm_loss(logits,lab.to(device),z_loss=0))*n
                count+=n
        result[k]=dict(nll=total/count,assistant_tokens=count)
    return result


def grade(row,text):
    k=row["kind"]
    if k in ("instruction","math","code"):
        return data.score(row,text)
    if k=="mbpp":
        return score_mbpp(text,row["function"],row["arity"],row["tests"])
    if k=="mathematics":
        # Use the reference's terminal line so earlier working numbers do not become the target.
        pattern=r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?"
        ref=re.findall(pattern,row["answer"].splitlines()[-1])
        got=re.findall(pattern,text.strip().split("\n")[-1])
        if not ref or not got:
            return False
        from fractions import Fraction
        try:
            return Fraction(ref[-1].replace(",",""))==Fraction(got[-1].replace(",",""))
        except (ValueError,ZeroDivisionError):
            return False
    return canonical(text).casefold().rstrip(".")==canonical(row.get("expected",row.get("answer",""))).casefold().rstrip(".")


def generation(model,tok,rows,smoke):
    groups=defaultdict(list)
    for r in rows:
        ids=tok.encode(data.fmt_prompt(r["prompt"])).ids
        groups[r["suite"],r["kind"]].append((r,ids))
    report={}
    for (suite,k),batch in groups.items():
        hits={}
        batch.sort(key=lambda row:len(row[1]))
        for i in range(0,len(batch),12):
            entries=batch[i:i+12]
            outs=sft.greedy_batch(model,[ids for _,ids in entries],5 if smoke else LIMITS[k])
            for (r,_),out in zip(entries,outs):
                hits[r["id"]]=grade(r,tok.decode(out))
        report.setdefault(suite,{})[k]=dict(count=len(hits),correct=sum(hits.values()),results=hits)
    return report


def pin_parent(input_root,arch):
    rel, sha=PARENTS[arch]
    matches=[]
    for marker in input_root.glob("**/palimpsa_chain.json"):
        meta=json.loads(marker.read_text("utf8"))
        if meta["seq"]==9 and meta["session"]=="s2-4":
            matches.append((marker,meta))
    if len(matches)!=1:
        raise RuntimeError("Mount exactly one notebook v10 output with the S2-4 sequence-9 marker")
    marker,meta=matches[0]
    parent=marker.parent/rel
    assert meta["checks"][rel]==sha and pilot.file_hash(parent)==sha
    return parent


def worker(args):
    arch=args.arch
    payload=args.payload
    design_file=payload/"design.json"
    design=json.loads(design_file.read_text("utf8"))
    for name,sha in design["data_hashes"].items():
        assert pilot.file_hash(payload/name)==sha
    tok=tokenizer(args.tokenizer)
    device="cpu" if args.smoke else "cuda"
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    train=read_split(payload/"train.jsonl")
    val=read_split(payload/"validation.jsonl")
    test=read_split(payload/"test.jsonl")
    random.Random(SEED).shuffle(train)
    order,packed=sft.batches(train,tok,context=512)
    assert [train[i]["id"] for i in order]==design["example_order"]
    assert sum(int(y.ne(-100).sum()) for _,y,_ in packed)==121341
    assert sum(x.numel() for x,_,_ in packed)==design["padded_positions"]
    external=data.lines(payload/"external.jsonl")
    if args.smoke:
        packed=packed[:1]
        val=[next(r for r in val if r["kind"]==k) for k in CATEGORIES]
        test=[next(r for r in test if r["kind"]==k) for k in CATEGORIES]
        external=list({(r["suite"],r["kind"]):r for r in external}.values())
    parent=sft.PARENTS[arch] if args.reference else pin_parent(args.input_root,arch)
    native=torch.load(parent,map_location="cpu",weights_only=True,mmap=True)
    assert native["step"]==19836
    assert native["config"]["variant"]==("base" if arch=="base" else "symA")
    del native
    root=args.output/arch
    root.mkdir(parents=True,exist_ok=True)
    result={}
    if args.reference:
        checkpoints={"v1":data.OUT/"full"/f"{arch}_sft.pt"}
    else:
        output=root/"v12.pt"
        info=sft.fit(arch,output,packed,pilot.file_hash(design_file),device,parent_path=parent)
        pilot.write_json(root/"training.json",info)
        checkpoints={"native":parent,"v12":output}
    for tag,path in checkpoints.items():
        model=load_checkpoint(path,device).eval()
        rows=external+[dict(r,suite="family_held_out") for r in test if r["kind"]!="programming"]
        result[tag]=dict(checkpoint_sha256=pilot.file_hash(path),
                         heldout_assistant_nll=assistant_nll(model,tok,test,device),
                         validation_assistant_nll=assistant_nll(model,tok,val,device),
                         generation=generation(model,tok,rows,args.smoke),
                         language_nll=val_loss(model,args.data_root,batch=2,max_windows=2 if args.smoke else 256,
                                               device=device,amp=device=="cuda"))
        pilot.write_json(root/"summary.json",result)
        del model
        if device=="cuda":
            torch.cuda.empty_cache()
    print(arch,"done",flush=True)


def orchestrate(args):
    deadline=time.monotonic()+args.max_minutes*60
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.smoke and not args.reference:
        assert torch.cuda.device_count()==2
    def spawn(arch,index):
        command=[sys.executable,"-u",__file__,"--arch",arch,"--input-root",str(args.input_root),
                 "--data-root",str(args.data_root),"--tokenizer",str(args.tokenizer),
                 "--payload",str(args.payload),"--output",str(args.output)]
        command+=(["--smoke"] if args.smoke else [])+(["--reference"] if args.reference else [])
        log=(args.output/f"{arch}.log").open("w",encoding="utf8")
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                                 env={**os.environ,"CUDA_VISIBLE_DEVICES":str(index)})
        return process,log
    codes={}
    # Run GPU arms concurrently on two T4s. Run local CPU dry runs and local references sequentially.
    pending=[]
    try:
        for index,arch in enumerate(PARENTS):
            proc,log=spawn(arch,0 if args.reference else index)
            pending.append((arch,proc,log))
            if args.smoke or args.reference:
                codes[arch]=proc.wait(timeout=max(1,deadline-time.monotonic()))
        for arch,proc,log in pending:
            codes[arch]=proc.wait(timeout=max(1,deadline-time.monotonic()))
    finally:
        for arch,proc,log in pending:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)
            log.close()
    assert all(v==0 for v in codes.values()),codes
    result={arch:json.loads((args.output/arch/"summary.json").read_text("utf8")) for arch in PARENTS}
    pilot.write_json(args.output/"summary.json",result)
    print(json.dumps({a:{k:{suite:{cat:(x["correct"],x["count"]) for cat,x in g.items()}
                                  for suite,g in m["generation"].items()} for k,m in v.items()}
                      for a,v in result.items()}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",type=Path)
    p.add_argument("--arch",choices=PARENTS)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--reference",action="store_true")
    p.add_argument("--payload",type=Path,default=PAYLOAD)
    p.add_argument("--input-root",type=Path,default=Path("/kaggle/input"))
    p.add_argument("--data-root",type=Path,default=data.ROOT/"data/tokens")
    p.add_argument("--tokenizer",type=Path,default=data.ROOT/"data/tokenizer/tokenizer.json")
    p.add_argument("--output",type=Path)
    p.add_argument("--max-minutes",type=float,default=45)
    args=p.parse_args()
    if args.prepare:
        prepare(args.prepare)
    elif args.arch:
        worker(args)
    else:
        orchestrate(args)


if __name__=="__main__":
    main()
