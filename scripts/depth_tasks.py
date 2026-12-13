"""Fixed held-out tasks for the training-free depth screen."""
import ast
import operator
import random
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from scripts.bench_1300_short import load_rows, make_cases
from scripts.depth_study import DEVICE, ROOT, get, sha, tensors

CHOICES = ("arc_easy", "arc_challenge", "hellaswag", "piqa", "mathqa", "arithmark3")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def test_inputs(tok):
    cases, provenance = {}, {}
    rng = random.Random(719481)
    for task in CHOICES:
        rows, meta = load_rows(task)
        ids = rng.sample(range(len(rows)), 128)
        cases[task] = make_cases(task, [rows[i] for i in ids])
        provenance[task] = dict(ids=ids, **meta)
    path = ROOT / "data/kaggle_upload/lambada_openai_en.parquet"
    source = pq.read_table(path, columns=["text"]).column(0).to_pylist()
    ids = rng.sample(range(len(source)), 128)
    cases["lambada"] = [source[i] for i in ids]
    provenance["lambada"] = dict(ids=ids, sha256=sha(path))
    code = []
    for i in range(32):
        op = ("+", "-", "*", "+")[i%4]
        var = ("x", "a", "value", "n")[i//8]
        k = (i//4)%8+2
        operation = {"+":"plus", "-":"minus", "*":"times"}[op]
        prompt = f'def compute_{i}({var}):\n    """Return {var} {operation} {k}."""\n    return'
        code.append(dict(prompt=prompt, var=var, k=k, op=op))
    cases["programming"] = code
    web = tensors("final","web")[:24].cpu().tolist()
    cases["generation"] = web
    provenance["programming"] = code
    provenance["generation"] = get("split.json")["final"]["web"][:24]
    return cases, provenance


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def choice_scores(reader, tok, cases, task):
    encoded = []
    for i, c in enumerate(cases):
        prefix = encode(tok, c["prompt"]+c["delimiter"])
        for j, choice in enumerate(c["choices"]):
            ids = encode(tok, c["prompt"]+c["delimiter"]+choice)
            n = 0
            while n < min(len(prefix),len(ids)) and prefix[n]==ids[n]:
                n += 1
            n = min(n,len(ids)-1)
            add = task!="arithmark3"
            seq = ([0]+ids) if add else ids
            start = n+int(add)
            if len(seq)>1024:
                excess = len(seq)-1024
                seq = [0]+seq[excess+1:] if add else seq[excess:]
                start = max(int(add),start-excess)
            if start<1:
                raise ValueError("continuation lacks context")
            den = len(encode(tok,choice)) if task=="arithmark3" else len(choice)
            encoded.append((i,j,seq,start,max(1,den)))
    values = [[] for _ in cases]
    encoded.sort(key=lambda r:len(r[2]))
    for k in range(0,len(encoded),8):
        group = encoded[k:k+8]
        width = max(len(s)-1 for _,_,s,_,_ in group)
        x = torch.zeros(len(group),width,dtype=torch.long,device=DEVICE)
        positions, owners, targets = [], [], []
        for b,(_,_,seq,start,_) in enumerate(group):
            x[b,:len(seq)-1] = torch.tensor(seq[:-1],device=DEVICE)
            positions.extend(range(start-1,len(seq)-1))
            owners.extend([b]*(len(seq)-start))
            targets.extend(seq[start:])
        hidden = reader.hidden(x)[owners,positions]
        gold = torch.tensor(targets,device=DEVICE)
        parts = [-torch.nn.functional.cross_entropy(reader.head(h),g,reduction="none")
                 for h,g in zip(hidden.split(128),gold.split(128))]
        sums = [v.sum().item() for v in torch.cat(parts).split([len(s)-a for _,_,s,a,_ in group])]
        for (i,j,_,_,den), val in zip(group,sums):
            values[i].append((j,val,val/den))
    rec = []
    for c, v in zip(cases,values):
        v.sort()
        raw = max(v,key=lambda x:x[1])[0]
        norm = max(v,key=lambda x:x[2])[0]
        rec.append(dict(correct=norm==c["gold"], raw_correct=raw==c["gold"], pred=norm, gold=c["gold"]))
    return rec


def generate(reader, tokens, count, tok=None):
    prompt = torch.tensor([tokens],device=DEVICE)
    logits, cache = reader.prefill(prompt,len(tokens)+count)
    emitted = []
    for step in range(count):
        token = logits[:, -1].argmax(-1,keepdim=True)
        emitted.append(token.item())
        if emitted[-1]==0 or (tok and "\n" in tok.decode(emitted)):
            break
        if step+1<count:
            logits = reader.append(token,cache)
    return emitted


def verified_code(expr, case):
    def evaluate(node, x):
        if isinstance(node,ast.Name) and node.id==case["var"]:
            return x
        if isinstance(node,ast.Constant) and type(node.value) is int and abs(node.value)<=1000:
            return node.value
        if isinstance(node,ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](evaluate(node.left,x),evaluate(node.right,x))
        raise ValueError("outside the arithmetic grammar")
    try:
        tree = ast.parse(expr.strip(),mode="eval").body
        if len(list(ast.walk(tree)))>32:
            return False
        fn = {"+":operator.add,"-":operator.sub,"*":operator.mul}[case["op"]]
        return all(evaluate(tree,x)==fn(x,case["k"]) for x in (-8,-1,0,7,13))
    except (SyntaxError,ValueError):
        return False


def score(reader,tok,task,cases):
    if task in CHOICES:
        return choice_scores(reader,tok,cases,task)
    records = []
    for c in cases:
        if task=="lambada":
            lead,word=c.rsplit(" ",1)
            expected=encode(tok," "+word)
            prompt=([0]+encode(tok,lead))[-(1024-len(expected)):]
            out=generate(reader,prompt,len(expected))
            records.append(dict(correct=out==expected,output=out,gold=expected))
        elif task=="programming":
            out=generate(reader,[0]+encode(tok,c["prompt"]),16,tok)
            expr=tok.decode(out).partition("\n")[0]
            records.append(dict(correct=verified_code(expr,c),expression=expr,tokens=out))
        else:
            out=generate(reader,c[:64],16)
            grams=list(zip(out,out[1:],out[2:]))
            records.append(dict(correct=out[:4]==c[64:68], tokens=out, text=tok.decode(out),
                reference=tok.decode(c[64:80]),repeated_trigram=1-len(set(grams))/max(1,len(grams)) if grams else 0.,
                early_eos=0 in out))
    return records

