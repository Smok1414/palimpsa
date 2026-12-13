"""Frozen data preparation and restricted code scoring for the paired dialogue SFT."""
import ast
import hashlib
import json
import operator as op
import random
import re
from decimal import Decimal

import pyarrow.parquet as pq

from bench_binding import ROOT

OUT = ROOT / "runs/local_10m/paired_dialog_sft"
SOURCE = OUT / "source"
SEED = 591047
CONTEXT = 256

BIN = {ast.Add:op.add, ast.Sub:op.sub, ast.Mult:op.mul, ast.FloorDiv:op.floordiv, ast.Mod:op.mod}
CMP = {ast.Lt:op.lt, ast.LtE:op.le, ast.Gt:op.gt, ast.GtE:op.ge, ast.Eq:op.eq, ast.NotEq:op.ne}


def interpret(node, env):
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10000:
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in BIN:
        a,b = interpret(node.left,env),interpret(node.right,env)
        value = BIN[type(node.op)](a,b)
        if abs(value) <= 10**9:
            return value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -interpret(node.operand,env)
    if isinstance(node, ast.Compare) and len(node.ops)==1 and type(node.ops[0]) in CMP:
        return CMP[type(node.ops[0])](interpret(node.left,env),interpret(node.comparators[0],env))
    if isinstance(node, ast.IfExp):
        return interpret(node.body if interpret(node.test,env) else node.orelse,env)
    raise ValueError("Outside the restricted integer expression subset")


def code_score(output, tests):
    source = output.strip()
    # Optional markdown fences are accepted. Generated text is parsed and interpreted, never executed by Python.
    fenced = re.fullmatch(r"\x60{3}(?:python)?\s*\n(.*?)\n\x60{3}",source,flags=re.S)
    if fenced:
        source = fenced[1]
    if len(source)>600:
        return False
    try:
        tree=ast.parse(source)
        if sum(1 for _ in ast.walk(tree))>70 or len(tree.body)!=1:
            return False
        fn=tree.body[0]
        if (not isinstance(fn,ast.FunctionDef) or fn.name!="f" or fn.decorator_list or fn.returns
                or fn.type_params or len(fn.body)!=1 or not isinstance(fn.body[0],ast.Return)
                or [arg.arg for arg in fn.args.args] != ["a","b"] or fn.args.posonlyargs
                or fn.args.kwonlyargs or fn.args.defaults or fn.args.vararg or fn.args.kwarg
                or any(arg.annotation for arg in fn.args.args)):
            return False
        expr=fn.body[0].value
        # Reject unsupported operations even in branches not taken by any individual test.
        allowed=(ast.Constant,ast.Name,ast.Load,ast.BinOp,ast.UnaryOp,ast.USub,ast.IfExp,ast.Compare,*BIN,*CMP)
        if any(not isinstance(node,allowed) for node in ast.walk(expr)):
            return False
        for a,b,expected in tests:
            actual=interpret(expr,{"a":a,"b":b})
            if type(actual) is not int or actual!=expected:
                return False
        return True
    except (SyntaxError, ValueError, ArithmeticError, RecursionError, TypeError):
        return False


def canonical(text):
    return " ".join(re.findall(r"\w+",text.casefold()))


def fmt_prompt(text):
    return "User: "+text.strip()+"\nAssistant:"


def tokenize(tok,row,context=CONTEXT):
    prefix=tok.encode(fmt_prompt(row["prompt"])).ids
    full=tok.encode(fmt_prompt(row["prompt"])+" "+row["answer"].strip()).ids
    if full[:len(prefix)]!=prefix or not full[len(prefix):] or 0 in full or len(full)+1>context:
        return None
    return [0]+full+[0],len(prefix)


def lines(path):
    with path.open(encoding="utf8") as src:
        return [json.loads(row) for row in src]


def public_data(tok,rng):
    math={}
    for split in ("train","test"):
        examples=[]
        rows=lines(SOURCE/f"gsm_{split}.jsonl")
        for i,x in enumerate(rows):
            solution,exact=x["answer"].rsplit("#### ",1)
            raw=exact.strip().replace(",","")
            answer=re.sub(r"<<.*?>>","",solution).strip()+"\nAnswer: "+raw
            prompt=x["question"].strip()+"\nSolve the problem and end with Answer: followed by the number."
            row=dict(id=f"gsm-{split}-{i}",kind="math",prompt=prompt,answer=answer,expected=raw)
            if tokenize(tok,row):
                examples.append(row)
        rng.shuffle(examples)
        math[split]=examples
    files=("oasst_train.parquet","oasst_validation.parquet")
    columns=["message_id","parent_id","text","role","lang","review_result","deleted","rank","synthetic","message_tree_id"]
    train,valid=[pq.read_table(SOURCE/file,columns=columns).to_pylist() for file in files]
    roots={r["message_id"]:r for r in train if r["parent_id"] is None and r["role"]=="prompter"
           and r["lang"]=="en" and r["review_result"] and not r["deleted"]}
    val_trees={r["message_tree_id"] for r in valid}
    dialog=[]
    for r in train:
        parent=roots.get(r["parent_id"])
        if (parent and r["role"]=="assistant" and r["lang"]=="en" and r["review_result"]
                and not r["deleted"] and not r["synthetic"] and r["rank"]==0
                and r["message_tree_id"] not in val_trees):
            text=r["text"].strip()
            row=dict(id="oasst-"+r["message_id"],kind="instruction",prompt=parent["text"].strip(),answer=text)
            if len(text)>=35 and tokenize(tok,row):
                dialog.append(row)
    rng.shuffle(dialog)
    return math,dialog,{canonical(r["text"]) for r in valid if r["parent_id"] is None}


def local_instruction(train):
    rng=random.Random(SEED+(2 if train else 3))
    result=[]
    for i in range(384 if train else 80):
        names=rng.sample(["raven","violet","kelp","hazel","indigo","copper","melon","crane"],3)
        nums=rng.sample(range(100,500) if train else range(600,950),3)
        a,b,c=names
        x,y,z=nums
        instructions=[
            (f"Sort these words alphabetically and reply only with a comma-separated list: {a}, {b}, {c}.",
             f"Alphabetize the three entries. Use commas and no extra words: {a}, {b}, {c}.", ", ".join(sorted(names))),
            (f"Repeat the middle entry only from this ordered list: {a}, {b}, {c}.",
             f"Give the second item as a single word: {a}, {b}, {c}.",b),
            (f"Output only the largest number in the list {x}, {y}, {z}.",
             f"Which integer is greatest among {x}, {y}, {z}? Write the integer alone.",str(max(nums))),
            (f"Return these two words in reverse order separated by a slash: {a} {b}.",
             f"Reverse this word pair and put a single / between them: {a} {b}.",b+"/"+a),
        ]
        first,second,gold=instructions[i%len(instructions)]
        result.append(dict(id=f"instruction-{train}-{i}",kind="instruction",
                           prompt=first if train else second,answer=gold,expected=gold))
    return result


def local_code(train):
    rng=random.Random(SEED+(4 if train else 5))
    codes=[
        ("add {k} to a and subtract b", "a+{k}-b"),
        ("multiply a by {k}, then add b", "a*{k}+b"),
        ("return a modulo {k} plus b", "a%{k}+b"),
        ("subtract b from {k} times a", "a*{k}-b"),
        ("return {k} plus the greater of a and b", "(a if a>b else b)+{k}"),
        ("return b plus a divided by {k} using integer floor division", "b+a//{k}"),
        ("subtract {k} from b, then multiply by a", "(b-{k})*a"),
        ("return a minus b if a exceeds b, otherwise return {k}", "a-b if a>b else {k}"),
    ]
    chosen=[]
    for i in range(900 if train else 80):
        # Test constants and phrasing are held out. Some compositions are held out as well.
        desc,expr=codes[i%(6 if train else len(codes))]
        k=rng.randrange(2,200) if train else rng.randrange(201,600)
        expr=expr.format(k=k)
        prompt=("Write Python code only. Define f(a, b) with one return expression to "
                if train else "Provide a Python function f(a, b) with a single return expression. It must ") + desc.format(k=k)+"."
        args=[(-7,2),(4,-3),(0,0),(11,11),(17,36),(-53,-15)]
        parsed=ast.parse(expr,mode="eval").body
        tests=[[a,b,interpret(parsed,{"a":a,"b":b})] for a,b in args]
        answer="def f(a, b):\n    return "+expr
        assert code_score(answer,tests)
        chosen.append(dict(id=f"code-{train}-{i}",kind="code",prompt=prompt,answer=answer,tests=tests))
    return chosen


def take_unique(pool,n,seen,exclude):
    selected=[]
    for row in pool:
        key=canonical(row["prompt"])
        if key not in seen and key not in exclude:
            seen.add(key)
            selected.append(row)
        if len(selected)==n:
            return selected
    raise RuntimeError(f"Only found {len(selected)} unique items out of required {n}")


def build(tok):
    rng=random.Random(SEED)
    math,dialog,held_dialog=public_data(tok,rng)
    test_seen=set()
    test=[*take_unique(local_instruction(False),64,test_seen,set()),
          *take_unique(math["test"],80,test_seen,set()),
          *take_unique(local_code(False),64,test_seen,set())]
    exclude=test_seen | held_dialog | {canonical(x["prompt"]) for x in math["test"]}
    train_seen=set()
    train=[*take_unique(local_instruction(True),256,train_seen,exclude),
           *take_unique(dialog,256,train_seen,exclude),
           *take_unique(math["train"],512,train_seen,exclude),
           *take_unique(local_code(True),512,train_seen,exclude)]
    rng.shuffle(train)
    assert all(tokenize(tok,row) for row in train+test)
    assert len({r["id"] for r in train+test})==len(train)+len(test)
    return train,test


def score(row,out):
    if row["kind"]=="instruction":
        return re.sub(r"\s*([,/])\s*",r"\1",out.strip().casefold())==re.sub(r"\s*([,/])\s*",r"\1",row["expected"])
    if row["kind"]=="code":
        return code_score(out,row["tests"])
    value=re.fullmatch(r"\s*(?:Answer:\s*)?([-+]?\d[\d,]*(?:\.\d+)?)\s*[.]?\s*",out)
    if not value:
        value=re.search(r"(?:Answer:|####)\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*[.]?\s*$",out)
    return bool(value and Decimal(value[1].replace(",",""))==Decimal(row["expected"]))
