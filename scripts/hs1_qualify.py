"""HS-1 numerical qualification runner: N8 single-batch overfit + data checks.

CPU only, tiny geometry. Each arm trains on ONE fixed batch (memorisation /
optimisability check, P1-D Stage1 precedent) for at most 1500 steps with
early stop at train criterion; this is a qualification smoke, not HS-1 training.
Usage: python scripts/hs1_qualify.py [--arm HB --task state]  (no args = all)
Writes/appends runs/hs1_qual/n8_results.json.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from palimpsa.hybrid import build_hybrid, check_finite_step
from palimpsa.model import Config, PalimpsaLM
from palimpsa.nontransformer import build_model as build_nt
from scripts import hs1_data as h1
from scripts import p1e_data as p1e
from scripts.p1e_run import Adapter, TINY, masked_loss

torch.set_num_threads(max(1, min(8, __import__("os").cpu_count() or 4)))


def build_arm(arm, seed):
    if arm in ("HB", "HB_P"):
        return Adapter(arm if arm == "HB" else "HB_P", build_hybrid(arm, seed=seed))
    if arm in ("TR4", "TR4W"):
        torch.manual_seed(seed)
        dff = 256 if arm == "TR4" else 432
        cfg = Config(vocab=512, d_model=128, n_layers=4, n_heads=4, n_kv_heads=4,
                     head_dim=32, d_ff=dff, variant="base")
        return Adapter("TR", PalimpsaLM(cfg))
    if arm == "A4":
        return Adapter("A", build_nt("A", **TINY, d_ff=256))
    raise ValueError(arm)


# Adapter/HybridLM interface shim: Adapter.forward_hidden handles TR and NT arms;
# hybrid arms go through their own forward_hidden with the same signature.
_orig_forward_hidden = Adapter.forward_hidden


def fwd_hidden(adapter, idx):
    if adapter.arm in ("HB", "HB_P"):
        mod = adapter.module
        impl = "chunk"
        return mod.forward_hidden(idx, impl=impl)
    return _orig_forward_hidden(adapter, idx)


def make_batch(task, seed=777, batch=16):
    rng = random.Random(seed)
    if task == "copy":
        exs = [p1e.gen_copy(rng, length=8) for _ in range(batch)]
    else:
        exs = [h1.gen_state_hs1(rng, k=4, n_updates=2, filler=8) for _ in range(batch)]
    rows, targets, _lengths = p1e.pack_batch(exs)
    return exs, rows, targets


def train_acc(adapter, exs, rows, targets, task):
    adapter.module.eval()
    with torch.no_grad():
        h = fwd_hidden(adapter, torch.tensor(rows))
        logits = adapter.logits(h) if hasattr(adapter, "logits") else adapter.module.embed(h) \
            if False else torch.nn.functional.linear(h, adapter.module.embed.weight)
        if task == "copy":
            correct = total = exact = 0
            for i, ex in enumerate(exs):
                ok = True
                for pos in range(ex["prefix_len"] - 1, len(ex["x"]) - 1):
                    pred = int(logits[i, pos].argmax())
                    total += 1; correct += int(pred == ex["x"][pos + 1]); ok &= (pred == ex["x"][pos + 1])
                exact += int(ok)
            return correct / total, exact / len(exs)
        # state: return (FREE vocab-argmax acc, choice acc among candidates).
        # N8 criterion uses free acc: choice-among-6 saturates in 1 step via the
        # tied embedding and does not test optimisability.
        free_correct = choice_correct = 0
        for i, ex in enumerate(exs):
            pos = ex["pos"]
            free_correct += int(int(logits[i, pos].argmax()) == ex["gold"])
            cand_logits = logits[i, pos, ex["candidates"]]
            pred = ex["candidates"][int(cand_logits.argmax())]
            choice_correct += int(pred == ex["gold"])
        return free_correct / len(exs), choice_correct / len(exs)


def run_one(arm, task, seed=5, max_steps=1500):
    torch.manual_seed(seed)
    adapter = build_arm(arm, seed)
    exs, rows, targets = make_batch(task)
    opt = torch.optim.AdamW(adapter.module.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)
    t0 = time.time()
    reached = None
    acc = 0.0
    for step in range(1, max_steps + 1):
        adapter.module.train()
        loss, nsup = masked_loss(adapter, rows, targets) if adapter.arm not in ("HB", "HB_P") \
            else _hybrid_loss(adapter, rows, targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(adapter.module.parameters(), 1.0)
        check_finite_step(loss=float(loss.item()), grad_norm=float(gnorm),
                          params=adapter.module.parameters())
        opt.step()
        if step % 50 == 0 or step == 1:
            acc, exact = train_acc(adapter, exs, rows, targets, task)
            if acc >= 0.99:
                reached = step
                break
    acc, exact = train_acc(adapter, exs, rows, targets, task)
    return {"arm": arm, "task": task, "steps_run": step, "reached_step": reached,
            "train_acc": acc, "train_exact": exact, "wall_s": time.time() - t0,
            "criterion": "train_acc>=0.95 by 1500 steps, early stop >=0.99; train_acc=free(state)/TF-token(copy), train_exact=choice(state)/exact(copy)"}


def _hybrid_loss(adapter, rows, targets):
    mod = adapter.module
    X = torch.tensor(rows, dtype=torch.long)
    Y = torch.full(X.shape, -100, dtype=torch.long)
    for i, tlist in enumerate(targets):
        for p, g in tlist:
            Y[i, p] = g
    logits = mod(X, impl="chunk")
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                             Y.reshape(-1), ignore_index=-100)
    return loss, int((Y != -100).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm")
    ap.add_argument("--task")
    args = ap.parse_args()
    arms = [args.arm] if args.arm else ["TR4", "TR4W", "HB", "HB_P", "A4"]
    tasks = [args.task] if args.task else ["state", "copy"]
    out_path = Path("runs/hs1_qual/n8_results.json")
    results = []
    if out_path.exists():
        results = json.loads(out_path.read_text())
    for arm in arms:
        for task in tasks:
            if any(r["arm"] == arm and r["task"] == task for r in results):
                print("skip done", arm, task); continue
            r = run_one(arm, task)
            print(r, flush=True)
            results.append(r)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=1))
    print("N8 done:", [(r["arm"], r["task"], r["reached_step"], round(r["train_acc"], 3)) for r in results])


if __name__ == "__main__":
    main()
