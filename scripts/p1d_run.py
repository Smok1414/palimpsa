"""PALIMPSA P1-D diagnostic protocol (runs/p1_failure_audit/P1_FAILURE_AUDIT.md §7,
user instruction 2026-12-11). Local RTX 2050 only, <=5 GPU-h, $0, no P2.

Stage 0: fp32 seq-vs-chunk gradient qualification for A/B/C0 (mixer core + model level).
Stage 1: single-batch overfit, 4 arms (incl. Transformer positive control), 2 seeds.
Stage 2: tiny fixed dataset (1024 examples), oracle-validated holdout.
Stage 3: balanced screen on corrected deciding tasks T3/T10, >=50k supervised tokens/run, 3 seeds.

All criteria are frozen in runs/p1d/header.json by `freeze` BEFORE any training.
Training is pure fp32 with finite checks before every optimiser step; the first
nonfinite loss/grad saves a diagnostic dump and stops that arm.
Outputs go to runs/p1d/ only; runs/p1_synthetic is never touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from palimpsa.model import BatchContext, Config, PalimpsaLM
from palimpsa.model import count_params as tf_count_params
from palimpsa.model import rope_cache
from palimpsa.nontransformer import DeltaMixer, GatedLinearMixer, build_model
from palimpsa.nontransformer import count_params as nt_count_params

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "p1d"
HEADER_PATH = OUT / "header.json"
BUDGET_PATH = OUT / "budget.json"
ARM_STATE_PATH = OUT / "arm_state.json"
GPU_BUDGET_S = 5 * 3600.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- vocab constants (as P1)
VOCAB = 512
PAD, BOS, SEP = 0, 1, 2
TASK = {"T1": 3, "T3": 4, "T9": 5, "T10": 6, "T4": 7}
KEY0, N_KEY = 16, 64
VAL0, N_VAL = 80, 112
ALPHA0 = 192
FILL0 = 208
NUM0 = 256
OP_SET, OP_ADD, OP_XOR, OP_SWAP, OP_QUERY = 272, 273, 274, 275, 276
EQ = 280
COPY_T = 290
REG0 = 300

ARMS_NT = ["A", "B", "C0"]
ARM_TR = "TR"  # Transformer positive control (palimpsa.model variant base)
ALL_ARMS = [ARM_TR, "A", "B", "C0"]  # Transformer runs first within each stage

NT_DFF = {"A": 256, "B": 208, "C0": 256}  # frozen P1 tiny geometry
TINY = dict(d_model=128, n_layers=4, n_heads=4, head_dim=32, vocab=VOCAB)

# frozen master seeds
S1_BATCH_SEED = {"T1": 91001, "T3": 91002, "T9": 91003}
S2_TRAIN_SEED = 92001
S2_DEV_SEED = 92002
S3_DEV_SEED = {"T3": 93002, "T10": 93003}
S3_STREAM_SEED = {"T3": 93000, "T10": 94000}
STAGE_RUN_SEED = {"stage1": [1, 2], "stage2": [1, 2], "stage3": [1, 2, 3]}


# ---------------------------------------------------------------- generators (corrected)
def _records(rng, k):
    keys = rng.sample(range(KEY0, KEY0 + N_KEY), k)
    vals = rng.sample(range(VAL0, VAL0 + N_VAL), k)
    order = list(range(k))
    rng.shuffle(order)
    recs = [(keys[i], vals[i]) for i in order]
    return recs, dict(zip(keys, vals))


def gen_t1(rng, k=8):
    """Corrected T1: queried key is random (audit: P1 always queried the first record)."""
    recs, gold_map = _records(rng, k)
    qkey = rng.choice([kk for kk, _ in recs])
    seq = [BOS, TASK["T1"]]
    for kk, vv in recs:
        seq += [kk, EQ, vv]
    seq += [SEP, qkey, EQ]
    gold = gold_map[qkey]
    return {"task": "T1", "x": seq + [gold], "pos": len(seq) - 1, "gold": gold,
            "candidates": sorted(gold_map.values())}


def gen_t10(rng, k=8, m=None):
    """Corrected T10: corrupt keys never equal the queried key; gold is the clean value."""
    recs, gold_map = _records(rng, k)
    qkey = rng.choice([kk for kk, _ in recs])
    if m is None:
        m = rng.choice([1, 2, 4])
    corrupt = []
    others = [kk for kk, _ in recs if kk != qkey]
    for _ in range(m):
        ck = rng.choice(others)
        wrong = rng.choice([v for v in range(VAL0, VAL0 + N_VAL) if v != gold_map[ck]])
        corrupt.append((ck, wrong))
    seq = [BOS, TASK["T10"]]
    for kk, vv in recs + corrupt:
        seq += [kk, EQ, vv]
    seq += [SEP, qkey, EQ]
    gold = gold_map[qkey]
    return {"task": "T10", "x": seq + [gold], "pos": len(seq) - 1, "gold": gold,
            "candidates": sorted(set(gold_map.values())), "m": m}


def gen_t3(rng, n_pairs=32, dist=128):
    """Single-query T3: pairs, filler, one query key; answer is the paired value."""
    codes = rng.sample(range(4096), n_pairs)
    keys = [[ALPHA0 + (c // 256) % 16, ALPHA0 + (c // 16) % 16, ALPHA0 + c % 16] for c in codes]
    vals = rng.sample(range(VAL0, VAL0 + N_VAL), n_pairs)
    seq = [BOS, TASK["T3"]]
    for kk, vv in zip(keys, vals):
        seq += kk + [vv]
    seq += [rng.randrange(FILL0, 256) for _ in range(dist)]
    i = rng.randrange(n_pairs)
    seq += keys[i]
    pos = len(seq) - 1
    return {"task": "T3", "x": seq + [vals[i]], "pos": pos, "gold": vals[i],
            "candidates": sorted(vals), "n_pairs": n_pairs, "dist": dist}


def gen_t9copy(rng, n=16):
    s = [rng.randrange(VAL0, VAL0 + N_VAL) for _ in range(n)]
    seq = [BOS, TASK["T9"], COPY_T] + s + [SEP] + s
    start = 3 + n  # index of SEP
    targets = [{"pos": p, "gold": seq[p + 1]} for p in range(start, len(seq) - 1)]
    return {"task": "T9", "x": seq, "targets": targets, "prefix_len": start + 1}


def gen_t4known(rng, n_ops=12):
    """Corrected T4: all registers are explicitly set before any other op (audit: P1 had
    hidden random initialisation, ceiling 0.816)."""
    regs = [None] * 4
    seq = [BOS, TASK["T4"]]
    for r in range(4):
        v = rng.randrange(16)
        seq += [OP_SET, REG0 + r, NUM0 + v]
        regs[r] = v
    for _ in range(n_ops):
        op = rng.choice(["set", "add", "xor", "swap"])
        if op == "swap":
            a, b = rng.sample(range(4), 2)
            seq += [OP_SWAP, REG0 + a, REG0 + b]
            regs[a], regs[b] = regs[b], regs[a]
        else:
            r, v = rng.randrange(4), rng.randrange(16)
            seq += [{"set": OP_SET, "add": OP_ADD, "xor": OP_XOR}[op], REG0 + r, NUM0 + v]
            regs[r] = v if op == "set" else (regs[r] + v) % 16 if op == "add" else regs[r] ^ v
    q = rng.randrange(4)
    seq += [OP_QUERY, REG0 + q]
    gold = NUM0 + regs[q]
    return {"task": "T4", "x": seq + [gold], "pos": len(seq) - 1, "gold": gold,
            "candidates": list(range(NUM0, NUM0 + 16))}


# ---------------------------------------------------------------- oracles (must score 100%)
def oracle_single(ex):
    x, task = ex["x"], ex["task"]
    if task in ("T1", "T10"):
        sep = x.index(SEP)
        pairs = [(x[i], x[i + 2]) for i in range(2, sep, 3)]
        qkey = x[sep + 1]
        return next(v for kk, v in pairs if kk == qkey)
    if task == "T3":
        n, d = ex["n_pairs"], ex["dist"]
        mp = {}
        for i in range(n):
            b = 2 + 4 * i
            mp[tuple(x[b:b + 3])] = x[b + 3]
        qpos = 2 + 4 * n + d
        return mp[tuple(x[qpos:qpos + 3])]
    if task == "T4":
        regs = [None] * 4
        i = 2
        while x[i] != OP_QUERY:
            op, a1, a2 = x[i], x[i + 1], x[i + 2]
            if op == OP_SWAP:
                regs[a1 - REG0], regs[a2 - REG0] = regs[a2 - REG0], regs[a1 - REG0]
            elif op == OP_SET:
                regs[a1 - REG0] = a2 - NUM0
            elif op == OP_ADD:
                regs[a1 - REG0] = (regs[a1 - REG0] + a2 - NUM0) % 16
            elif op == OP_XOR:
                regs[a1 - REG0] ^= a2 - NUM0
            i += 3
        return NUM0 + regs[x[i + 1] - REG0]
    raise ValueError(task)


def oracle_t9(ex):
    x = ex["x"]
    sep = x.index(SEP)
    return all(x[p + 1] == x[3 + (p - sep)] for p in range(sep, len(x) - 1))


def oracle_check(examples):
    ok = 0
    for ex in examples:
        if ex["task"] == "T9":
            ok += bool(oracle_t9(ex))
        else:
            ok += bool(oracle_single(ex) == ex["gold"])
    return ok / max(1, len(examples))


def examples_hash(examples):
    h = hashlib.sha256()
    for ex in examples:
        h.update(json.dumps(ex, sort_keys=True).encode())
    return h.hexdigest()


def chance_baselines(examples):
    """Exact expected accuracy under uniform guessing: choice over candidates;
    free over the plausible value range (VAL range 112, NUM range 16)."""
    singles = [e for e in examples if e["task"] != "T9"]
    out = {}
    if singles:
        out["choice_chance"] = statistics.mean(1.0 / len(e["candidates"]) for e in singles)
        rng_size = 16 if singles[0]["task"] == "T4" else N_VAL
        out["free_range_chance"] = 1.0 / rng_size
        out["free_vocab_chance"] = 1.0 / VOCAB
    else:
        out["choice_chance"] = None
        out["free_range_chance"] = 1.0 / N_VAL
        out["free_vocab_chance"] = 1.0 / VOCAB
    return out


# ---------------------------------------------------------------- datasets (deterministic)
def stage1_batch(task):
    rng = random.Random(S1_BATCH_SEED[task])
    if task == "T1":
        return [gen_t1(rng, k=8) for _ in range(32)]
    if task == "T3":
        return [gen_t3(rng, n_pairs=32, dist=256) for _ in range(16)]
    return [gen_t9copy(rng, n=16) for _ in range(32)]


S2_TASKS = ["T1", "T3", "T9", "T4"]


def s2_example(rng, task):
    if task == "T1":
        return gen_t1(rng, k=4)
    if task == "T3":
        return gen_t3(rng, n_pairs=8, dist=64)
    if task == "T9":
        return gen_t9copy(rng, n=16)
    return gen_t4known(rng, n_ops=12)


def stage2_datasets():
    train, dev = {}, {}
    for ti, task in enumerate(S2_TASKS):
        rng = random.Random(S2_TRAIN_SEED + 1000 * ti)
        train[task] = [s2_example(rng, task) for _ in range(256)]
        rng = random.Random(S2_DEV_SEED + 1000 * ti)
        dev[task] = [s2_example(rng, task) for _ in range(200)]
    return train, dev


def stage3_dev(task):
    rng = random.Random(S3_DEV_SEED[task])
    if task == "T3":
        return [gen_t3(rng, n_pairs=32, dist=128) for _ in range(1000)]
    return [gen_t10(rng, k=8) for _ in range(1000)]


def stage3_stream_batch(rng, task, batch):
    if task == "T3":
        return [gen_t3(rng, n_pairs=32, dist=128) for _ in range(batch)]
    return [gen_t10(rng, k=8) for _ in range(batch)]


# ---------------------------------------------------------------- models / adapter
def transformer_dff_search():
    target = nt_count_params(build_model("C0", **TINY, d_ff=NT_DFF["C0"]))["non_embedding"]
    best, bestd = None, None
    for dff in range(128, 513, 16):
        cfg = Config(vocab=VOCAB, d_model=128, n_layers=4, n_heads=4, n_kv_heads=4,
                     head_dim=32, d_ff=dff, variant="base")
        torch.manual_seed(0)
        m = PalimpsaLM(cfg)
        nonemb = tf_count_params(m)[1]
        if best is None or abs(nonemb - target) < best:
            best, bestd = abs(nonemb - target), dff
        del m
    return bestd


def build_adapter(arm, seed, tr_dff):
    torch.manual_seed(seed)
    if arm == ARM_TR:
        cfg = Config(vocab=VOCAB, d_model=128, n_layers=4, n_heads=4, n_kv_heads=4,
                     head_dim=32, d_ff=tr_dff, variant="base")
        module = PalimpsaLM(cfg)
    else:
        module = build_model(arm, **TINY, d_ff=NT_DFF[arm])
    return Adapter(arm, module)


class Adapter:
    def __init__(self, arm, module):
        self.arm = arm
        self.module = module
        self.embed = module.embed

    def forward_hidden(self, idx, impl="chunk"):
        if self.arm == ARM_TR:
            m = self.module
            length = idx.shape[1]
            rope = rope_cache(length, m.cfg.head_dim, m.cfg.rope_base, idx.device)
            ctx = BatchContext(rope, None)
            x = m.embed(idx)
            for blk in m.blocks:
                x = blk(x, ctx)
            return m.norm_f(x)
        return self.module.forward_hidden(idx, impl=impl)

    def mixer_stats(self):
        if self.arm == ARM_TR:
            return []
        out = []
        for blk in self.module.blocks:
            mx = blk.mixer
            entry = {"state_norm": float(mx._last_state_norm) if mx._last_state_norm is not None else None}
            d = getattr(mx, "_last_decay", None)
            if d is not None:
                if isinstance(mx, GatedLinearMixer) and not mx.gated:
                    vals = mx.decay_values().detach().float().flatten()
                else:
                    vals = d.detach().float().flatten()
                    if vals.numel() > 65536:
                        stride = math.ceil(vals.numel() / 65536)
                        vals = vals[::stride]
                entry["decay"] = {
                    "min": float(vals.min()), "mean": float(vals.mean()),
                    "p1": float(torch.quantile(vals, 0.01)),
                    "p50": float(torch.quantile(vals, 0.5)),
                }
            out.append(entry)
        return out


# ---------------------------------------------------------------- batching / loss / eval
def targets_of(ex):
    if ex["task"] == "T9":
        return [(t["pos"], t["gold"]) for t in ex["targets"]]
    return [(ex["pos"], ex["gold"])]


def make_padded(seqs):
    T = max(len(s) for s in seqs)
    X = torch.full((len(seqs), T), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = torch.tensor(s)
    return X


def batch_loss(adapter, X, tgts_list):
    h = adapter.forward_hidden(X, impl="chunk")
    total, n = 0.0, 0
    W = adapter.embed.weight
    for i, tlist in enumerate(tgts_list):
        if not tlist:
            continue
        pos = torch.tensor([p for p, _ in tlist], device=h.device)
        gold = torch.tensor([g for _, g in tlist], device=h.device)
        logits = F.linear(h[i, pos], W)
        total = total + F.cross_entropy(logits.float(), gold, reduction="sum")
        n += len(tlist)
    return total / max(n, 1)


@torch.no_grad()
def eval_single(adapter, examples, device, batch_size=32):
    """Free (full-vocab argmax) and candidate-choice accuracy for single-answer tasks."""
    adapter.module.eval()
    free, choice = [], []
    for s0 in range(0, len(examples), batch_size):
        batch = examples[s0:s0 + batch_size]
        prefixes = [e["x"][:e["pos"] + 1] for e in batch]
        X = make_padded(prefixes).to(device)
        h = adapter.forward_hidden(X, impl="chunk")
        pos = torch.tensor([e["pos"] for e in batch], device=device)
        logits = F.linear(h[torch.arange(len(batch), device=device), pos],
                          adapter.embed.weight).float().cpu()
        for j, e in enumerate(batch):
            free.append(bool(int(torch.argmax(logits[j])) == e["gold"]))
            cand = e["candidates"]
            choice.append(bool(cand[int(torch.argmax(logits[j, cand]))] == e["gold"]))
    adapter.module.train()
    return {"n": len(examples), "free_acc": statistics.mean(free) if free else 0.0,
            "choice_acc": statistics.mean(choice) if choice else 0.0}


@torch.no_grad()
def eval_t9(adapter, examples, device, batch_size=32):
    """Teacher-forced token accuracy / exact-sequence, plus batched greedy free generation."""
    adapter.module.eval()
    tok_hits, n_tok, exact = 0, 0, []
    for s0 in range(0, len(examples), batch_size):
        batch = examples[s0:s0 + batch_size]
        X = make_padded([e["x"] for e in batch]).to(device)
        h = adapter.forward_hidden(X, impl="chunk")
        pred = F.linear(h, adapter.embed.weight).argmax(-1).cpu()
        for i, e in enumerate(batch):
            hits = [bool(int(pred[i, p]) == g) for p, g in targets_of(e)]
            tok_hits += sum(hits)
            n_tok += len(hits)
            exact.append(all(hits))
    # greedy free generation on the continuation (equal prefix lengths by construction)
    prompts = [e["x"][:e["prefix_len"]] for e in examples]
    golds = [e["x"][e["prefix_len"]:] for e in examples]
    cur = make_padded(prompts).to(device)
    gen = [[] for _ in examples]
    for _ in range(len(golds[0])):
        h = adapter.forward_hidden(cur, impl="chunk")
        nxt = F.linear(h[:, -1], adapter.embed.weight).argmax(-1)
        for i in range(len(examples)):
            gen[i].append(int(nxt[i]))
        cur = torch.cat([cur, nxt[:, None]], dim=1)
    free_exact = [gen[i] == golds[i] for i in range(len(examples))]
    adapter.module.train()
    return {"n": len(examples), "token_acc": tok_hits / max(n_tok, 1),
            "teacher_forced_exact": statistics.mean(exact),
            "free_gen_exact": statistics.mean(free_exact)}


def eval_task(adapter, examples, device):
    if examples and examples[0]["task"] == "T9":
        return eval_t9(adapter, examples, device)
    return eval_single(adapter, examples, device)


def train_token_acc(adapter, per_task_examples, device):
    """Mean per-token free accuracy over a {task: examples} dict (Stage2 saturation check)."""
    hits, tot = 0, 0
    for task, exs in per_task_examples.items():
        if task == "T9":
            r = eval_t9(adapter, exs, device)
            hits += r["token_acc"] * 16 * len(exs)
            tot += 16 * len(exs)
        else:
            r = eval_single(adapter, exs, device)
            hits += r["free_acc"] * len(exs)
            tot += len(exs)
    return hits / max(tot, 1)


# ---------------------------------------------------------------- budget / arm state
def load_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def budget_add(seconds, label):
    b = load_json(BUDGET_PATH, {"gpu_seconds": 0.0, "entries": []})
    b["gpu_seconds"] += float(seconds)
    b["entries"].append({"label": label, "seconds": float(seconds)})
    BUDGET_PATH.write_text(json.dumps(b, indent=1))
    return b["gpu_seconds"]


def budget_total():
    return float(load_json(BUDGET_PATH, {"gpu_seconds": 0.0}).get("gpu_seconds", 0.0))


def arm_state():
    return load_json(ARM_STATE_PATH, {})


def set_arm_status(arm, status, reason):
    st = arm_state()
    st[arm] = {"status": status, "reason": reason, "updated_runs": st.get(arm, {}).get("updated_runs", 0) + 1}
    ARM_STATE_PATH.write_text(json.dumps(st, indent=1))


def arm_blocked(arm):
    return arm_state().get(arm, {}).get("status") in ("blocked_stage0", "aborted_nonfinite")


# ---------------------------------------------------------------- training loop
class NonfiniteAbort(Exception):
    pass


class BudgetAbort(Exception):
    pass


def _cpu_tree(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu_tree(v) for v in obj)
    return obj


def save_dump(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_cpu_tree(kw), path)


def grad_norms_by_name(named_params):
    norms, bad = {}, []
    for name, p in named_params:
        if p.grad is None:
            continue
        v = float(p.grad.detach().float().norm())
        norms[name] = v if math.isfinite(v) else None
        if not math.isfinite(v):
            bad.append(name)
    return norms, bad


def train_run(record_path, *, stage, arm, seed, task_label, adapter, device,
              planned_steps, get_batch, periodic_evals=None, final_eval=None,
              saturation=None, rolling_ckpt=None, final_ckpt=None,
              budget_cap_s=GPU_BUDGET_S):
    """Train one run. get_batch(step) -> (X_cpu, tgts_list).
    periodic_evals: {step: callable(adapter)->dict}; saturation: {steps:set, fn}"""
    periodic_evals = periodic_evals or {}
    module = adapter.module
    module.train()
    named = list(module.named_parameters())
    opt = torch.optim.AdamW(module.parameters(), lr=3e-3, betas=(0.9, 0.95),
                            weight_decay=0.01, eps=1e-8)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    budget_start = budget_total()
    t0 = time.perf_counter()
    loss_curve, stats_curve, eval_events = [], [], {}
    sup_tokens = padded_tokens = 0
    steps_run = 0
    status, reason = "completed", None
    dump_path = None
    eval_s = 0.0
    final_loss = None
    try:
        for step in range(1, planned_steps + 1):
            lr_scale = min(1.0, step / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / planned_steps)))
            for g in opt.param_groups:
                g["lr"] = 3e-3 * lr_scale
            X_cpu, tgts = get_batch(step)
            sup_tokens += sum(len(t) for t in tgts)
            padded_tokens += X_cpu.numel()
            X = X_cpu.to(device)
            opt.zero_grad(set_to_none=True)
            loss = batch_loss(adapter, X, tgts)
            lv = float(loss.detach().item())
            final_loss = lv
            if not math.isfinite(lv):
                norms, bad = grad_norms_by_name(named)
                dump_path = OUT / "dumps" / f"{stage}_{arm}_s{seed}_{task_label}_step{step}.pt"
                save_dump(dump_path, stage=stage, arm=arm, seed=seed, task=task_label, step=step,
                          kind="nonfinite_loss", loss=lv, model_state=module.state_dict(),
                          optimizer_state=opt.state_dict(), batch=X_cpu, targets=tgts,
                          grad_norms=norms, bad_grad_params=bad, mixer_stats=adapter.mixer_stats(),
                          lr=opt.param_groups[0]["lr"])
                raise NonfiniteAbort(f"nonfinite loss {lv} at step {step}")
            loss.backward()
            # finite-grad check BEFORE clipping/stepping (foreach norms, one probe)
            grads = [p.grad for _, p in named if p.grad is not None]
            probe = torch._foreach_norm(grads, 2.0)
            probe_t = torch.stack([p.float() for p in probe]) if probe else torch.zeros(1, device=device)
            if not bool(torch.isfinite(probe_t).all().item()):
                norms, bad = grad_norms_by_name(named)
                dump_path = OUT / "dumps" / f"{stage}_{arm}_s{seed}_{task_label}_step{step}.pt"
                save_dump(dump_path, stage=stage, arm=arm, seed=seed, task=task_label, step=step,
                          kind="nonfinite_grad", loss=lv, model_state=module.state_dict(),
                          optimizer_state=opt.state_dict(), batch=X_cpu, targets=tgts,
                          grad_norms=norms, bad_grad_params=bad, mixer_stats=adapter.mixer_stats(),
                          lr=opt.param_groups[0]["lr"])
                raise NonfiniteAbort(f"nonfinite grad at step {step}; bad={bad[:8]}")
            gnorm = float(torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0))
            opt.step()
            steps_run = step
            if step % 10 == 0 or step == planned_steps:
                loss_curve.append({"step": step, "loss": lv, "grad_norm": gnorm,
                                   "lr": opt.param_groups[0]["lr"]})
            if step % 50 == 0:
                stats_curve.append({"step": step, "layers": adapter.mixer_stats()})
            if step % 250 == 0:
                # periodic health: params + optimizer state finite
                pnorms = torch._foreach_norm([p for _, p in named], 2.0)
                pt = torch.stack([p.float() for p in pnorms])
                if not bool(torch.isfinite(pt).all().item()):
                    dump_path = OUT / "dumps" / f"{stage}_{arm}_s{seed}_{task_label}_step{step}.pt"
                    save_dump(dump_path, stage=stage, arm=arm, seed=seed, task=task_label, step=step,
                              kind="nonfinite_params", loss=lv, model_state=module.state_dict(),
                              optimizer_state=opt.state_dict(), batch=X_cpu, targets=tgts,
                              mixer_stats=adapter.mixer_stats())
                    raise NonfiniteAbort(f"nonfinite params at step {step}")
                elapsed = time.perf_counter() - t0
                if budget_start + elapsed > budget_cap_s:
                    raise BudgetAbort(f"GPU budget exceeded at step {step}")
                if rolling_ckpt is not None:
                    rolling_ckpt.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(_cpu_tree(module.state_dict()), rolling_ckpt)
            if step in periodic_evals:
                te = time.perf_counter()
                eval_events[str(step)] = periodic_evals[step](adapter)
                eval_s += time.perf_counter() - te
                module.train()
            if saturation is not None and step in saturation["steps"]:
                te = time.perf_counter()
                stop, metrics = saturation["fn"](adapter, step)
                eval_s += time.perf_counter() - te
                module.train()
                eval_events[f"saturation@{step}"] = metrics
                if stop:
                    reason = f"train_saturation@{step}"
                    break
    except NonfiniteAbort as e:
        status, reason = "aborted_nonfinite", str(e)
    except BudgetAbort as e:
        status, reason = "budget_aborted", str(e)
    wall = time.perf_counter() - t0
    metrics = {}
    if status == "completed" and final_eval is not None:
        te = time.perf_counter()
        metrics = final_eval(adapter)
        eval_s += time.perf_counter() - te
        module.train()
    if final_ckpt is not None and status == "completed":
        final_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(_cpu_tree(module.state_dict()), final_ckpt)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    record = {
        "stage": stage, "arm": arm, "seed": seed, "task": task_label, "status": status,
        "reason": reason, "steps_planned": planned_steps, "steps_run": steps_run,
        "supervised_tokens": sup_tokens, "padded_tokens": padded_tokens,
        "wall_s": wall, "eval_s_included": eval_s,
        "tok_s_padded": padded_tokens / wall if wall > 0 else 0.0,
        "peak_gib": peak, "final_loss": final_loss, "dump_path": str(dump_path) if dump_path else None,
        "loss_curve": loss_curve, "stats_curve": stats_curve,
        "eval_events": eval_events, "metrics": metrics,
    }
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=1))
    if device == "cuda":
        budget_add(wall, f"{stage}_{arm}_s{seed}_{task_label}")
    return record


def run_training_job(*, stage, arm, seed, task_label, tr_dff, device, **kw):
    record_path = OUT / stage / f"{arm}_s{seed}_{task_label}.json"
    if record_path.exists():
        rec = json.loads(record_path.read_text())
        if rec["status"] in ("completed", "aborted_nonfinite"):
            print(f"skip done {record_path.name} status={rec['status']}", flush=True)
            return rec
    if budget_total() >= GPU_BUDGET_S:
        rec = {"stage": stage, "arm": arm, "seed": seed, "task": task_label,
               "status": "budget_skipped", "reason": "GPU budget exhausted before launch"}
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(rec, indent=1))
        return rec
    adapter = build_adapter(arm, seed, tr_dff)
    adapter.module.to(device)
    final_ckpt = OUT / "ckpts" / f"{stage}_{arm}_s{seed}_{task_label}.pt"
    rec = train_run(record_path, stage=stage, arm=arm, seed=seed, task_label=task_label,
                    adapter=adapter, device=device, final_ckpt=final_ckpt, **kw)
    print(f"{stage} {arm} s{seed} {task_label}: {rec['status']} steps={rec['steps_run']}/{rec['steps_planned']} "
          f"loss={rec['final_loss']} wall={rec['wall_s']:.0f}s suptok={rec['supervised_tokens']}", flush=True)
    if device == "cuda":
        del adapter
        torch.cuda.empty_cache()
    return rec


# ---------------------------------------------------------------- Stage 0
def _rel2(a, b):
    return float(((a - b).norm() / (b.norm() + 1e-30)).item())


def stage0_core_case(arm, scenario, T, chunk, device):
    B, H, dk = 2, 4, 16
    g = torch.Generator(device="cpu").manual_seed(abs(hash((arm, scenario, T, chunk))) % (2**31))
    def rnd(*shape):
        return torch.randn(*shape, generator=g)
    q = rnd(B, T, H, dk)
    k = rnd(B, T, H, dk)
    v = rnd(B, T, H, dk)
    weight = rnd(B, T, H * dk)
    if arm == "A":
        mx = DeltaMixer(d_model=32, n_heads=H, head_dim=dk, chunk=chunk)
        beta = torch.sigmoid(rnd(B, T, H))
        if scenario.startswith("const"):
            w = torch.full((B, T, H), float(scenario[5:]))
        elif scenario == "rand_unif_005_099":
            w = 0.05 + 0.94 * torch.rand(B, T, H, generator=g)
        else:  # rand_low_005_06
            w = 0.05 + 0.55 * torch.rand(B, T, H, generator=g)
        ins = [q, k, v, beta, w]
        names = ["q", "k", "v", "beta", "w"]
    else:
        mx = GatedLinearMixer(d_model=H * dk, n_heads=H, head_dim=dk, chunk=chunk,
                               gated=(arm == "B"))
        if scenario.startswith("const"):
            f = torch.full((B, T, H, dk), float(scenario[5:]))
        elif scenario == "rand_channel_08_099":
            f = 0.8 + 0.19 * torch.rand(B, T, H, dk, generator=g)
        elif scenario == "rand_scalar_08_099":
            f = (0.8 + 0.19 * torch.rand(B, T, H, 1, generator=g)).expand(B, T, H, dk).contiguous()
        else:  # diag_const0.5 (non-blocking for B/C0, unreachable f<0.8)
            f = torch.full((B, T, H, dk), 0.5)
        ins = [q, k, v, f]
        names = ["q", "k", "v", "f"]
    mx = mx.to(device)
    wt = weight.to(device)
    results = {}
    for impl in ("chunk", "seq"):
        tensors = [t.clone().detach().to(device).requires_grad_(True) for t in ins]
        y = mx.forward_from_prep(*tensors, impl=impl)
        loss = (y * wt).sum() + 0.01 * (y * y).sum()
        loss.backward()
        results[impl] = (y.detach(), [t.grad.clone() if t.grad is not None else None for t in tensors])
    yc, gc = results["chunk"]
    ys, gs = results["seq"]
    per = {}
    finite = bool(torch.isfinite(yc).all().item())
    worst = _rel2(yc, ys)
    for nm, a, b in zip(names, gc, gs):
        fin = bool(torch.isfinite(a).all().item()) if a is not None else False
        finite = finite and fin
        rel = _rel2(a, b) if (a is not None and b is not None and fin and torch.isfinite(b).all()) else None
        per[nm] = {"finite_chunk": fin, "rel2": rel}
        if rel is not None:
            worst = max(worst, rel)
    passed = finite and worst < 1e-4 and all(p["rel2"] is not None and p["rel2"] < 1e-4 for p in per.values())
    return {"arm": arm, "scenario": scenario, "T": T, "chunk": chunk,
            "finite_chunk": finite, "worst_rel2": worst, "per_input": per, "pass": bool(passed)}


def stage0_model_case(arm, device):
    torch.manual_seed(0)
    m = build_model(arm, **TINY, d_ff=NT_DFF[arm]).to(device)
    g = torch.Generator().manual_seed(777)
    idx = torch.randint(0, VOCAB, (2, 256), generator=g).to(device)
    named = list(m.named_parameters())
    outs = {}
    for impl in ("chunk", "seq"):
        m.zero_grad(set_to_none=True)
        logits = m(idx, impl=impl)
        loss = logits.float().pow(2).mean()
        loss.backward()
        outs[impl] = (float(loss.item()), [p.grad.clone() if p.grad is not None else None for _, p in named])
    (lc, gc), (ls, gs) = outs["chunk"], outs["seq"]
    per, finite, worst = {}, True, 0.0
    ssd = sss = 0.0
    for (nm, _), a, b in zip(named, gc, gs):
        fin = bool(torch.isfinite(a).all().item()) if a is not None else False
        finite = finite and fin
        rel = _rel2(a, b) if (a is not None and b is not None and fin) else None
        per[nm] = {"finite_chunk": fin, "rel2": rel}
        if rel is not None:
            worst = max(worst, rel)
            ssd += float((a - b).float().pow(2).sum())
            sss += float(b.float().pow(2).sum())
    global_rel = math.sqrt(ssd / max(sss, 1e-30))
    passed = finite and worst < 1e-3
    return {"arm": arm, "finite_chunk": finite, "worst_param_rel2": worst,
            "global_rel2": global_rel, "loss_chunk": lc, "loss_seq": ls,
            "pass": bool(passed), "per_param_worst5": dict(
                sorted(per.items(), key=lambda kv: -(kv[1]["rel2"] or 0))[:5])}


def cmd_stage0(args):
    header = load_json(HEADER_PATH, None)
    if header is None:
        raise SystemExit("header.json missing: run freeze first")
    device = DEVICE
    t0 = time.perf_counter()
    cases = []
    a_scen = [f"const{x}" for x in (0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99)] + ["rand_unif_005_099", "rand_low_005_06"]
    bc_scen = [f"const{x}" for x in (0.8, 0.85, 0.9, 0.99)] + ["rand_channel_08_099", "rand_scalar_08_099"]
    plan = ([("A", s) for s in a_scen] + [("B", s) for s in bc_scen] + [("C0", s) for s in bc_scen])
    for arm, scen in plan:
        for T in (64, 65, 256, 1024):
            for chunk in (16, 32, 64):
                rec = stage0_core_case(arm, scen, T, chunk, device)
                cases.append(rec)
        print(f"stage0 core {arm} {scen}: done ({sum(c['pass'] for c in cases if c['arm']==arm)} pass cumul)", flush=True)
    diag = [stage0_core_case(arm, "diag_const0.5", 256, 64, device) for arm in ("B", "C0")]
    model_cases = [stage0_model_case(arm, device) for arm in ARMS_NT]
    # A gradcheck (fp64, CPU, small) — user condition for the A fix
    gradcheck_ok = True
    try:
        torch.manual_seed(3)
        mx = DeltaMixer(d_model=8, n_heads=2, head_dim=4, chunk=64).double()
        g = torch.Generator().manual_seed(11)
        B, T, H, dk = 1, 20, 2, 4
        q = torch.randn(B, T, H, dk, generator=g, dtype=torch.float64).requires_grad_(True)
        k = torch.randn(B, T, H, dk, generator=g, dtype=torch.float64).requires_grad_(True)
        v = torch.randn(B, T, H, dk, generator=g, dtype=torch.float64).requires_grad_(True)
        beta = torch.rand(B, T, H, generator=g, dtype=torch.float64).requires_grad_(True)
        w = (0.15 + 0.45 * torch.rand(B, T, H, generator=g, dtype=torch.float64)).requires_grad_(True)
        gradcheck_ok = bool(torch.autograd.gradcheck(
            lambda *ins: mx.forward_from_prep(*ins, impl="chunk"), (q, k, v, beta, w),
            eps=1e-6, atol=1e-4, rtol=1e-3, nondet_tol=1e-5))
    except Exception as e:  # recorded, blocks A
        gradcheck_ok = False
        print("A gradcheck exception:", repr(e), flush=True)
    wall = time.perf_counter() - t0
    arms = {}
    for arm in ARMS_NT:
        core = [c for c in cases if c["arm"] == arm]
        mc = next(m["pass"] for m in model_cases if m["arm"] == arm)
        ok = all(c["pass"] for c in core) and mc
        if arm == "A":
            ok = ok and gradcheck_ok
        arms[arm] = {
            "core_cases": len(core), "core_pass": sum(c["pass"] for c in core),
            "core_worst_rel2": max(c["worst_rel2"] for c in core),
            "core_failures": [c for c in core if not c["pass"]][:20],
            "model_level_pass": bool(mc),
            "gradcheck_fp64_pass": bool(gradcheck_ok) if arm == "A" else None,
            "qualified": bool(ok),
        }
        set_arm_status(arm, "qualified" if ok else "blocked_stage0",
                       "stage0 pass" if ok else "stage0 fail (see stage0.json)")
    out = {"arms": arms, "model_cases": model_cases, "diagnostic_unreachable_f05": diag,
           "wall_s": wall, "device": device}
    (OUT / "stage0.json").write_text(json.dumps(out, indent=1))
    if device == "cuda":
        budget_add(wall, "stage0")
    print(json.dumps({a: {"qualified": v["qualified"], "core": f"{v['core_pass']}/{v['core_cases']}",
                          "model": v["model_level_pass"]} for a, v in arms.items()}, indent=1), flush=True)
    print(f"stage0 wall {wall:.0f}s; cumulative GPU {budget_total()/3600:.2f} h", flush=True)


# ---------------------------------------------------------------- Stage 1
def cmd_stage1(args):
    header = load_json(HEADER_PATH, None)
    tr_dff = header["arms"]["transformer"]["d_ff"]
    device = DEVICE
    batches = {t: stage1_batch(t) for t in ("T1", "T3", "T9")}
    for t, exs in batches.items():
        assert examples_hash(exs) == header["datasets"]["stage1_batches"][t]["sha256"], t
        assert oracle_check(exs) == 1.0, t
    tasks = ["T1", "T3", "T9"]
    records = {}

    def make_job(arm, seed, task):
        exs = batches[task]
        X = make_padded([e["x"] for e in exs])
        tgts = [targets_of(e) for e in exs]
        def get_batch(step):
            return X, tgts
        def train_acc_eval(adapter):
            r = eval_task(adapter, exs, device)
            if task == "T9":
                return {"train_token_acc": r["token_acc"], **r}
            return {"train_free_acc": r["free_acc"], "train_choice_acc": r["choice_acc"], "n": r["n"]}
        periodic = {s: (lambda a: train_acc_eval(a)) for s in range(250, 1501, 250)}
        return run_training_job(stage="stage1", arm=arm, seed=seed, task_label=task, tr_dff=tr_dff,
                                device=device, planned_steps=1500, get_batch=get_batch,
                                periodic_evals=periodic, final_eval=lambda a: train_acc_eval(a))

    for seed in STAGE_RUN_SEED["stage1"]:
        for task in tasks:
            records[f"{ARM_TR}_s{seed}_{task}"] = make_job(ARM_TR, seed, task)
    def tr_pass(rec):
        if rec["status"] != "completed":
            return False
        acc = rec["metrics"].get("train_token_acc", rec["metrics"].get("train_free_acc", 0.0))
        return acc >= 0.95
    tr_ok = all(tr_pass(r) for r in records.values())
    gate = {"transformer_pass": bool(tr_ok),
            "per_run": {k: {"status": v["status"], "metrics": v.get("metrics")} for k, v in records.items()}}
    (OUT / "stage1_gate.json").write_text(json.dumps(gate, indent=1))
    if not tr_ok:
        print("STAGE1 GATE FAIL: Transformer positive control did not pass; NT arms not run, NO-GO.", flush=True)
        return 3
    for arm in ARMS_NT:
        if arm_blocked(arm):
            print(f"skip arm {arm}: {arm_state().get(arm)}", flush=True)
            continue
        for seed in STAGE_RUN_SEED["stage1"]:
            for task in tasks:
                if arm_blocked(arm):
                    break
                rec = make_job(arm, seed, task)
                records[f"{arm}_s{seed}_{task}"] = rec
                if rec["status"] == "aborted_nonfinite":
                    set_arm_status(arm, "aborted_nonfinite", rec["reason"])
    (OUT / "stage1_gate.json").write_text(json.dumps(
        {"transformer_pass": True,
         "per_run": {k: {"status": v["status"], "metrics": v.get("metrics")} for k, v in records.items()}}, indent=1))
    print("STAGE1 done. Cumulative GPU %.2f h" % (budget_total() / 3600), flush=True)
    return 0


# ---------------------------------------------------------------- Stage 2
def cmd_stage2(args):
    header = load_json(HEADER_PATH, None)
    g1 = load_json(OUT / "stage1_gate.json", None)
    if g1 is None or not g1.get("transformer_pass"):
        raise SystemExit("Stage1 Transformer gate not passed; Stage2 refused.")
    tr_dff = header["arms"]["transformer"]["d_ff"]
    device = DEVICE
    train_data, dev_data = stage2_datasets()
    for task in S2_TASKS:
        assert examples_hash(dev_data[task]) == header["datasets"]["stage2_dev"][task]["sha256"], task
        assert oracle_check(dev_data[task]) == 1.0, task
        assert oracle_check(train_data[task]) == 1.0, task
    records = {}

    def make_job(arm, seed):
        state = {"epoch": -1, "iters": None}
        def epoch_batches(epoch):
            rng = random.Random(95000 + seed * 10000 + epoch)
            per_task = {}
            for task in S2_TASKS:
                idxs = list(range(len(train_data[task])))
                rng.shuffle(idxs)
                per_task[task] = [idxs[i:i + 32] for i in range(0, len(idxs), 32)]
            batches = []
            for bi in range(8):
                for task in S2_TASKS:
                    sel = per_task[task][bi]
                    exs = [train_data[task][i] for i in sel]
                    batches.append((make_padded([e["x"] for e in exs]), [targets_of(e) for e in exs]))
            return iter(batches)
        def get_batch(step):
            epoch = (step - 1) // 32
            if state["epoch"] != epoch:
                state["epoch"] = epoch
                state["iters"] = epoch_batches(epoch)
            return next(state["iters"])
        def sat_fn(adapter, step):
            acc = train_token_acc(adapter, train_data, device)
            return (acc >= 0.99, {"train_token_acc": acc})
        def final_eval(adapter):
            out = {}
            for task in S2_TASKS:
                r = eval_task(adapter, dev_data[task], device)
                tr = eval_task(adapter, train_data[task], device)
                if task == "T9":
                    out[task] = {"holdout_token_acc": r["token_acc"], "holdout_exact": r["teacher_forced_exact"],
                                 "holdout_free_gen_exact": r["free_gen_exact"],
                                 "train_token_acc": tr["token_acc"]}
                else:
                    out[task] = {"holdout_free_acc": r["free_acc"], "holdout_choice_acc": r["choice_acc"],
                                 "train_free_acc": tr["free_acc"]}
            return out
        return run_training_job(stage="stage2", arm=arm, seed=seed, task_label="ALL", tr_dff=tr_dff,
                                device=device, planned_steps=6400, get_batch=get_batch,
                                saturation={"steps": set(range(128, 6401, 128)), "fn": sat_fn},
                                final_eval=final_eval)

    for seed in STAGE_RUN_SEED["stage2"]:
        records[f"{ARM_TR}_s{seed}"] = make_job(ARM_TR, seed)
    def holdout_ok(rec):
        if rec["status"] != "completed":
            return False
        m = rec.get("metrics", {})
        for task in S2_TASKS:
            v = m.get(task, {}).get("holdout_token_acc", m.get(task, {}).get("holdout_free_acc", 0.0))
            if v < 0.80:
                return False
        return True
    tr_ok = all(holdout_ok(r) for r in records.values())
    (OUT / "stage2_gate.json").write_text(json.dumps(
        {"transformer_pass": bool(tr_ok),
         "per_run": {k: {"status": v["status"], "metrics": v.get("metrics")} for k, v in records.items()}}, indent=1))
    if not tr_ok:
        # R8 (runs/p1d/progress.md): complete NT Stage2 arms diagnostically inside
        # Stage2 only; gate file keeps transformer_pass=false and Stage3 stays blocked.
        print("STAGE2 GATE FAIL: Transformer did not pass holdout>=0.80 all tasks/seeds; NO-GO to Stage3. "
              "Completing NT Stage2 arms diagnostically (R8).", flush=True)
    for arm in ARMS_NT:
        if arm_blocked(arm):
            continue
        for seed in STAGE_RUN_SEED["stage2"]:
            if arm_blocked(arm):
                break
            rec = make_job(arm, seed)
            records[f"{arm}_s{seed}"] = rec
            if rec["status"] == "aborted_nonfinite":
                set_arm_status(arm, "aborted_nonfinite", rec["reason"])
    (OUT / "stage2_gate.json").write_text(json.dumps(
        {"transformer_pass": bool(tr_ok),
         "per_run": {k: {"status": v["status"], "metrics": v.get("metrics")} for k, v in records.items()}}, indent=1))
    print("STAGE2 done. Cumulative GPU %.2f h" % (budget_total() / 3600), flush=True)
    return 0 if tr_ok else 3


# ---------------------------------------------------------------- Stage 3
def cmd_stage3(args):
    header = load_json(HEADER_PATH, None)
    g2 = load_json(OUT / "stage2_gate.json", None)
    if g2 is None or not g2.get("transformer_pass"):
        raise SystemExit("Stage2 Transformer gate not passed; Stage3 refused.")
    tr_dff = header["arms"]["transformer"]["d_ff"]
    device = DEVICE
    dev = {}
    for task in ("T3", "T10"):
        dev[task] = stage3_dev(task)
        assert examples_hash(dev[task]) == header["datasets"]["stage3_dev"][task]["sha256"], task
        assert oracle_check(dev[task]) == 1.0, task
    cfg = {"T3": {"batch": 16, "steps": 3125}, "T10": {"batch": 32, "steps": 1563}}
    records = {}

    def make_job(arm, seed, task):
        rng = random.Random(S3_STREAM_SEED[task] + seed)
        batch = cfg[task]["batch"]
        steps = cfg[task]["steps"]
        def get_batch(step):
            exs = stage3_stream_batch(rng, task, batch)
            return make_padded([e["x"] for e in exs]), [targets_of(e) for e in exs]
        def holdout_eval(adapter):
            r = eval_single(adapter, dev[task], device)
            return {"holdout_free_acc": r["free_acc"], "holdout_choice_acc": r["choice_acc"]}
        periodic = {int(steps * f): (lambda a: holdout_eval(a)) for f in (0.25, 0.5, 0.75)}
        rolling = OUT / "ckpts" / f"stage3_{arm}_s{seed}_{task}_latest.pt"
        return run_training_job(stage="stage3", arm=arm, seed=seed, task_label=task, tr_dff=tr_dff,
                                device=device, planned_steps=steps, get_batch=get_batch,
                                periodic_evals=periodic, final_eval=lambda a: holdout_eval(a),
                                rolling_ckpt=rolling)

    for seed in STAGE_RUN_SEED["stage3"]:
        for task in ("T3", "T10"):
            records[f"{ARM_TR}_s{seed}_{task}"] = make_job(ARM_TR, seed, task)
    def ok(rec):
        return rec["status"] == "completed" and rec.get("metrics", {}).get("holdout_free_acc", 0.0) >= 0.80 \
            and rec["supervised_tokens"] >= 50000
    tr_ok = all(ok(r) for r in records.values())
    (OUT / "stage3_gate.json").write_text(json.dumps(
        {"transformer_pass": bool(tr_ok),
         "per_run": {k: {"status": v["status"], "metrics": v.get("metrics"),
                         "supervised_tokens": v.get("supervised_tokens")} for k, v in records.items()}}, indent=1))
    if not tr_ok:
        print("STAGE3 GATE FAIL: Transformer did not reach free>=0.80 both tasks all seeds; NO-GO.", flush=True)
        return 3
    for arm in ARMS_NT:
        if arm_blocked(arm):
            continue
        for seed in STAGE_RUN_SEED["stage3"]:
            for task in ("T3", "T10"):
                if arm_blocked(arm):
                    break
                rec = make_job(arm, seed, task)
                records[f"{arm}_s{seed}_{task}"] = rec
                if rec["status"] == "aborted_nonfinite":
                    set_arm_status(arm, "aborted_nonfinite", rec["reason"])
    (OUT / "stage3_gate.json").write_text(json.dumps(
        {"transformer_pass": True,
         "per_run": {k: {"status": v["status"], "metrics": v.get("metrics"),
                         "supervised_tokens": v.get("supervised_tokens")} for k, v in records.items()}}, indent=1))
    print("STAGE3 done. Cumulative GPU %.2f h" % (budget_total() / 3600), flush=True)
    return 0


# ---------------------------------------------------------------- freeze / smoke
def sha256_file(p: Path):
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def cmd_freeze(args):
    if HEADER_PATH.exists():
        raise SystemExit("header.json already exists — refusing to overwrite a frozen protocol")
    OUT.mkdir(parents=True, exist_ok=True)
    tr_dff = transformer_dff_search()
    params = {}
    for arm in ARMS_NT:
        torch.manual_seed(0)
        params[arm] = nt_count_params(build_model(arm, **TINY, d_ff=NT_DFF[arm]))
    torch.manual_seed(0)
    cfg = Config(vocab=VOCAB, d_model=128, n_layers=4, n_heads=4, n_kv_heads=4,
                 head_dim=32, d_ff=tr_dff, variant="base")
    total_tr, nonemb_tr = tf_count_params(PalimpsaLM(cfg))
    params[ARM_TR] = {"total": total_tr, "embedding": VOCAB * 128, "non_embedding": nonemb_tr}
    datasets = {"stage1_batches": {}, "stage2_train": {}, "stage2_dev": {}, "stage3_dev": {}}
    for t in ("T1", "T3", "T9"):
        exs = stage1_batch(t)
        assert oracle_check(exs) == 1.0, t
        datasets["stage1_batches"][t] = {"sha256": examples_hash(exs), "n": len(exs),
                                         "chance": chance_baselines(exs),
                                         "supervised_tokens_per_batch": sum(len(targets_of(e)) for e in exs)}
    train_data, dev_data = stage2_datasets()
    for t in S2_TASKS:
        assert oracle_check(train_data[t]) == 1.0 and oracle_check(dev_data[t]) == 1.0, t
        datasets["stage2_train"][t] = {"sha256": examples_hash(train_data[t]), "n": len(train_data[t]),
                                       "chance": chance_baselines(train_data[t])}
        datasets["stage2_dev"][t] = {"sha256": examples_hash(dev_data[t]), "n": len(dev_data[t]),
                                     "chance": chance_baselines(dev_data[t])}
    for t in ("T3", "T10"):
        exs = stage3_dev(t)
        assert oracle_check(exs) == 1.0, t
        datasets["stage3_dev"][t] = {"sha256": examples_hash(exs), "n": len(exs),
                                     "chance": chance_baselines(exs)}
    header = {
        "protocol": "P1-D",
        "frozen_before_training": True,
        "device": DEVICE,
        "device_name": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
        "torch": torch.__version__,
        "gpu_budget_h_max": 5.0,
        "resources": "local RTX 2050 only, $0, no Kaggle/Modal/SWM, no full pretraining, no P2",
        "training": {"precision": "fp32 (no autocast/GradScaler)", "optimizer": "AdamW lr3e-3 betas(.9,.95) wd0.01 eps1e-8",
                     "schedule": "P1 warmup50+cosine to 0.1x over planned steps", "clip": 1.0,
                     "finite_check": "loss+grads every step before step; params/optimiser health every 250; dump+stop arm on first nonfinite"},
        "arms": {"nt_geometry": TINY, "nt_d_ff": NT_DFF,
                 "transformer": {"variant": "base (RoPE, MHA)", "d_ff": tr_dff, "n_kv_heads": 4}},
        "params": params,
        "stage0": {"core": "fp32 seq-vs-chunk, all grads finite and rel2<1e-4 per input+forward; "
                           "A w const {0.05,0.1,0.3,0.5,0.7,0.9,0.99}+rand[0.05,0.99]+randlow[0.05,0.6]; "
                           "B/C0 f const {0.8,0.85,0.9,0.99}+rand channel/scalar [0.8,0.99] (reachable range); "
                           "T {64,65,256,1024} x chunk {16,32,64}",
                   "model": "tiny model pair chunk-vs-seq, all chunk grads finite, worst per-param rel2<1e-3",
                   "A_fix_condition": "adaptive-subchunk backward (Wcum>=1e-4 per subchunk) allowed only if fp64 gradcheck passes and Stage0 core passes; else A blocked"},
        "stage1": {"tasks": {"T1": "k8 exact, batch32", "T3": "n32 d256 single-query, batch16", "T9": "copy16, batch32"},
                   "steps": 1500, "seeds": [1, 2],
                   "pass": "train free/token accuracy >=0.95 per task per run (Transformer gate: all seeds x tasks)"},
        "stage2": {"train_examples_total": 1024, "per_task": 256, "tasks": {"T1": "k4", "T3": "n8 d64",
                   "T9": "copy16", "T4": "known-register n_ops12"},
                   "dev_per_task": 200, "max_epochs": 200, "batch_per_task": 32,
                   "saturation_stop": "train token acc>=0.99 evaluated on train set every 128 steps",
                   "pass": "holdout free/token acc >=0.80 every task (Transformer gate: all seeds)"},
        "stage3": {"deciding_tasks": {"T3": "n32 d128 single-query, batch16, 3125 steps = 50000 supervised tokens",
                                     "T10": "k8 corrupt{1,2,4} clean-qkey, batch32, 1563 steps = 50016 supervised tokens"},
                   "seeds": [1, 2, 3],
                   "transformer_pass": "holdout free acc >=0.80 both tasks, all seeds, >=50000 supervised tokens/run"},
        "progression_rule": "Transformer positive control runs first in each stage; if it fails a stage gate, later arms/stages are not launched (NO-GO). A nonfinite abort stops that arm entirely. Stage0-blocked arms are excluded.",
        "datasets": datasets,
        "master_seeds": {"stage1_batches": S1_BATCH_SEED, "stage2_train": S2_TRAIN_SEED, "stage2_dev": S2_DEV_SEED,
                         "stage3_dev": S3_DEV_SEED, "stage3_stream": S3_STREAM_SEED},
        "code_sha256": {
            "scripts/p1d_run.py": sha256_file(Path(__file__)),
            "palimpsa/nontransformer.py": sha256_file(ROOT / "palimpsa/nontransformer.py"),
            "palimpsa/model.py": sha256_file(ROOT / "palimpsa/model.py"),
            "tests/test_t16_p1d_a_grad.py": sha256_file(ROOT / "tests/test_t16_p1d_a_grad.py"),
        },
    }
    HEADER_PATH.write_text(json.dumps(header, indent=1))
    print("frozen:", HEADER_PATH)
    print(json.dumps({k: params[k] for k in params}, indent=1))
    print("datasets oracle-validated 100%; header written before any training.")


def cmd_smoke(args):
    """Pre-freeze harness validation on CPU (no experiment results, no GPU budget)."""
    device = "cpu"
    tr_dff = transformer_dff_search()
    for task in ("T1", "T3", "T9"):
        exs = stage1_batch(task)[:4]
        assert oracle_check(exs) == 1.0, task
    train_data, dev_data = stage2_datasets()
    for t in S2_TASKS:
        assert oracle_check(dev_data[t]) == 1.0, t
    for t in ("T3", "T10"):
        assert oracle_check(stage3_dev(t)) == 1.0, t
    print("oracle: all datasets 100%")
    for arm in ALL_ARMS:
        adapter = build_adapter(arm, 1, tr_dff)
        exs = stage1_batch("T1")[:4]
        X = make_padded([e["x"] for e in exs])
        tgts = [targets_of(e) for e in exs]
        opt = torch.optim.AdamW(adapter.module.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)
        losses = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            loss = batch_loss(adapter, X, tgts)
            losses.append(float(loss.item()))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.module.parameters(), 1.0)
            opt.step()
        r = eval_single(adapter, stage1_batch("T1")[:4], device)
        assert all(math.isfinite(x) for x in losses), (arm, losses)
        print(f"smoke {arm}: losses={['%.3f' % x for x in losses]} eval={r}")
        del adapter
    print("smoke OK (CPU, pre-freeze, not counted in GPU budget)")


# ---------------------------------------------------------------- analyze / manifest
T_CRIT = {1: 12.706, 2: 4.303}


def mean_ci95(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "ci95": None}
    m = statistics.mean(vals)
    if len(vals) == 1:
        return {"n": 1, "mean": m, "sd": 0.0, "ci95": [m, m]}
    sd = statistics.stdev(vals)
    half = T_CRIT[len(vals) - 1] * sd / math.sqrt(len(vals))
    return {"n": len(vals), "mean": m, "sd": sd, "ci95": [max(0.0, m - half), min(1.0, m + half)]}


def load_records(stage):
    recs = {}
    d = OUT / stage
    if d.exists():
        for p in sorted(d.glob("*.json")):
            recs[p.stem] = json.loads(p.read_text())
    return recs


def cmd_analyze(args):
    header = load_json(HEADER_PATH, {})
    s0 = load_json(OUT / "stage0.json", {})
    gates = {s: load_json(OUT / f"{s}_gate.json", None) for s in ("stage1", "stage2", "stage3")}
    recs = {s: load_records(s) for s in ("stage1", "stage2", "stage3")}
    budget = load_json(BUDGET_PATH, {"gpu_seconds": 0.0, "entries": []})
    armst = arm_state()
    # Stage 3 statistics
    stage3_stats = {}
    for task in ("T3", "T10"):
        stage3_stats[task] = {}
        for arm in ALL_ARMS:
            vals = []
            for seed in (1, 2, 3):
                r = recs["stage3"].get(f"{arm}_s{seed}_{task}")
                if r and r["status"] == "completed":
                    vals.append(r["metrics"].get("holdout_free_acc"))
            stage3_stats[task][arm] = mean_ci95(vals)
        for arm in ("A", "B", "C0"):
            diffs = []
            for seed in (1, 2, 3):
                ra = recs["stage3"].get(f"{arm}_s{seed}_{task}")
                rc = recs["stage3"].get(f"C0_s{seed}_{task}")
                if ra and rc and ra["status"] == "completed" and rc["status"] == "completed":
                    diffs.append(ra["metrics"]["holdout_free_acc"] - rc["metrics"]["holdout_free_acc"])
            stage3_stats[task][f"{arm}-C0"] = mean_ci95(diffs)
    failures = []
    for stage, rr in recs.items():
        for key, r in rr.items():
            if r.get("status") not in ("completed", None):
                failures.append({"stage": stage, "run": key, "status": r.get("status"), "reason": r.get("reason")})
    for arm, st in armst.items():
        if st.get("status") != "qualified":
            failures.append({"stage": "arm_state", "run": arm, "status": st.get("status"), "reason": st.get("reason")})
    def gate_pass(s):
        g = gates[s]
        return bool(g and g.get("transformer_pass"))
    summary = {
        "protocol": "P1-D",
        "gpu_hours_total": budget.get("gpu_seconds", 0.0) / 3600,
        "budget_entries": budget.get("entries", []),
        "stage0_qualified": {a: v.get("qualified") for a, v in s0.get("arms", {}).items()},
        "transformer_gates": {s: gate_pass(s) for s in gates},
        "arm_state": armst,
        "stage3_stats_free_acc": stage3_stats,
        "stage1_records": {k: {"status": v.get("status"), "metrics": v.get("metrics"),
                               "wall_s": v.get("wall_s"), "peak_gib": v.get("peak_gib")} for k, v in recs["stage1"].items()},
        "stage2_records": {k: {"status": v.get("status"), "metrics": v.get("metrics"),
                               "wall_s": v.get("wall_s"), "peak_gib": v.get("peak_gib"),
                               "steps_run": v.get("steps_run")} for k, v in recs["stage2"].items()},
        "stage3_records": {k: {"status": v.get("status"), "metrics": v.get("metrics"),
                               "wall_s": v.get("wall_s"), "peak_gib": v.get("peak_gib"),
                               "supervised_tokens": v.get("supervised_tokens"),
                               "tok_s_padded": v.get("tok_s_padded")} for k, v in recs["stage3"].items()},
        "failures": failures,
        "chance": header.get("datasets", {}),
    }
    go = (gate_pass("stage1") and gate_pass("stage2") and gate_pass("stage3")
          and not any(f["status"] == "aborted_nonfinite" for f in failures))
    summary["verdict_go_to_revised_p1"] = bool(go)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    # human-readable report (numbers traceable to per-run JSONs)
    lines = [f"# P1-D report", "",
             f"- GPU time total: {summary['gpu_hours_total']:.3f} h / 5 h cap ({len(budget.get('entries', []))} timed entries incl. Stage 0).",
             f"- Stage0 qualified: {summary['stage0_qualified']}",
             f"- Transformer gates (stage1/2/3): {[gate_pass(s) for s in ('stage1','stage2','stage3')]}",
             f"- Verdict GO to revised P1 (audit rule: control passes 1-3 AND no nonfinite abort in stage1/3): **{summary['verdict_go_to_revised_p1']}**",
             "", "## Stage 3 free accuracy (holdout, per seed in per-run JSONs; CI95 = t, df=2)", "",
             "| task | arm | n seeds | mean | sd | CI95 |", "|---|---|---|---|---|---|"]
    for task in ("T3", "T10"):
        for arm in ALL_ARMS + (["A-C0", "B-C0"]):
            st = stage3_stats[task][arm]
            if st["mean"] is None:
                lines.append(f"| {task} | {arm} | 0 | — | — | — |")
            else:
                lines.append(f"| {task} | {arm} | {st['n']} | {st['mean']:.4f} | {st['sd']:.4f} | [{st['ci95'][0]:.4f}, {st['ci95'][1]:.4f}] |")
    lines += ["", "## Failures / blocked arms", ""]
    if failures:
        for f in failures:
            lines.append(f"- {f['stage']} {f['run']}: {f['status']} — {f['reason']}")
    else:
        lines.append("- none")
    lines += ["", "Per-run details, loss curves (loss_curve), mixer stats curves (stats_curve), "
                  "speed/VRAM (wall_s, tok_s_padded, peak_gib), dumps and checkpoints: runs/p1d/{stage1,stage2,stage3}/, runs/p1d/dumps/, runs/p1d/ckpts/.",
              "Exact chance baselines: header.json datasets.*.chance and summary.json chance.",
              "SHA-256 manifest: runs/p1d/manifest.json (generated after this report).", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))


def cmd_manifest(args):
    files = []
    def add(p: Path, rel):
        files.append({"path": rel, "size": p.stat().st_size, "sha256": sha256_file(p)})
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name not in ("manifest.json", "manifest.csv"):
            add(p, str(p.relative_to(ROOT)))
    for rel in ("scripts/p1d_run.py", "palimpsa/nontransformer.py", "palimpsa/model.py",
                "tests/test_t16_p1d_a_grad.py"):
        add(ROOT / rel, rel)
    files.sort(key=lambda f: f["path"])
    man = {"files": files, "n_files": len(files), "total_bytes": sum(f["size"] for f in files)}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    with open(OUT / "manifest.csv", "w") as fh:
        fh.write("path,size,sha256\n")
        for f in files:
            fh.write(f"{f['path']},{f['size']},{f['sha256']}\n")
    print(f"manifest: {len(files)} files, {man['total_bytes']} bytes -> runs/p1d/manifest.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("freeze", "smoke", "stage0", "stage1", "stage2", "stage3", "analyze", "manifest"):
        sub.add_parser(name)
    args = ap.parse_args()
    fn = {"freeze": cmd_freeze, "smoke": cmd_smoke, "stage0": cmd_stage0, "stage1": cmd_stage1,
          "stage2": cmd_stage2, "stage3": cmd_stage3, "analyze": cmd_analyze, "manifest": cmd_manifest}[args.cmd]
    rc = fn(args)
    return int(rc) if isinstance(rc, int) else 0


if __name__ == "__main__":
    sys.exit(main())
