"""P1 synthetic capability screen (09_EXPERIMENT_PLAN.md P1, 05_SYNTHETIC_BENCHMARKS.md).

Arms A/B/C0 (C0 = bounded-decay fixed control), 3 seeds, tiny models (<=3M
non-embedding), trained from scratch on a mixed synthetic distribution (answer-only
loss), evaluated on held-out generated sets (fixed master seeds, identical across
arms/seeds -> paired comparisons). Decisive tasks: T3 (long-range recall) and T10
(noisy memory recovery). Advance rule (pre-registered): beat C0 on T3 or T10 primary
metric with paired bootstrap CI excluding 0 after Holm across {T1,T3,T9,T10}x{A,B}.

All configuration decisions are frozen in the header written to
runs/p1_synthetic/header.json BEFORE any training. Steps are set by a speed probe
(compute budget only, no test information): target ~15 min/run.
"""
from __future__ import annotations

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

from palimpsa.nontransformer import build_model, count_params

OUT = Path("runs/p1_synthetic")
VOCAB = 512
PAD, BOS, SEP = 0, 1, 2
TASK = {"T1": 3, "T3": 4, "T9": 5, "T10": 6, "T4": 7}
KEY0, N_KEY = 16, 64
VAL0, N_VAL = 80, 112
ALPHA0 = 192          # 16 symbols -> 207
FILL0 = 208           # 208..255
NUM0 = 256            # 0..15 -> 271
OP_SET, OP_ADD, OP_XOR, OP_SWAP, OP_QUERY = 272, 273, 274, 275, 276
EQ, IS, QUERYTOK = 280, 281, 282
COPY_T, REV_T, SHIFT_T = 290, 291, 292
REG0 = 300            # registers 300..303
SEEDS = [1, 2, 3]
MICRO = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- generators
def _records(rng, k):
    keys = rng.sample(range(KEY0, KEY0 + N_KEY), k)
    vals = rng.sample(range(VAL0, VAL0 + N_VAL), k)
    order = list(range(k))
    rng.shuffle(order)
    return [(keys[i], vals[i]) for i in order], dict(zip(keys, vals))


def _query(form, qkey, rng):
    if form == "exact":
        return [SEP, qkey, EQ]
    if form == "paraphrase":
        return [SEP, QUERYTOK, qkey, IS]
    return [SEP] + [rng.randrange(FILL0, 256) for _ in range(20)] + [qkey, EQ]


def gen_t1_pair(rng, k=8, form="exact", corrupt_m=0):
    """Two counterfactual worlds sharing layout; gold swaps queried/partner values."""
    recs, gold_map = _records(rng, k)
    qkey, partner = recs[0][0], recs[1][0]
    corrupt = []
    for _ in range(corrupt_m):
        ck = rng.choice([r[0] for r in recs])
        wrong = rng.choice([v for v in range(VAL0, VAL0 + N_VAL) if v != gold_map[ck]])
        corrupt.append((ck, wrong))
    worlds = []
    for swap in (False, True):
        mp = dict(gold_map)
        if swap:
            mp[qkey], mp[partner] = mp[partner], mp[qkey]
        seq = [BOS, TASK["T10" if corrupt_m else "T1"]]
        body = [(kk, mp[kk]) for kk, _ in recs] + corrupt
        for kk, vv in body:
            seq += [kk, EQ, vv]
        seq += _query(form, qkey, rng)
        gold = mp[qkey]
        worlds.append({"x": seq + [gold], "pos": len(seq) - 1, "gold": gold,
                       "candidates": sorted({v for _, v in recs}),
                       "qkey": qkey, "form": form})
    return worlds


def gen_t3(rng, n_pairs, dist, n_queries=8):
    codes = rng.sample(range(4096), n_pairs)
    keys = [[ALPHA0 + (c // 256) % 16, ALPHA0 + (c // 16) % 16, ALPHA0 + c % 16] for c in codes]
    vals = [rng.randrange(VAL0, VAL0 + N_VAL) for _ in range(n_pairs)]
    seq = [BOS, TASK["T3"]]
    for kk, vv in zip(keys, vals):
        seq += kk + [vv]
    seq += [rng.randrange(FILL0, 256) for _ in range(dist)]
    targets = []
    for _ in range(n_queries):
        i = rng.randrange(n_pairs)
        pos = len(seq) + 2
        seq += keys[i] + [vals[i]]
        targets.append({"pos": pos, "gold": vals[i], "candidates": sorted(set(vals))})
    return {"x": seq, "targets": targets, "n_pairs": n_pairs, "dist": dist}


def gen_t9(rng, subtask):
    n = 48 if subtask == "copy" else 32
    s = [rng.randrange(VAL0, VAL0 + N_VAL) for _ in range(n)]
    cont = s if subtask == "copy" else (list(reversed(s)) if subtask == "reverse"
                                         else [VAL0 + (v - VAL0 + 1) % N_VAL for v in s])
    tag = {"copy": COPY_T, "reverse": REV_T, "shift": SHIFT_T}[subtask]
    seq = [BOS, TASK["T9"], tag] + s + [SEP] + cont
    start = 3 + n  # index of SEP; scored positions predict seq[start+1:]
    targets = [{"pos": p, "gold": seq[p + 1]} for p in range(start, len(seq) - 1)]
    return {"x": seq, "targets": targets, "subtask": subtask, "prefix_len": start + 1}


def gen_t4(rng, n_ops=24):
    regs = [rng.randrange(16) for _ in range(4)]
    seq = [BOS, TASK["T4"]]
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
        seq = seq[:1200]
    q = rng.randrange(4)
    seq += [OP_QUERY, REG0 + q]
    gold = NUM0 + regs[q]
    return {"x": seq + [gold], "targets": [{"pos": len(seq) - 1, "gold": gold}], "qreg": q}


def train_sample(rng):
    task = rng.choice(["T1", "T3", "T9", "T10", "T4"])
    if task == "T1":
        w = gen_t1_pair(rng, k=rng.choice([8, 32]), form=rng.choice(["exact", "paraphrase", "distant"]))
        ex = w[0]
        return task, ex["x"], [{"pos": ex["pos"], "gold": ex["gold"]}]
    if task == "T10":
        w = gen_t1_pair(rng, k=8, form="exact", corrupt_m=rng.choice([0, 1, 2, 4]))
        ex = w[0]
        return task, ex["x"], [{"pos": ex["pos"], "gold": ex["gold"]}]
    if task == "T3":
        ex = gen_t3(rng, rng.choice([32, 128]), rng.choice([256, 512]))
        return task, ex["x"], ex["targets"]
    if task == "T9":
        ex = gen_t9(rng, rng.choice(["copy", "reverse", "shift"]))
        return task, ex["x"], ex["targets"]
    ex = gen_t4(rng)
    return task, ex["x"], ex["targets"]


# ---------------------------------------------------------------- test sets
def build_testsets():
    R = lambda s: random.Random(s)
    sets = {}
    sets["T1"] = {  # primary cell k=8 exact; secondaries listed separately
        "primary_pairs": [gen_t1_pair(R(777101 + i), k=8, form="exact") for i in range(500)],
        "k32_pairs": [gen_t1_pair(R(777201 + i), k=32, form="exact") for i in range(250)],
        "paraphrase_pairs": [gen_t1_pair(R(777301 + i), k=8, form="paraphrase") for i in range(250)],
        "distant_pairs": [gen_t1_pair(R(777401 + i), k=8, form="distant") for i in range(250)],
    }
    sets["T3"] = {(n, d): [gen_t3(R(777500 + 1000 * ni + 100 * di + i), n, d)
                           for i in range(200)]
                  for ni, n in enumerate([32, 128]) for di, d in enumerate([256, 512])}
    sets["T9"] = {st: [gen_t9(R(777900 + 100 * si + i), st) for i in range(300)]
                  for si, st in enumerate(["copy", "reverse", "shift"])}
    sets["T10"] = {m: [gen_t1_pair(R(778100 + 500 * mi + i), k=8, form="exact", corrupt_m=m)
                       for i in range(400)] for mi, m in enumerate([0, 1, 2, 4])}
    sets["T4"] = [gen_t4(R(778900 + i)) for i in range(1000)]
    return sets


def sets_hash(sets):
    h = hashlib.sha256()
    def feed(x):
        for v in x:
            h.update(int(v).to_bytes(2, "little"))
    for pair in sets["T1"]["primary_pairs"]:
        for w in pair:
            feed(w["x"])
    for cell in sets["T3"].values():
        for ex in cell:
            feed(ex["x"])
    for cell in sets["T9"].values():
        for ex in cell:
            feed(ex["x"])
    for cell in sets["T10"].values():
        for pair in cell:
            for w in pair:
                feed(w["x"])
    for ex in sets["T4"]:
        feed(ex["x"])
    return h.hexdigest()


# ---------------------------------------------------------------- model/training
def choose_dff(arm):
    if arm == "C0":
        return 256
    torch.manual_seed(0)
    target = None
    m0 = build_model("C0", d_model=128, n_layers=4, n_heads=4, head_dim=32,
                     vocab=VOCAB, d_ff=256)
    target = count_params(m0)["non_embedding"]
    best, bestd = None, None
    for dff in range(160, 417, 16):
        m = build_model(arm, d_model=128, n_layers=4, n_heads=4, head_dim=32,
                        vocab=VOCAB, d_ff=dff)
        d = abs(count_params(m)["non_embedding"] - target)
        if best is None or d < best:
            best, bestd = d, dff
    return bestd


def build_tiny(arm, d_ff, seed):
    torch.manual_seed(seed)
    return build_model(arm, d_model=128, n_layers=4, n_heads=4, head_dim=32,
                       vocab=VOCAB, d_ff=d_ff)


def make_batch(rng, micro=MICRO):
    seqs, tgts = [], []
    for _ in range(micro):
        _, x, t = train_sample(rng)
        seqs.append(x)
        tgts.append(t)
    T = max(len(s) for s in seqs)
    X = torch.full((micro, T), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = torch.tensor(s)
    return X, tgts


def masked_loss(model, X, tgts):
    h = model.forward_hidden(X, impl="chunk")
    losses, n = 0.0, 0
    for i, tlist in enumerate(tgts):
        if not tlist:
            continue
        pos = torch.tensor([t["pos"] for t in tlist], device=h.device)
        gold = torch.tensor([t["gold"] for t in tlist], device=h.device)
        logits = F.linear(h[i, pos], model.embed.weight)
        losses = losses + F.cross_entropy(logits.float(), gold, reduction="sum")
        n += len(tlist)
    return losses / max(n, 1)


def probe_tps(arm, d_ff, seed=1):
    torch.manual_seed(seed)
    m = build_tiny(arm, d_ff, seed).to(DEVICE).train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)
    sc = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    rng = random.Random(4242)
    t0 = time.perf_counter()
    for _ in range(15):
        X, tg = make_batch(rng)
        X = X.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=(DEVICE == "cuda")):
            loss = masked_loss(m, X, tg)
        sc.scale(loss).backward()
        sc.step(opt)
        sc.update()
    dt = (time.perf_counter() - t0) / 15
    toks = MICRO * 1024
    return toks / dt, dt


def train_one(arm, seed, d_ff, steps):
    torch.manual_seed(seed)
    m = build_tiny(arm, d_ff, seed).to(DEVICE).train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)
    sc = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    rng = random.Random(10000 + seed)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        lr_scale = min(1.0, step / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = 3e-3 * lr_scale
        X, tg = make_batch(rng)
        X = X.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=(DEVICE == "cuda")):
            loss = masked_loss(m, X, tg)
        sc.scale(loss).backward()
        sc.step(opt)
        sc.update()
    peak = torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else 0.0
    return m, {"seconds": time.perf_counter() - t0, "peak_gib": peak, "final_loss": float(loss.detach())}


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def hidden_logits_at(model, seqs, positions):
    """seqs: list of token lists (prefixes, answer not included beyond pos).
    positions: list of int per seq. Returns logits (B,V) at those positions."""
    model.eval()
    T = max(len(s) for s in seqs)
    X = torch.full((len(seqs), T), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = torch.tensor(s)
    outs = []
    for s0 in range(0, len(seqs), 16):
        xb = X[s0:s0 + 16].to(DEVICE)
        h = model.forward_hidden(xb, impl="chunk")
        for j in range(xb.shape[0]):
            outs.append(F.linear(h[j, positions[s0 + j]], model.embed.weight).float().cpu())
    return torch.stack(outs)


def eval_pairs(model, pairs):
    """World-pair candidate-choice evaluation. Returns per-pair correctness."""
    seqs, poss, cand_lists, golds = [], [], [], []
    for pair in pairs:
        for w in pair:
            seqs.append(w["x"][:w["pos"] + 1])
            poss.append(w["pos"])
            cand_lists.append(w["candidates"])
            golds.append(w["gold"])
    logits = hidden_logits_at(model, seqs, poss)
    correct = []
    for i in range(0, len(seqs), 2):
        ok = True
        for j in (i, i + 1):
            cand = cand_lists[j]
            pred = cand[int(torch.argmax(logits[j, cand]))]
            ok = ok and (pred == golds[j])
        correct.append(bool(ok))
    return correct


def eval_t3(model, cells):
    out = {}
    for (n, d), seqs in cells.items():
        prefixes, poss, cands, golds, groups = [], [], [], [], []
        for si, ex in enumerate(seqs):
            for t in ex["targets"]:
                prefixes.append(ex["x"][:t["pos"] + 1])
                poss.append(t["pos"])
                cands.append(t["candidates"])
                golds.append(t["gold"])
                groups.append(si)
        logits = hidden_logits_at(model, prefixes, poss)
        choice, free = [], []
        for i in range(len(prefixes)):
            cand = cands[i]
            choice.append(bool(cand[int(torch.argmax(logits[i, cand]))] == golds[i]))
            free.append(bool(int(torch.argmax(logits[i])) == golds[i]))
        out[f"n{n}_d{d}"] = {"choice": choice, "free": free, "groups": groups}
    return out


def eval_t9(model, cells):
    out = {}
    for st, seqs in cells.items():
        exact, tokacc = [], []
        for s0 in range(0, len(seqs), 16):
            batch = seqs[s0:s0 + 16]
            T = max(len(e["x"]) for e in batch)
            X = torch.full((len(batch), T), PAD, dtype=torch.long)
            for i, e in enumerate(batch):
                X[i, :len(e["x"])] = torch.tensor(e["x"])
            h = model.forward_hidden(X.to(DEVICE), impl="chunk")
            logits = F.linear(h, model.embed.weight).argmax(-1).cpu()
            for i, e in enumerate(batch):
                hits = [bool(int(logits[i, t["pos"]]) == t["gold"]) for t in e["targets"]]
                exact.append(all(hits))
                tokacc.append(sum(hits) / len(hits))
        out[st] = {"exact_per_seq": exact, "tokacc_per_seq": tokacc}
    return out


def free_gen_copy(model, seqs, max_new=48):
    ok = []
    for e in seqs[:100]:
        x = list(e["x"][:e["prefix_len"]])
        gold = e["x"][e["prefix_len"]:]
        for _ in range(max_new):
            with torch.no_grad():
                h = model.forward_hidden(torch.tensor([x], device=DEVICE), impl="chunk")
                nxt = int(torch.argmax(F.linear(h[0, -1], model.embed.weight)).item())
            x.append(nxt)
        ok.append(x[e["prefix_len"]:] == gold)
    return ok


def eval_t4(model, seqs):
    prefixes = [e["x"][:e["targets"][0]["pos"] + 1] for e in seqs]
    poss = [e["targets"][0]["pos"] for e in seqs]
    golds = [e["targets"][0]["gold"] for e in seqs]
    logits = hidden_logits_at(model, prefixes, poss)
    return [bool(int(torch.argmax(logits[i])) == golds[i]) for i in range(len(seqs))]


def evaluate(model, sets):
    r = {}
    r["T1_primary"] = eval_pairs(model, sets["T1"]["primary_pairs"])
    r["T1_k32"] = eval_pairs(model, sets["T1"]["k32_pairs"])
    r["T1_paraphrase"] = eval_pairs(model, sets["T1"]["paraphrase_pairs"])
    r["T1_distant"] = eval_pairs(model, sets["T1"]["distant_pairs"])
    r["T3"] = eval_t3(model, sets["T3"])
    r["T9"] = eval_t9(model, sets["T9"])
    r["T10"] = {f"m{m}": eval_pairs(model, pairs) for m, pairs in sets["T10"].items()}
    r["T4"] = eval_t4(model, sets["T4"])
    return r


def summarize_eval(r):
    s = {}
    s["T1_primary_pair_acc"] = statistics.mean(r["T1_primary"])
    s["T1_k32"] = statistics.mean(r["T1_k32"])
    s["T1_paraphrase"] = statistics.mean(r["T1_paraphrase"])
    s["T1_distant"] = statistics.mean(r["T1_distant"])
    s["T3_choice_mean"] = statistics.mean([statistics.mean(c["choice"]) for c in r["T3"].values()])
    s["T3_free_mean"] = statistics.mean([statistics.mean(c["free"]) for c in r["T3"].values()])
    s["T3_cells"] = {k: {"choice": statistics.mean(v["choice"]), "free": statistics.mean(v["free"])}
                    for k, v in r["T3"].items()}
    s["T9_exact_mean"] = statistics.mean([statistics.mean(v["exact_per_seq"]) for v in r["T9"].values()])
    s["T9_cells"] = {k: {"exact": statistics.mean(v["exact_per_seq"]),
                         "tokacc": statistics.mean(v["tokacc_per_seq"])} for k, v in r["T9"].items()}
    s["T10_mean_m1234"] = statistics.mean([statistics.mean(r["T10"][f"m{m}"]) for m in (1, 2, 4)])
    s["T10_cells"] = {k: statistics.mean(v) for k, v in r["T10"].items()}
    s["T4_acc"] = statistics.mean(r["T4"])
    return s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sets = build_testsets()
    sh = sets_hash(sets)
    dffs = {arm: choose_dff(arm) for arm in ("A", "B", "C0")}
    counts = {}
    for arm in ("A", "B", "C0"):
        torch.manual_seed(0)
        counts[arm] = count_params(build_tiny(arm, dffs[arm], 0))
    header = {"testsets_sha256": sh, "d_ff": dffs, "params": counts,
              "seeds": SEEDS, "micro": MICRO, "device": DEVICE,
              "advance_rule": "beat C0 on T3 or T10 primary, paired bootstrap CI excl 0 after Holm over {T1,T3,T9,T10}x{A,B}",
              "created_note": "written before training; steps set by speed probe below"}
    (OUT / "header.json").write_text(json.dumps(header, indent=1))
    print("header:", json.dumps({k: header[k] for k in ("testsets_sha256", "d_ff", "params")}), flush=True)
    probes = {}
    for arm in ("A", "B", "C0"):
        tps, _ = probe_tps(arm, dffs[arm])
        probes[arm] = tps
        print(f"probe {arm}: {tps:.0f} tok/s", flush=True)
    steps = int(max(600, min(3000, 900 * min(probes.values()) * 1024 / (MICRO * 1024 * 60))))
    # steps ~= 15 min/run at the slowest arm's probed speed (tokens/step ~ MICRO*1024)
    steps = int(max(600, min(3000, 900 * min(probes.values()) / (MICRO * 1024))))
    header["probe_tok_s"] = probes
    header["steps"] = steps
    (OUT / "header.json").write_text(json.dumps(header, indent=1))
    print(f"steps={steps}", flush=True)
    allres = {}
    for arm in ("A", "B", "C0"):
        for seed in SEEDS:
            tag = f"{arm}_s{seed}"
            cache = OUT / f"eval_{tag}.json"
            if cache.exists():
                print(f"skip done {tag}", flush=True)
                allres[tag] = json.loads(cache.read_text())
                continue
            print(f"train {tag}...", flush=True)
            t0 = time.perf_counter()
            model, info = train_one(arm, seed, dffs[arm], steps)
            torch.save(model.state_dict(), OUT / f"ckpt_{tag}.pt")
            ev = evaluate(model, sets)
            summ = summarize_eval(ev)
            rec = {"arm": arm, "seed": seed, "train": info,
                   "wall_s": time.perf_counter() - t0, "summary": summ,
                   "raw": {k: (v if not isinstance(v, dict) else
                               {kk: (vv if not isinstance(vv, dict) else {kkk: vvv for kkk, vvv in vv.items()})
                                for kk, vv in v.items()}) for k, v in ev.items()}}
            cache.write_text(json.dumps(rec))
            allres[tag] = rec
            print(f"  done {tag}: T3choice={summ['T3_choice_mean']:.3f} T10={summ['T10_mean_m1234']:.3f} "
                  f"T1={summ['T1_primary_pair_acc']:.3f} T9={summ['T9_exact_mean']:.3f}", flush=True)
            del model
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
    # ---- statistics: paired stratified bootstrap candidate vs C0, Holm over 8 claims
    def primary(rec, task):
        s = rec["summary"]
        return {"T1": s["T1_primary_pair_acc"], "T3": s["T3_choice_mean"],
                "T9": s["T9_exact_mean"], "T10": s["T10_mean_m1234"]}[task]

    def raw_vec(rec, task, seed):
        r = rec["raw"]
        if task == "T1":
            return r["T1_primary"], list(range(len(r["T1_primary"])))
        if task == "T10":
            vec, grp = [], []
            for mi, m in enumerate((1, 2, 4)):
                v = r["T10"][f"m{m}"]
                vec += v
                grp += [mi * 100000 + i for i in range(len(v))]
            return vec, grp
        if task == "T3":
            vec, grp = [], []
            for ci, cell in enumerate(r["T3"].values()):
                vec += cell["choice"]
                grp += [ci * 100000 + g for g in cell["groups"]]
            return vec, grp
        vec, grp = [], []
        for ci, cell in enumerate(r["T9"].values()):
            vec += cell["exact_per_seq"]
            grp += [ci * 100000 + i for i in range(len(cell["exact_per_seq"]))]
        return vec, grp

    rng = random.Random(20261210)
    claims = {}
    for arm in ("A", "B"):
        for task in ("T1", "T3", "T9", "T10"):
            per_seed = []
            for seed in SEEDS:
                a, _ = raw_vec(allres[f"{arm}_s{seed}"], task, seed)
                c, grp = raw_vec(allres[f"C0_s{seed}"], task, seed)
                per_seed.append((a, c, grp))
            diffs = []
            for _ in range(10000):
                ds = []
                for a, c, grp in per_seed:
                    idx_by_grp = {}
                    for i, g in enumerate(grp):
                        idx_by_grp.setdefault(g, []).append(i)
                    glist = list(idx_by_grp)
                    sa = sc = n = 0.0
                    for g in glist:
                        ii = idx_by_grp[g]
                        pick = ii[rng.randrange(len(ii))]
                        sa += a[pick]
                        sc += c[pick]
                        n += 1
                    ds.append((sa - sc) / n)
                diffs.append(sum(ds) / len(ds))
            diffs.sort()
            lo, hi = diffs[250], diffs[9750]
            p = min(1.0, 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / len(diffs))
            mean_d = statistics.mean([primary(allres[f"{arm}_s{s}"], task) -
                                      primary(allres[f"C0_s{s}"], task) for s in SEEDS])
            seed_sd = statistics.pstdev([primary(allres[f"{arm}_s{s}"], task) -
                                         primary(allres[f"C0_s{s}"], task) for s in SEEDS])
            claims[f"{arm}:{task}"] = {"mean_diff": mean_d, "seed_sd_of_diff": seed_sd,
                                       "boot_ci95": [lo, hi], "p_raw": p,
                                       "per_seed_diff": [primary(allres[f"{arm}_s{s}"], task) -
                                                       primary(allres[f"C0_s{s}"], task) for s in SEEDS]}
    order = sorted(claims, key=lambda k: claims[k]["p_raw"])
    m = len(order)
    holm = {}
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, claims[k]["p_raw"] * (m - i))
        holm[k] = min(1.0, running)
    for k in claims:
        claims[k]["p_holm"] = holm[k]
    verdict = {}
    for arm in ("A", "B"):
        dec = [claims[f"{arm}:T3"], claims[f"{arm}:T10"]]
        verdict[arm] = "GO" if any(c["mean_diff"] > 0 and c["p_holm"] < 0.05 and c["boot_ci95"][0] > 0
                                   for c in dec) else "NO-GO"
    out = {"header": header, "claims": claims, "verdict": verdict,
           "per_run": {tag: {"summary": r["summary"], "train": r["train"], "wall_s": r["wall_s"]}
                       for tag, r in allres.items()}}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"verdict": verdict}, indent=1), flush=True)
    for k, v in claims.items():
        print(k, f"diff={v['mean_diff']:+.4f} CI[{v['boot_ci95'][0]:+.4f},{v['boot_ci95'][1]:+.4f}] "
                 f"p_holm={v['p_holm']:.4g} per_seed={[round(x,3) for x in v['per_seed_diff']]}", flush=True)


if __name__ == "__main__":
    main()
