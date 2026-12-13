"""P1-E Stage 0 generators (pure stdlib; no torch import so the Hypothesis
venv can test them). Fresh-stream tasks correcting the P1 defects found by
the P1 failure audit (runs/p1_failure_audit/P1_FAILURE_AUDIT.md):

- Copy: lengths 4/8/16/32, values sampled with replacement (repeats allowed),
  teacher-forced targets aligned after SEP, free generation supported.
- Variable Binding (VB): unique keys/values, shuffled record order, queried
  key uniform over record positions, counterfactual pairs swapping the
  queried and partner values, filler distractors from a disjoint vocab.
- State Update: explicit initial records, then overwrite assignments
  (last-write-wins), queried key uniform, gold = latest value; counterfactual
  pairs swap the latest values of queried and partner keys.

Every gold answer is resolvable from the visible prefix only; oracles below
parse tokens alone (no generator internals) and must return the gold.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from collections import Counter

PAD, BOS, SEP = 0, 1, 2
TASK_COPY, TASK_VB, TASK_STATE = 3, 4, 5
KEY0, N_KEY = 16, 64          # keys 16..79
VAL0, N_VAL = 80, 112         # values 80..191
FILL0 = 208                   # filler 208..255
EQ = 280
VOCAB = 512

COPY_LENGTHS = (4, 8, 16, 32)
VB_TRAIN_K = (4, 8)
VB_TRAIN_FILLER = (0, 8, 32)
STATE_TRAIN_K = (4, 8)
STATE_TRAIN_UPDATES = (1, 2, 3)
STATE_TRAIN_FILLER = (0, 8, 32)


# ---------------------------------------------------------------- helpers
def _filler(rng, n):
    return [rng.randrange(FILL0, 256) for _ in range(n)]


def _binding_finish(rng, task_tok, assignments, filler_n, qkey):
    """assignments: ordered [(key, value)] tokenised as key EQ value triples."""
    latest = {}
    for kk, vv in assignments:
        latest[kk] = vv
    seq = [BOS, task_tok]
    for kk, vv in assignments:
        seq += [kk, EQ, vv]
    seq += _filler(rng, filler_n)
    sep_pos = len(seq)
    seq += [SEP, qkey, EQ]
    gold = latest[qkey]
    return {"x": seq + [gold], "pos": len(seq) - 1, "sep_pos": sep_pos,
            "gold": gold, "qkey": qkey, "assignments": list(assignments)}


# ---------------------------------------------------------------- copy
def gen_copy(rng: random.Random, length: int = 8):
    s = [rng.randrange(VAL0, VAL0 + N_VAL) for _ in range(length)]
    prefix = [BOS, TASK_COPY] + s + [SEP]
    return {"task": "copy", "x": prefix + s, "length": length,
            "prefix_len": len(prefix), "source": list(s),
            "gold_continuation": list(s)}


def oracle_copy_continuation(prefix_tokens):
    sep = prefix_tokens.index(SEP)
    return list(prefix_tokens[2:sep])


# ---------------------------------------------------------------- variable binding
def gen_vb(rng: random.Random, k: int = 4, filler: int = 8):
    keys = rng.sample(range(KEY0, KEY0 + N_KEY), k)
    vals = rng.sample(range(VAL0, VAL0 + N_VAL), k)
    mp = dict(zip(keys, vals))
    order = list(range(k))
    rng.shuffle(order)
    recs = [(keys[i], vals[i]) for i in order]
    qpos = rng.randrange(k)
    qkey = recs[qpos][0]
    ex = _binding_finish(rng, TASK_VB, recs, filler, qkey)
    ex.update({"task": "vb", "k": k, "filler": filler, "qpos": qpos,
               "candidates": sorted(vals), "record_keys": [r[0] for r in recs]})
    return ex


def gen_vb_pair(rng: random.Random, k: int = 4, filler: int = 8):
    """Two worlds, identical layout; queried/partner values swapped in world 1."""
    assert k >= 2
    keys = rng.sample(range(KEY0, KEY0 + N_KEY), k)
    vals = rng.sample(range(VAL0, VAL0 + N_VAL), k)
    mp = dict(zip(keys, vals))
    order = list(range(k))
    rng.shuffle(order)
    recs = [(keys[i], vals[i]) for i in order]
    qpos = rng.randrange(k)
    ppos = (qpos + 1 + rng.randrange(k - 1)) % k
    qkey, partner = recs[qpos][0], recs[ppos][0]
    # deterministic filler shared by both worlds: generate filler here, not in finish
    shared_filler = _filler(rng, filler)

    def build(mp2):
        recs2 = [(kk, mp2[kk]) for kk, _ in recs]
        seq = [BOS, TASK_VB]
        for kk, vv in recs2:
            seq += [kk, EQ, vv]
        seq += shared_filler
        sep_pos = len(seq)
        seq += [SEP, qkey, EQ]
        return {"task": "vb", "x": seq + [mp2[qkey]], "pos": len(seq) - 1,
                "sep_pos": sep_pos, "gold": mp2[qkey], "qkey": qkey,
                "partner_gold": mp2[partner],
                "assignments": recs2, "k": k, "filler": filler, "qpos": qpos,
                "candidates": sorted(vals), "record_keys": [r[0] for r in recs2]}

    w0 = build(mp)
    mp_swap = dict(mp)
    mp_swap[qkey], mp_swap[partner] = mp[partner], mp[qkey]
    w1 = build(mp_swap)
    w0["partner_gold"] = mp[partner]
    w1["partner_gold"] = mp[qkey]
    w0["pair_partner"] = partner
    w1["pair_partner"] = partner
    return w0, w1


# ---------------------------------------------------------------- state update
def gen_state(rng: random.Random, k: int = 4, n_updates: int = 2, filler: int = 8):
    keys = rng.sample(range(KEY0, KEY0 + N_KEY), k)
    order = list(range(k))
    rng.shuffle(order)
    rec_keys = [keys[i] for i in order]
    used_vals = rng.sample(range(VAL0, VAL0 + N_VAL), k + n_updates + 2)
    assignments = [(rec_keys[i], used_vals[i]) for i in range(k)]
    for u in range(n_updates):
        ukey = rng.choice(rec_keys)
        assignments.append((ukey, used_vals[k + u]))
    qkey = rng.choice(rec_keys)
    qpos = rec_keys.index(qkey)
    ex = _binding_finish(rng, TASK_STATE, assignments, filler, qkey)
    latest = {}
    for kk, vv in assignments:
        latest[kk] = vv
    ex.update({"task": "state", "k": k, "n_updates": n_updates, "filler": filler,
               "qpos": qpos, "candidates": sorted(latest.values()),
               "record_keys": rec_keys})
    return ex


def gen_state_pair(rng: random.Random, k: int = 4, n_updates: int = 2, filler: int = 8):
    """Worlds identical except the latest-assignment value tokens of the queried
    and a partner key are swapped; golds swap accordingly (last-write-wins)."""
    assert k >= 2
    base = gen_state(rng, k=k, n_updates=n_updates, filler=filler)
    qkey = base["qkey"]
    partner = rng.choice([kk for kk in base["record_keys"] if kk != qkey])
    assignments = base["assignments"]
    latest_idx = {}
    for idx, (kk, vv) in enumerate(assignments):
        latest_idx[kk] = idx
    iq, ip = latest_idx[qkey], latest_idx[partner]
    gold0 = assignments[iq][1]
    gold1 = assignments[ip][1]

    def rebuild(assign2):
        seq = [BOS, TASK_STATE]
        for kk, vv in assign2:
            seq += [kk, EQ, vv]
        # filler tokens are copied from the base example (layout identical)
        n_init = len(assign2)
        fill = base["x"][2 + 3 * n_init:base["sep_pos"]]
        seq += fill
        sep_pos = len(seq)
        seq += [SEP, qkey, EQ]
        latest = {}
        for kk, vv in assign2:
            latest[kk] = vv
        return {"task": "state", "x": seq + [latest[qkey]], "pos": len(seq) - 1,
                "sep_pos": sep_pos, "gold": latest[qkey], "qkey": qkey,
                "partner_gold": latest[partner], "assignments": list(assign2),
                "k": k, "n_updates": n_updates, "filler": filler,
                "qpos": base["qpos"], "candidates": base["candidates"],
                "record_keys": base["record_keys"]}

    a0 = list(assignments)
    a1 = list(assignments)
    a1[iq] = (qkey, gold1)
    a1[ip] = (partner, gold0)
    w0 = rebuild(a0)
    w1 = rebuild(a1)
    w0["partner_gold"] = gold1
    w1["partner_gold"] = gold0
    return w0, w1


# ---------------------------------------------------------------- oracle (tokens only)
def oracle_binding(prefix_tokens):
    """Parse key EQ value triples before SEP; last write wins; answer for query key.

    Record keys live in [KEY0, KEY0+N_KEY) and filler in [FILL0, 256), so the
    record region ends at the first non-key token after position 2 (tokens-only
    rule, no generator state)."""
    sep = prefix_tokens.index(SEP)
    mp = {}
    i = 2
    while i < sep and KEY0 <= prefix_tokens[i] < KEY0 + N_KEY:
        kk, eq, vv = prefix_tokens[i], prefix_tokens[i + 1], prefix_tokens[i + 2]
        if eq != EQ:
            raise ValueError(f"expected EQ at {i + 1}")
        mp[kk] = vv
        i += 3
    qkey = prefix_tokens[sep + 1]
    if prefix_tokens[sep + 2] != EQ:
        raise ValueError("query must end with EQ")
    return mp[qkey]


# ---------------------------------------------------------------- targets / packing
def supervised_positions(ex):
    if ex["task"] == "copy":
        return [(p, ex["x"][p + 1]) for p in range(ex["prefix_len"] - 1, len(ex["x"]) - 1)]
    return [(ex["pos"], ex["gold"])]


def pack_batch(examples):
    rows, targets, lengths = [], [], []
    T = max(len(e["x"]) for e in examples)
    for e in examples:
        row = list(e["x"]) + [PAD] * (T - len(e["x"]))
        rows.append(row)
        targets.append(supervised_positions(e))
        lengths.append(len(e["x"]))
    return rows, targets, lengths


def example_hash(ex):
    return hashlib.sha256(json.dumps(ex["x"]).encode()).hexdigest()


# ---------------------------------------------------------------- training samplers (paired streams)
def train_example(rng: random.Random, task: str):
    if task == "copy":
        return gen_copy(rng, length=rng.choice(COPY_LENGTHS))
    if task == "vb":
        return gen_vb(rng, k=rng.choice(VB_TRAIN_K), filler=rng.choice(VB_TRAIN_FILLER))
    if task == "state":
        return gen_state(rng, k=rng.choice(STATE_TRAIN_K),
                         n_updates=rng.choice(STATE_TRAIN_UPDATES),
                         filler=rng.choice(STATE_TRAIN_FILLER))
    raise ValueError(task)


STREAM_BASE = {"copy": 2026121200, "vb": 2026121300, "state": 2026121400}


def stream_rng(task: str, train_seed: int) -> random.Random:
    """Identical data stream per (task, train_seed) across arms."""
    return random.Random(STREAM_BASE[task] + 100003 * train_seed)


# ---------------------------------------------------------------- evaluation sets (fixed master seeds)
EVAL_BASE = 2026122000


def _ev_rng(cell_idx, i):
    assert i < 1000, "eval seed blocks are disjoint only for i<1000"
    return random.Random(EVAL_BASE + 1000 * cell_idx + i)


def build_eval_sets():
    """Returns {cell: {"kind": "single"|"pair", "examples": [...] or "pairs": [[..],[..]]}}."""
    sets = {}
    ci = 0

    def add(name, kind, items):
        nonlocal ci
        sets[name] = {"kind": kind, "items": items, "cell_idx": ci}
        ci += 1

    for L in COPY_LENGTHS:
        add(f"copy_L{L}", "single", [gen_copy(_ev_rng(ci, i), length=L) for i in range(250)])
    add("vb_gated", "pair", [list(gen_vb_pair(_ev_rng(ci, i), k=4, filler=8)) for i in range(250)])
    add("vb_k8", "single", [gen_vb(_ev_rng(ci, i), k=8, filler=8) for i in range(400)])
    add("vb_filler64", "single", [gen_vb(_ev_rng(ci, i), k=4, filler=64) for i in range(400)])
    add("vb_k16", "single", [gen_vb(_ev_rng(ci, i), k=16, filler=8) for i in range(400)])
    add("state_gated", "pair",
        [list(gen_state_pair(_ev_rng(ci, i), k=4, n_updates=2, filler=8)) for i in range(250)])
    add("state_k8", "single", [gen_state(_ev_rng(ci, i), k=8, n_updates=2, filler=8) for i in range(400)])
    add("state_filler64", "single",
        [gen_state(_ev_rng(ci, i), k=4, n_updates=2, filler=64) for i in range(400)])
    add("state_upd4", "single", [gen_state(_ev_rng(ci, i), k=4, n_updates=4, filler=8) for i in range(400)])
    return sets


def eval_set_hash(sets):
    h = hashlib.sha256()
    for name in sorted(sets):
        cell = sets[name]
        items = cell["items"]
        flat = [w for it in items for w in (it if cell["kind"] == "pair" else [it])]
        for ex in flat:
            h.update(json.dumps(ex["x"]).encode())
            h.update(b";")
    return h.hexdigest()


# ---------------------------------------------------------------- baselines / chances
def copy_baselines(examples):
    """Trivial strategies on fresh copy examples (exact and token accuracy)."""
    strat = {
        "repeat_first": lambda s: [s[0]] * len(s),
        "repeat_last": lambda s: [s[-1]] * len(s),
        "repeat_at_offset0_is_gold_note": None,  # placeholder removed below
    }
    del strat["repeat_at_offset0_is_gold_note"]
    mode = lambda s: [Counter(s).most_common(1)[0][0]] * len(s)
    strat["mode"] = mode
    out = {}
    for name, fn in strat.items():
        exacts, toks = [], []
        for ex in examples:
            pred = fn(ex["source"])
            gold = ex["gold_continuation"]
            exacts.append(all(p == g for p, g in zip(pred, gold)))
            toks.append(statistics.mean([p == g for p, g in zip(pred, gold)]))
        out[f"{name}_exact"] = statistics.mean(exacts)
        out[f"{name}_token_acc"] = statistics.mean(toks)
    out["chance_token_acc_range"] = 1.0 / N_VAL
    out["chance_token_acc_vocab"] = 1.0 / VOCAB
    return out


def binding_baseline_predictions(ex):
    """Trivial strategy predictions for one vb/state example (used for both
    individual and pair-level baseline rates). `first_occurrence_qkey` binds
    the queried key but ignores overwrites: on state it is a partial heuristic
    (correct iff the queried key was never updated), NOT the gold rule."""
    latest = {}
    first_for_key = {}
    for kk, vv in ex["assignments"]:
        latest[kk] = vv
        first_for_key.setdefault(kk, vv)
    return {
        "first_record": ex["assignments"][0][1],
        "last_record": ex["assignments"][-1][1],
        "smallest_value": min(latest.values()),
        "first_key_sorted": latest[min(latest)],
        "first_occurrence_qkey": first_for_key[ex["qkey"]],
    }


def binding_baselines(examples, task):
    """Positional/frequency shortcuts for vb/state (free accuracy of each strategy)."""
    strat_names = list(binding_baseline_predictions(examples[0]).keys())
    out = {name: statistics.mean([binding_baseline_predictions(ex)[name] == ex["gold"]
                                  for ex in examples])
           for name in strat_names}
    out["chance_choice"] = statistics.mean(1.0 / len(ex["candidates"]) for ex in examples)
    out["chance_free_range"] = 1.0 / N_VAL
    out["chance_free_vocab"] = 1.0 / VOCAB
    out["chance_pair"] = out["chance_choice"] ** 2
    return out


def chance_summary(sets):
    out = {}
    for name, cell in sets.items():
        items = cell["items"]
        flat = [w for it in items for w in (it if cell["kind"] == "pair" else [it])]
        task = flat[0]["task"]
        if task == "copy":
            L = flat[0]["length"]
            out[name] = {"token_chance_range": 1.0 / N_VAL,
                         "token_chance_vocab": 1.0 / VOCAB,
                         "exact_chance_range": (1.0 / N_VAL) ** L}
        else:
            out[name] = {"choice_chance": statistics.mean(1.0 / len(e["candidates"]) for e in flat),
                         "free_range_chance": 1.0 / N_VAL,
                         "free_vocab_chance": 1.0 / VOCAB,
                         "pair_chance": statistics.mean(1.0 / len(e["candidates"]) for e in flat) ** 2
                         if cell["kind"] == "pair" else None}
    return out
