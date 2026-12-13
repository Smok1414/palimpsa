"""HS-1 runner: train / eval / probe / aggregate (no HS-1 campaign launched
by importing this module; training requires the frozen protocol + owner ok).

Frozen training definition (protocol runs/hs1/protocol.json):
  fp32 pure, AdamW lr 3e-3 betas(0.9,0.95) wd 0.01 eps 1e-8 (single group),
  clip 1.0, warmup50+cosine via lr_at (identical formula to P1-E scripts/p1e_run.py:169),
  batch 64 consecutive fresh-stream examples, answer-only loss, full schedule.
Seed mapping pinned: init_seed = train_seed = arm seed; stream = hs1_data
stream_rng_hs1(task, seed) (identical across arms). Remote-only guard:
CUDA training refused unless Kaggle T4/env; CPU only via --allow-cpu-smoke
with --steps <= 10 (qualification smoke, never a campaign).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from palimpsa.hybrid import (
    NonFiniteError, build_hybrid, check_finite_step, collect_monitor,
)
from palimpsa.model import BatchContext, Config, PalimpsaLM, rope_cache
from palimpsa.nontransformer import build_model as build_nt
from scripts import hs1_data as h1
from scripts import p1e_data as p1e

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "hs1"
LR = 3e-3
BATCH = 64
ARM_TR = "TR"
DEFAULT_STEPS = {"state": 3200, "copy": 1000, "vb": 1600}
TR4F_STEPS = {"state": 4775, "copy": 1492, "vb": 1600}  # mirrors frozen flop counter; protocol.json overrides


def lr_at(step, total_steps):
    scale = min(1.0, step / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total_steps)))
    return LR * scale


def assert_remote_training_allowed(device, allow_cpu_smoke=False, steps=None):
    if device == "cuda":
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        on_kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
        if "T4" in name or on_kaggle:
            return
        raise SystemExit("refused: CUDA training only on Kaggle T4 (remote-only guard)")
    if not allow_cpu_smoke:
        raise SystemExit("refused: CPU training requires --allow-cpu-smoke (<=10 steps)")
    if steps is not None and steps > 10:
        raise SystemExit("refused: CPU smoke limited to <=10 steps")


def protocol_steps(arm, task):
    p = OUT / "protocol.json"
    if p.exists():
        try:
            proto = json.loads(p.read_text())
            if arm == "TR4F":
                return int(proto["arms"]["TR4F"][f"steps_{task}"])
            return int(proto["tasks"][task]["steps"])
        except Exception:
            pass
    if arm == "TR4F":
        return TR4F_STEPS[task]
    return DEFAULT_STEPS[task]


class HS1Adapter:
    def __init__(self, arm, module):
        self.arm = arm
        self.module = module
        self.embed = module.embed

    def forward_hidden(self, idx, impl="chunk"):
        if self.arm == ARM_TR:
            m = self.module
            rope = rope_cache(idx.shape[1], m.cfg.head_dim, m.cfg.rope_base, idx.device)
            ctx = BatchContext(rope, None)
            x = m.embed(idx)
            for blk in m.blocks:
                x = blk(x, ctx)
            return m.norm_f(x)
        return self.module.forward_hidden(idx, impl=impl)

    def logits(self, h):
        return F.linear(h, self.embed.weight)


def build_adapter(arm, seed, device):
    if arm in ("HB", "HB_P"):
        mod = build_hybrid(arm, seed=seed)
        return HS1Adapter(arm, mod.to(device))
    if arm in ("TR4", "TR4W", "TR4F"):
        torch.manual_seed(seed)
        dff = 432 if arm == "TR4W" else 256
        cfg = Config(vocab=512, d_model=128, n_layers=4, n_heads=4, n_kv_heads=4,
                     head_dim=32, d_ff=dff, variant="base")
        return HS1Adapter(ARM_TR, PalimpsaLM(cfg).to(device))
    if arm == "A4":
        torch.manual_seed(seed)
        mod = build_nt("A", d_model=128, n_layers=4, n_heads=4, head_dim=32, vocab=512, d_ff=256)
        return HS1Adapter("A", mod.to(device))
    raise ValueError(arm)


def answer_loss(adapter, rows, targets):
    X = torch.tensor(rows, dtype=torch.long, device=next(adapter.module.parameters()).device)
    Y = torch.full(X.shape, -100, dtype=torch.long, device=X.device)
    for i, tlist in enumerate(targets):
        for p, g in tlist:
            Y[i, p] = g
    h = adapter.forward_hidden(X)
    logits = adapter.logits(h)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), Y.reshape(-1),
                           ignore_index=-100)
    return loss, int((Y != -100).sum().item())


def pin_determinism():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        cudnn = str(torch.backends.cudnn.version())
    except Exception:
        cudnn = "unavailable"
    return {"torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": cudnn,
            "allow_tf32": False, "float32_matmul_precision": "highest"}


def save_ckpt(path, adapter, opt, step, stream_rng, sup_tokens, device, variant_tag=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": adapter.module.state_dict(),
        "optimizer": opt.state_dict() if opt is not None else None,
        "step": int(step),
        "supervised_tokens": int(sup_tokens),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "stream_rng_state": stream_rng.getstate(),
        "device_class": "cuda" if str(device).startswith("cuda") else "cpu",
        "device_name": torch.cuda.get_device_name(0) if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu",
        "arm": adapter.arm,
        "variant_tag": variant_tag,
    }
    tmp = str(path) + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_ckpt(path, adapter, opt, device, expected_tag=None, require_optimizer=False):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    want = "cuda" if str(device).startswith("cuda") else "cpu"
    if payload.get("device_class") != want:
        raise SystemExit(f"checkpoint device_class={payload.get('device_class')} != {want}; "
                         "cross-device resume is forbidden (N10)")
    if expected_tag is not None and payload.get("variant_tag") not in (None, "", expected_tag):
        raise SystemExit(f"checkpoint variant_tag={payload.get('variant_tag')} != expected {expected_tag}")
    if require_optimizer and opt is None:
        raise SystemExit("resume requires an optimizer instance")
    adapter.module.load_state_dict(payload["model"])
    if opt is not None and payload.get("optimizer") is not None:
        opt.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng_state"].cpu())
    if payload.get("cuda_rng_state_all") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])
    return payload


def monitor_rows(adapter):
    if adapter.arm in ("HB", "HB_P"):
        return collect_monitor(adapter.module)  # loud on missing instrumentation (N13)
    if adapter.arm == "A":
        rows = []
        for i, blk in enumerate(adapter.module.blocks):
            d = getattr(blk.mixer, "_last_decay", None)
            if d is None:
                raise RuntimeError(f"A4 monitor missing at block {i} (called before forward?)")
            rows.append({"block": i, "decay_min": float(d.float().min()),
                         "decay_mean": float(d.float().mean()),
                         "state_rms": float(blk.mixer._last_state_norm)})
        return rows
    return []


def dev_eval(adapter, task):
    sets = h1.build_dev_eval_sets_hs1()
    keep = {"state": "state_gated", "copy": "copy_L8", "vb": "state_gated"}
    cell = sets[keep.get(task, "state_gated")]
    res, _preds = evaluate_cells(adapter, {keep.get(task, "state_gated"): cell})
    return res


def train_one(args):
    det_pins = pin_determinism()
    want_dev = getattr(args, "device", "auto")
    device = want_dev if want_dev in ("cpu", "cuda") else ("cuda" if torch.cuda.is_available() else "cpu")
    steps = args.steps if args.steps is not None else protocol_steps(args.arm, args.task)
    assert_remote_training_allowed(device, allow_cpu_smoke=args.allow_cpu_smoke, steps=steps)
    if getattr(args, "inject_nan_at_step", None) is not None and not args.allow_cpu_smoke:
        raise SystemExit("refused: NaN injection is a CPU-smoke qualification demo only")
    tag = f"{args.arm}_s{args.seed}_{args.task}" + ("_pilot" if args.pilot else "")
    adapter = build_adapter(args.arm, args.seed, device)
    opt = torch.optim.AdamW(adapter.module.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.01, eps=1e-8)
    if args.pilot:
        rng = h1.pilot_stream_rng_hs1(args.task, args.seed)
    else:
        rng = h1.stream_rng_hs1(args.task, args.seed)
    start_step = 0
    sup_tokens = 0
    loss_hist, mon_hist, dev_hist = [], [], []
    prev_wall = 0.0
    run_rec_path = OUT / "runs" / f"{tag}.json"
    if args.resume:
        payload = load_ckpt(Path(args.resume), adapter, opt, device, expected_tag=args.arm, require_optimizer=True)
        start_step = int(payload["step"])
        sup_tokens = int(payload.get("supervised_tokens", 0))
        rng.setstate(payload["stream_rng_state"])
        if run_rec_path.exists():
            try:
                prev = json.loads(run_rec_path.read_text())
                loss_hist = [r for r in prev.get("loss_history", []) if r.get("step", 0) <= start_step]
                mon_hist = [r for r in prev.get("monitor_history", []) if r.get("step", 0) <= start_step]
                dev_hist = [r for r in prev.get("dev_history", []) if r.get("step", 0) <= start_step]
                prev_wall = float(prev.get("train_wall_s", 0.0))
                if start_step >= steps and prev.get("status") == "completed":
                    print(f"skip already-completed resume {tag} at step {start_step}/{steps}", flush=True)
                    return prev
            except Exception:
                pass
        print(f"resumed {tag} at step {start_step} from {args.resume}", flush=True)
    t0 = time.time()
    status = "completed"
    last_step = start_step
    for step in range(start_step + 1, steps + 1):
        last_step = step
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps)
        adapter.module.train()
        if args.task == "state" and args.pilot:
            exs = [h1.gen_state_hs1(rng, k=rng.choice(p1e.STATE_TRAIN_K),
                                    n_updates=rng.choice(p1e.STATE_TRAIN_UPDATES),
                                    filler=rng.choice(p1e.STATE_TRAIN_FILLER)) for _ in range(BATCH)]
        elif args.task == "state":
            exs = [h1.train_example_hs1(rng, "state") for _ in range(BATCH)]
        else:
            exs = [h1.train_example_hs1(rng, args.task) for _ in range(BATCH)]
        rows, targets, _lens = p1e.pack_batch(exs)
        loss, nsup = answer_loss(adapter, rows, targets)
        if getattr(args, "inject_nan_at_step", None) == step:
            loss = loss + float("nan")  # N9 injection demo (CPU smoke only, guarded at CLI)
        sup_tokens += nsup
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(adapter.module.parameters(), 1.0)
        try:
            check_finite_step(loss=float(loss.item()), grad_norm=float(gnorm),
                              params=adapter.module.parameters())
        except NonFiniteError as e:
            diag = {"tag": tag, "step": step, "error": str(e), "loss": float(loss.item()),
                    "grad_norm": float(gnorm)}
            dpath = OUT / "diagnostics" / f"{tag}_nonfinite.json"
            dpath.parent.mkdir(parents=True, exist_ok=True)
            dpath.write_text(json.dumps(diag, indent=1))
            status = "INVALID_NONFINITE"
            print(f"NONFINITE {tag} step {step}: {e} (dump {dpath})", flush=True)
            break
        opt.step()
        if step % 10 == 0 or step == steps:
            loss_hist.append({"step": step, "loss": float(loss.item()),
                              "gnorm": float(gnorm), "lr": lr_at(step, steps),
                              "sup_tokens": sup_tokens})
        mon_every = getattr(args, "monitor_every", 100) or 100
        if step % mon_every == 0:
            mon_hist.append({"step": step, "monitor": monitor_rows(adapter)})
        if step % 250 == 0 and not args.allow_cpu_smoke:
            save_ckpt(OUT / "checkpoints" / f"{tag}_step{step}.pt", adapter, opt, step, rng, sup_tokens, device, variant_tag=args.arm)
            if args.dev_eval:
                adapter.module.eval()
                dev_hist.append({"step": step, "dev": dev_eval(adapter, args.task)})
    wall = prev_wall + (time.time() - t0)
    rec = {"tag": tag, "arm": args.arm, "seed": args.seed, "task": args.task,
           "pilot": bool(args.pilot), "status": status, "steps_planned": steps,
           "last_step": last_step, "supervised_tokens": sup_tokens,
           "train_wall_s": wall, "device": device, "determinism_pins": det_pins,
           "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
           "loss_history": loss_hist, "monitor_history": mon_hist, "dev_history": dev_hist}
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (OUT / "runs" / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    final_ckpt = OUT / "checkpoints" / f"{tag}_final.pt"
    if status == "completed" and not args.allow_cpu_smoke:
        save_ckpt(final_ckpt, adapter, opt, last_step, rng, sup_tokens, device, variant_tag=args.arm)
    rec["final_checkpoint"] = str(final_ckpt) if status == "completed" and not args.allow_cpu_smoke else None
    (OUT / "runs" / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({"tag": tag, "status": status, "last_step": last_step, "wall_s": wall}))
    return rec


def evaluate_cells(adapter, sets, placebo_eval=False, batch=64):
    """Returns (metrics_by_cell, predictions list). Predictions carry gold/free/
    choice/logit_gold/margin/strata/pair_id for the scoring audit."""
    module = adapter.module
    flipped = False
    if placebo_eval and adapter.arm == "HB":
        for blk in module.blocks:
            blk.placebo = True
        flipped = True
    metrics, preds = {}, []
    try:
        for name, cell in sets.items():
            kind = cell["kind"]
            items = cell["items"]
            _first = (items[0][0] if kind == "pair" else items[0]) if items else {}
            if _first.get("task") == "copy":
                metrics[name] = {}  # filled by evaluate_copy_free in evaluate_one
                continue
            flat = []  # (world_idx, pair_id or None, example)
            for pi, it in enumerate(items):
                if kind == "pair":
                    for wi, ex in enumerate(it):
                        flat.append((pi, wi, ex))
                else:
                    flat.append((None, pi, it))
            cell_preds = []
            for s in range(0, len(flat), batch):
                chunk = flat[s:s + batch]
                exs = [c[2] for c in chunk]
                rows, _targets, _lens = p1e.pack_batch(exs)
                X = torch.tensor(rows, dtype=torch.long, device=next(module.parameters()).device)
                with torch.no_grad():
                    module.eval()
                    logits = adapter.logits(adapter.forward_hidden(X))
                for (pair_id, wi, ex), i in zip(chunk, range(len(chunk))):
                    if ex["task"] == "copy":
                        continue  # copy cells handled by evaluate_copy_free in evaluate_one
                    rec = _binding_record(logits, ex, i, pair_id, wi)
                    rec["cell"] = name
                    cell_preds.append(rec)
                    preds.append(rec)
            metrics[name] = _summarize_cell(cell_preds, items, kind)
    finally:
        if flipped:
            for blk in module.blocks:
                blk.placebo = False
    return metrics, preds


def _binding_record(logits, ex, i, pair_id, wi):
    pos = ex["pos"]
    row = logits[i, pos].float().cpu()
    cands = ex["candidates"]
    cand_logits = row[cands]
    choice = cands[int(cand_logits.argmax())]
    gold_logit = float(row[ex["gold"]])
    others = [float(row[c]) for c in cands if c != ex["gold"]]
    return {
        "task": ex["task"], "pair_id": pair_id, "world": wi,
        "gold": ex["gold"], "pred_free": int(row.argmax()), "pred_choice": int(choice),
        "logit_gold": gold_logit, "margin": gold_logit - (max(others) if others else 0.0),
        "choice_correct": int(choice == ex["gold"]), "free_correct": int(int(row.argmax()) == ex["gold"]),
        "qkey_updated": bool(ex.get("qkey_updated", False)),
        "k": ex.get("k"), "filler": ex.get("filler"), "n_updates": ex.get("n_updates"),
        "candidates": list(cands),
    }


def _copy_record(adapter, ex, i, rows, pair_id, wi):
    # teacher-forced from the batched forward is recomputed by caller path via
    # free generation below (uniform for all arms); TF exact computed in summarize
    # from per-position records built here with one extra forward per batch is
    # wasteful, so TF is derived from free-gen prefix logits in evaluate copy path.
    return {"task": "copy", "pair_id": pair_id, "world": wi, "ex_ref": ex, "row_idx": i}


def evaluate_copy_free(adapter, exs):
    """Batched free generation for one copy cell (all same length)."""
    module = adapter.module
    module.eval()
    dev = next(module.parameters()).device
    L = exs[0]["length"]
    prefix = [ex["x"][:ex["prefix_len"]] for ex in exs]
    cur = torch.tensor(prefix, dtype=torch.long, device=dev)
    outs = []
    with torch.no_grad():
        for _ in range(L):
            logits = adapter.logits(adapter.forward_hidden(cur))
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            outs.append(nxt)
            cur = torch.cat([cur, nxt], dim=1)
    gen = torch.cat(outs, dim=1).cpu().tolist()
    recs = []
    for ex, g in zip(exs, gen):
        gold = ex["gold_continuation"]
        recs.append({"task": "copy", "gold_continuation": gold, "pred_free_seq": g,
                     "free_exact": int(g == gold),
                     "free_token_acc": sum(int(a == b) for a, b in zip(g, gold)) / len(gold),
                     "length": L})
    return recs


def _summarize_cell(cell_preds, items, kind):
    if cell_preds and cell_preds[0]["task"] == "copy":
        return {"n": len(cell_preds),
                "free_exact": sum(r["free_exact"] for r in cell_preds) / len(cell_preds),
                "free_token_acc": sum(r["free_token_acc"] for r in cell_preds) / len(cell_preds)}
    n = len(cell_preds)
    upd = [r for r in cell_preds if r["qkey_updated"]]
    notupd = [r for r in cell_preds if not r["qkey_updated"]]
    out = {"n_worlds": n,
           "choice_acc": sum(r["choice_correct"] for r in cell_preds) / n,
           "free_acc": sum(r["free_correct"] for r in cell_preds) / n,
           "choice_acc_updated": (sum(r["choice_correct"] for r in upd) / len(upd)) if upd else None,
           "choice_acc_not_updated": (sum(r["choice_correct"] for r in notupd) / len(notupd)) if notupd else None,
           "free_acc_updated": (sum(r["free_correct"] for r in upd) / len(upd)) if upd else None,
           "n_updated_worlds": len(upd)}
    if kind == "pair":
        by_pair = {}
        for r in cell_preds:
            by_pair.setdefault(r["pair_id"], []).append(r["choice_correct"])
        pair_ok = [int(all(v)) for v in by_pair.values()]
        out["pair_choice_acc"] = sum(pair_ok) / len(pair_ok)
        out["n_pairs"] = len(by_pair)
        upd_pairs = {r["pair_id"] for r in upd}
        out["n_updated_pairs"] = len(upd_pairs)
    return out


def evaluate_one(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adapter = build_adapter(args.arm, args.seed, device)
    if args.ckpt:
        load_ckpt(Path(args.ckpt), adapter, None, device, expected_tag=args.arm)
    if args.eval_set == "pilot":
        sets = h1.build_pilot_eval_sets_hs1()
    elif args.eval_set == "dev":
        sets = h1.build_dev_eval_sets_hs1()
    else:
        sets = h1.build_eval_sets_hs1()
    if args.task:
        keep = {"state": [k for k in sets if k.startswith("state")],
                "copy": [k for k in sets if k.startswith("copy")],
                "vb": [k for k in sets if k.startswith("vb")]}[args.task]
        sets = {k: sets[k] for k in keep}
    metrics, preds = evaluate_cells(adapter, sets, placebo_eval=args.placebo_eval)
    # copy cells: replace TF-style records with true free generation
    for name, cell in list(sets.items()):
        if cell["kind"] == "single" and cell["items"] and cell["items"][0]["task"] == "copy":
            exs = cell["items"]
            recs = []
            for s in range(0, len(exs), 50):
                recs.extend(evaluate_copy_free(adapter, exs[s:s + 50]))
            metrics[name] = _summarize_cell(recs, exs, "single")
            for r in recs:
                r["cell"] = name
                preds.append(r)
    suffix = "_placeboeval" if args.placebo_eval else ""
    tag = f"{args.arm}_s{args.seed}_{args.task or 'all'}_{args.eval_set}{suffix}"
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (OUT / "runs" / f"{tag}_eval.json").write_text(json.dumps(
        {"tag": tag, "arm": args.arm, "seed": args.seed, "placebo_eval": bool(args.placebo_eval),
         "metrics": metrics}, indent=1))
    with open(OUT / "runs" / f"{tag}_preds.jsonl", "w") as f:
        for r in preds:
            if r.get("task") == "copy" and "pred_free_seq" not in r:
                continue  # placeholder rows from evaluate_cells (replaced by free-gen records)
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"tag": tag, "metrics": metrics}))
    return metrics


def probe(args):
    want_dev = getattr(args, "device", "auto")
    device = want_dev if want_dev in ("cpu", "cuda") else ("cuda" if torch.cuda.is_available() else "cpu")
    assert_remote_training_allowed(device, allow_cpu_smoke=args.allow_cpu_smoke, steps=10)
    adapter = build_adapter(args.arm, args.seed, device)
    rng = h1.stream_rng_hs1(args.task, args.seed)
    opt = torch.optim.AdamW(adapter.module.parameters(), lr=LR)
    t0 = time.time()
    n = 10 if device == "cpu" else 20
    for _ in range(n):
        exs = [h1.train_example_hs1(rng, args.task) for _ in range(BATCH)]
        rows, targets, _ = p1e.pack_batch(exs)
        loss, _ns = answer_loss(adapter, rows, targets)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    dt = (time.time() - t0) / n
    print(json.dumps({"arm": args.arm, "task": args.task, "sec_per_step": dt, "device": device}))
    return dt


def aggregate(args):
    """Gates 1-6 from frozen protocol. Bootstrap over updated pair clusters."""
    runs_dir = OUT / "runs"
    diag_dir = OUT / "diagnostics"
    evals = {}
    placebo_evals = {}
    for f in sorted(runs_dir.glob("*_confirmatory*_eval.json")):
        rec = json.loads(f.read_text())
        if rec.get("placebo_eval"):
            placebo_evals.setdefault(rec["arm"], {}).setdefault(rec["seed"], {}).update(rec["metrics"])
            continue
        evals.setdefault(rec["arm"], {}).setdefault(rec["seed"], {}).update(rec["metrics"])

    def prim(arm, seed):
        m = evals.get(arm, {}).get(seed, {}).get("state_gated")
        if not m:
            return None, None, 0
        return m.get("choice_acc_updated"), m.get("free_acc_updated"), m.get("n_updated_pairs", 0)

    def copyv(arm, seed):
        m = evals.get(arm, {}).get(seed, {}).get("copy_L8")
        return None if not m else m.get("free_exact")

    def paired_diff(a_fn, b_fn, seed_list):
        out = []
        for s in seed_list:
            va, vb = a_fn(s), b_fn(s)
            out.append((va - vb) if (va is not None and vb is not None) else None)
        return out

    seeds = [1, 2, 3, 4, 5]
    diffs_main = paired_diff(lambda s: prim("HB", s)[0], lambda s: prim("TR4W", s)[0], seeds)
    diffs_mech = paired_diff(lambda s: prim("HB", s)[0], lambda s: prim("HB_P", s)[0], seeds)
    diffs_flop = paired_diff(lambda s: prim("HB", s)[0], lambda s: prim("TR4F", s)[0], seeds)
    diffs_free = paired_diff(lambda s: prim("HB", s)[1], lambda s: prim("TR4W", s)[1], seeds)
    copy_hb = [copyv("HB", s) for s in seeds]
    copy_tr4 = [copyv("TR4", s) for s in seeds]

    # pooled cluster bootstrap over updated pairs (REQUIRED gate 1 component):
    # per-seed pair-mean correctness from *_preds.jsonl, resampled pairs paired
    # across arms, independent across seeds; B=10000, seed 2026125111 (frozen).
    def pair_means(arm, seed):
        f = runs_dir / f"{arm}_s{seed}_state_confirmatory_preds.jsonl"
        if not f.exists():
            return None
        by_pair = {}
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if (r.get("cell") == "state_gated" and r.get("task") == "state"
                    and r.get("qkey_updated") and r.get("pair_id") is not None):
                by_pair.setdefault(r["pair_id"], []).append(r["choice_correct"])
        return {pid: sum(v) / len(v) for pid, v in sorted(by_pair.items())}

    boot_ci = None
    pm_hb = {s: pair_means("HB", s) for s in seeds}
    pm_tr = {s: pair_means("TR4W", s) for s in seeds}
    if all(pm_hb[s] and pm_tr[s] and set(pm_hb[s].keys()) == set(pm_tr[s].keys()) for s in seeds):
        rng = random.Random(2026125111)
        ests = []
        for _ in range(10000):
            ds = []
            for s in seeds:
                ids = sorted(pm_hb[s].keys())
                samp = [ids[rng.randrange(len(ids))] for _ in ids]
                ds.append(sum(pm_hb[s][i] - pm_tr[s][i] for i in samp) / len(samp))
            ests.append(sum(ds) / len(ds))
        ests.sort()
        boot_ci = [ests[int(0.025 * len(ests))], ests[int(0.975 * len(ests)) - 1]]

    # gate 5: every confirmatory arm-seed completed its schedule, no INVALID
    gate5 = True
    required_runs = (
        [(arm, s, "state") for arm in ("TR4", "TR4W", "HB", "HB_P", "TR4F") for s in seeds]
        + [(arm, s, "copy") for arm in ("TR4", "TR4W", "HB", "TR4F") for s in seeds]
        + [(arm, s, "vb") for arm in ("TR4", "HB") for s in (1, 2, 3)]
    )
    for arm, s, task in required_runs:
        f = runs_dir / f"{arm}_s{s}_{task}.json"
        if not f.exists():
            gate5 = False
            continue
        rec = json.loads(f.read_text())
        if rec.get("status") != "completed" or rec.get("last_step") != rec.get("steps_planned"):
            gate5 = False
        if (diag_dir / f"{arm}_s{s}_{task}_nonfinite.json").exists():
            gate5 = False

    def complete_num(xs):
        return bool(xs) and all(v is not None for v in xs)

    placebo_eval_prim = [
        placebo_evals.get("HB", {}).get(s, {}).get("state_gated", {}).get("choice_acc_updated")
        for s in seeds
    ]
    gates = {
        "1_effect_mean_ge_0.10": complete_num(diffs_main) and (sum(diffs_main) / len(diffs_main) >= 0.10),
        "1_effect_min_ge_0": complete_num(diffs_main) and (min(diffs_main) >= 0.0),
        "2_copy_worst_ge_0.98": complete_num(copy_hb) and (min(copy_hb) >= 0.98),
        "2_copy_mean_ge_TR4m0.02": complete_num(copy_hb) and complete_num(copy_tr4) and (
            sum(copy_hb) / len(copy_hb) >= sum(copy_tr4) / len(copy_tr4) - 0.02
        ),
        "3_mechanism_mean_ge_0.05": complete_num(diffs_mech) and (sum(diffs_mech) / len(diffs_mech) >= 0.05),
        "3_mechanism_min_ge_0": complete_num(diffs_mech) and (min(diffs_mech) >= 0.0),
        "4_isoflop_mean_ge_0.05": complete_num(diffs_flop) and (sum(diffs_flop) / len(diffs_flop) >= 0.05),
        "4_isoflop_min_ge_0": complete_num(diffs_flop) and (min(diffs_flop) >= 0.0),
        "6_free_mean_ge_-0.02": complete_num(diffs_free) and (sum(diffs_free) / len(diffs_free) >= -0.02),
        "1_bootstrap_CI_excludes_0": bool(boot_ci and boot_ci[0] > 0),
        "5_stability_complete": gate5,
    }
    verdict = "GO" if all(gates.values()) else "NO-GO"
    out = {
        "per_seed_diff_HB_TR4W": diffs_main,
        "per_seed_diff_HB_HBP": diffs_mech,
        "per_seed_diff_HB_TR4F": diffs_flop,
        "per_seed_diff_free": diffs_free,
        "copy_HB": copy_hb,
        "copy_TR4": copy_tr4,
        "placebo_eval_HB_state_updated": placebo_eval_prim,
        "gates": gates,
        "verdict": verdict,
        "bootstrap_ci_HB_vs_TR4W_updated": boot_ci,
        "note": "gate1 CI is a required condition (seed-fixed pooled cluster bootstrap over updated pairs, B=10000 seed 2026125111); it does not cover seed variance -- mean/min seed conditions are load-bearing",
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("train", "probe"):
        p = sub.add_parser(mode)
        p.add_argument("--arm", required=True)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--task", required=True, choices=["state", "copy", "vb"])
        p.add_argument("--steps", type=int, default=None)
        p.add_argument("--pilot", action="store_true")
        p.add_argument("--resume")
        p.add_argument("--allow-cpu-smoke", action="store_true")
        p.add_argument("--dev-eval", action="store_true")
        p.add_argument("--monitor-every", type=int, default=100)
        p.add_argument("--inject-nan-at-step", type=int, default=None)
        p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--task", choices=["state", "copy", "vb"])
    p.add_argument("--ckpt"); p.add_argument("--eval-set", default="confirmatory",
                                             choices=["confirmatory", "pilot", "dev"])
    p.add_argument("--placebo-eval", action="store_true")
    sub.add_parser("aggregate")
    args = ap.parse_args()
    if args.mode == "train":
        train_one(args)
    elif args.mode == "probe":
        probe(args)
    elif args.mode == "eval":
        evaluate_one(args)
    elif args.mode == "aggregate":
        aggregate(args)


if __name__ == "__main__":
    main()
