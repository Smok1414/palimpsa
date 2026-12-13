"""PALIMPSA P1-E runner: fresh-stream per-task training of TR/A/B.

Modes: --probe (throughput only) | --freeze (protocol.json + SHA-256, before
training) | --train --arm --seed --task [--resume] | --eval --arm --seed --task
| --aggregate | --manifest | --resume-test (CPU exact-resume smoke).

Protocol (frozen by --freeze in runs/p1e/protocol.json): pure fp32, AdamW
lr 3e-3 betas(.9,.95) wd0.01 eps1e-8, warmup50 + cosine to 0.1x over planned
steps (P1 schedule), clip 1.0, batch 64, answer-only loss, fresh examples
every step from a stream seeded identically across arms per (task, seed).
Finite checks every step (loss, total grad norm); params+optimizer finite
every 250 steps; checkpoints (model+optimizer+RNG+stream state) every 250
steps. First nonfinite: diagnostic dump, arm marked failed, checkpoint
excluded from quality evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
from palimpsa.nontransformer import GatedLinearMixer, build_model
from palimpsa.nontransformer import count_params as nt_count_params
from scripts.p1e_data import (
    VOCAB, build_eval_sets, eval_set_hash, pack_batch, stream_rng,
    supervised_positions, train_example,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "p1e"
PROTOCOL_PATH = OUT / "protocol.json"
PROTOCOL_SHA_PATH = OUT / "protocol.sha256.txt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TINY = dict(d_model=128, n_layers=4, n_heads=4, head_dim=32, vocab=VOCAB)
NT_DFF = {"A": 256, "B": 208}
TR_DFF = 256
ARM_TR = "TR"
BATCH = 64
LR = 3e-3
CHECKPOINT_EVERY = 250
GATED_CELL = {"copy": "copy_L8", "vb": "vb_gated", "state": "state_gated"}
GATED_METRIC = {"copy": "free_exact", "vb": "choice_acc", "state": "choice_acc"}


# ---------------------------------------------------------------- models
class Adapter:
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

    def mixer_monitor(self, step_batch_decay=None):
        """Per-layer decay min/max/mean + state RMS from the last forward (NT only)."""
        if self.arm == ARM_TR:
            return []
        out = []
        for li, blk in enumerate(self.module.blocks):
            mx = blk.mixer
            d = getattr(mx, "_last_decay", None)
            entry = {"layer": li,
                     "state_rms": float(mx._last_state_norm) if mx._last_state_norm is not None else None}
            if d is not None:
                e = {"min": float(d.min()), "max": float(d.max()), "mean": float(d.float().mean())}
                if self.arm == "A":
                    # estimate adaptive subchunk splits mimicking DeltaMixer._chunk:
                    # global wmin over each nominal 64-wide slice -> sub size
                    w = d.detach().float().cpu()
                    T = w.shape[1]
                    splits = seq_subs = total_subs = chunks = 0
                    for s in range(0, T, 64):
                        e_chunk = min(s + 64, T)
                        wmin = float(w[:, s:e_chunk].min())
                        chunks += 1
                        if not math.isfinite(wmin) or wmin <= 0:
                            sub = 1
                        elif wmin >= 1.0:
                            sub = 64
                        else:
                            sub = max(1, min(64, int(math.log(1e-4) / math.log(wmin))))
                        if sub < 64:
                            splits += 1
                        for ss in range(s, e_chunk, sub):
                            ee = min(ss + sub, e_chunk)
                            total_subs += 1
                            if ee - ss == 1 or float(w[:, ss:ee].min()) < 1e-3:
                                seq_subs += 1
                    e["est_split_chunks"] = splits
                    e["est_seq_subchunks"] = seq_subs
                    e["est_subchunks_total"] = total_subs
                    e["n_chunks"] = chunks
                entry["decay"] = e
            out.append(entry)
        return out


def build_adapter(arm, seed):
    torch.manual_seed(seed)
    if arm == ARM_TR:
        cfg = Config(vocab=VOCAB, d_model=128, n_layers=4, n_heads=4, n_kv_heads=4,
                     head_dim=32, d_ff=TR_DFF, variant="base")
        module = PalimpsaLM(cfg)
    else:
        module = build_model(arm, **TINY, d_ff=NT_DFF[arm])
    return Adapter(arm, module)


def param_counts(arm):
    torch.manual_seed(0)
    if arm == ARM_TR:
        cfg = Config(vocab=VOCAB, d_model=128, n_layers=4, n_heads=4, n_kv_heads=4,
                     head_dim=32, d_ff=TR_DFF, variant="base")
        m = PalimpsaLM(cfg)
        total, nonemb = tf_count_params(m)
        return {"total": total, "embedding": m.embed.weight.numel(), "non_embedding": nonemb}
    m = build_model(arm, **TINY, d_ff=NT_DFF[arm])
    return nt_count_params(m)


def masked_loss(adapter, rows, targets):
    """Answer-only CE, vectorised: target matrix with -100 everywhere except
    supervised positions (identical mean-over-supervised-tokens semantics to
    the per-example loop; verified by the timing prototype equivalence)."""
    device = next(adapter.module.parameters()).device
    X = torch.tensor(rows, dtype=torch.long, device=device)
    T = X.shape[1]
    Y = torch.full((X.shape[0], T), -100, dtype=torch.long, device=device)
    n = 0
    for i, tlist in enumerate(targets):
        for p, g in tlist:
            Y[i, p] = g
            n += 1
    h = adapter.forward_hidden(X)
    logits = adapter.logits(h)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), Y.reshape(-1),
                           ignore_index=-100, reduction="mean")
    return loss, n


def lr_at(step, total_steps):
    scale = min(1.0, step / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total_steps)))
    return LR * scale


def assert_remote_training_allowed(device):
    """Programmatic local-training prohibition (owner policy 2026-12-11):
    CUDA training steps are refused unless running on Kaggle (T4 device name,
    /kaggle tree, or Kaggle kernel env). CPU smoke/tests (device='cpu') exempt.
    This guard is enforced in code, not only by AGENTS.md rule 20."""
    if device != "cuda":
        return
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    # NOTE: Path("/kaggle") is NOT a valid signal on Windows (resolves to
    # C:\\kaggle, which exists on the local machine) — that bypass was caught
    # by the guard test on 2026-12-11 and removed. Kaggle sets
    # KAGGLE_KERNEL_RUN_TYPE in notebook sessions; T4 name check covers the rest.
    on_kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
    if "T4" in name or on_kaggle:
        return
    raise SystemExit(
        f"REFUSING local GPU training (device={name!r}): P1-E training must run on free Kaggle. "
        "Local GPU use for training is prohibited; use the Kaggle bundle (runs/p1e/kaggle/p1e_cell.py).")


# ---------------------------------------------------------------- probe
def probe(steps_timing=60, warmup_steps=15):
    assert_remote_training_allowed(DEVICE)
    res = {}
    for arm in (ARM_TR, "A", "B"):
        for task in ("copy", "vb", "state"):
            adapter = build_adapter(arm, 1)
            adapter.module.to(DEVICE)
            adapter.module.train()
            opt = torch.optim.AdamW(adapter.module.parameters(), lr=LR, betas=(0.9, 0.95),
                                    weight_decay=0.01, eps=1e-8)
            rng = stream_rng(task, 1)
            for _ in range(warmup_steps):  # untimed CUDA/warmup steps (throughput only)
                exs = [train_example(rng, task) for _ in range(BATCH)]
                rows, targets, _ = pack_batch(exs)
                opt.zero_grad(set_to_none=True)
                loss, _ = masked_loss(adapter, rows, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.module.parameters(), 1.0)
                opt.step()
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps_timing):
                exs = [train_example(rng, task) for _ in range(BATCH)]
                rows, targets, _ = pack_batch(exs)
                opt.zero_grad(set_to_none=True)
                loss, _ = masked_loss(adapter, rows, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.module.parameters(), 1.0)
                opt.step()
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / steps_timing
            res[f"{arm}:{task}"] = {"sec_per_step": dt}
            print(f"probe {arm} {task}: {dt:.4f} s/step", flush=True)
            del adapter, opt
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
    (OUT / "probe.json").write_text(json.dumps(res, indent=1))
    return res


def choose_steps(probe_res):
    """Deterministic sizing rule (throughput only): slowest-arm train time
    target <=300s, capped at 2500 steps, floors: copy>=1000 steps,
    vb/state>=1600 steps (at batch 64: >=102400 supervised tokens, above the
    50k minimum; copy at 1000 steps averages ~960k supervised tokens)."""
    steps = {}
    for task in ("copy", "vb", "state"):
        slowest = max(probe_res[f"{a}:{task}"]["sec_per_step"] for a in (ARM_TR, "A", "B"))
        by_time = int(300 / slowest) if slowest > 0 else 2500
        s = max(min(by_time, 2500), 1000 if task == "copy" else 1600)
        steps[task] = s
    return steps


# ---------------------------------------------------------------- freeze
def freeze():
    if PROTOCOL_PATH.exists():
        raise SystemExit("protocol.json already frozen; refusing overwrite")
    probe_res = json.loads((OUT / "probe.json").read_text())
    steps = choose_steps(probe_res)
    sets = build_eval_sets()
    counts = {a: param_counts(a) for a in (ARM_TR, "A", "B")}
    qual = {}
    if (OUT / "data_qualification.json").exists():
        q = json.loads((OUT / "data_qualification.json").read_text())
        qual = {"eval_set_sha256": q["eval_set_sha256"], "all_checks_pass": q["all_checks_pass"],
                "oracle_acc_all_cells_1.0": all(c["oracle_acc"] == 1.0 for c in q["cells"].values())}
    protocol = {
        "protocol": "P1-E",
        "frozen_before_training": True,
        "purpose": "Do A/B learn generalisable rules on fresh synthetic streams (Copy, Variable Binding, State Update), with Transformer as positive control?",
        "historical_context": "P1 NO-GO (floor screen, no positive control); P1-D Stage2 FAIL (tiny repeated dataset, pooled saturation stop); A backward fixed (fp32 adaptive subchunking, P1-D Stage0); C0 excluded (fp32 grad equivalence 5.7e-4 > 1e-4 bound). Historical verdicts unchanged.",
        "device": DEVICE, "torch": torch.__version__,
        "resources": "Local RTX 2050 only for smoke-scale runs (probe-sized, checkpointed every 250 steps); total GPU cap 5.0 h; $0; Kaggle path prepared but local runs only within 5-min-per-run smoke envelope; no Modal/SWM/AMD; no P2.",
        "gpu_budget_h_max": 5.0,
        "arms": {
            "TR": {"description": "Transformer base (RoPE, MHA) positive control", "geometry": TINY, "d_ff": TR_DFF, "params": counts[ARM_TR]},
            "A": {"description": "coupled gated delta-rule matrix memory (fixed adaptive-subchunk backward)", "geometry": TINY, "d_ff": NT_DFF["A"], "params": counts["A"]},
            "B": {"description": "multi-timescale gated linear recurrence (per-key-channel decay in [0.8,1))", "geometry": TINY, "d_ff": NT_DFF["B"], "params": counts["B"]},
            "C0": {"description": "EXCLUDED (blocked by P1-D Stage0 fp32 equivalence bound)", "params": None},
        },
        "training": {
            "precision": "fp32 pure (no autocast, no GradScaler)",
            "optimizer": "AdamW lr=3e-3 betas(0.9,0.95) wd=0.01 eps=1e-8",
            "schedule": "warmup 50 steps linear, then cosine decay to 0.1*lr at planned steps (P1 formula), full schedule every run, no early/saturation stopping",
            "clip_global_norm": 1.0,
            "batch_examples_per_step": BATCH,
            "per_task_separate_training": True,
            "fresh_stream": "examples generated on the fly, never repeated; stream seed = STREAM_BASE[task]+100003*train_seed, identical across arms",
            "init_seed": "train_seed (torch.manual_seed before build)",
            "steps_per_task": steps,
            "supervised_tokens": "actual counted per run; vb/state steps floor guarantees >=102400 at batch 64 (copy >>50k at any step count >=1000)",
            "checkpoint_every_steps": CHECKPOINT_EVERY,
            "checkpoint_contents": ["model", "optimizer", "python_random_stream_state", "torch_rng_state", "step", "supervised_tokens"],
        },
        "steps_sizing_rule": "slowest-arm sec/step from throughput-only probe.json; steps=clamp(floor(300/slowest), floor, cap 2500); floors copy>=1000, vb/state>=1600 (batch 64). No quality information used.",
        "probe_sec_per_step": probe_res,
        "seeds": {"screening_train_seeds": [1, 2],
                  "confirmatory_seed3_rule": "run seed 3 for an NT arm+task (and TR seed 3 on that task) iff TR-qualified(task) and (mean gated of 2 seeds >=0.50 or >= TR mean -0.10) and GPU budget remains; screening GO labels remain distinct from confirmatory"},
        "eval": {
            "sets_sha256": eval_set_hash(sets),
            "cells": {name: {"kind": c["kind"], "n_items": len(c["items"])} for name, c in sets.items()},
            "gated_cells": GATED_CELL,
            "primary_metrics": {
                "copy": "free-generation exact sequence accuracy on copy_L8",
                "vb": "candidate-choice accuracy on vb_gated (500 worlds from 250 counterfactual pairs)",
                "state": "candidate-choice accuracy on state_gated (500 worlds from 250 pairs)"},
            "secondary_metrics": ["teacher-forced token accuracy", "free-generation token accuracy",
                                  "TF exact", "pair-correct accuracy", "per-position accuracy (copy)",
                                  "accuracy by length/k/filler/distractors", "first-error position (free)",
                                  "recovery after first error (free)", "free (vocab argmax) accuracy for vb/state"],
            "in_distribution_vs_generalisation": "gated cells are in-distribution short configs; other cells (L16/L32, k8/k16, filler64, upd4) are length/distractor generalisation",
            "bootstrap": "cluster bootstrap over examples (copy) / counterfactual pairs (vb/state gated), B=4000, seed 20261211; paired diffs resample identical clusters for both arms within seed; seed variance reported separately (per-seed values, mean, sd, range)",
        },
        "baselines": "chance and trivial baselines in data_qualification.json (choice=1/k etc.; position/frequency/mode baselines at chance on gated cells)",
        "minimum_meaningful_effect": "advantage over TR claimed only if mean gated diff >= +0.05 AND paired cluster-bootstrap 95% CI excludes 0",
        "gates": {
            "stage1_TR_qualified_per_task": "both TR seeds >=0.80 on gated cell primary metric (copy_L8 free exact; vb/state choice)",
            "stage2_NT_GO_per_task": "TR qualified AND both NT seeds >=0.80 on gated cell (screening); confirmatory GO additionally requires seed3 >=0.80 when seed3 run",
            "stage2_NT_NO_GO_per_task": "TR qualified AND any NT seed <0.80",
            "unqualified_task": "TR not qualified -> NT verdict INCONCLUSIVE for that task (diagnostic values reported, no comparative claim)",
            "progression": "TR runs first for all tasks; A/B main comparison only on TR-qualified tasks; A/B diagnostic runs on unqualified tasks only if budget remains, labelled diagnostic",
            "nonfinite": "first nonfinite loss/grad/param: dump diagnostics, stop arm, run invalid for quality",
        },
        "stopping_rules": ["GPU budget 5.0 h ledger in budget.json", "nonfinite stops the arm", "failed TR gate stops main A/B comparison for that task", "no budget increases after seeing results"],
        "stage0": qual,
        "code_sha256": {},
    }
    for rel in ("scripts/p1e_data.py", "scripts/p1e_run.py", "scripts/p1e_qualify.py",
                "palimpsa/nontransformer.py", "palimpsa/model.py", "tests/test_t17_p1e_data.py"):
        p = ROOT / rel
        protocol["code_sha256"][rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(protocol, indent=1)
    PROTOCOL_PATH.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    PROTOCOL_SHA_PATH.write_text(sha + "\n")
    print(f"frozen steps={steps} protocol_sha256={sha}")


def load_protocol():
    text = PROTOCOL_PATH.read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    expect = PROTOCOL_SHA_PATH.read_text().strip()
    if sha != expect:
        raise SystemExit(f"protocol SHA mismatch: {sha} != {expect}")
    return json.loads(text)


# ---------------------------------------------------------------- training
def finite_params(module):
    return all(bool(torch.isfinite(p.detach()).all()) for p in module.parameters())


def finite_optimizer(opt):
    for st in opt.state.values():
        for v in st.values():
            if torch.is_tensor(v) and not bool(torch.isfinite(v).all()):
                return False
    return True


def save_checkpoint(path, adapter, opt, rng, step, sup_tokens, loss_hist, mon_hist, cfg):
    payload = {
        "arm": cfg["arm"], "seed": cfg["seed"], "task": cfg["task"], "step": step,
        "steps_total": cfg["steps_total"], "sup_tokens": sup_tokens,
        "model": adapter.module.state_dict(), "optimizer": opt.state_dict(),
        "stream_rng_state": rng.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "global_random_state": random.getstate(),
        "loss_history": loss_hist, "monitor_history": mon_hist,
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train_one(arm, seed, task, steps_total=None, device=None, resume=False,
              out_dir=None, max_steps_for_test=None):
    protocol = None
    if steps_total is None:
        protocol = load_protocol()
        steps_total = protocol["training"]["steps_per_task"][task]
    device = device or DEVICE
    assert_remote_training_allowed(device)
    out_dir = Path(out_dir) if out_dir else OUT
    run_dir = out_dir / "runs"
    ckpt_dir = out_dir / "checkpoints"
    diag_dir = out_dir / "diagnostics"
    for d in (run_dir, ckpt_dir, diag_dir):
        d.mkdir(parents=True, exist_ok=True)
    tag = f"{arm}_s{seed}_{task}"
    latest = ckpt_dir / f"{tag}_latest.pt"
    # Stale-final quarantine (Numerical Auditor): a pre-existing final from an
    # earlier run of this tag must never be evaluated after a failed rerun.
    final_path = ckpt_dir / f"{tag}_final.pt"
    if final_path.exists():
        os.replace(final_path, ckpt_dir / f"{tag}_superseded_final_{int(time.time())}.pt")

    adapter = build_adapter(arm, seed)
    adapter.module.to(device)
    adapter.module.train()
    opt = torch.optim.AdamW(adapter.module.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.01, eps=1e-8)
    rng = stream_rng(task, seed)
    start_step, sup_tokens = 0, 0
    loss_hist, mon_hist = [], []
    resumed = False
    if resume and not latest.exists():
        raise SystemExit(f"--resume requested but no checkpoint at {latest}")
    if resume:
        ck = torch.load(latest, map_location=device, weights_only=False)
        assert ck["arm"] == arm and ck["seed"] == seed and ck["task"] == task, \
            f"checkpoint identity mismatch: {ck['arm']}_s{ck['seed']}_{ck['task']} vs {tag}"
        assert ck["steps_total"] == steps_total, \
            f"checkpoint steps_total {ck['steps_total']} != planned {steps_total}"
        adapter.module.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        rng.setstate(ck["stream_rng_state"])
        # map_location=device may have moved RNG ByteTensors to CUDA;
        # set_rng_state requires CPU ByteTensors (post-freeze bugfix, resume path only)
        torch.set_rng_state(ck["torch_rng_state"].cpu())
        if ck.get("cuda_rng_state") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ck["cuda_rng_state"].cpu())
        random.setstate(ck["global_random_state"])
        start_step, sup_tokens = ck["step"], ck["sup_tokens"]
        loss_hist, mon_hist = ck["loss_history"], ck["monitor_history"]
        resumed = True
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    cfg = {"arm": arm, "seed": seed, "task": task, "steps_total": steps_total}
    t0 = time.perf_counter()
    nonfinite = None
    step = start_step
    while step < steps_total:
        step += 1
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps_total)
        exs = [train_example(rng, task) for _ in range(BATCH)]
        rows, targets, _ = pack_batch(exs)
        n_sup = sum(len(t) for t in targets)
        opt.zero_grad(set_to_none=True)
        loss, _ = masked_loss(adapter, rows, targets)
        loss_val = float(loss.detach())
        if not math.isfinite(loss_val):
            nonfinite = {"step": step, "kind": "loss", "value": loss_val}
            break
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(adapter.module.parameters(), 1.0)
        gnorm_val = float(gnorm.detach()) if torch.is_tensor(gnorm) else float(gnorm)
        if not math.isfinite(gnorm_val):
            nonfinite = {"step": step, "kind": "grad_norm", "value": gnorm_val,
                         "loss": loss_val}
            break
        opt.step()
        sup_tokens += n_sup
        if step % 10 == 0 or step == 1:
            loss_hist.append({"step": step, "loss": loss_val, "gnorm": gnorm_val,
                              "lr": lr_at(step, steps_total), "sup_tokens": sup_tokens})
        if step % 100 == 0:
            try:
                mon = adapter.mixer_monitor()
            except Exception as e:  # monitoring must never kill training silently
                mon = [{"monitor_error": repr(e)}]
            mon_hist.append({"step": step, "sup_tokens": sup_tokens, "layers": mon})
        if step % CHECKPOINT_EVERY == 0 or step == steps_total:
            if not finite_params(adapter.module) or not finite_optimizer(opt):
                nonfinite = {"step": step, "kind": "params_or_optimizer"}
                break
            save_checkpoint(latest, adapter, opt, rng, step, sup_tokens,
                            loss_hist, mon_hist, cfg)
        if max_steps_for_test is not None and step >= max_steps_for_test:
            save_checkpoint(latest, adapter, opt, rng, step, sup_tokens,
                            loss_hist, mon_hist, cfg)
            break

    wall = time.perf_counter() - t0
    peak = (torch.cuda.max_memory_allocated() / 2**30) if device == "cuda" else 0.0
    result = {
        "tag": tag, "arm": arm, "seed": seed, "task": task, "device": device,
        "steps_total_planned": steps_total, "start_step": start_step,
        "resumed": resumed, "last_step": step, "completed": step >= steps_total and nonfinite is None,
        "nonfinite": nonfinite, "supervised_tokens": sup_tokens,
        "wall_s_this_process": wall, "peak_gib": peak,
        "final_loss": loss_hist[-1]["loss"] if loss_hist else None,
        "loss_history": loss_hist, "monitor_history": mon_hist,
        "params": param_counts(arm),
        "trackio_available": _trackio_available(),
        "protocol_sha256": PROTOCOL_SHA_PATH.read_text().strip() if PROTOCOL_SHA_PATH.exists() else None,
    }
    if nonfinite is not None:
        dump = {"tag": tag, "nonfinite": nonfinite,
                "param_finite_sample": {n: bool(torch.isfinite(p.detach()).all())
                                        for n, p in list(adapter.module.named_parameters())[:5]},
                "sup_tokens": sup_tokens}
        (diag_dir / f"{tag}_nonfinite_dump.json").write_text(json.dumps(dump, indent=1))
        invalid = ckpt_dir / f"{tag}_INVALID_nonfinite.pt"
        if latest.exists():
            os.replace(latest, invalid)
        result["status"] = "failed_nonfinite"
    else:
        result["status"] = "completed" if step >= steps_total else "partial_test_stop"
        if step >= steps_total:
            final = ckpt_dir / f"{tag}_final.pt"
            if latest.exists():
                os.replace(latest, final)
            result["final_checkpoint"] = str(final)
    (run_dir / f"{tag}.json").write_text(json.dumps(result, indent=1))
    print(f"{tag}: status={result['status']} step={step}/{steps_total} sup={sup_tokens} "
          f"wall={wall:.1f}s peak={peak:.2f}GiB loss={result['final_loss']}", flush=True)
    return result


def _trackio_available():
    try:
        import trackio  # noqa: F401
        return True
    except Exception:
        return False


def resume_test():
    """CPU exact-resume smoke: 12 steps uninterrupted vs 5 + resume to 12."""
    import tempfile
    base = Path(tempfile.mkdtemp(prefix="p1e_resume_"))
    a = train_one("B", 99, "vb", steps_total=12, device="cpu", out_dir=base / "full")
    b1 = train_one("B", 99, "vb", steps_total=12, device="cpu", out_dir=base / "split",
                   max_steps_for_test=5)
    # partial stop leaves _latest.pt; resume continues to 12
    b = train_one("B", 99, "vb", steps_total=12, device="cpu", out_dir=base / "split",
                  resume=True)
    fa = torch.load(base / "full" / "checkpoints" / "B_s99_vb_final.pt", weights_only=False)["model"]
    fb = torch.load(base / "split" / "checkpoints" / "B_s99_vb_final.pt", weights_only=False)["model"]
    maxdiff = max(float((fa[k] - fb[k]).abs().max()) for k in fa)
    out = {"max_param_abs_diff": maxdiff, "full_sup": a["supervised_tokens"],
           "split_sup": b["supervised_tokens"], "full_final_loss": a["final_loss"],
           "split_final_loss": b["final_loss"], "pass": maxdiff < 1e-6 and a["supervised_tokens"] == b["supervised_tokens"]}
    (OUT / "smoke_resume.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return out


# ---------------------------------------------------------------- evaluation
def _strat(preds, updated):
    sub = [p for p in preds if p.get("qkey_updated") == updated]
    if not sub:
        return {"acc": None, "n": 0}
    return {"acc": statistics.mean([p["choice_correct"] for p in sub]), "n": len(sub)}


@torch.no_grad()
def eval_binding(adapter, examples, device):
    """examples: list of ex dicts (prefix without gold); returns per-example preds."""
    adapter.module.eval()
    preds = []
    B = 128
    for s0 in range(0, len(examples), B):
        batch = examples[s0:s0 + B]
        T = max(len(e["x"]) - 1 for e in batch)
        X = torch.full((len(batch), T), 0, dtype=torch.long)
        for i, e in enumerate(batch):
            X[i, :len(e["x"]) - 1] = torch.tensor(e["x"][:-1])
        X = X.to(device)
        h = adapter.forward_hidden(X)
        for i, e in enumerate(batch):
            logits = adapter.logits(h[i, e["pos"]]).float().cpu()
            cand = e["candidates"]
            pred_free = int(torch.argmax(logits))
            pred_choice = cand[int(torch.argmax(logits[cand]))]
            n_q = sum(1 for kk, _ in e.get("assignments", []) if kk == e.get("qkey"))
            preds.append({"gold": e["gold"], "pred_free": pred_free,
                          "pred_choice": pred_choice,
                          "choice_correct": bool(pred_choice == e["gold"]),
                          "free_correct": bool(pred_free == e["gold"]),
                          "qpos": e.get("qpos"), "qkey": e.get("qkey"),
                          "k": e.get("k"), "filler": e.get("filler"),
                          "n_updates": e.get("n_updates"),
                          "qkey_n_assignments": n_q,
                          "qkey_updated": bool(n_q > 1)})
    adapter.module.train()
    return preds


@torch.no_grad()
def eval_copy(adapter, examples, device):
    adapter.module.eval()
    preds = []
    # teacher-forced
    for s0 in range(0, len(examples), 64):
        batch = examples[s0:s0 + 64]
        T = batch[0]["x"].__len__()
        X = torch.tensor([e["x"] for e in batch], dtype=torch.long, device=device)
        h = adapter.forward_hidden(X)
        am = adapter.logits(h).argmax(-1).cpu()
        for i, e in enumerate(batch):
            sup = supervised_positions(e)
            tf_pred = [int(am[i, p]) for p, _ in sup]
            preds.append({"gold_continuation": e["gold_continuation"], "tf_pred": tf_pred,
                          "length": e["length"]})
    # free generation, batched by cell (all same length in a cell)
    by_idx = {id(e): p for e, p in zip(examples, preds)}
    B = 64
    for s0 in range(0, len(examples), B):
        batch = examples[s0:s0 + B]
        L = batch[0]["length"]
        cur = [list(e["x"][:e["prefix_len"]]) for e in batch]
        for _ in range(L):
            T = len(cur[0])
            X = torch.tensor(cur, dtype=torch.long, device=device)
            h = adapter.forward_hidden(X)
            nxt = adapter.logits(h[:, -1]).argmax(-1).cpu().tolist()
            for row, tok in zip(cur, nxt):
                row.append(int(tok))
        for e, row in zip(batch, cur):
            by_idx[id(e)]["free_pred"] = row[e["prefix_len"]:]
    out = []
    for e, p in zip(examples, preds):
        gold, tf, fr = p["gold_continuation"], p["tf_pred"], p["free_pred"]
        tf_ok = [a == b for a, b in zip(tf, gold)]
        fr_ok = [a == b for a, b in zip(fr, gold)]
        first_err = next((i for i, ok in enumerate(fr_ok) if not ok), None)
        rec = None
        if first_err is not None and first_err + 1 < len(fr_ok):
            rec = statistics.mean(fr_ok[first_err + 1:])
        out.append({"cell_length": e["length"], "gold_continuation": gold,
                    "tf_pred": tf, "free_pred": fr, "tf_correct": tf_ok,
                    "free_correct": fr_ok,
                    "tf_exact": all(tf_ok), "free_exact": all(fr_ok),
                    "first_error_free": first_err, "recovery_free": rec})
    adapter.module.train()
    return out


def evaluate_run(arm, seed, task, device=None):
    device = device or DEVICE
    protocol = load_protocol()
    tag = f"{arm}_s{seed}_{task}"
    ckpt = OUT / "checkpoints" / f"{tag}_final.pt"
    if not ckpt.exists():
        raise SystemExit(f"missing final checkpoint {ckpt} (train first; INVALID/nonfinite checkpoints are excluded)")
    run_rec0 = json.loads((OUT / "runs" / f"{tag}.json").read_text())
    if run_rec0.get("status") != "completed":
        raise SystemExit(f"refusing to evaluate non-completed run {tag}: status={run_rec0.get('status')}")
    adapter = build_adapter(arm, seed)
    state = torch.load(ckpt, map_location=device, weights_only=False)["model"]
    adapter.module.load_state_dict(state)
    adapter.module.to(device)
    sets = build_eval_sets()
    pred_dir = OUT / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    lines, metrics = [], {}
    for cell_name, cell in sorted(sets.items()):
        ctask = "copy" if cell_name.startswith("copy") else ("vb" if cell_name.startswith("vb") else "state")
        if ctask != task:
            continue
        if cell["kind"] == "pair":
            flat = []
            for pi, pair in enumerate(cell["items"]):
                for wi, w in enumerate(pair):
                    flat.append((pi, wi, w))
            preds = eval_binding(adapter, [w for _, _, w in flat], device)
            pair_ok = {}
            for (pi, wi, w), p in zip(flat, preds):
                pair_ok.setdefault(pi, []).append(p["choice_correct"])
            pair_correct = [all(v) for _, v in sorted(pair_ok.items())]
            for (pi, wi, w), p in zip(flat, preds):
                p.update({"cell": cell_name, "pair_idx": pi, "world": wi,
                          "pair_choice_correct": all(pair_ok[pi]),
                          "key": f"{cell_name}:{pi}:{wi}"})
                lines.append(p)
            metrics[cell_name] = {
                "choice_acc": statistics.mean([p["choice_correct"] for p in preds]),
                "free_acc": statistics.mean([p["free_correct"] for p in preds]),
                "pair_choice_acc": statistics.mean(pair_correct),
                "choice_acc_qkey_updated": _strat(preds, True),
                "choice_acc_qkey_not_updated": _strat(preds, False),
                "n_pairs": len(pair_correct), "n_worlds": len(preds)}
        elif ctask == "copy":
            preds = eval_copy(adapter, cell["items"], device)
            for idx, p in enumerate(preds):
                p.update({"cell": cell_name, "idx": idx, "key": f"{cell_name}:{idx}"})
                lines.append(p)
            pos_acc_tf, pos_acc_fr = [], []
            L = cell["items"][0]["length"]
            for j in range(L):
                pos_acc_tf.append(statistics.mean([p["tf_correct"][j] for p in preds]))
                pos_acc_fr.append(statistics.mean([p["free_correct"][j] for p in preds]))
            errs = [p["first_error_free"] for p in preds if p["first_error_free"] is not None]
            recs = [p["recovery_free"] for p in preds if p["recovery_free"] is not None]
            metrics[cell_name] = {
                "free_exact": statistics.mean([p["free_exact"] for p in preds]),
                "tf_exact": statistics.mean([p["tf_exact"] for p in preds]),
                "free_token_acc_micro": sum(sum(p["free_correct"]) for p in preds) / (len(preds) * L),
                "tf_token_acc_micro": sum(sum(p["tf_correct"]) for p in preds) / (len(preds) * L),
                "pos_acc_tf": pos_acc_tf, "pos_acc_free": pos_acc_fr,
                "first_error_mean": statistics.mean(errs) if errs else None,
                "recovery_mean": statistics.mean(recs) if recs else None,
                "n": len(preds), "length": L}
        else:
            preds = eval_binding(adapter, cell["items"], device)
            for idx, p in enumerate(preds):
                p.update({"cell": cell_name, "idx": idx, "key": f"{cell_name}:{idx}"})
                lines.append(p)
            metrics[cell_name] = {
                "choice_acc": statistics.mean([p["choice_correct"] for p in preds]),
                "free_acc": statistics.mean([p["free_correct"] for p in preds]),
                "choice_acc_qkey_updated": _strat(preds, True),
                "choice_acc_qkey_not_updated": _strat(preds, False),
                "n": len(preds)}
    wall = time.perf_counter() - t0
    with open(pred_dir / f"{tag}.jsonl", "w") as f:
        for ln in lines:
            f.write(json.dumps(ln) + "\n")
    run_rec = json.loads((OUT / "runs" / f"{tag}.json").read_text())
    out = {"tag": tag, "arm": arm, "seed": seed, "task": task,
           "gated_cell": GATED_CELL[task], "gated_metric": GATED_METRIC[task],
           "gated_value": metrics[GATED_CELL[task]][GATED_METRIC[task]],
           "cells": metrics, "eval_wall_s": wall,
           "supervised_tokens": run_rec["supervised_tokens"],
           "train_wall_s": run_rec["wall_s_this_process"],
           "peak_gib": run_rec["peak_gib"], "status": run_rec["status"]}
    (OUT / "runs" / f"{tag}_eval.json").write_text(json.dumps(out, indent=1))
    print(f"{tag} eval: gated {GATED_METRIC[task]}={out['gated_value']:.4f} wall={wall:.1f}s")
    return out


# ---------------------------------------------------------------- aggregate + bootstrap
def load_preds(tag):
    path = OUT / "predictions" / f"{tag}.jsonl"
    if not path.exists():
        return None
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def cluster_values(preds, task):
    """Map cluster key -> per-cluster gated metric value (copy: example exact;
    vb/state gated pairs: mean choice over the 2 worlds of the pair)."""
    gated = GATED_CELL[task]
    clusters = {}
    for p in preds:
        if p["cell"] != gated:
            continue
        if task == "copy":
            clusters[p["key"]] = 1.0 if p["free_exact"] else 0.0
        else:
            clusters.setdefault(f"{gated}:{p['pair_idx']}", []).append(1.0 if p["choice_correct"] else 0.0)
    if task == "copy":
        return clusters
    return {k: statistics.mean(v) for k, v in clusters.items()}


def bootstrap_ci(values_by_key, keys, rng, B=4000):
    vals = [values_by_key[k] for k in keys]
    n = len(vals)
    means = []
    for _ in range(B):
        means.append(statistics.mean(vals[rng.randrange(n)] for _ in range(n)))
    means.sort()
    return [means[int(0.025 * B)], means[int(0.975 * B)]]


def paired_diff_ci(nt_by_seed, tr_by_seed, seeds, rng, B=4000):
    """Cluster-bootstrap CI for mean over seeds of (NT-TR) gated metric."""
    diffs = []
    per_seed_keys = {}
    for s in seeds:
        ks = sorted(set(nt_by_seed[s]) & set(tr_by_seed[s]))
        per_seed_keys[s] = ks
    for _ in range(B):
        ds = []
        for s in seeds:
            ks = per_seed_keys[s]
            n = len(ks)
            picks = [ks[rng.randrange(n)] for _ in range(n)]
            ds.append(statistics.mean([nt_by_seed[s][k] - tr_by_seed[s][k] for k in picks]))
        diffs.append(statistics.mean(ds))
    diffs.sort()
    return [diffs[int(0.025 * B)], diffs[int(0.975 * B)]]


def aggregate():
    protocol = load_protocol()
    rng = random.Random(20261211)
    per_seed, summary_runs = {}, {}
    tags = []
    eval_files = sorted((OUT / "runs").glob("*_eval.json"))
    excluded = []
    for f in eval_files:
        r = json.loads(f.read_text())
        run_path = OUT / "runs" / f"{r['tag']}.json"
        status = json.loads(run_path.read_text()).get("status") if run_path.exists() else None
        if status != "completed":
            excluded.append({"tag": r["tag"], "status": status})
            continue
        tags.append(r["tag"])
        summary_runs[r["tag"]] = r
    # organize by (arm, task) -> seed -> gated value / clusters
    by = {}
    for tag, r in summary_runs.items():
        by.setdefault((r["arm"], r["task"]), {})[r["seed"]] = r
    verdicts = {}
    tr_qualified = {}
    for task in ("copy", "vb", "state"):
        tr_seeds = sorted(by.get((ARM_TR, task), {}).keys())
        tr_vals = [by[(ARM_TR, task)][s]["gated_value"] for s in tr_seeds] if tr_seeds else []
        qualified = len(tr_seeds) >= 2 and all(v >= 0.80 for v in tr_vals[:2]) if tr_seeds else False
        # with 3 seeds (confirmatory), qualification still judged on first 2 screening seeds
        tr_qualified[task] = {"seeds": tr_seeds, "values": tr_vals, "qualified": bool(qualified)}
    for (arm, task), seedmap in sorted(by.items()):
        if arm == ARM_TR:
            continue
        seeds = sorted(seedmap)
        vals = [seedmap[s]["gated_value"] for s in seeds]
        entry = {"seeds": seeds, "gated_values": vals,
                 "mean": statistics.mean(vals) if vals else None,
                 "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                 "range": [min(vals), max(vals)] if vals else None,
                 "tr_qualified": tr_qualified[task]["qualified"]}
        # paired diff vs TR for seeds present in both
        common = [s for s in seeds if s in by.get((ARM_TR, task), {})]
        if common and tr_qualified[task]["qualified"]:
            nt_c, tr_c = {}, {}
            for s in common:
                nt_c[s] = cluster_values(load_preds(f"{arm}_s{s}_{task}"), task)
                tr_c[s] = cluster_values(load_preds(f"{ARM_TR}_s{s}_{task}"), task)
            mean_diff = statistics.mean([seedmap[s]["gated_value"] - by[(ARM_TR, task)][s]["gated_value"] for s in common])
            ci = paired_diff_ci(nt_c, tr_c, common, rng)
            entry["paired_diff_vs_TR"] = {"mean": mean_diff, "ci95": ci, "seeds": common,
                                          "advantage_claim": bool(mean_diff >= 0.05 and ci[0] > 0)}
        if not tr_qualified[task]["qualified"]:
            entry["verdict"] = "INCONCLUSIVE"
            entry["verdict_reason"] = "Transformer positive control not qualified on this task"
        elif all(v >= 0.80 for v in vals):
            entry["verdict"] = "GO"
        else:
            entry["verdict"] = "NO-GO"
        verdicts[f"{arm}:{task}"] = entry
    for task in ("copy", "vb", "state"):
        tr_entry = {"seeds": tr_qualified[task]["seeds"], "gated_values": tr_qualified[task]["values"]}
        verdicts[f"{ARM_TR}:{task}"] = {**tr_entry,
                                        "verdict": "GO" if tr_qualified[task]["qualified"] else "NO-GO",
                                        "verdict_reason": "qualified iff both screening seeds >=0.80"}
    # per-seed CIs for gated metric
    seed_cis = {}
    for tag, r in summary_runs.items():
        cv = cluster_values(load_preds(tag), r["task"])
        keys = sorted(cv)
        seed_cis[tag] = {"gated_value": r["gated_value"], "ci95_cluster": bootstrap_ci(cv, keys, rng),
                         "n_clusters": len(keys)}
    out_summary = {"protocol_sha256": protocol_sha(), "excluded_noncompleted": excluded,
                   "tr_qualification": tr_qualified,
                   "verdicts": verdicts, "per_seed_gated_ci": seed_cis,
                   "excluded_noncompleted": excluded,
                   "runs": {t: {"arm": r["arm"], "seed": r["seed"], "task": r["task"],
                                "gated_value": r["gated_value"], "supervised_tokens": r["supervised_tokens"],
                                "train_wall_s": r["train_wall_s"], "eval_wall_s": r["eval_wall_s"],
                                "peak_gib": r["peak_gib"], "status": r["status"],
                                "cells": r["cells"]} for t, r in summary_runs.items()}}
    (OUT / "summary.json").write_text(json.dumps(out_summary, indent=1))
    (OUT / "per_seed_results.json").write_text(json.dumps(
        {"per_seed_gated_ci": seed_cis,
         "per_run": out_summary["runs"]}, indent=1))
    # loss curves csv
    lines = ["tag,step,loss,gnorm,lr,sup_tokens"]
    for f in sorted((OUT / "runs").glob("*.json")):
        if f.name.endswith("_eval.json"):
            continue
        r = json.loads(f.read_text())
        for h in r.get("loss_history", []):
            lines.append(f"{r['tag']},{h['step']},{h['loss']},{h['gnorm']},{h['lr']},{h['sup_tokens']}")
    (OUT / "loss_curves.csv").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v["verdict"] for k, v in verdicts.items()}, indent=1))
    return out_summary


def protocol_sha():
    return hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest() if PROTOCOL_PATH.exists() else None


def manifest():
    files = []
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            files.append(f"{h}  {p.relative_to(OUT).as_posix()}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(files) + "\n")
    print(f"manifest: {len(files)} files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--resume-test", action="store_true")
    ap.add_argument("--arm", choices=[ARM_TR, "A", "B"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--task", choices=["copy", "vb", "state"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.probe:
        probe()
    elif args.freeze:
        freeze()
    elif args.resume_test:
        resume_test()
    elif args.train:
        train_one(args.arm, args.seed, args.task, resume=args.resume)
    elif args.eval:
        evaluate_run(args.arm, args.seed, args.task)
    elif args.aggregate:
        aggregate()
    elif args.manifest:
        manifest()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
