"""HS-2 trainer and stage-1 qualification helpers (protocol 13, sec.11 Q-A/Q-B/Q-F/Q-G/Q-H/Q-J).

Separate module on purpose: palimpsa/train.py (historical S2 runs) is untouched and
shared helpers (lr_at, param_groups, save_atomic, lm_loss) are imported, not copied.
Frozen HS-1 files (model.py, hybrid.py, nontransformer.py) are also untouched --
the Q-F subchunk journal is a subclass in this module, so HS-1 code hashes stand.

Arms: HB (HybridLM, base geometry + parallel Delta, chunk 64, alpha0 0.1) and
BaseW (PalimpsaLM base, d_ff=1544, iso-param to HB within 108 params).
BaseT is BaseW geometry trained for steps_base_t() steps (sec.4); it is a run
label, not a third architecture. BaseF does not exist as an arm (sec.2 decision a).

This module is qualification tooling until the protocol freeze (owner ok on
D1-D8): CPU use is restricted to --allow-cpu-smoke (<=10 steps); CUDA requires
Kaggle T4 / Kaggle env, mirroring scripts/hs1_run.py guards and AGENTS rule 20.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .eval import val_loss
from .hybrid import HybridConfig, HybridLM, NonFiniteError, collect_monitor
from .loader import TrainStream, find_data_root
from .model import BatchContext, Config, PalimpsaLM, lm_loss, rope_cache
from .nontransformer import DeltaMixer

# imported (not copied) so historical and HS-2 runs share one schedule/optimizer rule
from .train import lr_at, param_groups, save_atomic

HS2_ARMS = ("HB", "BaseW", "BaseT")  # BaseT = BaseW geometry, steps from sec.4 formula
_MODEL_KIND = {"HB": "HB", "BaseW": "BaseW", "BaseT": "BaseW"}
FULL_GEOMETRY = dict(vocab=32000, d_model=384, n_layers=6, n_heads=6, n_kv_heads=2, head_dim=64)

# Protocol constants (13_HS2_REAL_LM_PROTOCOL.md sec.3/sec.4). Production resume
# uses these module constants, never a CLI-supplied milestone/steps value.
SCREEN_STEPS = 1526
CONFIRMATORY_STEPS = 6638
MILESTONE_STEP = 1250
SESSION_CHECKPOINT_BUDGET_BYTES = 12_000_000_000  # sec.3: session checkpoints <= 12 GB
# BaseW_A/A is the screen-only init-noise control (sec.1): BaseW geometry batched
# with data seed 101 but initialised with seed 102. Kept as BaseW+seed-pair (not a
# separate arm label); resume policy recognises this exact pair and rejects it
# for screen->confirmatory extension (sec.3).
AA_SEED_PAIR = (101, 102)
# Training/optimizer/schedule keys compared on resume. Operational keys
# (log_every, eval_every/eval_windows, monitor_every, journal, ckpt_*,
# stop_at, out, resume*) are deliberately absent: they may change on recovery.
_TRAINING_CONTRACT_KEYS = ("seq_len", "global_batch_tokens", "lr", "weight_decay",
                           "clip", "z_loss", "head_chunk",
                           "data_root_resolved", "data_manifest_sha256")


def is_basew_aa_arm_seed(arm, data_seed, init_seed) -> bool:
    """True exactly for the screen-only BaseW_A/A seed pair (data=101, init=102)."""
    if arm != "BaseW" or data_seed is None or init_seed is None:
        return False
    try:
        return (int(data_seed), int(init_seed)) == AA_SEED_PAIR
    except (TypeError, ValueError):
        return False


class LineageError(ValueError):
    """Resume lineage violation: the child run is INVALID, never silently continued."""


# --------------------------------------------------------------------- determinism pins (Q-H)
def pin_determinism_hs2() -> dict:
    """Pin TF32 off and fp32 matmul precision to highest. HS-2 trainer only:
    palimpsa/train.py has no pins and historical runs must not change."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        cudnn = str(torch.backends.cudnn.version())
    except Exception:
        cudnn = "unavailable"
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": cudnn,
            "allow_tf32": False, "float32_matmul_precision": "highest"}


def resolve_seed_pair(seed=None, data_seed=None, init_seed=None):
    """(data_seed, init_seed). Legacy single-seed behavior is the default:
    --seed 101 (or nothing -> 1, as in train.py) sets both; explicit
    --data-seed/--init-seed override their half. BaseW_A/A is data=101, init=102."""
    resolved_data = data_seed if data_seed is not None else (seed if seed is not None else 1)
    resolved_init = init_seed if init_seed is not None else resolved_data
    return int(resolved_data), int(resolved_init)


# --------------------------------------------------------------------- model construction (Q-A)
def hs2_model_config(arm: str, overrides: dict | None = None):
    kind = _MODEL_KIND.get(arm)
    if kind is None:
        raise ValueError(
            f"unknown HS-2 arm {arm!r}; expected one of {HS2_ARMS}. "
            "BaseF is not an HS-2 arm (protocol sec.2 decision (a): no BaseF run, no BaseF steps)")
    ov = dict(overrides or {})
    if kind == "BaseW":
        d = dict(FULL_GEOMETRY, d_ff=1544)
        d.update(ov)
        return Config(variant="base", **d)
    d = dict(FULL_GEOMETRY, d_ff=1024, chunk=64, alpha_init=0.1)
    d.update(ov)
    return HybridConfig(**d)


def build_hs2_model(arm: str, init_seed: int, device="cpu", overrides: dict | None = None,
                    journal: bool = False):
    """Build by init_seed only (data order is TrainStream's business, sec.1/Q-H)."""
    cfg = hs2_model_config(arm, overrides)
    torch.manual_seed(int(init_seed))
    model = HybridLM(cfg) if isinstance(cfg, HybridConfig) else PalimpsaLM(cfg)
    if journal and isinstance(model, HybridLM):
        install_subchunk_journal(model)
    return model.to(device)


# --------------------------------------------------------------------- unified call adapter (Q-A/Q-B)
def forward_hidden_hs2(model, idx, doc=None):
    """One hidden-state entry point for both arms. `doc` is accepted and ignored:
    HybridLM.forward's second positional argument is `impl`, never doc ids, and
    BaseW (variant=base) consumes no doc ids either. Callers pass doc here; it
    can never leak into `impl`."""
    if isinstance(model, HybridLM):
        return model.forward_hidden(idx, impl="chunk")
    if isinstance(model, PalimpsaLM):
        cfg = model.cfg
        if cfg.variant != "base" or cfg.residual != "prenorm":
            raise ValueError("HS-2 adapter supports plain pre-norm base PalimpsaLM only "
                             f"(got variant={cfg.variant!r} residual={cfg.residual!r})")
        rope = rope_cache(idx.shape[1], cfg.head_dim, cfg.rope_base, idx.device) if cfg.use_rope else None
        ctx = BatchContext(rope, None)
        x = model.embed(idx)
        for blk in model.blocks:
            x = blk(x, ctx)
        return model.norm_f(x)
    raise TypeError(f"unsupported HS-2 model type {type(model).__name__}")


def forward_logits_hs2(model, idx, doc=None):
    return F.linear(forward_hidden_hs2(model, idx, doc), model.embed.weight)


def hs2_chunked_loss(model, x, y, doc=None, z_loss=1e-4, ignore_index=-100, head_chunk=1024):
    """Mean CE (+z-loss) via lm_loss over head chunks: no full-vocab fp32 logits
    (and no full logits at all) are materialized -- the tied head runs chunk by
    chunk over rows, each chunk scored by the chunked lm_loss. Chunk losses are
    weighted by kept-target counts (exact for uneven ignored rows)."""
    hidden = forward_hidden_hs2(model, x, doc)
    h = hidden.reshape(-1, hidden.shape[-1])
    t = y.reshape(-1)
    weighted = None
    total_keep = None
    for s in range(0, h.shape[0], head_chunk):
        e = min(s + head_chunk, h.shape[0])
        logits = F.linear(h[s:e], model.embed.weight)
        part = lm_loss(logits, t[s:e], z_loss=z_loss, ignore_index=ignore_index, chunk=head_chunk)
        keep = (t[s:e] != ignore_index).sum()
        weighted = part * keep if weighted is None else weighted + part * keep
        total_keep = keep if total_keep is None else total_keep + keep
    return weighted / total_keep


class HS2EvalAdapter(nn.Module):
    """Makes an HS-2 model satisfy palimpsa.eval.val_loss's model(x, doc) call:
    doc ids are accepted and ignored, logits come from the unified adapter.
    Eval dtype is inherited from val_loss (fp16 autocast forward / fp32 CE)."""

    def __init__(self, model):
        super().__init__()
        self.module = model

    def forward(self, idx, doc=None, *args, **kwargs):
        return forward_logits_hs2(self.module, idx)


def nll_on_batches(model, batches, device=None) -> float:
    """Mean pure-CE NLL (no z-loss) over [(x, y), ...], token-weighted, eval mode."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        with torch.no_grad():
            for x, y in batches:
                if device is not None:
                    x, y = x.to(device), y.to(device)
                loss = hs2_chunked_loss(model, x, y, z_loss=0.0)
                kept = int((y != -100).sum().item())
                total += loss.item() * kept
                count += kept
    finally:
        model.train(was_training)
    return total / max(count, 1)


# --------------------------------------------------------------------- liveness switches (Q-G, sec.7)
def _require_hybrid_eval(model, what: str):
    if not isinstance(model, HybridLM):
        raise TypeError(f"{what} applies to HybridLM only, got {type(model).__name__}")
    if model.training:
        raise RuntimeError(f"{what} is eval-only; refusing to run in training mode")


@contextmanager
def alpha_zero_eval(model):
    """Eval-only: alpha_h = 0 for every block/head (delta branch switched off,
    attention/MLP as trained). Restores alpha_raw on exit."""
    _require_hybrid_eval(model, "alpha_zero_eval")
    saved = [blk.alpha_raw.detach().clone() for blk in model.blocks]
    try:
        with torch.no_grad():
            for blk in model.blocks:
                blk.alpha_raw.fill_(-100.0)  # sigmoid(-100) == 0.0 in fp32
        yield model
    finally:
        with torch.no_grad():
            for blk, s in zip(model.blocks, saved):
                blk.alpha_raw.copy_(s)


@contextmanager
def state_reset_eval(model):
    """Eval-only: delta state M reset to zero before every token (the frozen
    placebo branch computes exactly M_{t-1}=0 reads with trained weights)."""
    _require_hybrid_eval(model, "state_reset_eval")
    saved = [blk.placebo for blk in model.blocks]
    try:
        for blk in model.blocks:
            blk.placebo = True
        yield model
    finally:
        for blk, s in zip(model.blocks, saved):
            blk.placebo = s


def liveness_deltas(model, batches, device=None) -> dict:
    """Sec.7 ablation: delta_noDelta = NLL(alpha=0)-NLL(full);
    delta_reset = NLL(state-reset)-NLL(full)."""
    full = nll_on_batches(model, batches, device=device)
    with alpha_zero_eval(model):
        a0 = nll_on_batches(model, batches, device=device)
    with state_reset_eval(model):
        rst = nll_on_batches(model, batches, device=device)
    return {"nll_full": full, "nll_alpha0": a0, "delta_noDelta": a0 - full,
            "nll_reset": rst, "delta_reset": rst - full}


# --------------------------------------------------------------------- subchunk journal (Q-F)
@dataclass
class SubchunkJournal:
    """Counts realized subchunk sizes Cs in DeltaMixer._chunk. Pure Python ints:
    no tensor ops, no extra .item() syncs beyond the kernel's existing ones."""
    counts: dict = field(default_factory=dict)

    def record(self, cs: int) -> None:
        cs = int(cs)
        self.counts[cs] = self.counts.get(cs, 0) + 1

    def reset(self) -> None:
        self.counts.clear()

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def summary(self) -> dict:
        total = self.total
        return {"total": total,
                "frac_cs1": (self.counts.get(1, 0) / total) if total else 0.0,
                "distribution": {str(k): self.counts[k] for k in sorted(self.counts)}}


class JournaledDeltaMixer(DeltaMixer):
    """DeltaMixer with the Q-F journal. _chunk below is the frozen kernel's code
    verbatim plus one journal.record(Cs) per realized subchunk -- math, op order
    and .item() syncs unchanged (invariance is test-pinned bitwise on CPU).
    The frozen palimpsa/nontransformer.py is not modified."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.subchunk_journal = SubchunkJournal()

    def _chunk(self, q, khat, v, beta, w):
        B, T, H, dk = q.shape
        dv = v.shape[-1]
        qh, kh, vh = q.transpose(1, 2), khat.transpose(1, 2), v.transpose(1, 2)
        bh, wh = beta.transpose(1, 2), w.transpose(1, 2)
        M = torch.zeros(B, H, dk, dv, device=q.device, dtype=q.dtype)
        outs = []
        for s in range(0, T, self.chunk):
            e = min(s + self.chunk, T)
            K, V, Q = kh[:, :, s:e], vh[:, :, s:e], qh[:, :, s:e]
            bc, wc = bh[:, :, s:e], wh[:, :, s:e]
            wmin = float(wc.detach().min().item())
            if not math.isfinite(wmin):
                sub = 1
            elif wmin >= 1.0:
                sub = self.chunk
            elif wmin <= 0.0:
                sub = 1
            else:
                sub = int(math.log(self._WCUM_MIN) / math.log(wmin))
                sub = max(1, min(self.chunk, sub))
            for ss in range(0, e - s, sub):
                ee = min(ss + sub, e - s)
                Cs = ee - ss
                self.subchunk_journal.record(Cs)  # Q-F journal: the only added line
                Ks, Vs, Qs = K[:, :, ss:ee], V[:, :, ss:ee], Q[:, :, ss:ee]
                bcs, wcs = bc[:, :, ss:ee], wc[:, :, ss:ee]
                if Cs == 1 or float(wcs.detach().min().item()) < 1e-3:
                    steps = []
                    for i in range(Cs):
                        kt, vt, qt = Ks[:, :, i], Vs[:, :, i], Qs[:, :, i]
                        pred = torch.einsum("bhki,bhk->bhi", M, kt)
                        bt = bcs[:, :, i][..., None, None]
                        wt = wcs[:, :, i][..., None, None]
                        corr = torch.einsum("bhk,bhi->bhki", kt, vt - wcs[:, :, i][..., None] * pred)
                        M = wt * M + bt * corr
                        steps.append(torch.einsum("bhki,bhk->bhi", M, qt))
                    outs.append(torch.stack(steps, dim=2))
                    continue
                Wcum = torch.cumprod(wcs, dim=2)
                Tgt = Vs / Wcum[..., None]
                KM0 = torch.einsum("bhtk,bhkv->bhtv", Ks, M)
                rhs = bcs[..., None] * (Tgt - KM0)
                KK = torch.einsum("bhtk,bhsk->bhts", Ks, Ks)
                Lmat = bcs[..., :, None] * KK
                Lmat = torch.tril(Lmat, diagonal=-1)
                A = torch.eye(Cs, device=q.device, dtype=q.dtype).expand_as(Lmat) + Lmat
                U = torch.linalg.solve_triangular(A, rhs, upper=False)
                QK = torch.einsum("bhtk,bhsk->bhts", Qs, Ks)
                QK = torch.tril(QK)
                Ys = torch.einsum("bhtk,bhkv->bhtv", Qs, M) + torch.einsum("bhts,bhsv->bhtv", QK, U)
                outs.append(Wcum[..., None] * Ys)
                M = Wcum[:, :, -1][..., None, None] * (M + torch.einsum("bhtk,bhtv->bhkv", Ks, U))
        self._last_state_norm = M.detach().double().pow(2).mean().sqrt()
        return torch.cat(outs, dim=2).transpose(1, 2)


def _mixers_of(model):
    if isinstance(model, DeltaMixer):
        return [model]
    blocks = getattr(model, "blocks", None)
    if blocks is None:
        raise RuntimeError("subchunk journal: model has no blocks/mixers to journal")
    mixers = [getattr(blk, "mixer", None) for blk in blocks]
    if any(m is None for m in mixers):
        raise RuntimeError("subchunk journal missing: not every block carries a DeltaMixer "
                           "(journal applies to HybridLM only)")
    return mixers


def install_subchunk_journal(model):
    """Replace each block's DeltaMixer with a JournaledDeltaMixer holding the
    same weights (call before creating the optimizer). Returns the model."""
    for blk in model.blocks:
        mixer = blk.mixer
        if isinstance(mixer, JournaledDeltaMixer):
            continue
        new = JournaledDeltaMixer(mixer.d, mixer.H, mixer.dk, mixer.chunk, mixer.eps)
        new.load_state_dict(mixer.state_dict())
        new.to(device=next(mixer.parameters()).device)
        blk.mixer = new
    return model


def reset_subchunk_journals(model) -> None:
    for i, mx in enumerate(_mixers_of(model)):
        journal = getattr(mx, "subchunk_journal", None)
        if journal is None:
            raise RuntimeError(f"subchunk journal missing at block {i}: mixer is not journaled")
        journal.reset()


def collect_subchunk_journal(model) -> dict:
    """Aggregate Cs distribution over blocks. Loud like collect_monitor: raises
    when instrumentation is absent (plain DeltaMixer) or nothing was recorded
    (no chunk forward yet / seq impl), instead of silently returning zeros."""
    agg = SubchunkJournal()
    for i, mx in enumerate(_mixers_of(model)):
        journal = getattr(mx, "subchunk_journal", None)
        if journal is None:
            raise RuntimeError(f"subchunk journal missing at block {i}: mixer is not journaled; "
                               "install_subchunk_journal must run before training")
        for cs, n in journal.counts.items():
            agg.counts[cs] = agg.counts.get(cs, 0) + n
    if agg.total == 0:
        raise RuntimeError("subchunk journal empty: no chunk forward recorded "
                           "(collect after a chunk-impl forward)")
    return agg.summary()


def require_subchunk_journal(model) -> None:
    """HB protocol runs must carry the Q-F journal (sec.7 Cs distribution).

    Raises RuntimeError unless every Hybrid block mixer is journaled. This is an
    instrumentation-presence check only (no forward needed); emptiness after a
    forward is caught by collect_subchunk_journal."""
    if not isinstance(model, HybridLM):
        return
    for i, mx in enumerate(_mixers_of(model)):
        if getattr(mx, "subchunk_journal", None) is None:
            raise RuntimeError(f"subchunk journal missing at block {i}: mixer is not journaled; "
                               "install_subchunk_journal must run before training")


def hs2_monitor_rows(model) -> dict:
    """HB monitor rows (loud via collect_monitor) plus the mandatory journal
    summary. An HB model without a non-empty journal fails loudly here -- the
    protocol requires the realized Cs distribution, not an absent metric.
    BaseW has no delta instrumentation: monitor is empty by arm definition and
    needs no journal."""
    if not isinstance(model, HybridLM):
        return {"monitor": [], "subchunk_journal": None}
    rows = collect_monitor(model)  # raises loudly before any forward
    journal = collect_subchunk_journal(model)  # loud if unjournaled or empty
    return {"monitor": rows, "subchunk_journal": journal}


# --------------------------------------------------------------------- sec.4 equal-time steps
def steps_base_t(tok_s_basew: float, tok_s_hb: float, base_steps: int = 6638) -> int:
    """steps_BaseT = round(6638 * tok_s(BaseW) / tok_s(HB)). Slower HB (smaller
    tok/s) must give MORE steps: BaseT wall = steps*65536/tok_s(BaseW) equals
    HB wall 6638*65536/tok_s(HB) identically. No BaseF steps exist (sec.2)."""
    for name, v in (("tok_s_basew", tok_s_basew), ("tok_s_hb", tok_s_hb)):
        if not math.isfinite(float(v)) or float(v) <= 0:
            raise ValueError(f"{name} must be positive and finite, got {v!r}")
    return int(round(base_steps * float(tok_s_basew) / float(tok_s_hb)))


# --------------------------------------------------------------------- optimizer / step (Q-A)
def make_optimizer(model, lr=3e-3, weight_decay=0.1):
    return torch.optim.AdamW(param_groups(model, weight_decay), lr=lr,
                             betas=(0.9, 0.95), eps=1e-8)


def hs2_train_step(model, opt, scaler, batches, *, lr, z_loss=1e-4, clip=1.0,
                   device="cpu", amp=False, head_chunk=1024) -> dict:
    """One optimizer step over accumulation micro-batches [(x, y, doc), ...].
    Nonfinite loss/grad-norm raises BEFORE scaler.step (arm-seed INVALID, sec.3);
    AMP skips are counted by GradScaler scale drops exactly as in train.py."""
    for group in opt.param_groups:
        group["lr"] = lr
    loss_sum = 0.0
    for x, y, doc in batches:
        use_amp = amp and x.device.type == "cuda"
        ctx = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True) if use_amp else nullcontext()
        with ctx:
            loss = hs2_chunked_loss(model, x, y, doc, z_loss=z_loss, head_chunk=head_chunk) / len(batches)
        scaler.scale(loss).backward()
        loss_sum += float(loss.detach().item())
    if not math.isfinite(loss_sum):
        raise NonFiniteError(f"nonfinite loss {loss_sum} before optimizer step")
    scaler.unscale_(opt)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip).detach().item())
    if not math.isfinite(grad_norm):
        raise NonFiniteError(f"nonfinite grad_norm {grad_norm} before optimizer step")
    scale_before = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = int(scaler.get_scale() < scale_before)
    opt.zero_grad(set_to_none=True)
    return {"loss": loss_sum, "grad_norm": grad_norm, "lr": lr,
            "skipped": skipped, "scale": scaler.get_scale()}


def train_range(model, opt, scaler, stream, *, args, device="cpu", amp=False,
                start_step=0, stop_step=None, rank=0, on_step=None, log_every=0) -> dict:
    """Optimizer steps [start_step, stop_step) with train.py semantics:
    lr = lr_at(step, args) and batches = stream.batch(step, micro, micro_batch, rank),
    so a resumed run reproduces the uninterrupted data order and LR trajectory."""
    if stop_step is None:
        stop_step = args.steps
    tokens_per_micro = args.micro_batch * args.seq_len
    if args.global_batch_tokens % tokens_per_micro:
        raise ValueError("global batch must be a multiple of micro_batch * seq_len")
    accum = args.global_batch_tokens // tokens_per_micro
    model.train()
    step, rows, skipped_total = int(start_step), [], 0
    # Throughput accounting (sec.4): training tok/s is measured ONLY over
    # training work (batch fetch + optimizer step) with a monotonic clock.
    # on_step work (eval/monitor/checkpoint) falls between the per-step
    # training measurements, so it cannot enter a training window -- window
    # reset placement alone must not define this (the old code reset the
    # window before on_step and thereby charged on_step to the next window).
    # Total wall time (including all overhead) is reported separately and is
    # never presented as training throughput.
    t_start = time.perf_counter()
    window_train_s, window_tokens = 0.0, 0
    train_elapsed_s = 0.0
    while step < stop_step:
        train_t0 = time.perf_counter()
        lr = lr_at(step, args)
        batches = []
        for micro in range(accum):
            x, y, doc, _ = stream.batch(step, micro, args.micro_batch, rank)
            batches.append((x.to(device, non_blocking=True), y.to(device, non_blocking=True),
                            doc.to(device, non_blocking=True)))
        res = hs2_train_step(model, opt, scaler, batches, lr=lr, z_loss=args.z_loss,
                             clip=args.clip, device=device, amp=amp,
                             head_chunk=getattr(args, "head_chunk", 1024))
        train_dt = time.perf_counter() - train_t0
        window_train_s += train_dt
        train_elapsed_s += train_dt
        step += 1
        skipped_total += res["skipped"]
        window_tokens += accum * tokens_per_micro
        info = dict(res, step=step)
        info["logged"] = bool(log_every and (step % log_every == 0 or step == stop_step))
        if info["logged"]:
            now = time.perf_counter()
            info["tok_s"] = window_tokens / max(window_train_s, 1e-9)  # training-only
            info["window_train_s"] = window_train_s
            info["train_elapsed_s"] = train_elapsed_s
            info["elapsed_s"] = now - t_start        # total wall so far (legacy key)
            info["total_wall_s"] = now - t_start     # total wall incl. overhead
            rows.append(info)
            window_train_s, window_tokens = 0.0, 0
        if on_step is not None:
            on_step(step, info)
    total_wall_s = time.perf_counter() - t_start
    return {"step": step, "rows": rows, "skipped": skipped_total,
            "train_elapsed_s": train_elapsed_s, "total_wall_s": total_wall_s}


# --------------------------------------------------------------------- checkpoints + rotation (Q-J)
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint(model) -> dict:
    cfg = model.cfg
    fp = {"kind": "HB" if isinstance(cfg, HybridConfig) else "BaseW",
          "d_model": cfg.d_model, "n_layers": cfg.n_layers, "n_heads": cfg.n_heads,
          "n_kv_heads": cfg.n_kv_heads, "head_dim": cfg.head_dim, "d_ff": cfg.d_ff,
          "vocab": cfg.vocab}
    if isinstance(cfg, HybridConfig):
        fp.update({"chunk": cfg.chunk, "alpha_init": cfg.alpha_init, "placebo": bool(cfg.placebo)})
    return fp


def _cudnn_version_str() -> str:
    try:
        return str(torch.backends.cudnn.version())
    except Exception:
        return "unavailable"


def _execution_metadata(model) -> dict:
    """Execution-version identity needed for exact same-device resume: device
    class/name of the model's actual device plus torch/CUDA/cuDNN versions."""
    param = next(model.parameters())
    dev = param.device
    device_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    return {"device_class": dev.type, "device_name": device_name,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": _cudnn_version_str()}


def _checkpoint_payload(model, opt, scaler, *, step, arm, args_dict, extra=None) -> dict:
    execution = _execution_metadata(model)
    return {
        "model": model.state_dict(),
        "opt": opt.state_dict() if opt is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": int(step), "arm": arm, "args": dict(args_dict),
        "config": asdict(model.cfg) if hasattr(model.cfg, "__dict__") else None,
        "fingerprint": _fingerprint(model),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "device_class": execution["device_class"],
        "device_name": execution["device_name"],
        "execution": execution,
        "data_identity": {"root": args_dict.get("data_root_resolved"),
                          "manifest_sha256": args_dict.get("data_manifest_sha256")},
        "extra": extra or {},
    }


def save_hs2_checkpoint(path, model, opt, scaler, *, step, arm, args_dict, extra=None) -> str:
    """Atomic save (save_atomic from train.py) of model+opt+scaler+RNG+step+args.
    Returns the file SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(_checkpoint_payload(model, opt, scaler, step=step, arm=arm,
                                    args_dict=args_dict, extra=extra), path)
    return sha256_file(path)


def peek_hs2_checkpoint(path) -> dict:
    """Read checkpoint metadata (step/arm/args/fingerprint/device/execution)
    WITHOUT applying any state to a model/optimizer/scaler or restoring RNGs.

    Resume policy validates lineage/contract from this peek output before
    load_hs2_checkpoint mutates anything, so a rejected parent cannot change
    process state. The returned sha256 is the freshly computed file digest --
    callers must compare it against an *externally recorded* SHA, never treat
    this value itself as the recorded expectation."""
    path = Path(path)
    if not path.exists():
        raise LineageError(f"INVALID resume: checkpoint missing: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise LineageError(f"INVALID resume: checkpoint payload is not a dict: {path}")
    return {"step": int(payload["step"]) if payload.get("step") is not None else None,
            "arm": payload.get("arm"), "args": payload.get("args") or {},
            "fingerprint": payload.get("fingerprint"),
            "device_class": payload.get("device_class"),
            "device_name": payload.get("device_name"),
            "execution": payload.get("execution") or {},
            "data_identity": payload.get("data_identity") or {},
            "sha256": sha256_file(path), "extra": payload.get("extra") or {}}


def load_hs2_checkpoint(path, model, opt=None, scaler=None, *, expected_arm=None,
                        expected_step=None, expected_sha256=None,
                        training_resume=True) -> dict:
    """Restore model+opt+scaler+RNGs. Same-device resume only.

    ALL checks (externally recorded SHA, fingerprint presence/equality, exact
    arm label, step, device_class, device_name, execution versions and -- for
    training_resume=True, the DEFAULT used by main() -- presence of the full
    training state) run BEFORE model/opt/scaler.load_state_dict and before
    any RNG restore, so a rejected checkpoint leaves process state untouched.
    expected_sha256 is mandatory: a SHA computed from the file just loaded is
    not a check, so the caller must supply an independently recorded digest
    and there is no self-SHA fallback. expected_arm is an exact label match
    (BaseW != BaseT, even though their fingerprints coincide).

    training_resume=True requires: model, opt, scaler (presence by key and
    not-None -- a disabled scaler's empty {} state_dict is present), torch CPU
    RNG, Python RNG, NumPy RNG, and CUDA RNG states when the checkpoint or
    the model is on CUDA. Missing any of them is INVALID (exact resume would
    silently become fresh-optimizer/other-RNG continuation). Pass
    training_resume=False ONLY for explicit inference-only model loading;
    main() never does."""
    path = Path(path)
    if not expected_sha256:
        raise LineageError("INVALID resume: externally recorded expected_sha256 is required; "
                           "refusing self-SHA fallback (a digest computed from the file being "
                           f"loaded for {path} is not an independent check)")
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise LineageError(f"INVALID resume: SHA-256 mismatch for {path}: {digest} != {expected_sha256}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint payload is not a dict: {path}")
    fp_saved, fp_now = payload.get("fingerprint"), _fingerprint(model)
    if fp_saved is None:
        raise ValueError("checkpoint fingerprint missing: exact-resume fingerprint check impossible")
    if fp_saved != fp_now:
        raise ValueError(f"checkpoint fingerprint mismatch: saved={fp_saved} model={fp_now}")
    if expected_arm is not None and payload.get("arm") != expected_arm:
        raise ValueError(f"checkpoint arm {payload.get('arm')!r} != expected {expected_arm!r} "
                         "(exact arm label required; BaseW and BaseT share a fingerprint "
                         "but are different run labels)")
    step = int(payload["step"])
    if expected_step is not None and step != int(expected_step):
        raise ValueError(f"checkpoint step {step} != expected {expected_step}")
    param = next(model.parameters())
    device_type = param.device.type
    execution_saved = payload.get("execution")
    if not isinstance(execution_saved, dict) or not execution_saved:
        raise ValueError("checkpoint execution metadata missing: exact-resume version check impossible")
    saved_device_class = payload.get("device_class") or execution_saved.get("device_class")
    if training_resume:
        # Presence by key/None, never truthiness (disabled scaler == {}).
        missing_state = [name for name in ("model", "opt", "scaler", "torch_rng_state",
                                           "python_rng_state", "numpy_rng_state")
                         if name not in payload or payload.get(name) is None]
        if (saved_device_class == "cuda" or device_type == "cuda") and (
                "cuda_rng_state_all" not in payload or payload.get("cuda_rng_state_all") is None):
            missing_state.append("cuda_rng_state_all")
        if missing_state:
            raise ValueError("checkpoint missing required training-resume state: "
                             f"{', '.join(missing_state)} (exact resume requires model+opt+scaler+RNGs; "
                             "training_resume=False is inference-only and main() never uses it)")
    elif payload.get("model") is None:
        raise ValueError("checkpoint missing required state: model")
    if saved_device_class != device_type:
        raise ValueError(f"cross-device resume forbidden: checkpoint {saved_device_class} "
                         f"!= model {device_type} (same-device rule)")
    current_name = torch.cuda.get_device_name(param.device) if device_type == "cuda" else "cpu"
    saved_name = payload.get("device_name") or execution_saved.get("device_name")
    if saved_name != current_name:
        raise ValueError(f"same-device resume forbidden: checkpoint device_name {saved_name!r} "
                         f"!= current device {current_name!r} (exact same-device rule)")
    if not execution_saved:
        raise ValueError("checkpoint execution metadata missing: exact-resume version check impossible")
    if execution_saved.get("torch") != torch.__version__:
        raise ValueError(f"execution-version mismatch: checkpoint torch {execution_saved.get('torch')!r} "
                         f"!= current {torch.__version__!r} (exact same-device resume)")
    if execution_saved.get("cuda") != torch.version.cuda:
        raise ValueError(f"execution-version mismatch: checkpoint CUDA {execution_saved.get('cuda')!r} "
                         f"!= current {torch.version.cuda!r} (exact same-device resume)")
    if execution_saved.get("cudnn") != _cudnn_version_str():
        raise ValueError(f"execution-version mismatch: checkpoint cuDNN {execution_saved.get('cudnn')!r} "
                         f"!= current {_cudnn_version_str()!r} (exact same-device resume)")
    if payload.get("opt") is not None and opt is None:
        raise ValueError("checkpoint contains optimizer state but opt=None was passed")
    model.load_state_dict(payload["model"])
    if opt is not None and payload.get("opt") is not None:
        opt.load_state_dict(payload["opt"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    rng = payload.get("torch_rng_state")
    if rng is not None:
        torch.set_rng_state(rng.cpu() if torch.is_tensor(rng) else rng)
    if payload.get("cuda_rng_state_all") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])
    if payload.get("python_rng_state") is not None:
        random.setstate(payload["python_rng_state"])
    if payload.get("numpy_rng_state") is not None:
        np.random.set_state(payload["numpy_rng_state"])
    return {"step": step, "arm": payload.get("arm"), "args": payload.get("args") or {},
            "sha256": digest, "extra": payload.get("extra") or {}}


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def record_ledger(path, entry: dict) -> None:
    _append_jsonl(Path(path), {"ts": time.time(), **entry})


def read_ledger(path) -> list:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


class CheckpointRotator:
    """Sec.3 rotation: retained set is always a subset of {last-2 rolling,
    milestone step, final}. Deletion happens only after the new checkpoint is
    atomically written and SHA-verified (and the victim's own SHA still matches
    its ledger entry). The milestone survives until confirm_resume()."""

    def __init__(self, run_dir, *, milestone_step=1250, keep_last=2, session_budget_bytes=None,
                 session_root=None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.milestone_step = int(milestone_step)
        self.keep_last = int(keep_last)
        self.session_budget_bytes = session_budget_bytes
        # Session/campaign root shared by every arm-seed run-dir of the session;
        # the budget aggregates checkpoint bytes under it, not in one run-dir.
        # Default (direct/unit use): this run-dir alone.
        self.session_root = Path(session_root) if session_root is not None else self.run_dir
        self.index_path = self.run_dir / "checkpoint_index.jsonl"
        self._resumed = False

    def _path_for(self, step, final=False) -> Path:
        return self.run_dir / ("ckpt_final.pt" if final else f"ckpt_step{int(step)}.pt")

    def _index(self) -> list:
        return read_ledger(self.index_path)

    def _step_files(self) -> dict:
        out = {}
        for p in self.run_dir.glob("ckpt_step*.pt"):
            m = re.fullmatch(r"ckpt_step(\d+)\.pt", p.name)
            if m:
                out[int(m.group(1))] = p
        return out

    def _final_step(self):
        final = self.run_dir / "ckpt_final.pt"
        if not final.exists():
            return None
        steps = [e["step"] for e in self._index() if e.get("event") == "save" and e.get("final")]
        return int(steps[-1]) if steps else None

    def retained_steps(self) -> list:
        steps = sorted(self._step_files())
        fs = self._final_step()
        if fs is not None and fs not in steps:
            steps.append(fs)
        return sorted(steps)

    def retained_bytes(self) -> int:
        paths = list(self._step_files().values())
        if (self.run_dir / "ckpt_final.pt").exists():
            paths.append(self.run_dir / "ckpt_final.pt")
        return sum(p.stat().st_size for p in paths)

    def session_retained_bytes(self) -> int:
        """Checkpoint bytes under the shared session root (all run-dirs)."""
        root = self.session_root
        seen = set()
        total = 0
        candidates = set(root.rglob("ckpt_*.pt")) if root.exists() else set()
        # This run-dir too, in case it is not nested under session_root.
        candidates.update(self.run_dir.glob("ckpt_*.pt"))
        for p in candidates:
            try:
                key = p.resolve()
            except OSError:
                key = p
            if key in seen:
                continue
            seen.add(key)
            total += p.stat().st_size
        return total

    def confirm_resume(self, **extra) -> None:
        self._resumed = True
        _append_jsonl(self.index_path,
                      {"event": "resume_confirmed", "milestone_step": self.milestone_step, **extra})

    def save(self, step, payload, *, final=False) -> Path:
        path = self._path_for(step, final=final)
        save_atomic(payload() if callable(payload) else payload, path)
        digest = sha256_file(path)
        try:
            torch.load(path, map_location="cpu", weights_only=False)  # readability + SHA gate before pruning
        except Exception as exc:
            raise RuntimeError(f"checkpoint verification failed for {path} (SHA {digest}): {exc}; STOP") from exc
        _append_jsonl(self.index_path, {"event": "save", "step": int(step), "final": bool(final),
                                        "path": path.name, "sha256": digest, "bytes": path.stat().st_size})
        self._prune()
        if self.session_budget_bytes is not None:
            session_bytes = self.session_retained_bytes()
            if session_bytes > self.session_budget_bytes:
                raise RuntimeError(f"checkpoint session budget exceeded: {session_bytes} > "
                                   f"{self.session_budget_bytes} bytes (session root "
                                   f"{self.session_root}); STOP")
        return path

    def _expected_sha(self, name):
        sha = None
        for e in self._index():
            if e.get("event") == "save" and e.get("path") == name:
                sha = e.get("sha256")
        return sha

    def _prune(self) -> None:
        files = self._step_files()
        if not files:
            return
        # A rolling file for the final step is superseded by ckpt_final.pt
        # (written and SHA/readability-verified before this prune in save()):
        # the same step must never be retained twice as two physical files.
        final_step = self._final_step()
        rolling = [s for s in sorted(files)
                   if (self._resumed or s != self.milestone_step) and s != final_step]
        keep = set(rolling[-self.keep_last:]) if self.keep_last else set()
        if self.milestone_step in files and not self._resumed and self.milestone_step != final_step:
            keep.add(self.milestone_step)
        for step in sorted(files):
            if step in keep:
                continue
            path = files[step]
            expected = self._expected_sha(path.name)
            actual = sha256_file(path)
            if expected is None or actual != expected:
                raise RuntimeError(f"SHA mismatch for {path.name} before rotation delete: "
                                   f"{actual} != {expected}; STOP, deleting nothing")
            os.remove(path)
            _append_jsonl(self.index_path, {"event": "delete", "step": int(step), "path": path.name,
                                            "sha256": expected})


# --------------------------------------------------------------------- resume lineage (Q-J, sec.3)
def _args_seed_pair(args: dict):
    data = args.get("data_seed", args.get("seed"))
    init = args.get("init_seed", args.get("seed", data))
    return data, init


def _effective_warmup(args: dict):
    steps = args.get("steps")
    warmup = args.get("warmup", 0)
    if warmup:
        return int(warmup)
    return max(100, int(steps) // 100) if steps else None


def _effective_decay_start(args: dict):
    steps = args.get("steps")
    decay_start = args.get("decay_start", -1)
    if decay_start is not None and int(decay_start) >= 0:
        return int(decay_start)
    if not steps:
        return None
    return int(int(steps) * (1 - float(args.get("decay_frac", 0.15))))


def _contract_errors(parent_args: dict, child_args: dict, *, allow_steps_change: bool) -> list:
    """Training-contract mismatches between parent and child arg dicts.

    Only keys present in BOTH dicts are compared (production checkpoints store
    the full CLI namespace on both sides). Geometry is compared via the model
    fingerprint by the caller, not via raw override args."""
    errors = []
    for key in _TRAINING_CONTRACT_KEYS:
        if key in parent_args and key in child_args and parent_args[key] != child_args[key]:
            errors.append(f"{key} changed: {parent_args[key]!r} -> {child_args[key]!r}")
    pw, cw = _effective_warmup(parent_args), _effective_warmup(child_args)
    if pw is not None and cw is not None and pw != cw:
        errors.append(f"warmup changed: {pw} -> {cw}")
    if ("decay_frac" in parent_args and "decay_frac" in child_args
            and parent_args["decay_frac"] != child_args["decay_frac"]):
        errors.append(f"decay_frac changed: {parent_args['decay_frac']!r} -> {child_args['decay_frac']!r}")
    if not allow_steps_change:
        if "steps" in parent_args and "steps" in child_args and parent_args["steps"] != child_args["steps"]:
            errors.append(f"steps changed: {parent_args['steps']!r} -> {child_args['steps']!r} "
                          "(same-schedule recovery requires identical total steps; a schedule "
                          "extension must use --resume-mode schedule-extension)")
        pd_, cd_ = _effective_decay_start(parent_args), _effective_decay_start(child_args)
        if pd_ is not None and cd_ is not None and pd_ != cd_:
            errors.append(f"decay_start changed: {pd_} -> {cd_}")
    return errors


def validate_same_schedule_resume_lineage(*, parent_path, parent_sha256, parent_step,
                                          parent_arm, child_arm, parent_args, child_args,
                                          parent_fingerprint=None, child_fingerprint=None,
                                          expected_screen_steps=None) -> dict:
    """Mode A: same-schedule crash recovery (sec.3 checkpoints).

    Requires the exact same arm LABEL (BaseW->BaseT and HB->BaseW are rejected
    even though BaseW/BaseT share a fingerprint), the same model fingerprint,
    data/init seeds, micro/global batch, seq len, rank and the full
    training/optimizer/schedule contract. Only operational parameters
    (logging/eval/checkpoint frequency, stop_at, out, ...) may differ.
    BaseT recovery from its own BaseT checkpoint is allowed; any screen ->
    BaseT change is not (screen schedules differ from BaseT at step 0, and
    the label change itself is rejected). BaseW_A/A is screen-only: its
    same-schedule recovery is allowed only under the screen schedule. Any
    violation raises LineageError (child INVALID)."""
    errors = []
    if parent_arm not in HS2_ARMS:
        errors.append(f"unknown parent arm {parent_arm!r}")
    if child_arm not in HS2_ARMS:
        errors.append(f"unknown child arm {child_arm!r}")
    if parent_arm != child_arm:
        errors.append(f"arm label changed across same-schedule resume: {parent_arm!r} -> {child_arm!r} "
                      "(exact arm label required, including BaseW -> BaseT)")
    if parent_fingerprint is not None and child_fingerprint is not None \
            and parent_fingerprint != child_fingerprint:
        errors.append(f"model fingerprint changed: {parent_fingerprint} != {child_fingerprint}")
    if not parent_sha256:
        errors.append("parent SHA-256 missing: an externally recorded SHA-256 is required "
                      "(no self-SHA fallback)")
    pfile = Path(parent_path)
    digest = None
    if not pfile.exists():
        errors.append(f"parent checkpoint missing: {pfile}")
    else:
        digest = sha256_file(pfile)
        if parent_sha256 and digest != parent_sha256:
            errors.append(f"parent SHA-256 mismatch: {digest} != recorded {parent_sha256}")
    pdata, pinit = _args_seed_pair(parent_args)
    cdata, cinit = _args_seed_pair(child_args)
    if (pdata, pinit) != (cdata, cinit):
        errors.append(f"arm-seed changed across resume: parent (data={pdata}, init={pinit}) "
                      f"!= child (data={cdata}, init={cinit})")
    if parent_args.get("micro_batch") != child_args.get("micro_batch"):
        errors.append(f"micro-batch changed: {parent_args.get('micro_batch')} -> {child_args.get('micro_batch')}")
    if parent_args.get("rank", 0) != child_args.get("rank", 0):
        errors.append(f"rank changed: {parent_args.get('rank', 0)} -> {child_args.get('rank', 0)}")
    errors.extend(_contract_errors(parent_args, child_args, allow_steps_change=False))
    screen_steps = int(expected_screen_steps) if expected_screen_steps is not None \
        else int(globals().get("SCREEN_STEPS", SCREEN_STEPS))
    if (is_basew_aa_arm_seed(parent_arm, pdata, pinit)
            or is_basew_aa_arm_seed(child_arm, cdata, cinit)):
        if child_args.get("steps") != screen_steps:
            errors.append("BaseW_A/A is screen-only (sec.1/sec.3): A/A resume under a "
                          f"non-screen schedule (steps={child_args.get('steps')!r}) is forbidden")
    try:
        pstep, csteps = int(parent_step), child_args.get("steps")
        if pstep < 0 or (csteps is not None and pstep > int(csteps)):
            errors.append(f"parent step {pstep} outside child schedule (steps={csteps!r})")
    except (TypeError, ValueError):
        errors.append(f"parent step {parent_step!r} is not an integer step")
    if errors:
        raise LineageError("INVALID resume lineage: " + "; ".join(errors))
    return {"event": "resume_same_schedule", "parent_arm": parent_arm, "child_arm": child_arm,
            "parent_arm_seed": {"data_seed": pdata, "init_seed": pinit},
            "child_arm_seed": {"data_seed": cdata, "init_seed": cinit},
            "parent_step": int(parent_step), "parent_sha256": digest,
            "data_root_resolved": parent_args.get("data_root_resolved"),
            "data_manifest_sha256": parent_args.get("data_manifest_sha256"),
            "parent_path": str(pfile)}


def validate_screen_resume_lineage(*, parent_path, parent_sha256, parent_step,
                                   parent_arm, child_arm, parent_args, child_args,
                                   expected_parent_step=1250, max_parent_step=1250,
                                   expected_parent_steps=1526, expected_child_steps=6638) -> dict:
    """All sec.3 conditions for screen->confirmatory resume. Any violation raises
    LineageError (child run INVALID) -- never a silent continuation."""
    errors = []
    if child_arm == "BaseT":
        errors.append("BaseT resume from screen is forbidden (its schedule differs from step 0)")
    elif child_arm not in ("HB", "BaseW"):
        errors.append(f"unknown child arm {child_arm!r}")
    if parent_arm not in ("HB", "BaseW"):
        errors.append(f"unknown parent arm {parent_arm!r}")
    elif child_arm in ("HB", "BaseW") and parent_arm != child_arm:
        errors.append(f"arm changed across resume: {parent_arm} -> {child_arm}")
    if int(parent_step) > int(max_parent_step):
        errors.append(f"parent step {parent_step} > {max_parent_step} (resume parent must be <= {max_parent_step})")
    if expected_parent_step is not None and int(parent_step) != int(expected_parent_step):
        errors.append(f"parent step {parent_step} != milestone {expected_parent_step}")
    if not parent_sha256:
        errors.append("parent SHA-256 missing: an independently recorded SHA-256 is required "
                      "(no self-SHA fallback)")
    pfile = Path(parent_path)
    if not pfile.exists():
        errors.append(f"parent checkpoint missing: {pfile}")
        digest = None
    else:
        digest = sha256_file(pfile)
        if parent_sha256 and digest != parent_sha256:
            errors.append(f"parent SHA-256 mismatch: {digest} != recorded {parent_sha256}")
    pdata, pinit = _args_seed_pair(parent_args)
    cdata, cinit = _args_seed_pair(child_args)
    if (pdata, pinit) != (cdata, cinit):
        errors.append(f"arm-seed changed across resume: parent (data={pdata}, init={pinit}) "
                      f"!= child (data={cdata}, init={cinit})")
    if parent_args.get("micro_batch") != child_args.get("micro_batch"):
        errors.append(f"micro-batch changed: {parent_args.get('micro_batch')} -> {child_args.get('micro_batch')}")
    if parent_args.get("rank", 0) != child_args.get("rank", 0):
        errors.append(f"rank changed: {parent_args.get('rank', 0)} -> {child_args.get('rank', 0)}")
    if parent_args.get("steps") != expected_parent_steps:
        errors.append(f"parent steps {parent_args.get('steps')} != screen schedule {expected_parent_steps}")
    if child_args.get("steps") != expected_child_steps:
        errors.append(f"child steps {child_args.get('steps')} != confirmatory schedule {expected_child_steps}")
    if is_basew_aa_arm_seed(parent_arm, pdata, pinit) or is_basew_aa_arm_seed(child_arm, cdata, cinit):
        errors.append("BaseW_A/A resume into confirmatory is forbidden (sec.3: screen->confirmatory "
                      "resume only for HB/BaseW arm-seeds, not A/A)")
    errors.extend(_contract_errors(parent_args, child_args, allow_steps_change=True))
    # LR identity up to the milestone (sec.3(i)): neither schedule may have
    # started decaying at or before the parent step.
    for label, aargs in (("parent", parent_args), ("child", child_args)):
        ds = _effective_decay_start(aargs)
        if ds is not None and int(parent_step) >= ds:
            errors.append(f"{label} decay_start {ds} <= parent step {parent_step}: LR schedules "
                          "diverge at/before the resume milestone")
    if errors:
        raise LineageError("INVALID resume lineage: " + "; ".join(errors))
    return {"event": "resume_lineage", "parent_arm": parent_arm, "child_arm": child_arm,
            "parent_arm_seed": {"data_seed": pdata, "init_seed": pinit},
            "child_arm_seed": {"data_seed": cdata, "init_seed": cinit},
            "parent_step": int(parent_step), "parent_sha256": digest,
            "data_root_resolved": parent_args.get("data_root_resolved"),
            "data_manifest_sha256": parent_args.get("data_manifest_sha256"),
            "parent_path": str(pfile),
            "steps_override": {"from": int(parent_args["steps"]), "to": int(child_args["steps"])}}


# --------------------------------------------------------------------- CLI / main (Q-A)
def build_args_hs2(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="HS-2 trainer (protocol 13; qualification until freeze)")
    ap.add_argument("--arm", required=True, choices=list(HS2_ARMS))
    ap.add_argument("--data", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None, help="legacy single seed: sets both data and init")
    ap.add_argument("--data-seed", type=int, default=None)
    ap.add_argument("--init-seed", type=int, default=None)
    ap.add_argument("--steps", type=int, required=True, help="total optimizer steps of this schedule")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--global-batch-tokens", type=int, default=65_536)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=0, help="0 -> max(100, steps//100) via lr_at")
    ap.add_argument("--decay-frac", type=float, default=0.15)
    ap.add_argument("--decay-start", type=int, default=-1, help="-1 -> int(steps*0.85)")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--z-loss", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-windows", type=int, default=200, help="per domain; 0 = full validation")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--monitor-every", type=int, default=100, help="HB monitor rows; 0 disables")
    ap.add_argument("--journal", action="store_true",
                    help="enable Q-F subchunk journal; REQUIRED for every HB run (sec.7)")
    ap.add_argument("--head-chunk", type=int, default=1024)
    ap.add_argument("--ckpt-every-steps", type=int, default=250)
    ap.add_argument("--ckpt-minutes", type=float, default=10.0)
    ap.add_argument("--stop-at", type=int, default=0, help="pause cleanly (checkpoint) at this step")
    ap.add_argument("--session-root", default="",
                    help="shared session/campaign root (session ledger + 12GB checkpoint "
                         "budget across all run-dirs); default: parent of --out")
    ap.add_argument("--resume", default="",
                    help="checkpoint path, or 'auto' = latest in --out (same-schedule only)")
    ap.add_argument("--resume-mode", default="", choices=["", "same-schedule", "schedule-extension"],
                    help="explicit resume mode: 'same-schedule' = crash recovery under the "
                         "identical schedule/contract; 'schedule-extension' = screen->confirmatory "
                         "(explicit path + --parent-sha256; parent step/steps are protocol "
                         "constants, not CLI values). Empty = same-schedule candidate.")
    ap.add_argument("--parent-sha256", default="",
                    help="independently recorded parent SHA-256; required for schedule-extension, "
                         "and for same-schedule when no checkpoint-index SHA is recorded")
    ap.add_argument("--allow-cpu-smoke", action="store_true",
                    help="qualification only: CPU steps<=10 (rule 20 forbids local training)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for flag, dest in (("--d-model", "d_model"), ("--n-layers", "n_layers"), ("--n-heads", "n_heads"),
                       ("--n-kv-heads", "n_kv_heads"), ("--head-dim", "head_dim"), ("--d-ff", "d_ff"),
                       ("--vocab", "vocab"), ("--chunk", "chunk")):
        ap.add_argument(flag, type=int, default=None, dest=dest,
                        help="qualification override; default is the frozen protocol geometry")
    return ap.parse_args(argv)


def cuda_training_guard_error(*, kaggle_env: bool, cuda_available: bool, device_name: str):
    """CUDA HS-2 training requires ALL of: a real Kaggle environment, CUDA
    actually available, and a Tesla T4 device. Returns an error string or
    None (allow). Any single failure rejects -- a Kaggle env on a P100, a
    local T4, and unavailable CUDA are all refused."""
    if not cuda_available:
        return "refused: CUDA unavailable (HS-2 CUDA training requires a real Kaggle Tesla T4)"
    if not kaggle_env:
        return "refused: CUDA HS-2 training only in a real Kaggle environment with a Tesla T4 " \
               "(local CUDA, including a local T4, is refused)"
    if "T4" not in (device_name or ""):
        return f"refused: CUDA HS-2 training only on Tesla T4, got device {device_name!r}"
    return None


def _require_cuda_training_env() -> None:
    kaggle_env = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
    cuda_available = bool(torch.cuda.is_available())
    device_name = torch.cuda.get_device_name(0) if cuda_available else ""
    error = cuda_training_guard_error(kaggle_env=kaggle_env, cuda_available=cuda_available,
                                      device_name=device_name)
    if error is not None:
        raise SystemExit(error)


def data_manifest_sha256(root) -> str:
    """SHA-256 over the dataset content identity: sorted relative paths, sizes
    and per-file SHA-256 of every file under the data root (train/val bins and
    SHA256SUMS.txt when present). A matching path string alone does not prove
    the bytes are unchanged -- this manifest is stored in checkpoints/lineage
    and compared on resume (tokenizer/code binding is added by the Q-I freeze
    manifest before any Kaggle launch)."""
    root = Path(root)
    h = hashlib.sha256()
    if not root.exists():
        h.update(f"<missing:{root}>".encode())
        return h.hexdigest()
    for p in sorted((p for p in root.rglob("*") if p.is_file()),
                    key=lambda p: str(p.relative_to(root))):
        rel = str(p.relative_to(root))
        h.update(rel.encode()); h.update(b"\0")
        h.update(str(p.stat().st_size).encode()); h.update(b"\0")
        h.update(sha256_file(p).encode()); h.update(b"\n")
    return h.hexdigest()


def _recorded_checkpoint_sha(path, out_dir: Path):
    """Latest SHA recorded for this checkpoint file name in a checkpoint index
    (sibling of the checkpoint, else the run-dir index). This is a record made
    at save time -- distinct from a digest computed at load time."""
    path = Path(path)
    candidates = []
    for index in (path.parent / "checkpoint_index.jsonl", out_dir / "checkpoint_index.jsonl"):
        if index not in candidates:
            candidates.append(index)
    for index in candidates:
        for entry in reversed(read_ledger(index)):
            if entry.get("event") == "save" and entry.get("path") == path.name and entry.get("sha256"):
                return entry["sha256"]
    return None


def _ledger_entries_match(entries, *, arm, data_seed, init_seed, steps=None, events=()) -> list:
    """Ledger entries for this arm-seed with one of `events`.

    steps=None means ANY schedule (arm-seed history regardless of steps --
    used for the fresh-init prohibition); steps=int means that exact schedule.
    Entries written before the steps field existed (steps None) match
    conservatively in both modes: an arm-seed identity cannot be
    distinguished by schedule."""
    matched = []
    for e in entries:
        if e.get("event") not in events:
            continue
        if (e.get("arm") == arm and e.get("data_seed") == data_seed
                and e.get("init_seed") == init_seed
                and (steps is None or e.get("steps") is None or e.get("steps") == steps)):
            matched.append(e)
    return matched


def _find_auto_resume(out: Path):
    steps = []
    for p in out.glob("ckpt_step*.pt"):
        m = re.fullmatch(r"ckpt_step(\d+)\.pt", p.name)
        if m:
            steps.append((int(m.group(1)), p))
    if steps:
        return max(steps)[1]
    final = out / "ckpt_final.pt"
    return final if final.exists() else None


def main(argv=None) -> dict:
    args = build_args_hs2(argv)
    pins = pin_determinism_hs2()
    device = str(args.device).strip()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # Guard on the device KIND: "cuda:1" must not slip past the cuda branch.
    device_kind = device.split(":")[0].lower()
    if device_kind == "cpu":
        if not args.allow_cpu_smoke:
            raise SystemExit("refused: CPU HS-2 runs require --allow-cpu-smoke (qualification smoke only, <=10 steps)")
        if args.steps > 10:
            raise SystemExit("refused: CPU smoke limited to <=10 steps (rule 20: no local training)")
    elif device_kind == "cuda":
        _require_cuda_training_env()
    else:
        raise SystemExit(f"refused: unsupported --device {args.device!r} (expected cpu, cuda[:N], or auto)")
    amp = device_kind == "cuda"
    if device_kind == "cuda":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    data_seed, init_seed = resolve_seed_pair(seed=args.seed, data_seed=args.data_seed,
                                             init_seed=args.init_seed)
    args.data_seed, args.init_seed = data_seed, init_seed
    # Centralized BaseW_A/A guard (sec.1/sec.3): the A/A init-noise control is
    # screen-only. This runs for fresh AND resume modes, before any out-dir /
    # checkpoint creation or training, using the protocol SCREEN_STEPS constant
    # (module global, so scaled tests monkeypatch it; no CLI override exists).
    _screen_steps_now = int(globals().get("SCREEN_STEPS", SCREEN_STEPS))
    if is_basew_aa_arm_seed(args.arm, data_seed, init_seed) and int(args.steps) != _screen_steps_now:
        raise SystemExit("refused: BaseW_A/A (data_seed=101, init_seed=102) is screen-only: "
                         f"steps={args.steps} != SCREEN_STEPS={_screen_steps_now}; A/A runs outside "
                         "the screen schedule are forbidden (fresh and resume)")
    # HB protocol runs require the Q-F journal before any training (sec.7 Cs
    # distribution is a required measurement, not an optional metric).
    if args.arm == "HB" and not args.journal:
        raise SystemExit("refused: HB protocol runs require --journal (Q-F subchunk journal; "
                         "sec.7 requires the realized Cs distribution)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    session_root = Path(args.session_root) if getattr(args, "session_root", "") else out.parent
    session_root.mkdir(parents=True, exist_ok=True)
    ledger_path = out / "ledger.jsonl"
    session_ledger_path = session_root / "ledger.jsonl"

    def record_ledger_both(entry: dict) -> None:
        record_ledger(ledger_path, entry)
        if session_ledger_path.resolve() != ledger_path.resolve():
            record_ledger(session_ledger_path, entry)

    # Session-wide repeat protection: completed AND invalid (nonfinite /
    # lineage) arm-seeds for this exact schedule cannot be repeated in any
    # run-dir of the session; a paused arm-seed may only continue by a valid
    # recovery, never silently from init.
    ledger_entries = read_ledger(ledger_path)
    if session_ledger_path.resolve() != ledger_path.resolve():
        ledger_entries = ledger_entries + read_ledger(session_ledger_path)
    # Arm-seed state machine (steps must NOT be the only filter):
    # - fresh init is refused if this arm-seed has ANY completed/paused/invalid
    #   history in the session, whatever schedule steps that history used;
    # - a same-schedule recovery may continue its own paused schedule but not
    #   a terminal (completed/invalid) one;
    # - a schedule-extension child is checked against ITS confirmatory
    #   schedule here, and against the PARENT state after the peek below --
    #   a completed/paused screen parent is the legitimate extension source,
    #   an invalid parent is never resurrectable.
    _TERMINAL_EVENTS = ("completed", "invalid_nonfinite", "invalid_lineage")
    if not args.resume:
        any_terminal = _ledger_entries_match(
            ledger_entries, arm=args.arm, data_seed=data_seed, init_seed=init_seed,
            steps=None, events=_TERMINAL_EVENTS)
        if any_terminal:
            raise SystemExit(f"refused: terminal ledger entry already exists for this arm-seed "
                             f"(event={any_terminal[-1].get('event')}, arm={args.arm}, "
                             f"data_seed={data_seed}, init_seed={init_seed}, "
                             f"recorded steps={any_terminal[-1].get('steps')}); fresh init of an "
                             "arm-seed with completed/INVALID history is forbidden regardless of steps")
        any_paused = _ledger_entries_match(
            ledger_entries, arm=args.arm, data_seed=data_seed, init_seed=init_seed,
            steps=None, events=("paused",))
        if any_paused:
            raise SystemExit("refused: paused arm-seed in session ledger "
                             f"(arm={args.arm}, data_seed={data_seed}, init_seed={init_seed}, "
                             f"recorded steps={any_paused[-1].get('steps')}); fresh init is forbidden "
                             "regardless of steps -- continue only by a valid --resume recovery "
                             "in the same session")
    else:
        terminal_child = _ledger_entries_match(
            ledger_entries, arm=args.arm, data_seed=data_seed, init_seed=init_seed,
            steps=args.steps, events=_TERMINAL_EVENTS)
        if terminal_child:
            raise SystemExit(f"refused: terminal ledger entry already exists for this arm-seed+schedule "
                             f"(event={terminal_child[-1].get('event')}, arm={args.arm}, "
                             f"data_seed={data_seed}, init_seed={init_seed}, steps={args.steps}); "
                             "repeating a completed or INVALID arm-seed is forbidden")
    root = find_data_root(args.data)
    # Dataset identity bound into every checkpoint/lineage from this run and
    # compared on resume: resolved root path + content manifest SHA-256.
    args.data_root_resolved = str(Path(root).resolve())
    args.data_manifest_sha256 = data_manifest_sha256(root)
    overrides = {k: v for k, v in vars(args).items() if v is not None and k in
                 ("d_model", "n_layers", "n_heads", "n_kv_heads", "head_dim", "d_ff", "vocab", "chunk")}
    model = build_hs2_model(args.arm, init_seed=init_seed, device=device,
                            overrides=overrides, journal=args.journal)
    if args.arm == "HB":
        require_subchunk_journal(model)  # belt-and-braces: instrumentation present pre-training
    opt = make_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # ---- resume policy: two explicit modes, validated from a metadata peek
    # BEFORE any state is loaded into model/opt/scaler or RNGs are restored.
    resume_mode = getattr(args, "resume_mode", "") or ""
    start_step = 0
    resume_path = None
    resume_parent_sha256 = None
    lineage_entry = None
    if resume_mode and not args.resume:
        raise SystemExit("refused: --resume-mode requires --resume (a checkpoint path, or 'auto' "
                         "for same-schedule recovery only)")
    if args.resume:
        is_auto = args.resume == "auto"
        if resume_mode == "schedule-extension" and is_auto:
            raise SystemExit("refused: schedule-extension resume requires an explicit checkpoint "
                             "path; --resume auto is never a schedule extension")
        if is_auto:
            resume_path = _find_auto_resume(out)
            if resume_path is None:
                raise SystemExit(f"refused: --resume auto found no checkpoint in {out}; "
                                 "auto-resume without a checkpoint does not silently mean fresh init")
        else:
            resume_path = Path(args.resume)
            if not resume_path.exists():
                raise SystemExit(f"refused: explicit --resume checkpoint does not exist: {resume_path}")
        effective_mode = resume_mode or "same-schedule"

        def _fail_invalid(message: str, sha_value=None):
            record_ledger_both({"event": "invalid_lineage", "arm": args.arm, "steps": args.steps,
                                "data_seed": data_seed, "init_seed": init_seed,
                                "parent_path": str(resume_path), "parent_sha256": sha_value,
                                "resume_mode": effective_mode, "error": message})
            raise SystemExit(message)

        # Externally recorded SHA (never computed-and-trusted from the file):
        # schedule-extension demands the operator-supplied --parent-sha256;
        # same-schedule accepts the checkpoint-index record and/or the CLI
        # value, and every supplied/recorded source must equal the file digest.
        recorded_sha = _recorded_checkpoint_sha(resume_path, out)
        cli_sha = args.parent_sha256 or None
        if effective_mode == "schedule-extension" and not cli_sha:
            _fail_invalid("refused: schedule-extension resume requires --parent-sha256 with the "
                          "independently recorded parent SHA-256 (missing external SHA)")
        expected_shas = [s for s in (cli_sha, recorded_sha) if s]
        if not expected_shas:
            _fail_invalid("refused: resume requires an externally recorded parent SHA-256 "
                          "(--parent-sha256, or a checkpoint-index record for this file); "
                          "the file's own freshly computed SHA is not a check")
        digest = sha256_file(resume_path)
        for source_sha in expected_shas:
            if digest != source_sha:
                _fail_invalid(f"INVALID resume: SHA-256 mismatch for {resume_path}: "
                              f"{digest} != recorded {source_sha}", sha_value=source_sha)
        resume_parent_sha256 = digest
        try:
            peek = peek_hs2_checkpoint(resume_path)
        except LineageError as exc:
            _fail_invalid(str(exc), sha_value=resume_parent_sha256)
        peek_args = peek["args"] if isinstance(peek.get("args"), dict) else {}
        # Production checkpoints store the full CLI namespace; a crafted file
        # with a partial args dict must not slip past contract comparison
        # (which only compares keys present on both sides) in main().
        _required_keys = ("steps", "seq_len", "micro_batch", "global_batch_tokens", "rank",
                          "lr", "warmup", "decay_frac", "decay_start", "weight_decay",
                          "clip", "z_loss", "head_chunk",
                          "data_root_resolved", "data_manifest_sha256")
        missing_keys = [k for k in _required_keys if k not in peek_args]
        if "seed" not in peek_args and not ("data_seed" in peek_args and "init_seed" in peek_args):
            missing_keys.append("seed pair (seed or data_seed+init_seed)")
        if missing_keys:
            _fail_invalid("INVALID resume lineage: parent checkpoint training contract incomplete; "
                          f"missing keys: {', '.join(missing_keys)}",
                          sha_value=resume_parent_sha256)
        # Parent arm-seed state (screen schedule for extensions, own schedule
        # for same-schedule recovery) from run+session ledgers and the parent
        # run's own ledger: an INVALID parent is never resurrectable through
        # any resume, and a completed parent schedule is not repeatable as a
        # same-schedule resume. Completed/paused SCREEN parents remain the
        # legitimate schedule-extension source (checked in mode B below).
        _parent_entries = list(ledger_entries) + read_ledger(
            resume_path.parent / "ledger.jsonl")
        _pdata, _pinit = _args_seed_pair(peek_args)
        _parent_invalid = _ledger_entries_match(
            _parent_entries, arm=peek["arm"], data_seed=_pdata, init_seed=_pinit,
            steps=peek_args.get("steps"), events=("invalid_nonfinite", "invalid_lineage"))
        if _parent_invalid:
            _fail_invalid("INVALID resume lineage: parent arm-seed has "
                          f"{_parent_invalid[-1].get('event')} history for steps="
                          f"{peek_args.get('steps')}; an INVALID parent cannot be resurrected "
                          "through resume/schedule-extension", sha_value=resume_parent_sha256)
        if effective_mode == "same-schedule":
            _parent_completed = _ledger_entries_match(
                _parent_entries, arm=peek["arm"], data_seed=_pdata, init_seed=_pinit,
                steps=peek_args.get("steps"), events=("completed",))
            if _parent_completed:
                _fail_invalid("INVALID resume lineage: parent arm-seed already completed its "
                              f"schedule (steps={peek_args.get('steps')}); same-schedule resume "
                              "would repeat a completed arm-seed", sha_value=resume_parent_sha256)
        try:
            if effective_mode == "schedule-extension":
                lineage_entry = validate_screen_resume_lineage(
                    parent_path=str(resume_path), parent_sha256=cli_sha,
                    parent_step=peek["step"], parent_arm=peek["arm"], child_arm=args.arm,
                    parent_args=peek["args"], child_args=vars(args),
                    expected_parent_step=int(globals().get("MILESTONE_STEP", MILESTONE_STEP)),
                    max_parent_step=int(globals().get("MILESTONE_STEP", MILESTONE_STEP)),
                    expected_parent_steps=int(globals().get("SCREEN_STEPS", SCREEN_STEPS)),
                    expected_child_steps=int(globals().get("CONFIRMATORY_STEPS", CONFIRMATORY_STEPS)))
            else:
                lineage_entry = validate_same_schedule_resume_lineage(
                    parent_path=str(resume_path), parent_sha256=resume_parent_sha256,
                    parent_step=peek["step"], parent_arm=peek["arm"], child_arm=args.arm,
                    parent_args=peek["args"], child_args=vars(args),
                    parent_fingerprint=peek["fingerprint"], child_fingerprint=_fingerprint(model),
                    expected_screen_steps=int(globals().get("SCREEN_STEPS", SCREEN_STEPS)))
        except LineageError as exc:
            record_ledger_both({"event": "invalid_lineage", "arm": args.arm, "steps": args.steps,
                                "data_seed": data_seed, "init_seed": init_seed,
                                "parent_path": str(resume_path), "parent_sha256": resume_parent_sha256,
                                "resume_mode": effective_mode, "error": str(exc)})
            raise SystemExit(str(exc)) from exc
        # Lineage and contract are established from the peek; load_* re-checks
        # SHA/exact-arm/fingerprint/device/execution before mutating any state.
        try:
            info = load_hs2_checkpoint(resume_path, model, opt, scaler,
                                       expected_arm=args.arm, expected_step=peek["step"],
                                       expected_sha256=resume_parent_sha256,
                                       training_resume=True)
        except (LineageError, ValueError) as exc:
            record_ledger_both({"event": "invalid_lineage", "arm": args.arm, "steps": args.steps,
                                "data_seed": data_seed, "init_seed": init_seed,
                                "parent_path": str(resume_path), "parent_sha256": resume_parent_sha256,
                                "resume_mode": effective_mode, "error": str(exc)})
            raise SystemExit(str(exc)) from exc
        start_step = info["step"]
        record_ledger_both({**lineage_entry, "arm": args.arm, "steps": args.steps,
                            "data_seed": data_seed, "init_seed": init_seed,
                            "resume_mode": effective_mode, "session_root": str(session_root)})
        if effective_mode == "schedule-extension":
            # The parent milestone is deletable only now that the confirmatory
            # resume has been confirmed (loaded under full lineage). Record
            # the confirmation in the PARENT run-dir's checkpoint index; the
            # child's own rotator milestone protection is unaffected.
            parent_rotator = CheckpointRotator(resume_path.parent,
                                               milestone_step=peek["step"])
            parent_rotator.confirm_resume(parent_path=resume_path.name,
                                          parent_sha256=resume_parent_sha256,
                                          child_arm=args.arm, child_steps=args.steps)
            record_ledger_both({"event": "resume_confirmed", "arm": args.arm,
                                "data_seed": data_seed, "init_seed": init_seed,
                                "steps": args.steps, "parent_path": str(resume_path),
                                "parent_step": peek["step"],
                                "parent_sha256": resume_parent_sha256})
    elif _find_auto_resume(out) is not None:
        raise SystemExit(f"refused: checkpoint already exists in {out} but no --resume was given; "
                         "silent restart from init would discard it -- use --resume auto "
                         "(same-schedule recovery) or a new out/session")
    stop_step = args.stop_at if args.stop_at else args.steps
    if not (start_step <= stop_step <= args.steps):
        raise SystemExit(f"refused: start_step={start_step}, stop_at={stop_step}, steps={args.steps}")
    stream = TrainStream(root, args.seq_len, seed=data_seed)
    rotator = CheckpointRotator(out, milestone_step=int(globals().get("MILESTONE_STEP", MILESTONE_STEP)),
                                session_budget_bytes=int(globals().get(
                                    "SESSION_CHECKPOINT_BUDGET_BYTES", SESSION_CHECKPOINT_BUDGET_BYTES)),
                                session_root=session_root)
    adapter = HS2EvalAdapter(model)
    total_params = sum(p.numel() for p in model.parameters())
    log = (out / "metrics.jsonl").open("a", encoding="utf-8")

    def record(row: dict) -> None:
        log.write(json.dumps(row, default=str) + "\n")
        log.flush()

    def payload_at(step):
        return lambda: _checkpoint_payload(model, opt, scaler, step=step, arm=args.arm,
                                           args_dict=vars(args))

    record({"event": "start", "step": start_step, "arm": args.arm, "data_seed": data_seed,
            "init_seed": init_seed, "seed": args.seed, "fingerprint": _fingerprint(model),
            "params": total_params, "journal": bool(args.journal),
            "determinism_pins": pins, "data_root": str(root),
            "session_root": str(session_root), "resume_mode": resume_mode or None,
            "parent_sha256": resume_parent_sha256,
            "resumed_from": str(resume_path) if resume_path and Path(resume_path).exists() else None})
    state = {"last_step": start_step, "skipped": 0, "nonfinite": 0,
             "last_ckpt": time.time(), "t0": time.perf_counter()}
    reason, status = "finished", "completed"

    def on_step(step, info):
        state["last_step"] = step
        state["skipped"] += info.get("skipped", 0)
        if info.get("logged"):
            # tok_s = training-only throughput (sec.4); elapsed/total wall are
            # reported separately and include eval/monitor/checkpoint overhead.
            row = {"step": step, "loss": round(info["loss"], 5), "lr": info["lr"],
                   "grad_norm": round(info["grad_norm"], 4), "scale": info["scale"],
                   "skipped": state["skipped"], "nonfinite": state["nonfinite"],
                   "tok_s": round(info["tok_s"], 1),
                   "train_elapsed_s": round(info.get("train_elapsed_s", 0.0), 3),
                   "total_wall_s": round(info.get("total_wall_s", info.get("elapsed_s", 0.0)), 3),
                   "elapsed_s": round(info.get("total_wall_s", info.get("elapsed_s", 0.0)), 1),
                   "peak_gib": (round(torch.cuda.max_memory_allocated() / 2**30, 2)
                                if device_kind == "cuda" else None)}
            record(row)
            print(json.dumps(row), flush=True)
        if args.monitor_every and step % args.monitor_every == 0 and isinstance(model, HybridLM):
            mon = hs2_monitor_rows(model)
            record({"step": step, "monitor": mon["monitor"],
                    "subchunk_journal": mon["subchunk_journal"]})
        if args.eval_every and (step % args.eval_every == 0 or step == stop_step):
            ev = val_loss(adapter, root, args.seq_len, batch=args.micro_batch,
                          max_windows=args.eval_windows or None, device=device, amp=amp)
            record({"step": step, "eval": ev})
        # Never write a rolling checkpoint at stop_step here: the post-loop
        # save writes exactly one file for that step (final if step==steps,
        # else the paused rolling checkpoint), so the final step can never be
        # physically duplicated as rolling+final.
        due_steps = args.ckpt_every_steps and step % args.ckpt_every_steps == 0
        due_minutes = args.ckpt_minutes and (time.time() - state["last_ckpt"] > args.ckpt_minutes * 60)
        if step != stop_step and (due_steps or due_minutes):
            rotator.save(step, payload_at(step))
            state["last_ckpt"] = time.time()

    try:
        result = train_range(model, opt, scaler, stream, args=args, device=device, amp=amp,
                             start_step=start_step, stop_step=stop_step, rank=args.rank,
                             on_step=on_step, log_every=args.log_every)
        step = result["step"]
    except NonFiniteError as exc:
        step = state["last_step"]
        state["nonfinite"] += 1
        reason, status = f"nonfinite: {exc}", "invalid_nonfinite"
        record({"event": "nonfinite", "step": step, "error": str(exc)[:500]})
        save_atomic(_checkpoint_payload(model, opt, scaler, step=step, arm=args.arm,
                                        args_dict=vars(args)), out / "ckpt_error.pt")
        record_ledger_both({"event": "invalid_nonfinite", "arm": args.arm, "steps": args.steps,
                            "step": step, "data_seed": data_seed, "init_seed": init_seed})
    else:
        if step == args.steps:
            rotator.save(step, payload_at(step), final=True)
            record_ledger_both({"event": "completed", "arm": args.arm, "steps": args.steps,
                                "step": step, "data_seed": data_seed, "init_seed": init_seed})
        elif step > start_step:
            rotator.save(step, payload_at(step))
            record_ledger_both({"event": "paused", "arm": args.arm, "steps": args.steps,
                                "step": step, "data_seed": data_seed, "init_seed": init_seed})
            status = "paused"
    summary = {"event": "end", "step": step, "reason": reason, "status": status,
               "skipped": state["skipped"], "nonfinite": state["nonfinite"],
               "minutes": round((time.perf_counter() - state["t0"]) / 60, 3),
               "total_wall_s": round(time.perf_counter() - state["t0"], 3)}
    record(summary)
    log.close()
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    main()
