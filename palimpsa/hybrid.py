"""H1-B hybrid: parallel Transformer attention + Delta memory branch (HS-1).

Equations frozen in docs/architecture_discovery/hybrid_memory/03 sec.4:
per block, a = RMSNorm1(x) feeds both branches;
  o = Wo_A Attn(a) + Wo_Delta(alpha_h * Delta_y_h), alpha_h = sigmoid(alpha_raw_h)
  x <- x + o ; x <- x + MLP(RMSNorm2(x))
alpha init 0.1 per head (alpha_raw = -ln 9). Delta branch reuses the corrected
DeltaMixer (palimpsa/nontransformer.py) unchanged: _prep + forward_from_prep.
Placebo (HB_P): identical parameters and branch, but M_{t-1} == 0 at every token,
so the read is exactly the self-term beta_t * (khat_t . q_t) * v_t.
No other architectural change is permitted by the HS-1 design.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .model import Attention, BatchContext, Config as AttnConfig, RMSNorm, rope_cache
from .nontransformer import DeltaMixer, SwiGLU, _half_lives, _logit


class NonFiniteError(RuntimeError):
    """Raised by check_finite_step before any optimizer step on nonfinite values."""


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


@dataclass
class HybridConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int | None = None
    head_dim: int = 32
    d_ff: int = 256
    vocab: int = 512
    chunk: int = 64
    norm_eps: float = 1e-6
    init_std: float = 0.02
    alpha_init: float = 0.1
    placebo: bool = False

    def __post_init__(self):
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if not 0.0 < self.alpha_init < 1.0:
            raise ValueError("alpha_init must be in (0,1) for a finite logit init")


class HybridBlock(nn.Module):
    def __init__(self, cfg: HybridConfig, attn_cfg: AttnConfig):
        super().__init__()
        self.cfg = cfg
        self.placebo = cfg.placebo
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(attn_cfg)
        self.mixer = DeltaMixer(cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.chunk, cfg.norm_eps)
        self.alpha_raw = nn.Parameter(torch.full((cfg.n_heads,), _logit(torch.tensor(cfg.alpha_init)).item()))
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    @property
    def alpha(self):
        return torch.sigmoid(self.alpha_raw)

    def _apply_alpha_wo(self, y_heads, ref_dtype):
        # y_heads: (B,T,H,dk) in mixer compute dtype; alpha before Wo_Delta (frozen design).
        alpha = self.alpha.to(y_heads.dtype)
        y = (y_heads * alpha[None, None, :, None]).reshape(*y_heads.shape[:2], -1)
        return F.linear(y.to(self.mixer.wo.weight.dtype), self.mixer.wo.weight).to(ref_dtype)

    def delta_branch(self, a, impl="chunk"):
        mixer = self.mixer
        q, k, v, beta, w = mixer._prep(a)
        cd = _compute_dtype(q)
        if self.placebo:
            khat = F.normalize(k.to(cd), dim=-1, eps=1e-6)
            qs = q.to(cd) / math.sqrt(mixer.dk)
            coef = (khat * qs).sum(-1, keepdim=True)
            y = beta.to(cd)[..., None] * coef * v.to(cd)
            mixer._last_state_norm = y.new_zeros(())
        else:
            y_flat = mixer.forward_from_prep(q, k, v, beta, w, impl=impl)
            y = y_flat.reshape(*a.shape[:2], mixer.H, mixer.dk)
        return self._apply_alpha_wo(y, a.dtype)

    def forward(self, x, ctx: BatchContext, impl="chunk"):
        a = self.norm1(x)
        x = x + self.attn(a, ctx) + self.delta_branch(a, impl=impl)
        return x + self.mlp(self.norm2(x))


class HybridLM(nn.Module):
    def __init__(self, cfg: HybridConfig):
        super().__init__()
        self.cfg = cfg
        self.attn_cfg = AttnConfig(vocab=cfg.vocab, d_model=cfg.d_model, n_layers=cfg.n_layers,
                                   n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                                   head_dim=cfg.head_dim, d_ff=cfg.d_ff, variant="base",
                                   norm_eps=cfg.norm_eps)
        assert self.attn_cfg.attn_gate == "none" and self.attn_cfg.variant == "base", \
            "decode_step assumes base attention without wg/wf paths (frozen design)"
        self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList(HybridBlock(cfg, self.attn_cfg) for _ in range(cfg.n_layers))
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        cfg = self.cfg
        out_std = cfg.init_std / math.sqrt(2 * cfg.n_layers)
        logit_alpha = math.log(cfg.alpha_init / (1.0 - cfg.alpha_init))
        for name, p in self.named_parameters():
            if name.endswith("alpha_raw"):
                p.fill_(logit_alpha)
            elif name.endswith("beta_proj.bias"):
                p.zero_()
            elif name.endswith("decay_proj.bias"):
                continue  # set per block below
            elif name.endswith(("wo.weight", "w_down.weight")):
                nn.init.normal_(p, 0.0, out_std)
            elif p.dim() == 2:
                nn.init.normal_(p, 0.0, cfg.init_std)
            elif p.dim() == 1:
                nn.init.ones_(p)
            # dim==3 (depthwise conv weight): keep PyTorch default init, as in arm A.
        for blk in self.blocks:
            hl = _half_lives(cfg.n_heads, 16.0, 512.0)
            w_init = torch.pow(2.0, -1.0 / hl)
            blk.mixer.decay_proj.bias.copy_(_logit(w_init).to(blk.mixer.decay_proj.bias.dtype))

    def forward_hidden(self, idx, impl="chunk"):
        rope = rope_cache(idx.shape[1], self.cfg.head_dim, self.attn_cfg.rope_base, idx.device)
        ctx = BatchContext(rope, None)
        x = self.embed(idx)
        for blk in self.blocks:
            x = blk(x, ctx, impl=impl)
        return self.norm_f(x)

    def forward(self, idx, impl="chunk"):
        return F.linear(self.forward_hidden(idx, impl=impl), self.embed.weight)

    # ---- autoregressive stepwise decode (state + conv-tail cache carried) ----
    def init_decode_state(self, batch: int, device):
        cfg = self.cfg
        cd = torch.float64 if any(p.dtype == torch.float64 for p in self.parameters()) else torch.float32
        state = []
        for _ in self.blocks:
            state.append({
                "k_cache": None,
                "v_cache": None,
                "M": torch.zeros(batch, cfg.n_heads, cfg.head_dim, cfg.head_dim,
                                 device=device, dtype=cd),
                "conv_cache": torch.zeros(batch, 3 * cfg.d_model, 3, device=device, dtype=cd),
            })
        return state

    def _delta_step(self, blk: HybridBlock, a_t, st):
        mixer = blk.mixer
        cd = _compute_dtype(a_t)
        xf = a_t.to(cd)  # (B,1,d)
        qkv = torch.cat([F.linear(xf, w.weight.to(cd)) for w in (mixer.wq, mixer.wk, mixer.wv)], dim=-1)
        window = torch.cat([st["conv_cache"], qkv.transpose(1, 2)], dim=2)  # (B,3d,4)
        conv_out = F.silu(F.conv1d(window, mixer.conv.weight.to(cd), bias=None,
                                   groups=window.shape[1]))
        st["conv_cache"] = window[:, :, 1:].clone()
        q, k, v = conv_out.transpose(1, 2).chunk(3, dim=-1)
        B = a_t.shape[0]
        q = q.view(B, 1, mixer.H, mixer.dk); k = k.view(B, 1, mixer.H, mixer.dk)
        v = v.view(B, 1, mixer.H, mixer.dk)
        beta = torch.sigmoid(F.linear(xf, mixer.beta_proj.weight.to(cd),
                                      mixer.beta_proj.bias.to(cd))).view(B, 1, mixer.H)
        w = torch.sigmoid(F.linear(xf, mixer.decay_proj.weight.to(cd),
                                   mixer.decay_proj.bias.to(cd))).view(B, 1, mixer.H)
        mixer._last_decay = w.detach()
        khat = F.normalize(k, dim=-1, eps=1e-6)
        qs = q / math.sqrt(mixer.dk)
        if blk.placebo:
            coef = (khat * qs).sum(-1, keepdim=True)
            y = beta[..., None] * coef * v
            mixer._last_state_norm = y.new_zeros(())
        else:
            kt, vt, qt = khat[:, 0], v[:, 0], qs[:, 0]
            M = st["M"]
            pred = torch.einsum("bhki,bhk->bhi", M, kt)
            bt = beta[:, 0][..., None, None]; wt = w[:, 0][..., None, None]
            corr = torch.einsum("bhk,bhi->bhki", kt, vt - w[:, 0][..., None] * pred)
            M = wt * M + bt * corr
            st["M"] = M
            mixer._last_state_norm = M.detach().double().pow(2).mean().sqrt()
            y = torch.einsum("bhki,bhk->bhi", M, qt).unsqueeze(1)
        return blk._apply_alpha_wo(y, a_t.dtype)

    def decode_step(self, idx_t, state, pos: int):
        if idx_t.dim() == 1:
            idx_t = idx_t[:, None]
        assert len(state) == len(self.blocks), "decode state must have one entry per block"
        cached = state[0]["k_cache"]
        cached_len = 0 if cached is None else cached.shape[2]
        assert pos == cached_len, f"decode pos {pos} != cache length {cached_len}"
        x = self.embed(idx_t)  # (B,1,d)
        cos, sin = rope_cache(pos + 1, self.cfg.head_dim, self.attn_cfg.rope_base, idx_t.device)
        ctx = BatchContext((cos[pos:pos + 1], sin[pos:pos + 1]), None)
        for blk, st in zip(self.blocks, state):
            a = blk.norm1(x)
            q, k, v = blk.attn.project(a, ctx)
            st["k_cache"] = k if st["k_cache"] is None else torch.cat([st["k_cache"], k], dim=2)
            st["v_cache"] = v if st["v_cache"] is None else torch.cat([st["v_cache"], v], dim=2)
            ke, ve = blk.attn.expand_kv(st["k_cache"], st["v_cache"])
            att_out = F.scaled_dot_product_attention(q, ke, ve)
            attn_full = blk.attn.wo(att_out.transpose(1, 2).reshape(x.shape[0], 1, -1))
            x = x + attn_full + self._delta_step(blk, a, st)
            x = x + blk.mlp(blk.norm2(x))
        return F.linear(self.norm_f(x), self.embed.weight)


def build_hybrid(arm: str = "HB", seed: int = 0, **kw) -> HybridLM:
    if arm not in ("HB", "HB_P"):
        raise ValueError(f"arm must be HB or HB_P, got {arm!r}")
    kw.setdefault("placebo", arm == "HB_P")
    torch.manual_seed(seed)
    return HybridLM(HybridConfig(**kw))


def count_params_hybrid(model: HybridLM) -> dict:
    total = sum(p.numel() for p in model.parameters())
    emb = model.embed.weight.numel()
    return {"total": total, "embedding": emb, "non_embedding": total - emb}


def check_finite_step(*, loss, grad_norm, params) -> None:
    """Raise NonFiniteError unless loss, grad_norm and all params are finite.

    The training runner must call this AFTER backward and BEFORE optimizer.step();
    raising here guarantees no step is taken on a nonfinite update (N9).
    """
    vals = {"loss": loss, "grad_norm": grad_norm}
    bad = [k for k, v in vals.items() if v is None or not math.isfinite(float(v))]
    if bad:
        raise NonFiniteError(f"nonfinite {bad}: loss={loss} grad_norm={grad_norm}")
    for i, p in enumerate(params):
        if p is not None and not torch.isfinite(p.detach()).all():
            raise NonFiniteError(f"nonfinite parameter tensor at index {i}")
        if p is not None and p.grad is not None and not torch.isfinite(p.grad.detach()).all():
            raise NonFiniteError(f"nonfinite gradient tensor at index {i}")


def collect_monitor(model: HybridLM) -> list:
    """Per-block decay/state/alpha monitor. Raises loudly (never silently skips)
    when instrumentation is missing — e.g. called before any forward (N13)."""
    rows = []
    for i, blk in enumerate(model.blocks):
        decay = getattr(blk.mixer, "_last_decay", None)
        state_rms = getattr(blk.mixer, "_last_state_norm", None)
        if decay is None or state_rms is None:
            raise RuntimeError(
                f"monitor instrumentation missing at block {i}: "
                "collect_monitor must be called after a forward pass")
        alpha = torch.sigmoid(blk.alpha_raw.detach()).float().cpu().tolist()
        rows.append({
            "block": i,
            "decay_min": float(decay.detach().float().min().item()),
            "decay_mean": float(decay.detach().float().mean().item()),
            "decay_max": float(decay.detach().float().max().item()),
            "state_rms": float(state_rms.detach().float().item()) if torch.is_tensor(state_rms) else float(state_rms),
            "alpha": alpha,
            "placebo": bool(blk.placebo),
        })
    return rows


def _model_fingerprint(model: HybridLM) -> dict:
    c = model.cfg
    return {"placebo": bool(c.placebo), "d_model": c.d_model, "n_layers": c.n_layers,
            "n_heads": c.n_heads, "head_dim": c.head_dim, "d_ff": c.d_ff, "vocab": c.vocab}


def save_checkpoint(path, model: HybridLM, optimizer, *, step: int, extra=None) -> None:
    """Atomic save (temp file + os.replace) with optimizer, CPU+CUDA RNG,
    python RNG, model fingerprint. Scheduler is stateless (lr_at from step)."""
    import random as _random
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": int(step),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_rng_state": _random.getstate(),
        "fingerprint": _model_fingerprint(model),
        "extra": extra or {},
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model: HybridLM, optimizer) -> dict:
    """Restore model+optimizer+RNGs. Raises on fingerprint/arm mismatch or
    when an optimizer is required by the payload but not supplied."""
    import random as _random
    payload = torch.load(path, map_location="cpu", weights_only=False)
    fp_saved = payload.get("fingerprint")
    if fp_saved is not None and fp_saved != _model_fingerprint(model):
        raise ValueError(f"checkpoint fingerprint mismatch: saved={fp_saved} model={_model_fingerprint(model)}")
    if payload.get("optimizer") is not None and optimizer is None:
        raise ValueError("checkpoint contains optimizer state but optimizer=None was passed")
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    rng = payload.get("torch_rng_state")
    if rng is not None:
        torch.set_rng_state(rng.cpu() if torch.is_tensor(rng) else rng)
    if payload.get("cuda_rng_state_all") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])
    if payload.get("python_rng_state") is not None:
        _random.setstate(payload["python_rng_state"])
    return {"step": int(payload["step"]), "extra": payload.get("extra", {})}
