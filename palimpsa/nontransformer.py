"""P0 implementations for the non-transformer candidates A/B/C0 (research gate P0).

Design frozen in docs/architecture_discovery/non_transformer_research/10_FINAL_RECOMMENDATION.md
and 09_EXPERIMENT_PLAN.md (P0). State convention (per head): M in R^{dk x dv},
prediction y_hat = M^T k, read y = M^T q. Mixer core computes in fp32 (fp64 stays
fp64 for equivalence tests); projections run in the mixer compute dtype by design.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .model import RMSNorm

DFF_BY_ARM = {"A": 832, "B": 704, "C0": 832}


def _logit(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return torch.log(p / (1 - p))


def _half_lives(n: int, lo: float, hi: float) -> torch.Tensor:
    if n == 1:
        return torch.tensor([lo])
    return torch.exp(torch.linspace(math.log(lo), math.log(hi), n))


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


class DeltaMixer(nn.Module):
    """Candidate A: coupled gated delta-rule matrix memory (GDN-1 class equations).

    khat = k/||k||_2 per head; beta_t, w_t in (0,1)^H from x_t;
    M_t = w_t[(I - beta_t khat khat^T) M_{t-1}] + beta_t khat v_t^T ; y_t = M_t^T (q_t/sqrt(dk)).
    Short depthwise causal conv (kernel 4) + SiLU on q,k,v.
    """

    def __init__(self, d_model: int, n_heads: int, head_dim: int, chunk: int = 64, eps: float = 1e-6):
        super().__init__()
        self.d, self.H, self.dk, self.chunk, self.eps = d_model, n_heads, head_dim, chunk, eps
        self.wq = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        self.conv = nn.Conv1d(3 * d_model, 3 * d_model, kernel_size=4, groups=3 * d_model,
                              bias=False, padding=0)
        self._last_state_norm = None  # P0 instrumentation: detached mean ||M|| of last forward
        self._last_decay = None  # P1-D instrumentation: detached w of last forward

    def _prep(self, x):
        B, T, _ = x.shape
        cd = _compute_dtype(x)
        xf = x.to(cd)
        qkv = torch.cat([F.linear(xf, w.weight.to(cd)) for w in (self.wq, self.wk, self.wv)], dim=-1)
        qkv = qkv.transpose(1, 2)  # (B, 3d, T)
        qkv = F.silu(self.conv(F.pad(qkv, (3, 0))))
        q, k, v = qkv.transpose(1, 2).chunk(3, dim=-1)
        q = q.view(B, T, self.H, self.dk)
        k = k.view(B, T, self.H, self.dk)
        v = v.view(B, T, self.H, self.dk)
        beta = torch.sigmoid(F.linear(xf, self.beta_proj.weight.to(cd), self.beta_proj.bias.to(cd)))
        w = torch.sigmoid(F.linear(xf, self.decay_proj.weight.to(cd), self.decay_proj.bias.to(cd)))
        self._last_decay = w.detach()
        return q, k, v, beta.view(B, T, self.H), w.view(B, T, self.H)

    def forward_from_prep(self, q, k, v, beta, w, impl="chunk"):
        B, T, H, dk = q.shape
        cd = _compute_dtype(q)
        with torch.autocast(device_type=q.device.type, enabled=False):
            q = q.to(cd) / math.sqrt(dk)
            khat = F.normalize(k.to(cd), dim=-1, eps=1e-6)
            v = v.to(cd)
            beta = beta.to(cd)
            w = w.to(cd)
            if impl == "seq":
                y = self._seq(q, khat, v, beta, w)
            else:
                y = self._chunk(q, khat, v, beta, w)
        return y.reshape(B, T, H * dk)

    def _seq(self, q, khat, v, beta, w):
        B, T, H, dk = q.shape
        dv = v.shape[-1]
        M = torch.zeros(B, H, dk, dv, device=q.device, dtype=q.dtype)
        outs = []
        for t in range(T):
            kt, vt, qt = khat[:, t], v[:, t], q[:, t]
            pred = torch.einsum("bhki,bhk->bhi", M, kt)
            bt = beta[:, t][..., None, None]
            wt = w[:, t][..., None, None]
            corr = torch.einsum("bhk,bhi->bhki", kt, vt - w[:, t][..., None] * pred)
            M = wt * M + bt * corr
            outs.append(torch.einsum("bhki,bhk->bhi", M, qt))
        self._last_state_norm = M.detach().double().pow(2).mean().sqrt()
        return torch.stack(outs, dim=1)

    _WCUM_MIN = 1e-4  # P1-D Stage 0 fix bound on within-subchunk cumulative decay

    def _chunk(self, q, khat, v, beta, w):
        # P1-D Stage 0 fix (fp32 backward stability, mathematically equivalent):
        # the plain 64-wide WY chunk divides by Wcum (cumprod of w inside the
        # chunk); at sustained w=0.3-0.5, 1/Wcum reaches 1e19-1e33 and the
        # backward wrt w through the triangular solve returns NaN in fp32
        # while the forward stays finite (P1 failure, audit 2026-12-11).
        # Subdividing each nominal chunk so the within-subchunk cumulative
        # decay stays >= _WCUM_MIN bounds 1/Wcum (<=1e4 for length>1) and
        # keeps the backward finite. The partition is a detached discrete
        # choice; for any fixed partition the chunk algebra is exactly the
        # sequential recurrence, so gradients are exact (gradcheck-verified
        # in tests/test_t16_p1d_a_grad.py). Degenerate w~0 subchunks fall
        # back to sequential stepping, which is also exact.
        B, T, H, dk = q.shape
        dv = v.shape[-1]
        # to (B,H,T,...)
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
                sub = 1  # NaN decay: force sequential (NaN reaches the caller's loss check)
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
                Ks, Vs, Qs = K[:, :, ss:ee], V[:, :, ss:ee], Q[:, :, ss:ee]
                bcs, wcs = bc[:, :, ss:ee], wc[:, :, ss:ee]
                # P1-E numerical-audit fix: size-1 subchunks and tiny-w subchunks
                # go sequential: for Cs=1 the chunk path divides by Wcum=w (fp32
                # grad rel-err up to 5.9e-2 at w=2e-6, Numerical Auditor 2026-12-11);
                # sequential stepping is exact and avoids 1/w entirely.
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
                Wcum = torch.cumprod(wcs, dim=2)  # (B,H,Cs)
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

    def forward(self, x, impl="chunk"):
        q, k, v, beta, w = self._prep(x)
        y = self.forward_from_prep(q, k, v, beta, w, impl=impl)
        return F.linear(y.to(self.wo.weight.dtype), self.wo.weight).to(x.dtype)

    def decode_stepwise(self, x):
        q, k, v, beta, w = self._prep(x)
        y = self.forward_from_prep(q, k, v, beta, w, impl="seq")
        return F.linear(y.to(self.wo.weight.dtype), self.wo.weight).to(x.dtype)


class GatedLinearMixer(nn.Module):
    """Candidates B (gated=True) and C0 (gated=False): per-key-channel diagonal decay
    matrix state M_t = diag(f_t) M_{t-1} + k_t v_t^T, y_t = M_t^T q_t.
    B: f_t = 0.8 + 0.2*sigmoid(W_f x_t) per channel (lower-bounded).
    C0: f = 0.8 + 0.2*sigmoid(theta) per channel (bounded; fixed, no input gate).
    """

    def __init__(self, d_model: int, n_heads: int, head_dim: int, chunk: int = 64,
                 gated: bool = True, eps: float = 1e-6):
        super().__init__()
        self.d, self.H, self.dk, self.chunk, self.gated = d_model, n_heads, head_dim, chunk, gated
        self.wq = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)
        self.out_norm = RMSNorm(head_dim, eps)  # read normaliser (section 10, Candidate B)
        self._last_state_norm = None  # P0 instrumentation: detached mean ||M|| of last forward
        self._last_decay = None  # P1-D instrumentation: detached f of last forward
        if gated:
            self.forget_proj = nn.Linear(d_model, d_model, bias=True)
            self.decay_raw = None
        else:
            # Bounded decay (P1 fix): f = 0.8 + 0.2*sigmoid(theta) in (0.8, 1).
            # The previous unbounded exp(decay_log) exploded in smoke (state RMS
            # 3e24 -> 3e35): learned decay_log -> -inf made 1/Fcum astronomically large.
            self.forget_proj = None
            self.decay_raw = nn.Parameter(torch.zeros(n_heads, head_dim))

    def decay_values(self):
        """Per-channel fixed decay f in (0.8, 1) for C0; None for gated B."""
        if self.gated:
            return None
        return 0.8 + 0.2 * torch.sigmoid(self.decay_raw)

    def _prep(self, x):
        B, T, _ = x.shape
        cd = _compute_dtype(x)
        xf = x.to(cd)
        q = F.linear(xf, self.wq.weight.to(cd)).view(B, T, self.H, self.dk)
        k = F.linear(xf, self.wk.weight.to(cd)).view(B, T, self.H, self.dk)
        v = F.linear(xf, self.wv.weight.to(cd)).view(B, T, self.H, self.dk)
        q = self.q_norm(q.to(q.dtype)) if q.dtype == torch.float64 else self.q_norm(q)
        k = self.k_norm(k.to(k.dtype)) if k.dtype == torch.float64 else self.k_norm(k)
        q = q.to(cd)
        k = k.to(cd)
        if self.gated:
            f = 0.8 + 0.2 * torch.sigmoid(
                F.linear(xf, self.forget_proj.weight.to(cd), self.forget_proj.bias.to(cd)))
            f = f.view(B, T, self.H, self.dk)
        else:
            f = self.decay_values().to(cd).expand(B, T, self.H, self.dk).contiguous()
        self._last_decay = f.detach()
        return q, k, v, f

    def forward_from_prep(self, q, k, v, f, impl="chunk"):
        B, T, H, dk = q.shape
        cd = _compute_dtype(q)
        with torch.autocast(device_type=q.device.type, enabled=False):
            q, k, v, f = q.to(cd), k.to(cd), v.to(cd), f.to(cd)
            if impl == "seq":
                y = self._seq(q, k, v, f)
            else:
                y = self._chunk(q, k, v, f)
            y = self.out_norm(y)
        return y.reshape(B, T, H * dk)

    def _seq(self, q, k, v, f):
        B, T, H, dk = q.shape
        dv = v.shape[-1]
        M = torch.zeros(B, H, dk, dv, device=q.device, dtype=q.dtype)
        outs = []
        for t in range(T):
            M = M * f[:, t][..., None] + torch.einsum("bhk,bhv->bhkv", k[:, t], v[:, t])
            outs.append(torch.einsum("bhki,bhk->bhi", M, q[:, t]))
        self._last_state_norm = M.detach().double().pow(2).mean().sqrt()
        return torch.stack(outs, dim=1)

    def _chunk(self, q, k, v, f):
        B, T, H, dk = q.shape
        dv = v.shape[-1]
        qh, kh, vh, fh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), f.transpose(1, 2)
        M = torch.zeros(B, H, dk, dv, device=q.device, dtype=q.dtype)
        outs = []
        for s in range(0, T, self.chunk):
            e = min(s + self.chunk, T)
            C = e - s
            Lam = torch.cumsum(torch.log(fh[:, :, s:e].clamp_min(1e-12)), dim=2)
            Fcum = torch.exp(Lam)
            Khat = kh[:, :, s:e] / Fcum
            Qhat = qh[:, :, s:e] * Fcum
            A = torch.einsum("bhtk,bhsk->bhts", Qhat, Khat)
            mask = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool))
            A = A * mask
            Y = torch.einsum("bhtk,bhkv->bhtv", Qhat, M) + torch.einsum("bhts,bhsv->bhtv", A, vh[:, :, s:e])
            outs.append(Y)
            M = Fcum[:, :, -1][..., None] * (M + torch.einsum("bhtk,bhtv->bhkv", Khat, vh[:, :, s:e]))
        self._last_state_norm = M.detach().double().pow(2).mean().sqrt()
        return torch.cat(outs, dim=2).transpose(1, 2)

    def _out(self, y, x):
        return F.linear(y.to(self.wo.weight.dtype), self.wo.weight).to(x.dtype)

    def forward(self, x, impl="chunk"):
        q, k, v, f = self._prep(x)
        return self._out(self.forward_from_prep(q, k, v, f, impl=impl), x)

    def decode_stepwise(self, x):
        q, k, v, f = self._prep(x)
        return self._out(self.forward_from_prep(q, k, v, f, impl="seq"), x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class NTBlock(nn.Module):
    def __init__(self, cfg: "NTConfig"):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        if cfg.arm == "A":
            self.mixer = DeltaMixer(cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.chunk, cfg.norm_eps)
        else:
            self.mixer = GatedLinearMixer(cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.chunk,
                                          gated=(cfg.arm == "B"), eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x, impl="chunk"):
        x = x + self.mixer(self.norm1(x), impl=impl)
        return x + self.mlp(self.norm2(x))


@dataclass
class NTConfig:
    arm: str = "A"
    vocab: int = 32000
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    head_dim: int = 64
    d_ff: int | None = None
    chunk: int = 64
    norm_eps: float = 1e-6
    init_std: float = 0.02

    def __post_init__(self):
        if self.arm not in DFF_BY_ARM:
            raise ValueError(f"arm must be one of {sorted(DFF_BY_ARM)}")
        if self.d_ff is None:
            # full-size defaults only when geometry matches the section-10 config
            self.d_ff = DFF_BY_ARM[self.arm]


class NonTransformerLM(nn.Module):
    def __init__(self, cfg: NTConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList(NTBlock(cfg) for _ in range(cfg.n_layers))
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        cfg = self.cfg
        out_std = cfg.init_std / math.sqrt(2 * cfg.n_layers)
        for name, p in self.named_parameters():
            if "decay_raw" in name or name.endswith("bias"):
                continue  # set explicitly below
            if name.endswith(("wo.weight", "w_down.weight")):
                nn.init.normal_(p, 0.0, out_std)
            elif p.dim() == 2:
                nn.init.normal_(p, 0.0, cfg.init_std)
            elif p.dim() == 1:
                nn.init.ones_(p)
        for blk in self.blocks:
            mx = blk.mixer
            if isinstance(mx, DeltaMixer):
                nn.init.zeros_(mx.beta_proj.bias)
                hl = _half_lives(cfg.n_heads, 16.0, 512.0)
                w_init = torch.pow(2.0, -1.0 / hl)
                mx.decay_proj.bias.copy_(_logit(w_init))
            elif mx.gated:
                lam = torch.pow(2.0, -1.0 / _half_lives(cfg.d_model, 4.0, 4096.0))
                sig = ((lam - 0.8) / 0.2).clamp(1e-4, 1 - 1e-4)
                mx.forget_proj.bias.copy_(_logit(sig))
            else:
                lam = torch.pow(2.0, -1.0 / _half_lives(cfg.n_heads * cfg.head_dim, 4.0, 4096.0))
                sig = ((lam - 0.8) / 0.2).clamp(1e-4, 1 - 1e-4)
                mx.decay_raw.copy_(_logit(sig).view(cfg.n_heads, cfg.head_dim))

    def forward_hidden(self, idx, impl="chunk"):
        x = self.embed(idx)
        for blk in self.blocks:
            x = blk(x, impl=impl)
        return self.norm_f(x)

    def forward(self, idx, impl="chunk"):
        return F.linear(self.forward_hidden(idx, impl=impl), self.embed.weight)

    def loss_on_tokens(self, idx, targets, impl="chunk", head_chunk=8192):
        """Mean CE over all positions, chunked over the head to bound logits memory."""
        h = self.forward_hidden(idx, impl=impl)
        B, T, d = h.shape
        hf = h.reshape(B * T, d)
        tf = targets.reshape(B * T)
        total = torch.zeros((), device=h.device, dtype=torch.float32)
        for s in range(0, B * T, head_chunk):
            logits = F.linear(hf[s:s + head_chunk], self.embed.weight)
            total = total + F.cross_entropy(logits.float(), tf[s:s + head_chunk], reduction="sum")
        return total / (B * T)


def build_model(arm: str, **kw) -> NonTransformerLM:
    return NonTransformerLM(NTConfig(arm=arm, **kw))


def count_params(model: NonTransformerLM) -> dict:
    total = sum(p.numel() for p in model.parameters())
    emb = model.embed.weight.numel()
    return {"total": total, "embedding": emb, "non_embedding": total - emb}
