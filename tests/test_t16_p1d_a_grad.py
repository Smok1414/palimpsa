"""P1-D Stage 0: DeltaMixer (candidate A) fp32 chunkwise backward must be finite and
mathematically equivalent to the sequential implementation at low sustained decay
w (the P1 failure: NaN grads at w=0.3-0.5 inside a 64-chunk, runs/p1_failure_audit),
plus decay instrumentation used by the P1-D finite/nefinite monitoring."""
import torch
from torch.autograd import gradcheck

from palimpsa.nontransformer import DeltaMixer, build_model


def _core_inputs(wval, T=128, seed=7, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    B, H, dk = 2, 2, 8
    q = torch.randn(B, T, H, dk, generator=g, dtype=dtype)
    k = torch.randn(B, T, H, dk, generator=g, dtype=dtype)
    v = torch.randn(B, T, H, dk, generator=g, dtype=dtype)
    beta = torch.sigmoid(torch.randn(B, T, H, generator=g, dtype=dtype))
    w = torch.full((B, T, H), float(wval), dtype=dtype)
    weight = torch.randn(B, T, H * dk, generator=g, dtype=dtype)
    tensors = []
    for t in (q, k, v, beta, w):
        tt = t.clone().detach().requires_grad_(True)
        tensors.append(tt)
    return tensors, weight


def _run(mx, tensors, weight, impl):
    for t in tensors:
        if t.grad is not None:
            t.grad = None
    y = mx.forward_from_prep(*tensors, impl=impl)
    loss = (y * weight).sum()
    loss.backward()
    return y.detach(), [t.grad.clone() for t in tensors]


def _rel(a, b):
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


import pytest


@pytest.mark.parametrize("wval", [0.3, 0.5])
def test_a_chunk_fp32_grad_finite_and_matches_seq(wval):
    torch.manual_seed(0)
    mx = DeltaMixer(d_model=16, n_heads=2, head_dim=8, chunk=64)
    tensors, weight = _core_inputs(wval)
    y_c, g_c = _run(mx, tensors, weight, "chunk")
    y_s, g_s = _run(mx, tensors, weight, "seq")
    assert torch.isfinite(y_c).all()
    for name, gc, gs in zip(("q", "k", "v", "beta", "w"), g_c, g_s):
        assert torch.isfinite(gc).all(), f"nonfinite chunk grad wrt {name} at w={wval}"
        assert _rel(gc, gs) < 1e-4, (name, _rel(gc, gs))
    assert _rel(y_c, y_s) < 1e-5


def test_a_chunk_gradcheck_fp64_low_decay():
    torch.manual_seed(3)
    mx = DeltaMixer(d_model=8, n_heads=2, head_dim=4, chunk=64).double()
    B, T, H, dk = 1, 20, 2, 4
    g = torch.Generator().manual_seed(11)
    q = torch.randn(B, T, H, dk, generator=g, dtype=torch.float64).requires_grad_(True)
    k = torch.randn(B, T, H, dk, generator=g, dtype=torch.float64).requires_grad_(True)
    v = torch.randn(B, T, H, dk, generator=g, dtype=torch.float64).requires_grad_(True)
    beta = torch.rand(B, T, H, generator=g, dtype=torch.float64).requires_grad_(True)
    w = (0.15 + 0.45 * torch.rand(B, T, H, generator=g, dtype=torch.float64)).requires_grad_(True)
    func = lambda *ins: mx.forward_from_prep(*ins, impl="chunk")
    assert gradcheck(func, (q, k, v, beta, w), eps=1e-6, atol=1e-4, rtol=1e-3, nondet_tol=1e-5)


@pytest.mark.parametrize("arm", ["A", "B", "C0"])
def test_mixer_decay_instrumentation_present(arm):
    torch.manual_seed(0)
    m = build_model(arm, d_model=32, n_layers=2, n_heads=2, head_dim=16, vocab=97, d_ff=64)
    idx = torch.randint(0, 97, (2, 40))
    m(idx, impl="chunk")
    for blk in m.blocks:
        d = blk.mixer._last_decay
        assert d is not None, f"{arm} mixer did not record last decay"
        assert torch.isfinite(d).all()
        assert float(d.min()) >= 0.0 and float(d.max()) <= 1.0
