"""P1-E Numerical Auditor regression: DeltaMixer chunk path at tiny decay w.

Auditor found (2026-12-11): for size-1 subchunks Wcum=w, so at w=2e-6 the fp32
chunk grads degraded vs seq (rel err 5.9e-2) because the chunk code divided by
Wcum<1e-4. Fix in palimpsa/nontransformer.py: sequential fallback whenever a
subchunk is size-1 or its min(w)<1e-3, and nonfinite nominal wmin forces sub=1.
These tests pin chunk==seq (fwd+grads) in the tiny-w regimes. See test_t16 for
the sustained w=0.3-0.5 NaN regime.
"""
import pytest
import torch

from palimpsa.nontransformer import DeltaMixer


def _core(w, T=64, seed=7):
    g = torch.Generator().manual_seed(seed)
    B, H, dk = 2, 2, 8
    q = torch.randn(B, T, H, dk, generator=g)
    k = torch.randn(B, T, H, dk, generator=g)
    v = torch.randn(B, T, H, dk, generator=g)
    beta = torch.sigmoid(torch.randn(B, T, H, generator=g))
    weight = torch.randn(B, T, H * dk, generator=g)
    tensors = [t.clone().detach().requires_grad_(True) for t in (q, k, v, beta, w)]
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


@pytest.mark.parametrize("wval", [2e-6, 1e-5, 1e-4, 5e-4, 2e-3])
@pytest.mark.parametrize("chunk", [16, 64])
def test_a_chunk_tiny_w_matches_seq(wval, chunk):
    torch.manual_seed(0)
    mx = DeltaMixer(d_model=16, n_heads=2, head_dim=8, chunk=chunk)
    w = torch.full((2, 64, 2), float(wval))
    tensors, weight = _core(w)
    y_c, g_c = _run(mx, tensors, weight, "chunk")
    y_s, g_s = _run(mx, tensors, weight, "seq")
    assert torch.isfinite(y_c).all()
    for name, gc, gs in zip(("q", "k", "v", "beta", "w"), g_c, g_s):
        assert torch.isfinite(gc).all(), f"nonfinite chunk grad wrt {name} at w={wval}"
        assert _rel(gc, gs) < 1e-3, (name, _rel(gc, gs), wval, chunk)
    assert _rel(y_c, y_s) < 1e-4


def test_a_chunk_mixed_tiny_w_matches_seq():
    torch.manual_seed(0)
    mx = DeltaMixer(d_model=16, n_heads=2, head_dim=8, chunk=16)
    g = torch.Generator().manual_seed(5)
    w = torch.rand(2, 64, 2, generator=g) * 2e-3  # all tiny, mixed
    tensors, weight = _core(w)
    y_c, g_c = _run(mx, tensors, weight, "chunk")
    y_s, g_s = _run(mx, tensors, weight, "seq")
    assert torch.isfinite(y_c).all()
    for gc, gs in zip(g_c, g_s):
        assert torch.isfinite(gc).all()
        assert _rel(gc, gs) < 1e-3
    assert _rel(y_c, y_s) < 1e-4
