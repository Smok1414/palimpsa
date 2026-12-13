"""C0 bounded-decay fix (P1 precondition): f = 0.8 + 0.2*sigmoid(theta) per channel,
input-independent. The unbounded exp(decay_log) failed smoke with state-RMS explosion
(runs/p0_nontransformer/smoke_rerun.json). These tests pin the bounded behaviour,
fp64 seq/chunk equivalence, and finite state under extreme theta."""
import torch

from palimpsa.nontransformer import build_model


def small_c0(seed=0):
    torch.manual_seed(seed)
    return build_model("C0", d_model=32, n_layers=2, n_heads=2, head_dim=16,
                       vocab=97, d_ff=64, chunk=64).double()


def test_c0_decay_bounded_and_in_band_init():
    m = small_c0()
    mx = m.blocks[0].mixer
    assert hasattr(mx, "decay_raw")
    f = mx.decay_values().detach()
    assert f.shape == (mx.H, mx.dk)
    assert float(f.min()) >= 0.8 and float(f.max()) <= 1.0
    # init aligns with B's per-channel half-life grid (4..4096): min near 2^-1/4=0.841
    assert abs(float(f.min()) - 2 ** -0.25) < 0.01


def test_c0_decay_bounded_under_extreme_theta():
    m = small_c0()
    mx = m.blocks[0].mixer
    with torch.no_grad():
        mx.decay_raw.copy_(torch.tensor([[-60.0, 60.0] * (mx.dk // 2)] * mx.H, dtype=torch.float64))
    f = mx.decay_values().detach()
    assert float(f.min()) >= 0.8 and float(f.max()) <= 1.0
    idx = torch.randint(0, 97, (2, 130))
    with torch.no_grad():
        out = m(idx, impl="chunk")
    assert torch.isfinite(out).all()
    assert torch.isfinite(mx._last_state_norm)


def test_c0_fixed_seq_chunk_equivalence_and_grads():
    m = small_c0()
    idx = torch.randint(0, 97, (2, 65))
    grads = []
    for impl in ("seq", "chunk"):
        m.zero_grad(set_to_none=True)
        loss = m(idx, impl=impl).pow(2).mean()
        loss.backward()
        grads.append([p.grad.clone() for p in m.parameters()])
    mx = m.blocks[0].mixer
    assert float(mx.decay_raw.grad.abs().max()) > 0  # theta receives gradient (bounded path)
    for g1, g2 in zip(*grads):
        denom = g1.abs().max().item() + 1e-30
        assert (g1 - g2).abs().max().item() / denom < 1e-7
