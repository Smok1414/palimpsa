"""P0 gates for the non-transformer candidates (A/B/C0): sequential vs chunkwise
equivalence in fp64 across regimes, causality, and iso-parameter counts.
See docs/architecture_discovery/non_transformer_research/09_EXPERIMENT_PLAN.md P0."""
import torch
import pytest

from palimpsa.nontransformer import build_model, count_params


def small_model(arm, seed=0):
    torch.manual_seed(seed)
    return build_model(arm, d_model=32, n_layers=2, n_heads=2, head_dim=16,
                       vocab=97, d_ff=64, chunk=64).double()


@pytest.mark.parametrize("arm", ["A", "B", "C0"])
@pytest.mark.parametrize("seq", [1, 37, 64, 65, 130])
def test_seq_vs_chunk_forward_fp64(arm, seq):
    m = small_model(arm)
    idx = torch.randint(0, 97, (2, seq))
    with torch.no_grad():
        a = m(idx, impl="seq")
        b = m(idx, impl="chunk")
    assert (a - b).abs().max().item() < 1e-9


@pytest.mark.parametrize("arm", ["A", "B", "C0"])
def test_seq_vs_chunk_grad_fp64(arm):
    m = small_model(arm)
    idx = torch.randint(0, 97, (2, 65))
    losses = []
    for impl in ("seq", "chunk"):
        m.zero_grad(set_to_none=True)
        out = m(idx, impl=impl)
        loss = out.pow(2).mean()
        loss.backward()
        losses.append((loss.item(), [p.grad.clone() for p in m.parameters()]))
    assert abs(losses[0][0] - losses[1][0]) < 1e-12
    for g1, g2 in zip(losses[0][1], losses[1][1]):
        denom = g1.abs().max().item() + 1e-30
        assert (g1 - g2).abs().max().item() / denom < 1e-7


@pytest.mark.parametrize("arm", ["A", "B", "C0"])
def test_causality_future_change(arm):
    m = small_model(arm)
    idx = torch.randint(0, 97, (1, 40))
    idx2 = idx.clone()
    idx2[0, 25:] = (idx2[0, 25:] + 1) % 97
    with torch.no_grad():
        a = m(idx, impl="chunk")
        b = m(idx2, impl="chunk")
    assert torch.equal(a[:, :25], b[:, :25])


def test_delta_duplicate_keys_and_saturated_gates():
    # mixer-level: identical keys every step, beta saturated at 0 and 1, w=0.95
    from palimpsa.nontransformer import DeltaMixer
    torch.manual_seed(1)
    mx = DeltaMixer(d_model=16, n_heads=2, head_dim=8, chunk=64).double()
    B, T, H, dk = 2, 70, 2, 8
    q = torch.randn(B, T, H, dk, dtype=torch.float64)
    k = torch.randn(B, 1, H, dk, dtype=torch.float64).expand(B, T, H, dk).contiguous()
    v = torch.randn(B, T, H, dk, dtype=torch.float64)
    beta = torch.zeros(B, T, H, dtype=torch.float64)
    beta[:, ::2] = 1.0
    w = torch.full((B, T, H), 0.95, dtype=torch.float64)
    a = mx.forward_from_prep(q, k, v, beta, w, impl="seq")
    b = mx.forward_from_prep(q, k, v, beta, w, impl="chunk")
    assert (a - b).abs().max().item() < 1e-9


def test_fullsize_param_counts_within_band():
    base_nonemb = 9_442_944
    lo, hi = int(base_nonemb * 0.98), int(base_nonemb * 1.02)
    for arm in ("A", "B", "C0"):
        m = build_model(arm)  # full 10M geometry from section 10
        counts = count_params(m)
        assert lo <= counts["non_embedding"] <= hi, (arm, counts)
        assert counts["total"] == counts["non_embedding"] + 32000 * 384


def test_streaming_decode_matches_full_forward():
    # sequential recurrence stepped token-by-token (mixer level) == full forward
    from palimpsa.nontransformer import GatedLinearMixer
    torch.manual_seed(2)
    mx = GatedLinearMixer(d_model=16, n_heads=2, head_dim=8, chunk=64, gated=True).double()
    x = torch.randn(1, 50, 16, dtype=torch.float64)
    with torch.no_grad():
        full = mx(x, impl="chunk")
        stepped = mx.decode_stepwise(x)
    assert (full - stepped).abs().max().item() < 1e-9
