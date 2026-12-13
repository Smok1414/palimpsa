"""Parity and invariants for the three cached decoder variants."""
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from torch import nn

from palimpsa.cached import prefill_buckets
from palimpsa.model import Config, PalimpsaLM, count_params, ladder_config, ordered_windows_config
from palimpsa.ordered_windows import OrderedWindow, window_summaries
from palimpsa.sampling import generate

ARMS = ("base", "ow_signed", "ow_symmetric")


def tiny(arm, width=8):
    return PalimpsaLM(Config(vocab=47, d_model=24, n_heads=3, n_kv_heads=1, head_dim=8,
                             n_layers=4, d_ff=32, variant=arm, ow_window=width,
                             ow_ffn=() if arm == "base" else (40, 40)))


def oracle_summaries(a, b, width, sign):
    rows = []
    for end in range(1, a.size(1) + 1):
        aa, bb = a[:, max(0, end - width):end], b[:, max(0, end - width):end]
        i, j = torch.triu_indices(aa.size(1), aa.size(1), offset=1, device=a.device)
        rows.append((aa.sum(1), bb.sum(1), (aa[:, i] * bb[:, j] + sign * bb[:, i] * aa[:, j]).sum(1)))
    return tuple(torch.stack(col, dim=1) for col in zip(*rows))


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("width", [1, 4, 16])
def test_summaries_and_gradients(sign, width):
    gen = torch.Generator().manual_seed(11)
    a, b = (torch.randn(2, 9, 3, dtype=torch.float64, generator=gen).tanh().requires_grad_() for _ in range(2))
    expected = oracle_summaries(a, b, width, sign)
    got = window_summaries(a, b, width, sign)
    for x, y in zip(got, expected):
        torch.testing.assert_close(x, y, atol=2e-13, rtol=0)
    assert torch.autograd.gradcheck(lambda x, y: window_summaries(x, y, width, sign), (a, b))


def test_sign_order_witness():
    a = torch.tensor([[[1.], [0.], [0.]], [[0.], [1.], [0.]]])
    b = torch.tensor([[[0.], [1.], [0.]], [[1.], [0.], [0.]]])
    signed = window_summaries(a, b, 128, -1)[2][:, -1, 0]
    symmetric = window_summaries(a, b, 128, 1)[2][:, -1, 0]
    torch.testing.assert_close(signed, torch.tensor([1., -1.]))
    torch.testing.assert_close(symmetric, torch.tensor([1., 1.]))


@pytest.mark.parametrize("arm", ARMS)
def test_cached_causal_prefix_and_wrap(arm):
    torch.manual_seed(3)
    model = tiny(arm).double().eval()
    x = torch.randint(47, (2, 45))
    x[:, 5] = 0  # Packed EOS is visible within the row.
    with torch.no_grad():
        full = model(x)
        altered = x.clone()
        altered[:, 19:] = (altered[:, 19:] + 1) % 47
        torch.testing.assert_close(model(altered)[:, :19], full[:, :19], atol=2e-13, rtol=0)
        altered = x.clone()
        altered[1] = (altered[1] + 1) % 47
        torch.testing.assert_close(model(altered)[0], full[0], atol=2e-13, rtol=0)
        for cut in (1, 7, 8, 9, 19):
            prefix, cache = model.prefill(x[:, :cut], capacity=45, last_only=False)
            assert model.decode(x[:, :0], cache).shape == (2, 0, 47)
            parts = [prefix, model.decode(x[:, cut:cut + 9], cache), model.decode(x[:, cut + 9:], cache)]
            torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=2e-13, rtol=0)
            with pytest.raises(ValueError, match="capacity"):
                model.decode(x[:, :1], cache)


@pytest.mark.parametrize("arm", ARMS)
def test_padded_buckets_cache_forks_and_isolation(arm):
    model = tiny(arm).eval()
    x = torch.randint(47, (3, 13))
    with torch.no_grad():
        for rows, logits, cache in prefill_buckets(model, x, [8, 13, 8], capacity=16):
            prefix = x[rows, :cache.position]
            torch.testing.assert_close(logits, model(prefix, last_only=True), atol=1e-6, rtol=0)
            selection = torch.tensor([len(rows) - 1, 0, 0])
            fork = cache.select(selection)
            token = torch.tensor([[2], [3], [4]])
            expected = model(torch.cat((prefix[selection], token), 1), last_only=True)
            torch.testing.assert_close(model.decode(token, fork), expected, atol=1e-6, rtol=0)
            assert cache.position + 1 == fork.position
            with pytest.raises(ValueError, match="another model"):
                tiny(arm).decode(token, fork)
            torch.testing.assert_close(model.decode(token[:1], cache.select(torch.tensor([0]))),
                                       model(torch.cat((prefix[:1], token[:1]), 1), last_only=True),
                                       atol=1e-6, rtol=0)


@pytest.mark.parametrize("arm", ARMS)
def test_cached_sampler_rebases_at_context(arm):
    torch.manual_seed(0)
    model = tiny(arm).eval()
    # Keep the generation contract exercised past the cap regardless of EOS preference.
    with torch.no_grad():
        model.embed.weight[0].zero_()
    expected = generate(model, [[2, 3, 4], [5, 6, 7]], 10, temperature=0, context=6)
    actual = generate(model, [[2, 3, 4], [5, 6, 7]], 10, temperature=0, context=6, use_cache=True)
    assert expected == actual and all(len(row) == 10 for row in actual)


@pytest.mark.parametrize("sign", [-1, 1])
def test_fp32_cancellation_stress_with_ring(sign):
    class ReplayProjection(OrderedWindow):
        def project(self, x):
            return (*x.chunk(3, -1), x.dtype)

    generator = torch.Generator().manual_seed(29)
    a, b = (torch.rand(3, 1024, 4, generator=generator) * 2 - 1 for _ in range(2))
    a[1, :448] = 1.
    b[1, 448:896] = 1.
    a[1, 896:] *= 0.001
    b[1, 896:] *= 0.001
    a[2].fill_(0.9999)
    b[2].fill_(0.9998)
    g = torch.full_like(a, 0.73)
    x = torch.cat((a, b, g), -1)
    m = ReplayProjection(12, 4, 128, sign)
    m.wo = nn.Identity()
    sa, sb, order = oracle_summaries(a.double(), b.double(), m.width, sign)
    n = torch.arange(1, 1025).clamp_max(128)[None, :, None]
    ref = torch.cat((sa / n, sb / n, g * torch.nn.functional.softsign(order / n)), -1).float()
    with torch.no_grad():
        scan = m(x)
        prefix, ring = m(x[:, :83], seed=True)
        decoded = torch.cat([prefix] + [m.append(x[:, i:i + 1], ring, i) for i in range(83, 1024)], 1)
    torch.testing.assert_close(scan, ref, atol=6e-4, rtol=0)
    torch.testing.assert_close(decoded, ref, atol=6e-4, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("arm", ARMS)
def test_cuda_amp_train_and_cache_parity(arm):
    torch.manual_seed(57)
    model = tiny(arm, width=128).cuda()
    x = torch.randint(47, (2, 410), device="cuda")
    fp32 = model(x)
    weight_grads = torch.autograd.grad(fp32.square().mean(), tuple(model.parameters()))
    with torch.autocast("cuda", dtype=torch.float16):
        fp16 = model(x)
        amp_loss = fp16.float().square().mean() * 4096
        prefix, cache = model.prefill(x[:, :125], last_only=False)
        cached = torch.cat((prefix, model.decode(x[:, 125:], cache)), 1)
    amp_grads = tuple(g / 4096 for g in torch.autograd.grad(amp_loss, tuple(model.parameters())))
    torch.testing.assert_close(fp16.float(), fp32, atol=8e-4, rtol=0)
    torch.testing.assert_close(cached, fp16, atol=8e-4, rtol=0)
    torch.testing.assert_close(torch.cat([g.flatten() for g in amp_grads]),
                               torch.cat([g.flatten() for g in weight_grads]), atol=5e-6, rtol=0.025)


def test_research_sizes_and_legacy_keys():
    plan = json.loads(Path("docs/next_computational_architecture/configurations.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        for stage, arms in plan["scales"].items():
            for variant, arm in zip(ARMS, ("base", "signed", "symmetric")):
                expected = arms[arm]
                model = PalimpsaLM(ordered_windows_config(stage, variant))
                assert count_params(model) == (expected["params_total"], expected["params_trunk"])
        assert ladder_config("100M", "base").d_model == 768
        assert ladder_config("ow-100M", "base").d_model == 960
    for arm in ("base", "symA", "fox", "symA_rope", "ell_rope"):
        config = asdict(ladder_config("1M", arm))
        old_config = {k: v for k, v in config.items() if not k.startswith("ow_")}
        old = PalimpsaLM(Config(**old_config))
        model = PalimpsaLM(Config(**config))
        model.load_state_dict(old.state_dict(), strict=True)
        assert not any("wi.weight" in k for k in model.state_dict())
