import math

import pytest
import torch

from palimpsa.h1_research import (MODES, Budget, FrozenGQA, PageIndex, oracle_pages, route,
                                  selected_tokens, sparse_attention, teacher_mass, unit)
from palimpsa.model import Config, PalimpsaLM


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(123)
    return PalimpsaLM(Config(vocab=79, d_model=24, n_layers=3, n_heads=6, n_kv_heads=2,
                             head_dim=4, d_ff=32, variant="base")).eval()


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_frozen_causality_cache_and_reproducibility(model, mode):
    ids = torch.arange(132).reshape(2, 66) % model.cfg.vocab
    budget = Budget(page=4, local=8, pages=3, beam=4, width=4, tile=17)
    arm = FrozenGQA(model, mode, budget)
    seen = {}

    def observe(mass, pages, eligible, positions, visits, shortfall):
        if pages is not None:
            for p, row in zip(positions.tolist(), pages.unbind(2)):
                seen[p] = row.clone()
            if pages.numel():
                assert (pages < eligible[..., None]).all()
                need = eligible.clamp_max(budget.pages)
                assert (pages.ge(0).sum(-1) == need).all()
                for row in pages.flatten(0, 2).tolist():
                    assert len(set(p for p in row if p >= 0)) == sum(p >= 0 for p in row)
        if visits is not None and mode == "h1":
            cap = torch.tensor([e.bit_count() + 2 * budget.beam * (max(1, e) - 1).bit_length()
                                for e in eligible.tolist()])
            assert (visits <= cap).all()

    full = arm.logits(arm.full(ids, observe))
    assert all(not p.requires_grad for p in model.parameters())
    if mode == "dense":
        torch.testing.assert_close(full, model(ids), rtol=0, atol=0)
    routes = seen.copy()
    assert torch.equal(full, arm.logits(arm.full(ids)))
    changed = torch.cat((ids[:, :45], (ids[:, 45:] + 13) % model.cfg.vocab), dim=1)
    torch.testing.assert_close(full[:, :45], arm.logits(arm.full(changed, observe))[:, :45], atol=2e-6, rtol=2e-5)
    for p in range(45):
        if p in routes:
            assert torch.equal(routes[p], seen[p])
    prefix, cache = arm.prefill(ids[:, :29], 80, last_only=False)
    torch.testing.assert_close(full[:, :29], prefix, atol=2e-6, rtol=2e-5)
    order = torch.tensor([1, 0, 1])
    fork = cache.select(order)
    actual = arm.decode(ids[order, 29:51], fork)
    torch.testing.assert_close(full[order, 29:51], actual, atol=2e-6, rtol=2e-5)
    actual = torch.cat([arm.decode(ids[:, 29:36], cache), arm.decode(ids[:, 36:], cache)], dim=1)
    torch.testing.assert_close(full[:, 29:], actual, atol=2e-6, rtol=2e-5)
    assert not torch.equal(fork.layers[0].k[0, :, :29], fork.layers[0].k[1, :, :29])
    with pytest.raises(ValueError):
        arm.decode(ids, cache)


def test_tree_matches_scalar_search_and_ignores_future_descriptors():
    torch.manual_seed(931)
    budget = Budget(page=4, local=8, pages=4, beam=4, width=8)
    keys = unit(torch.randn(1, 1, 152, 8, dtype=torch.float64))
    queries = unit(torch.randn(1, 1, 39, 8, dtype=torch.float64))
    eligible = torch.arange(39)
    index = PageIndex.build(keys, 208, budget, True)
    pages, visits, _ = route("h1", queries, eligible, budget, index, 38)
    for e, q in enumerate(queries[0, 0]):
        cover, offset = [], 0
        for depth in reversed(range(e.bit_length())):
            if e & (1 << depth):
                cover.append((index.base + offset) >> depth)
                offset += 1 << depth

        def priority(node):
            return (-float((index.nodes[0, 0, node] @ q).max()), node)

        frontier = sorted(cover, key=priority)[:budget.beam]
        expected, visited, expanded = [], len(cover), 0
        cap = budget.beam * (max(1, e) - 1).bit_length()
        while frontier and len(expected) < min(e, budget.pages):
            node = frontier.pop(0)
            if node >= index.base:
                expected.append(node - index.base)
            elif expanded < cap:
                expanded += 1
                visited += 2
                frontier = sorted([*frontier, node * 2, node * 2 + 1], key=priority)[:budget.beam]
        expected += [p for p in range(e) if p not in expected][:budget.pages - len(expected)]
        expected += [-1] * (budget.pages - len(expected))
        if e:
            short = PageIndex.build(keys[:, :, :e * budget.page], e * budget.page, budget, True)
            short_pages, *_ = route("h1", q.reshape(1, 1, 1, -1), eligible[e:e + 1], budget, short, e)
            assert short_pages.flatten().tolist() == expected
        assert pages[0, 0, e].tolist() == expected
        assert visits[0, 0, e] == visited


def test_fixed_route_fp64_gradient_against_dense_mask():
    torch.manual_seed(22)
    budget = Budget(page=2, local=3, pages=2)
    positions, eligible = torch.tensor([7, 8]), torch.tensor([2, 3])
    pages = torch.tensor([[[[1, -1], [1, 2]]]])
    ids = selected_tokens(pages, positions, eligible, budget)
    q = torch.randn(1, 1, 2, 3, 4, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 1, 9, 4, dtype=torch.float64, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    actual = sparse_attention(q, k, v, ids)
    mask = (ids[..., None] == torch.arange(9)).any(-2)
    logits = (q @ k.transpose(-1, -2).unsqueeze(2)) / math.sqrt(4)
    ref = logits.masked_fill(~mask[..., None, :], -torch.inf).softmax(-1) @ v.unsqueeze(2)
    torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-12)
    probe = torch.randn_like(ref)
    for a, b in zip(torch.autograd.grad(actual, (q, k, v), probe), torch.autograd.grad(ref, (q, k, v), probe)):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    mass = teacher_mass(q, k, positions, eligible, budget.page)
    assert torch.equal(oracle_pages(mass, eligible, 2).sort(-1).values[0, 0, 0], torch.tensor([0, 1]))
    assert q.grad is None and k.grad is None and v.grad is None
