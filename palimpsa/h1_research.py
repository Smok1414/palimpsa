"""Frozen Base research path for causal dyadic page routing."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import torch
import torch.nn.functional as F

from .cached import KVState, _precision
from .model import BatchContext, apply_rope, rope_cache

MODES = ("dense", "local", "static", "flat", "h1", "oracle")


@dataclass(frozen=True)
class Budget:
    page: int = 32
    local: int = 128
    pages: int = 4
    beam: int = 4
    width: int = 32
    tile: int = 256


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-8)


def representatives(x):
    """Use fixed candidate order for deterministic ties during build and append."""
    mean = x.mean(-2, keepdim=True)
    first = (x @ mean.transpose(-1, -2)).argmax(-2, keepdim=True)
    first = x.gather(-2, first.expand(*first.shape[:-1], x.size(-1)))
    second = (x @ first.transpose(-1, -2)).argmin(-2, keepdim=True)
    second = x.gather(-2, second.expand(*second.shape[:-1], x.size(-1)))
    return torch.cat((first, second), dim=-2)


@dataclass
class PageIndex:
    nodes: torch.Tensor  # [batch, KV group, heap node, representative, channel]
    pending: torch.Tensor
    base: int

    @classmethod
    def build(cls, keys, capacity, budget, tree):
        b, g, length, width = keys.shape
        base = 1 << (max(1, ceil(capacity / budget.page)) - 1).bit_length()
        closed = length // budget.page
        nodes = keys.new_zeros(b, g, 2 * base, 2, width)
        if closed:
            leaves = keys[:, :, :closed * budget.page].reshape(b, g, closed, budget.page, width)
            nodes[:, :, base:base + closed] = representatives(leaves)
        if tree:
            first = base
            while closed >= 2:
                closed //= 2
                children = nodes[:, :, first:first + 2 * closed].flatten(-3, -2)
                nodes[:, :, first // 2:first // 2 + closed] = representatives(
                    children.reshape(b, g, closed, 4, width))
                first //= 2
        pending = keys.new_empty(b, g, budget.page, width)
        tail = length % budget.page
        pending[:, :, :tail].copy_(keys[:, :, length - tail:])
        return cls(nodes, pending, base)

    def append(self, key, pos, budget, tree):
        slot = pos % budget.page
        self.pending[:, :, slot:slot + 1].copy_(key)
        if slot + 1 == budget.page:
            node = self.base + pos // budget.page
            self.nodes[:, :, node] = representatives(self.pending)
            while tree and node > 1 and node % 2:
                self.nodes[:, :, node // 2] = representatives(self.nodes[:, :, node - 1:node + 1].flatten(-3, -2))
                node //= 2

    def select(self, rows):
        return PageIndex(self.nodes.index_select(0, rows), self.pending.index_select(0, rows), self.base)


def best(ids, scores, count):
    """Descending scores with lower IDs first on ties, including CUDA."""
    order = ids.argsort(dim=-1, stable=True)
    ids, scores = ids.gather(-1, order), scores.gather(-1, order)
    order = scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
    return ids.gather(-1, order), scores.gather(-1, order)


def static_pages(eligible, budget):
    rank = torch.arange(budget.pages, device=eligible.device)
    count = eligible[..., None].clamp(1, budget.pages)
    stratified = (2 * rank + 1) * eligible[..., None] // (2 * count)
    return stratified.masked_fill(rank >= eligible[..., None], -1)


def tree_pages(query, eligible, index, budget, max_pages):
    """Best-first bounded beam over the disjoint dyadic cover of each prefix."""
    b, g, length, _ = query.shape
    batch = torch.arange(b, device=query.device)[:, None, None, None]
    group = torch.arange(g, device=query.device)[None, :, None, None]
    levels = torch.arange(max_pages.bit_length(), device=query.device)
    bits = eligible[:, None] >> levels
    roots = ((index.base >> levels) + ((bits >> 1) << 1)).masked_fill(bits % 2 == 0, 0)
    roots = roots.expand(b, g, length, -1)

    def score(ids):
        reps = index.nodes[batch, group, ids]
        logits = (reps @ query[..., None, :, None]).squeeze(-1).amax(-1)
        return logits.masked_fill(ids == 0, -torch.inf)

    visits = roots.ne(0).sum(-1)
    frontier = F.pad(roots, (0, max(0, budget.beam - roots.size(-1))))
    ids, scores = best(frontier, score(frontier), budget.beam)
    result = torch.full((*ids.shape[:-1], budget.pages), -1, device=query.device, dtype=torch.long)
    count = torch.zeros_like(visits)
    expanded = torch.zeros_like(visits)
    maximum = budget.beam * (max_pages - 1).bit_length()
    row_limit = budget.beam * (eligible[:, None] > (1 << levels)).sum(-1)
    slots = torch.arange(budget.pages, device=query.device)
    child_offset = torch.arange(2, device=query.device)
    for _ in range(maximum + budget.pages):
        valid = (count[..., None] < eligible.clamp_max(budget.pages)[..., None]) & (
            (ids >= index.base) | ((ids > 0) & (expanded[..., None] < row_limit[..., None])))
        choice = valid.to(torch.int32).argmax(-1, keepdim=True)
        node = ids.gather(-1, choice).squeeze(-1).masked_fill(~valid.any(-1), 0)
        leaf = node >= index.base
        split = (node > 0) & ~leaf
        result = torch.where(leaf[..., None] & (slots == count[..., None]), node[..., None] - index.base, result)
        count = count + leaf
        expanded = expanded + split
        visits = visits + 2 * split
        children = (2 * node[..., None] + child_offset).masked_fill(~split[..., None], 0)
        ids = ids.scatter(-1, choice, 0)
        scores = scores.scatter(-1, choice, -torch.inf)
        ids, scores = best(torch.cat((ids, children), -1), torch.cat((scores, score(children)), -1), budget.beam)

    # A fixed deterministic fill keeps the real remote-token budget matched.
    candidates = torch.arange(2 * budget.pages, device=query.device)
    available = (candidates < eligible[..., None]) & ~(result[..., None] == candidates).any(-2)
    fill = torch.where(available, candidates, index.base).sort(-1).values
    fallback = fill.gather(-1, (slots - count[..., None]).clamp_min(0))
    final = torch.where(result >= 0, result, fallback.masked_fill(fallback == index.base, -1))
    return final, visits, eligible.clamp_max(budget.pages) - count


def teacher_mass(q, k, positions, eligible, page):
    """Sum dense probability within remote pages, keeping individual Q heads."""
    dtype = torch.promote_types(q.dtype, torch.float32)
    target = torch.arange(k.size(-2), device=k.device)
    b, g, length, heads, dim = q.shape
    logits = q.to(dtype).flatten(2, 3) @ k.to(dtype).transpose(-1, -2)
    logits = logits.view(b, g, length, heads, -1) * dim**-0.5
    weights = logits.masked_fill(target > positions[:, None, None], -torch.inf).softmax(-1)
    closed = k.size(-2) // page
    mass = weights[..., :closed * page].unflatten(-1, (closed, page)).sum(-1)
    return mass.masked_fill(torch.arange(closed, device=k.device) >= eligible[:, None, None], 0)


def oracle_pages(mass, eligible, pages):
    scores = mass.sum(-2)
    order = scores.argsort(dim=-1, descending=True, stable=True)[..., :pages]
    order = F.pad(order, (0, pages - order.size(-1)), value=-1)
    return order.masked_fill(torch.arange(pages, device=mass.device) >= eligible[..., None], -1)


def route(mode, query, eligible, budget, index, max_pages, mass=None):
    shape = query.shape[:-1]
    if mode == "local" or max_pages == 0:
        return (torch.empty((*shape, 0), dtype=torch.long, device=query.device), None, None)
    if mode == "static":
        return static_pages(eligible, budget).expand(*shape, -1), None, None
    if mode == "flat":
        reps = index.nodes[:, :, index.base:index.base + max_pages].flatten(-3, -2)
        logits = (query @ reps.transpose(-1, -2)).unflatten(-1, (max_pages, 2)).amax(-1)
        pages = torch.arange(max_pages, device=query.device)
        scores = logits.masked_fill(pages >= eligible[..., None], -torch.inf)
        order = scores.argsort(dim=-1, descending=True, stable=True)[..., :budget.pages]
        order = F.pad(order, (0, budget.pages - order.size(-1)), value=-1)
        order = order.masked_fill(torch.arange(budget.pages, device=query.device) >= eligible[..., None], -1)
        return order, eligible.expand(shape), None
    if mode == "h1":
        return tree_pages(query, eligible, index, budget, max_pages)
    if mode == "oracle" and mass is not None:
        return oracle_pages(mass, eligible, budget.pages), None, None
    raise ValueError(f"invalid sparse route: {mode}")


def selected_tokens(pages, positions, eligible, budget):
    size = budget.local + budget.page - 1
    remote = pages[..., None] * budget.page + torch.arange(budget.page, device=positions.device)
    local = positions[:, None] - torch.arange(size - 1, -1, -1, device=positions.device)
    local = local.masked_fill(local < eligible[:, None] * budget.page, -1)
    return torch.cat((remote.flatten(-2), local.expand(*pages.shape[:-1], size)), -1)


def sparse_attention(q, k, v, ids):
    b, g, length, heads, dim = q.shape
    batch = torch.arange(b, device=q.device)[:, None, None, None]
    group = torch.arange(g, device=q.device)[None, :, None, None]
    safe = ids.clamp_min(0)
    keys, values = k[batch, group, safe], v[batch, group, safe]
    logits = q @ keys.transpose(-1, -2)
    dtype = torch.promote_types(logits.dtype, torch.float32)
    weights = (logits.to(dtype) * dim**-0.5).masked_fill(ids[..., None, :] < 0, -torch.inf).softmax(-1)
    return weights.to(v.dtype) @ values


@dataclass
class FrozenCache:
    owner: object
    layers: list[KVState]
    rope: tuple[torch.Tensor, torch.Tensor]
    position: int
    index: PageIndex | None
    dtype: torch.dtype
    valid: bool = True

    def select(self, rows):
        if not self.valid or rows.ndim != 1 or not rows.numel():
            raise ValueError("cache selection requires a live cache and nonempty row indices")
        return FrozenCache(self.owner, [state.select(rows) for state in self.layers], self.rope, self.position,
                           None if self.index is None else self.index.select(rows), self.dtype)


class FrozenGQA:
    """One research attention edit; reuse Base projections, blocks and tied output."""

    def __init__(self, model, mode, budget=Budget(), layer=None):
        if model.cfg.variant != "base" or not model.cfg.supports_cache or mode not in MODES:
            raise ValueError("frozen screen requires plain Base with SDPA and a known mode")
        if min(budget.page, budget.local, budget.pages, budget.beam, budget.width, budget.tile) < 1:
            raise ValueError("routing budgets must be positive")
        if budget.width > model.cfg.head_dim:
            raise ValueError("routing channels exceed head dimension")
        self.model = model.eval().requires_grad_(False)
        self.mode, self.budget = mode, budget
        self.layer = len(model.blocks) // 2 if layer is None else layer
        if not 0 <= self.layer < len(model.blocks):
            raise ValueError("routed layer is out of range")

    def project(self, block, source, ctx, routed):
        attn = block.attn
        if not routed or self.mode not in ("flat", "h1"):
            return *attn.project(source, ctx), None, None
        b, length, _ = source.shape
        cfg = self.model.cfg
        plain_q = attn.q_norm(attn.wq(source).view(b, length, cfg.n_heads, cfg.head_dim))
        plain_k = attn.k_norm(attn.wk(source).view(b, length, cfg.n_kv_heads, cfg.head_dim))
        v = attn.wv(source).view_as(plain_k).transpose(1, 2)
        q = apply_rope(plain_q, *ctx.rope).transpose(1, 2).contiguous()
        k = apply_rope(plain_k, *ctx.rope).transpose(1, 2)
        dtype = torch.promote_types(q.dtype, torch.float32)
        width = self.budget.width
        rq = plain_q[..., :width].to(dtype).unflatten(2, (cfg.n_kv_heads, -1)).mean(-2).transpose(1, 2)
        rk = plain_k[..., :width].to(dtype).transpose(1, 2)
        return q, k, v, unit(rq), unit(rk)

    def attend(self, block, q, k, v, rq, index, start, observe, routed, trace):
        if not routed or (self.mode == "dense" and observe is None):
            ek, ev = block.attn.expand_kv(k, v)
            return F.scaled_dot_product_attention(q, ek, ev, is_causal=start == 0 and q.size(-2) > 1)
        b, groups, _, dim = k.shape
        length = q.size(-2)
        q_grouped = q.reshape(b, groups, -1, length, dim).transpose(2, 3)
        budget = self.budget
        outputs = []
        for left in range(0, length, budget.tile):
            right = min(left + budget.tile, length)
            positions = torch.arange(start + left, start + right, device=q.device)
            eligible = ((positions + 1 - budget.local) // budget.page).clamp_min(0)
            max_pages = max(0, (start + right - budget.local) // budget.page)
            tile = q_grouped[:, :, left:right]
            probe = getattr(observe, "position", None)
            inspect = observe is not None and (probe is None or start + left <= probe < start + right)
            # The teacher reads only through the last query in the tile, then masks per query.
            single = inspect and probe is not None and self.mode != "oracle"
            target = slice(probe - start - left, probe - start - left + 1) if single else slice(None)
            observed_end = probe + 1 if single else start + right
            mass = (teacher_mass(tile, k[:, :, :start + right], positions, eligible, budget.page)
                    if self.mode == "oracle" and (inspect or max_pages) else None)
            if inspect and mass is None:
                mass = teacher_mass(tile[:, :, target], k[:, :, :observed_end], positions[target], eligible[target],
                                    budget.page)
            if self.mode == "dense":
                if inspect:
                    observe(mass, None, eligible[target], positions[target], None, None)
                continue
            query = tile[..., 0, :] if rq is None else rq[:, :, left:right]
            pages, visits, shortfall = route(self.mode, query, eligible, budget, index, max_pages, mass)
            if trace is not None:
                trace(start + left, start + right, pages)
            if inspect:
                observe(mass, pages[:, :, target], eligible[target], positions[target],
                        None if visits is None else visits[:, :, target],
                        None if shortfall is None else shortfall[:, :, target])
            ids = selected_tokens(pages, positions, eligible, budget)
            outputs.append(sparse_attention(tile, k, v, ids))
        if self.mode == "dense":
            ek, ev = block.attn.expand_kv(k, v)
            return F.scaled_dot_product_attention(q, ek, ev, is_causal=start == 0 and q.size(-2) > 1)
        return torch.cat(outputs, dim=2).transpose(2, 3).reshape_as(q)

    def _forward(self, ids, rope, capacity=None, cache=None, observe=None, trace=None):
        start = 0 if cache is None else cache.position
        end = start + ids.size(1)
        ctx = BatchContext(tuple(t[start:end] for t in rope), None)
        x = self.model.embed(ids)
        layers = []
        index = None if cache is None else cache.index
        for i, block in enumerate(self.model.blocks):
            routed = i == self.layer
            q, k, v, rq, rk = self.project(block, block.norm1(x), ctx, routed)
            if cache is not None:
                state = cache.layers[i]
                state.k[:, :, start:end].copy_(k)
                state.v[:, :, start:end].copy_(v)
                k, v = state.k[:, :, :end], state.v[:, :, :end]
                if rk is not None:
                    index.append(rk, start, self.budget, self.mode == "h1")
            else:
                if capacity is not None:
                    shape = (*k.shape[:2], capacity, k.size(-1))
                    state = KVState(k.new_empty(shape), v.new_empty(shape))
                    state.k[:, :, :end].copy_(k)
                    state.v[:, :, :end].copy_(v)
                    layers.append(state)
                if rk is not None:
                    index = PageIndex.build(rk.detach(), capacity or end, self.budget, self.mode == "h1")
            context = self.attend(block, q, k, v, rq, index, start, observe, routed, trace)
            x = x + block.attn.wo(context.transpose(1, 2).reshape(*ids.shape, -1))
            x = x + block.mlp(block.norm2(x))
        if cache is not None:
            cache.position = end
        return x, None if capacity is None else FrozenCache(self, layers, rope, end, index, _precision(self.model, ids))

    def logits(self, hidden):
        return F.linear(self.model.norm_f(hidden), self.model.embed.weight)

    def full(self, ids, observe=None, *, trace=None):
        cfg = self.model.cfg
        rope = rope_cache(ids.size(1), cfg.head_dim, cfg.rope_base, ids.device)
        return self._forward(ids, rope, observe=observe, trace=trace)[0]

    @torch.no_grad()
    def prefill(self, ids, capacity, *, last_only=True):
        if ids.ndim != 2 or not ids.size(0) or not 0 < ids.size(1) <= capacity:
            raise ValueError("prefill requires nonempty [batch, length] within capacity")
        cfg = self.model.cfg
        rope = rope_cache(capacity, cfg.head_dim, cfg.rope_base, ids.device)
        x, cache = self._forward(ids, rope, capacity)
        return self.logits(x[:, -1:] if last_only else x), cache

    @torch.no_grad()
    def decode(self, ids, cache, *, trace=None):
        if (cache.owner is not self or not cache.valid or ids.ndim != 2 or not ids.size(1)
                or ids.size(0) != cache.layers[0].k.size(0) or ids.device != cache.rope[0].device
                or cache.dtype != _precision(self.model, ids)
                or cache.position + ids.size(1) > cache.rope[0].size(0)):
            raise ValueError("append does not match a live cache and its capacity")
        cache.valid = False
        outputs = []
        for token in ids.split(1, dim=1):
            outputs.append(self.logits(self._forward(token, cache.rope, cache=cache, trace=trace)[0]))
        cache.valid = True
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
