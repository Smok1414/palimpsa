"""Compact causal inference for plain Base and the two Ordered Window variants."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import BatchContext, rope_cache
from .ordered_windows import OrderedWindow, WindowState


@dataclass
class KVState:
    k: torch.Tensor
    v: torch.Tensor

    def select(self, rows: torch.Tensor) -> KVState:
        return KVState(self.k.index_select(0, rows), self.v.index_select(0, rows))


@dataclass
class RequestCache:
    owner: object
    layers: list[WindowState | KVState]
    rope: tuple[torch.Tensor, torch.Tensor]
    position: int
    capacity: int
    batch: int
    dtype: torch.dtype
    valid: bool = True

    def select(self, rows: torch.Tensor) -> RequestCache:
        """Fork or reorder rows from a single length bucket. Duplicate rows are independent."""
        if not self.valid or rows.ndim != 1 or rows.numel() == 0:
            raise ValueError("cache selection requires a live cache and non-empty row indices")
        return RequestCache(self.owner, [layer.select(rows) for layer in self.layers],
                            self.rope, self.position, self.capacity, rows.numel(), self.dtype)


def _precision(model, idx: torch.Tensor) -> torch.dtype:
    device_type = idx.device.type
    if torch.is_autocast_enabled(device_type) and model.embed.weight.dtype != torch.float64:
        return torch.get_autocast_dtype(device_type)
    return model.embed.weight.dtype


@torch.no_grad()
def prefill(model, idx: torch.Tensor, capacity: int, last_only: bool):
    if not model.cfg.supports_cache:
        raise ValueError("cached inference requires plain Base or Ordered Windows with SDPA")
    if idx.ndim != 2 or not idx.size(0) or not 1 <= idx.size(1) <= capacity <= 1024:
        raise ValueError("expected non-empty [batch, length] within cache capacity [1, 1024]")
    cfg = model.cfg
    b, length = idx.shape
    rope = rope_cache(capacity, cfg.head_dim, cfg.rope_base, idx.device)
    ctx = BatchContext(tuple(t[:length] for t in rope), None)
    layers = []
    x = model.embed(idx)
    for block in model.blocks:
        source = block.norm1(x)
        mixer = block.attn
        if isinstance(mixer, OrderedWindow):
            out, state = mixer(source, seed=True)
        else:
            q, k, v = mixer.project(source, ctx)
            shape = (b, cfg.n_kv_heads, capacity, cfg.head_dim)
            state = KVState(k.new_empty(shape), v.new_empty(shape))
            state.k[:, :, :length].copy_(k)
            state.v[:, :, :length].copy_(v)
            k, v = mixer.expand_kv(k, v)
            context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = mixer.wo(context.transpose(1, 2).reshape(b, length, -1))
        layers.append(state)
        y = x + out
        x = y + block.mlp(block.norm2(y))
    out = model.norm_f(x[:, -1:] if last_only else x)
    return F.linear(out, model.embed.weight), RequestCache(
        model, layers, rope, length, capacity, b, _precision(model, idx))


def prefill_buckets(model, idx: torch.Tensor, lengths: list[int], *, capacity: int = 1024,
                   last_only: bool = True):
    """Prefill right-padded requests, returning (original row IDs, logits, cache) per length."""
    if idx.ndim != 2 or len(lengths) != idx.size(0) or not lengths:
        raise ValueError("one unpadded length is required for each prompt row")
    groups: dict[int, list[int]] = {}
    for i, length in enumerate(lengths):
        if not 1 <= length <= min(idx.size(1), capacity):
            raise ValueError("prompt length exceeds the input or cache capacity")
        groups.setdefault(length, []).append(i)
    result = []
    for length, indices in groups.items():
        rows = torch.tensor(indices, device=idx.device, dtype=torch.long)
        logits, cache = prefill(model, idx[:, :length].index_select(0, rows), capacity, last_only)
        result.append((rows, logits, cache))
    return result


def _decode_one(model, idx: torch.Tensor, cache: RequestCache) -> torch.Tensor:
    pos = cache.position
    ctx = BatchContext(tuple(t[pos:pos + 1] for t in cache.rope), None)
    x = model.embed(idx)
    for block, state in zip(model.blocks, cache.layers):
        source = block.norm1(x)
        mixer = block.attn
        if isinstance(state, WindowState):
            out = mixer.append(source, state, pos)
        else:
            q, k, v = mixer.project(source, ctx)
            state.k[:, :, pos:pos + 1].copy_(k)
            state.v[:, :, pos:pos + 1].copy_(v)
            k, v = mixer.expand_kv(state.k[:, :, :pos + 1], state.v[:, :, :pos + 1])
            # With one query the entire stored prefix is eligible.
            context = F.scaled_dot_product_attention(q, k, v)
            out = mixer.wo(context.transpose(1, 2).reshape(cache.batch, 1, -1))
        y = x + out
        x = y + block.mlp(block.norm2(y))
    logits = F.linear(model.norm_f(x), model.embed.weight)
    cache.position += 1
    return logits


@torch.no_grad()
def decode(model, idx: torch.Tensor, cache: RequestCache) -> torch.Tensor:
    if (cache.owner is not model or not cache.valid or cache.rope[0].device != idx.device
            or cache.dtype != _precision(model, idx)):
        raise ValueError("cache is invalid or belongs to another model, device or precision mode")
    if idx.ndim != 2 or idx.size(0) != cache.batch or cache.position + idx.size(1) > cache.capacity:
        raise ValueError("append shape or capacity does not match request cache")
    length = idx.size(1)
    if not length:
        return torch.empty((cache.batch, 0, model.cfg.vocab), device=idx.device, dtype=cache.dtype)
    cache.valid = False
    if length == 1:
        out = _decode_one(model, idx, cache)
    else:
        out = torch.cat([_decode_one(model, idx[:, t:t + 1], cache) for t in range(length)], dim=1)
    cache.valid = True
    return out
