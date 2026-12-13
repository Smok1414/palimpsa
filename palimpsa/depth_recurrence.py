"""Inference-only tied block schedules for the frozen six-layer research checkpoints."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .model import BatchContext, rope_cache
from .symbolic import attend, bucket_lut, match_index, match_len, sym_bias


def schedules(depth):
    native = tuple(range(depth))
    yield "native", 0, 0, 1, native
    for width in (1, 2, 3):
        for start in range(depth - width + 1):
            block = native[start:start + width]
            for passes in (2, 3, 4, 8):
                yield "extra", start, width, passes, native[:start] + block * passes + native[start + width:]
            # Replace a disjoint neighboring group with these same weights at depth L.
            for neighbor in (start - width, start + width):
                if 0 <= neighbor <= depth - width:
                    yield "matched", start, width, 2, native[:neighbor] + block + native[neighbor + width:]


@dataclass
class State:
    owner: object
    ids: torch.Tensor
    layers: list
    position: int
    rope: tuple | None


class FrozenDepth:
    def __init__(self, model, order):
        self.model = model
        self.order = tuple(order)
        self.cfg = model.cfg
        if self.cfg.variant not in ("base", "symA", "symA_rope", "ell_rope"):
            raise ValueError("unsupported research checkpoint")

    def context(self, ids):
        cfg = self.cfg
        rope = rope_cache(ids.size(1), cfg.head_dim, cfg.rope_base, ids.device) if cfg.use_rope else None
        sym = match_index(match_len(ids, n_max=cfg.n_match), cfg.n_heads) if cfg.use_ell else None
        return BatchContext(rope, sym)

    def hidden(self, ids, trace=None):
        ctx = self.context(ids)
        x = self.model.embed(ids)
        for layer in self.order:
            new = self.model.blocks[layer](x, ctx)
            if trace is not None:
                trace.append(torch.stack((new.square().mean().sqrt(),
                    (new-x).norm() / x.norm().clamp_min(1e-12),
                    F.cosine_similarity(x, new, dim=-1).mean())))
            x = new
        return self.model.norm_f(x)

    def head(self, x):
        return F.linear(x, self.model.embed.weight)

    def __call__(self, ids, last_only=False):
        x = self.hidden(ids)
        return self.head(x[:, -1:] if last_only else x)

    def prefill(self, ids, capacity):
        b, length = ids.shape
        if not 1 <= length <= capacity <= 1024:
            raise ValueError("invalid prompt length or cache capacity")
        ctx = self.context(ids)
        layers = []
        x = self.model.embed(ids)
        for layer in self.order:
            block = self.model.blocks[layer]
            att = block.attn
            source = block.norm1(x)
            q, k, v = att.project(source, ctx)
            shape = (b, self.cfg.n_kv_heads, capacity, self.cfg.head_dim)
            keys, values = k.new_empty(shape), v.new_empty(shape)
            keys[:, :, :length] = k
            values[:, :, :length] = v
            logs = F.logsigmoid(att.wf(source).to(torch.promote_types(source.dtype, torch.float32))) if att.wf is not None else None
            table = F.pad(att.b_free, (1, 0)) * self.cfg.ell_scale if att.b_free is not None else None
            bias = sym_bias(logs, table, ctx.sym, length, q.dtype) if self.cfg.use_ell else None
            cumulative = None
            if logs is not None:
                cumulative = logs.new_empty(b, self.cfg.n_heads, capacity)
                cumulative[:, :, :length] = logs.transpose(1, 2).cumsum(-1)
            layers.append((keys, values, cumulative))
            k, v = att.expand_kv(k, v)
            y = x + att.wo(attend(q, k, v, bias).transpose(1, 2).reshape(b, length, -1))
            x = y + block.mlp(block.norm2(y))
        tokens = ids.new_empty(b, capacity)
        tokens[:, :length] = ids
        rope = rope_cache(capacity, self.cfg.head_dim, self.cfg.rope_base, ids.device) if self.cfg.use_rope else None
        return self.head(self.model.norm_f(x[:, -1:])), State(self, tokens, layers, length, rope)

    def append(self, token, state):
        pos = state.position
        if state.owner is not self or token.shape != (state.ids.size(0), 1) or pos >= state.ids.size(1):
            raise ValueError("cache mismatch or capacity exceeded")
        state.ids[:, pos:pos+1] = token
        ctx = BatchContext(tuple(t[pos:pos+1] for t in state.rope) if state.rope else None, None)
        buckets = None
        if self.cfg.use_ell:
            # For key j compare the current suffix with the suffix ending at j-1.
            ids = state.ids[:, :pos+1]
            lengths = torch.zeros_like(ids)
            alive = torch.ones_like(ids, dtype=torch.bool)
            for lag in range(min(self.cfg.n_match, pos)):
                alive[:, :lag+1] = False
                alive[:, lag+1:] &= ids[:, :pos-lag] == ids[:, pos-lag:pos-lag+1]
                lengths += alive
            buckets = bucket_lut(ids.device)[lengths].long()
        x = self.model.embed(token)
        for layer, (keys, values, cumulative) in zip(self.order, state.layers):
            block = self.model.blocks[layer]
            att = block.attn
            source = block.norm1(x)
            q, k, v = att.project(source, ctx)
            keys[:, :, pos:pos+1] = k
            values[:, :, pos:pos+1] = v
            bias = None
            if buckets is not None:
                table = F.pad(att.b_free, (1, 0)) * self.cfg.ell_scale
                bias = table[:, buckets].permute(1, 0, 2).unsqueeze(2)
            if cumulative is not None:
                cumulative[:, :, pos] = cumulative[:, :, pos-1] + F.logsigmoid(att.wf(source[:, 0]).to(cumulative.dtype))
                bias = bias + (cumulative[:, :, pos:pos+1] - cumulative[:, :, :pos+1]).unsqueeze(2)
            k, v = att.expand_kv(keys[:, :, :pos+1], values[:, :, :pos+1])
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            y = x + att.wo(out.transpose(1, 2).reshape(token.size(0), 1, -1))
            x = y + block.mlp(block.norm2(y))
        state.position += 1
        return self.head(self.model.norm_f(x))

