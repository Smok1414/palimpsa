"""Ordered Window sequence mixer and bounded inference state."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _lag(x: torch.Tensor, width: int) -> torch.Tensor:
    """At position t return the inclusive prefix at t-width, or zero."""
    if x.size(1) <= width:
        return torch.zeros_like(x)
    return F.pad(x[:, :-width], (0, 0, width, 0))


def _read(a: torch.Tensor, b: torch.Tensor, m: torch.Tensor, g: torch.Tensor,
          count: torch.Tensor | int) -> torch.Tensor:
    order = m / count
    return torch.cat((a / count, b / count, g * F.softsign(order)), dim=-1)


def window_summaries(a: torch.Tensor, b: torch.Tensor, width: int,
                     sign: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized suffix of the discrete prefix product, accumulated in FP32/FP64."""
    prefix = torch.cat((a, b), -1).cumsum(1)
    pa, pb = F.pad(prefix[:, :-1], (0, 0, 1, 0)).chunk(2, -1)
    pairs = (pa * b + sign * pb * a).cumsum(1)
    left = _lag(prefix, width)
    left_a, left_b = left.chunk(2, -1)
    sa, sb = (prefix - left).chunk(2, -1)
    sm = pairs - _lag(pairs, width) - left_a * sb - sign * left_b * sa
    return sa, sb, sm


@dataclass
class WindowState:
    events: torch.Tensor  # [B, W, 2r]
    a: torch.Tensor
    b: torch.Tensor
    m: torch.Tensor

    def select(self, rows: torch.Tensor) -> WindowState:
        return WindowState(*(tensor.index_select(0, rows) for tensor in (self.events, self.a, self.b, self.m)))


class OrderedWindow(nn.Module):
    def __init__(self, d: int, r: int, width: int, sign: int):
        super().__init__()
        self.width, self.sign = width, sign
        self.wi = nn.Linear(d, 3 * r, bias=False)
        self.wo = nn.Linear(3 * r, d, bias=False)
        self.observe = None

    def project(self, x: torch.Tensor):
        packed = self.wi(x)
        a, b, g = packed.to(torch.promote_types(packed.dtype, torch.float32)).chunk(3, -1)
        return a.tanh(), b.tanh(), g.sigmoid(), packed.dtype

    def forward(self, x: torch.Tensor, ctx=None, *, seed: bool = False):
        a, b, g, dtype = self.project(x)
        sa, sb, sm = window_summaries(a, b, self.width, self.sign)
        if seed:
            size = min(self.width, a.size(1))
            events = torch.cat((a[:, -size:], b[:, -size:]), -1)
            # Use absolute position modulo width for ring slots even after a long prefill.
            events = F.pad(events, (0, 0, 0, self.width - size)).roll(
                max(0, a.size(1) - self.width) % self.width, dims=1)
            state = WindowState(events, sa[:, -1:].contiguous().clone(), sb[:, -1:].contiguous().clone(),
                                sm[:, -1:].contiguous().clone())
        count = torch.arange(1, a.size(1) + 1, device=x.device).clamp_max(self.width)[None, :, None]
        features = _read(sa, sb, sm, g, count)
        if self.observe is not None:
            self.observe(sm, count, g, features)
        out = self.wo(features.to(dtype))
        return (out, state) if seed else out

    def append(self, x: torch.Tensor, state: WindowState, pos: int) -> torch.Tensor:
        a, b, g, dtype = self.project(x)
        old_a, old_b, m = state.a, state.b, state.m
        slot = state.events[:, pos % self.width:pos % self.width + 1]
        if pos >= self.width:
            ao, bo = slot.chunk(2, -1)
            old_a, old_b = old_a - ao, old_b - bo
            m = m - ao * old_b - self.sign * bo * old_a
        state.m = m + old_a * b + self.sign * old_b * a
        state.a, state.b = old_a + a, old_b + b
        slot.copy_(torch.cat((a, b), -1))
        return self.wo(_read(state.a, state.b, state.m, g, min(pos + 1, self.width)).to(dtype))
