"""Sample exact Ordered Window state and adjoints without changing its forward."""
from __future__ import annotations

from functools import partial
import math

import torch

from .ordered_windows import OrderedWindow


class OWTelemetry:
    def __init__(self, model, loss_scale):
        self.rows = {}
        self.loss_scale = loss_scale
        self.mixers = [(i, b.attn) for i, b in enumerate(model.blocks, 1)
                       if isinstance(b.attn, OrderedWindow)]

    def __enter__(self):
        for i, mixer in self.mixers:
            mixer.observe = partial(self.sample, i)
        return self

    def __exit__(self, *_):
        for _, mixer in self.mixers:
            mixer.observe = None

    def sample(self, i, raw, count, gate, features):
        with torch.no_grad():
            z = (raw.detach()[:, ::8] / count[:, ::8]).abs()
            g = gate.detach()[:, ::8]
            pair = features.detach()[:, ::8].chunk(3, -1)[2]
            self.rows[i] = {
                "order_abs_p99": torch.quantile(z.flatten().float(), .99),
                "softsign_saturation_fraction": (z >= 9).float().mean(),
                "nonfinite_fraction": (~z.isfinite()).float().mean(),
                "gate_mean": g.mean(),
                "pair_rms": pair.float().square().mean().sqrt(),
            }
        if features.requires_grad:
            features.register_hook(partial(self.adjoint, i))
            raw.register_hook(partial(self.order_adjoint, i))

    def adjoint(self, i, grad):
        first, second, pair = grad.detach().float().chunk(3, -1)
        scale = self.loss_scale
        self.rows[i]["mean_lanes_grad_rms"] = ((first.square().mean() + second.square().mean()) / 2).sqrt() / scale
        self.rows[i]["pair_grad_rms"] = pair.square().mean().sqrt() / scale

    def order_adjoint(self, i, grad):
        self.rows[i]["raw_pair_sum_grad_rms"] = grad.detach().float().square().mean().sqrt() / self.loss_scale

    def report(self):
        data = {str(i): {name: value.item() for name, value in row.items()} for i, row in self.rows.items()}
        return {i: {name: value if math.isfinite(value) else None for name, value in row.items()}
                for i, row in data.items()}
