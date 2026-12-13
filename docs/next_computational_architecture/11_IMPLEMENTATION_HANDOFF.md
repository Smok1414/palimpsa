# Implementation handoff

The implemented decoder, compatibility checks and local RTX 2050 measurements are recorded in the [implementation and profile report](12_IMPLEMENTATION_AND_PROFILE.md). The CPU reference below remains the independent design oracle.

The first deliverable for a future implementation is an isolated Ordered Window mixer and equivalent cached Base path. The two mixer modes differ only by the sign in the pair term. Configuration counts cover ordinary Base, the signed lead, its identical-shape twin, and the historical 10M GQA-7 rival. Use the [math](05_MATHEMATICAL_SPECIFICATION.md) as the functional contract and the [blueprint](06_IMPLEMENTATION_BLUEPRINT.md) for integration. Freeze the candidate geometry and a benchmark manifest before any paired profile. Each later GPU or training stage follows the repository's approval and quota rules.

The recorded CPU run passed 59 checks. The largest FP64 full-decoder error across forward, gradients and cached execution was about $1.11\times10^{-16}$. At context 1,024 in the synthetic FP32 state stress, maximum absolute feature error was $4.45\times10^{-4}$ for the scan and $2.37\times10^{-4}$ for the ring. This cancellation result sets a concrete target for a block-local fallback if CUDA or ranked-logit checks are sensitive. The FP32 stress covers the mixer in isolation and the full decoder is a tiny FP64 model. [Results](validation.json)

## Reproduce the CPU results

From the project root, extract the single Python block in this file into stdin. This process uses CPU tensors and meta parameters. It computes a small differentiable forward and its gradients, with no optimization or data-loading loop. JSON is printed to stdout. The recorded run's output is [validation.json](validation.json).

```powershell
rtk proxy pwsh -NoProfile -Command '$p = Get-Content -Raw -Encoding utf8 docs/next_computational_architecture/11_IMPLEMENTATION_HANDOFF.md; [regex]::Match($p, "(?ms)^\x60{3}python\r?\n(.*?)^\x60{3}").Groups[1].Value | & C:/Python314/python.exe -B -'
```

```python
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.manual_seed(20261130)
torch.set_default_dtype(torch.float64)
results = {}


def compare(name, actual, expected, tolerance):
    assert actual.shape == expected.shape, name
    assert torch.isfinite(actual).all(), name
    error = (actual - expected).abs().max().item()
    assert error <= tolerance, (name, error, tolerance)
    results[name] = dict(status="pass", max_abs=error, tolerance=tolerance)


def prepend_zero(x):
    return torch.cat((torch.zeros_like(x[:, :1]), x), dim=1)


def feature(a, b, m, g, n):
    order = m / n
    return torch.cat((a / n, b / n, g * (order / (1 + order.abs()))), dim=-1)


def scanned(a, b, g, width, sigma):
    p, q = prepend_zero(torch.cat((a, b), dim=-1).cumsum(1)).chunk(2, dim=-1)
    r = prepend_zero((p[:, :-1] * b + sigma * q[:, :-1] * a).cumsum(1))
    t = torch.arange(1, a.size(1) + 1)
    k = (t - width).clamp_min(0)
    sa, sb = p[:, 1:] - p[:, k], q[:, 1:] - q[:, k]
    m = r[:, 1:] - r[:, k] - p[:, k] * sb - sigma * q[:, k] * sa
    n = (t - k)[None, :, None].to(a)
    return feature(sa, sb, m, g, n), (sa[:, -1], sb[:, -1], m[:, -1])


def direct(a, b, g, width, sigma):
    rows = []
    for t in range(a.size(1)):
        u, v = a[:, max(0, t + 1 - width):t + 1], b[:, max(0, t + 1 - width):t + 1]
        n = u.size(1)
        i, j = torch.triu_indices(n, n, offset=1)
        pairs = (u[:, i] * v[:, j] + sigma * v[:, i] * u[:, j]).sum(1)
        rows.append(feature(u.sum(1), v.sum(1), pairs, g[:, t], a.new_tensor(n)))
    return torch.stack(rows, dim=1)


class Ring:
    def __init__(self, a, b, width, summary, sigma):
        self.width, self.sigma = width, sigma
        self.a = a.new_zeros(a.size(0), width, a.size(-1))
        self.b = torch.zeros_like(self.a)
        self.count = min(width, a.size(1))
        self.a[:, :self.count] = a[:, -width:]
        self.b[:, :self.count] = b[:, -width:]
        self.sa, self.sb, self.m = (v.clone() for v in summary)
        self.cursor = self.count % width

    def add(self, a, b, g):
        if self.count == self.width:
            ao, bo = self.a[:, self.cursor], self.b[:, self.cursor]
            self.sa = self.sa - ao
            self.sb = self.sb - bo
            self.m = self.m - ao * self.sb - self.sigma * bo * self.sa
        else:
            self.count += 1
        self.m = self.m + self.sa * b + self.sigma * self.sb * a
        self.sa, self.sb = self.sa + a, self.sb + b
        self.a[:, self.cursor], self.b[:, self.cursor] = a, b
        self.cursor = (self.cursor + 1) % self.width
        return feature(self.sa, self.sb, self.m, g, a.new_tensor(self.count))


def scan_from_logit(z, width, sigma):
    a, b, gate = z.chunk(3, dim=-1)
    return scanned(a.tanh(), b.tanh(), gate.sigmoid(), width, sigma)[0]


for sigma in (-1, 1):
    for width in (1, 4, 16):
        z = torch.randn(2, 9, 6, requires_grad=True)
        a, b, gate = z.chunk(3, dim=-1)
        actual = scan_from_logit(z, width, sigma)
        expected = direct(a.tanh(), b.tanh(), gate.sigmoid(), width, sigma)
        compare(f"oracle_{sigma}_{width}", actual, expected, 2e-13)
        upstream = torch.randn_like(actual)
        got = torch.autograd.grad(actual, z, upstream, retain_graph=True)[0]
        want = torch.autograd.grad(expected, z, upstream)[0]
        compare(f"gradient_oracle_{sigma}_{width}", got, want, 2e-13)
    small = torch.randn(1, 6, 6, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: scan_from_logit(x, 3, sigma), small)
    results[f"finite_difference_gradcheck_{sigma}"] = dict(status="pass")

    width = 4
    a = torch.randn(1, 9, 2).tanh().requires_grad_()
    b = torch.randn(1, 9, 2).tanh().requires_grad_()
    g = torch.randn_like(a).sigmoid().requires_grad_()
    output, (_, _, m) = scanned(a, b, g, width, sigma)
    upstream = torch.randn_like(output[:, -1])
    ga, gb, gg = torch.autograd.grad(output[:, -1], (a, b, g), upstream)
    eta_a, eta_b, eta_c = upstream.chunk(3, dim=-1)
    z = m / width
    mu = eta_c * g[:, -1] / (width * (1 + z.abs()).square())
    expect_a, expect_b, expect_g = (torch.zeros_like(v) for v in (a, b, g))
    for i in range(a.size(1) - width, a.size(1)):
        start = a.size(1) - width
        expect_a[:, i] = eta_a / width + mu * (b[:, i + 1:].sum(1) + sigma * b[:, start:i].sum(1))
        expect_b[:, i] = eta_b / width + mu * (a[:, start:i].sum(1) + sigma * a[:, i + 1:].sum(1))
    expect_g[:, -1] = eta_c * z / (1 + z.abs())
    compare(f"analytic_window_vjp_{sigma}", torch.cat((ga, gb, gg), -1),
            torch.cat((expect_a, expect_b, expect_g), -1), 2e-13)

    with torch.no_grad():
        old_a, old_b = a.clone(), b.clone()
        old_a[:, :-width].neg_()
        old_b[:, :-width].neg_()
        altered = scanned(old_a, old_b, g, width, sigma)[0]
        compare(f"expired_source_isolation_{sigma}", altered[:, -1], output[:, -1], 2e-13)

# Appending the same neutral record makes the query/gate identical.
pairs = torch.tensor([[[1., 0.], [0., 1.], [0., 0.]],
                      [[0., 1.], [1., 0.], [0., 0.]]])
a, b = pairs.split(1, dim=-1)
g = torch.full_like(a, 0.5)
signed = scanned(a, b, g, 128, -1)[0][:, -1, -1]
symmetric = scanned(a, b, g, 128, 1)[0][:, -1, -1]
compare("signed_reversal", signed, torch.tensor([1., -1.]) / 8, 0)
compare("symmetric_reversal", symmetric, torch.tensor([1., 1.]) / 8, 0)

a = torch.tensor([[[1.], [0.], [0.], [1.], [0.]],
                  [[0.], [1.], [1.], [0.], [0.]]])
b = 1 - a
b[:, -1] = 0
out = scanned(a, b, torch.full_like(a, 0.5), 128, -1)[0][:, -1]
compare("collision_abba_baab", out[0], out[1], 0)

# Stress true context size, including a high-magnitude prefix followed by
# a nearly canceling tail. The oracle uses promoted quantized source values.
for sigma in (-1, 1):
    ab = torch.rand(3, 1024, 8, dtype=torch.float32) * 2 - 1
    a, b = ab.chunk(2, dim=-1)
    a[1, :448] = 1
    b[1, 448:896] = 1
    a[1, 896:] *= 0.001
    b[1, 896:] *= 0.001
    a[2].fill_(0.9999)
    b[2].fill_(0.9998)
    g = torch.full_like(a, 0.73)
    width = 128
    prefix = 83
    expected = direct(a.double(), b.double(), g.double(), width, sigma)
    forward = scanned(a, b, g, width, sigma)[0]
    head, summary = scanned(a[:, :prefix], b[:, :prefix], g[:, :prefix], width, sigma)
    ring = Ring(a[:, :prefix], b[:, :prefix], width, summary, sigma)
    tail = torch.stack([ring.add(a[:, t], b[:, t], g[:, t])
                        for t in range(prefix, a.size(1))], dim=1)
    compare(f"fp32_scan_stress_{sigma}", forward, expected, 5e-4)
    compare(f"fp32_ring_stress_{sigma}", torch.cat((head, tail), 1), expected, 5e-4)


def norm(x, gamma):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * gamma


def rope(x, pos):
    phases = pos.to(x)[:, None] * 10000 ** (-2 * torch.arange(x.size(-1) // 2).to(x) / x.size(-1))
    c, s = phases.cos()[None, :, None], phases.sin()[None, :, None]
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * c - b * s, a * s + b * c), -1)


class Block(nn.Module):
    def __init__(self, d, f, k, head, r, ordered):
        super().__init__()
        self.d, self.k, self.head, self.r, self.ordered = d, k, head, r, ordered
        self.n1 = nn.Parameter(torch.ones(d))
        self.n2 = nn.Parameter(torch.ones(d))
        if ordered:
            self.wi = nn.Linear(d, 3 * r, bias=False)
            self.wo = nn.Linear(3 * r, d, bias=False)
        else:
            self.wq = nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, k, bias=False)
            self.wv = nn.Linear(d, k, bias=False)
            self.q_gain = nn.Parameter(torch.ones(head))
            self.k_gain = nn.Parameter(torch.ones(head))
            self.wo = nn.Linear(d, d, bias=False)
        self.w_gate = nn.Linear(d, f, bias=False)
        self.w_up = nn.Linear(d, f, bias=False)
        self.w_down = nn.Linear(f, d, bias=False)

    def apply_block(self, x, pos, width, sigma, cache, seed, oracle):
        source = norm(x, self.n1)
        if self.ordered:
            a, b, g = self.wi(source).chunk(3, dim=-1)
            a, b, g = a.tanh(), b.tanh(), g.sigmoid()
            if cache is not None:
                assert x.size(1) == 1
                h = cache.add(a[:, 0], b[:, 0], g[:, 0])[:, None]
            elif oracle:
                h = direct(a, b, g, width, sigma)
            else:
                h, summary = scanned(a, b, g, width, sigma)
                if seed:
                    cache = Ring(a, b, width, summary, sigma)
        else:
            shape = (*x.shape[:2], -1, self.head)
            q = rope(norm(self.wq(source).reshape(shape), self.q_gain), pos).transpose(1, 2)
            k = rope(norm(self.wk(source).reshape(shape), self.k_gain), pos).transpose(1, 2)
            v = self.wv(source).reshape(shape).transpose(1, 2)
            if cache is not None:
                k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
            if seed or cache is not None:
                cache = (k, v)
            k, v = k.repeat_interleave(3, dim=1), v.repeat_interleave(3, dim=1)
            valid = torch.arange(k.size(2))[None, :] <= pos[:, None]
            if oracle:
                scores = (q @ k.transpose(-2, -1)) / self.head ** 0.5
                h = scores.masked_fill(~valid, -torch.inf).softmax(-1) @ v
            else:
                h = F.scaled_dot_product_attention(q, k, v, attn_mask=valid)
            h = h.transpose(1, 2).reshape_as(x)
        y = x + self.wo(h)
        u = norm(y, self.n2)
        return y + self.w_down(F.silu(self.w_gate(u)) * self.w_up(u)), cache


class Decoder(nn.Module):
    def __init__(self, d, k, head, r, spec, vocab, width, sigma):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, f, k, head, r, ordered) for ordered, f in spec)
        self.gain = nn.Parameter(torch.ones(d))
        self.width, self.sigma = width, sigma

    def forward(self, idx, start=0, caches=None, seed=False, oracle=False):
        pos = torch.arange(start, start + idx.size(1))
        x = self.emb(idx)
        states = []
        for i, block in enumerate(self.blocks):
            old = None if caches is None else caches[i]
            x, cache = block.apply_block(x, pos, self.width, self.sigma, old, seed, oracle)
            states.append(cache)
        return F.linear(norm(x, self.gain), self.emb.weight), states


ids = torch.randint(0, 41, (2, 23))
ids[:, 5] = 0
for sigma in (-1, 1):
    model = Decoder(12, 4, 4, 4, [(False, 16), (True, 20)] * 2, 41, 5, sigma)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2:
                scale = 0.02 / (8 ** 0.5) if name.endswith(("wo.weight", "w_down.weight")) else 0.02
                p.normal_(0, scale)
    got = model(ids)[0]
    want = model(ids, oracle=True)[0]
    compare(f"full_decoder_oracle_{sigma}", got, want, 2e-13)
    target = torch.roll(ids, -1, 1)[:, :-1].reshape(-1)
    def objective(logits):
        logits = logits[:, :-1].reshape(-1, 41)
        return F.cross_entropy(logits, target) + 1e-4 * logits.logsumexp(-1).square().mean()
    params = tuple(model.parameters())
    grad1 = torch.autograd.grad(objective(got), params)
    grad2 = torch.autograd.grad(objective(want), params)
    compare(f"full_decoder_backward_{sigma}", torch.cat([g.flatten() for g in grad1]),
            torch.cat([g.flatten() for g in grad2]), 2e-13)
    with torch.no_grad():
        for cut in (1, 5, 13):
            prefill, cache = model(ids[:, :cut], seed=True)
            pieces = [prefill]
            for j in range(cut, ids.size(1)):
                step, cache = model(ids[:, j:j + 1], start=j, caches=cache)
                pieces.append(step)
            compare(f"full_decoder_cached_{sigma}_{cut}", torch.cat(pieces, 1), got, 2e-13)
        altered = ids.clone()
        altered[:, 11:] = (altered[:, 11:] + 1) % 41
        compare(f"future_token_causality_{sigma}", model(altered)[0][:, :11], got[:, :11], 2e-13)
        altered = ids.clone()
        altered[1] = (altered[1] + 1) % 41
        compare(f"batch_isolation_{sigma}", model(altered)[0][0], got[0], 2e-13)

base = Path("docs/next_computational_architecture")
config = json.loads((base / "configurations.json").read_text(encoding="utf-8"))
for scale, group in config["scales"].items():
    for arm, row in group.items():
        with torch.device("meta"):
            model = Decoder(row["d"], row["k"], row["head_dim"], row["r"],
                            [(layer["kind"] == "ordered", layer["ffn"]) for layer in row["layers"]],
                            config["vocabulary"], config["window"], row["sigma"])
        total = sum(p.numel() for p in model.parameters())
        trunk = total - model.emb.weight.numel()
        matrices = sum(p.numel() for p in model.parameters() if p.ndim == 2)
        assert (total, trunk, matrices) == (row["params_total"], row["params_trunk"], row["matrix_weights"])
        results[f"meta_count_{scale}_{arm}"] = dict(status="pass", total=total, trunk=trunk, matrices=matrices)
        t = config["context"]
        pairs = sum(range(1, t + 1))
        anchor_count = sum(layer["kind"] == "gqa" for layer in row["layers"])
        recomputed = 2 * matrices * t + 4 * row["d"] * anchor_count * pairs
        assert recomputed == row["matrix_flops"]["forward_full_window"]
        kv = sum(2 * 2 * t * row["k"] for layer in row["layers"] if layer["kind"] == "gqa")
        cache = sum(4 * (2 * config["window"] + 3) * row["r"]
                    for layer in row["layers"] if layer["kind"] == "ordered")
        assert (kv, cache) == (row["cache_bytes"]["kv"], row["cache_bytes"]["window"])
        results[f"accounting_{scale}_{arm}"] = dict(status="pass", kv=kv, window_state=cache)

# Hash the local inputs and record corpus coverage without copying file contents.
research = {}
for folder in ("computational_depth_research", "architecture_research_v2", "next_generation"):
    files = {}
    for p in sorted((Path("docs") / folder).rglob("*")):
        if p.is_file():
            content = p.read_bytes()
            files[p.as_posix()] = dict(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
    research[folder] = files

print(json.dumps(dict(
    status="pass", date="2026-11-30", device="cpu", torch=torch.__version__,
    seed=20261130, check_count=len(results), checks=results,
    research_input_inventory=research,
    exercised=["real CPU prefix/ring/gradient and tiny decoder tests", "meta parameter counts",
               "independent matrix and cache arithmetic"],
    open=["CUDA/AMP parity and throughput", "padded/forked request APIs", "trained quality",
          "matched resource endpoints", "all production integration"],
    training_runs=0, optimizer_updates=0, accelerator_jobs=0, cloud_jobs=0,
), indent=2))
```
