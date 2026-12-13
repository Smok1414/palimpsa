import time
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

dev, f16 = "cuda", torch.float16
torch.manual_seed(0)
L, H, Hkv, h, d, ff, nL, V = 1024, 12, 4, 64, 768, 2048, 12, 32000
BLOCK_FLOPS = 6 * (2 * d * H * h + 2 * d * Hkv * h + 3 * d * ff) + 3 * 4 * d * (L // 2)
MODEL_FLOPS = nL * BLOCK_FLOPS + 6 * V * d
causal = torch.ones(L, L, dtype=torch.bool, device=dev).tril()
print("torch", torch.__version__, "|", torch.cuda.get_device_name())


def check_mask_grad():
    q, k, v = (torch.randn(2, H, L, h, device=dev, dtype=f16, requires_grad=True) for _ in range(3))
    bias = (2 * torch.randn(2, H, L, L, device=dev)).masked_fill(~causal, float("-inf")).to(f16).requires_grad_()
    go = torch.randn(2, H, L, h, device=dev, dtype=f16)
    try:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            g = torch.autograd.grad(out, (q, k, v, bias), go)
    except RuntimeError as e:
        print("A: EFFICIENT + grad(attn_mask) НЕ работает:", str(e)[:300])
        return False
    ref = [t.detach().float().requires_grad_() for t in (q, k, v, bias)]
    with sdpa_kernel(SDPBackend.MATH):
        out_ref = F.scaled_dot_product_attention(*ref[:3], attn_mask=ref[3])
        g_ref = torch.autograd.grad(out_ref, ref, go.float())
    ok = True
    for name, a, b, tol in zip(("dq", "dk", "dv", "dbias"), g, g_ref, (1e-2, 1e-2, 1e-2, 2e-2)):
        err = ((a.float() - b).abs().max() / b.abs().max()).item()
        ok = ok and err <= tol
        print(f"A: {name:5s} rel.err {err:.2e} (порог {tol:.0e})")
    print("A:", "OK" if ok else "FAIL")
    return ok


def bench(step, sec):
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    t0, n, mark = time.time(), 0, None
    while time.time() - t0 < sec:
        step()
        n += 1
        if mark is None and time.time() - t0 > sec / 2:
            torch.cuda.synchronize()
            mark = (time.time(), n)
    torch.cuda.synchronize()
    return (time.time() - mark[0]) / max(1, n - mark[1])


def block_step(mode, B):
    lin = lambda i, o: torch.nn.Linear(i, o, bias=False, device=dev)
    Wqkv, Wo, W1, W2 = lin(d, (H + 2 * Hkv) * h), lin(H * h, d), lin(d, 2 * ff), lin(ff, d)
    x = torch.randn(B, L, d, device=dev, requires_grad=True)
    bias = None
    if mode != "base":
        bias = torch.zeros(B, H, L, L, device=dev, dtype=f16).masked_fill(~causal, float("-inf")).requires_grad_()

    def step():
        with torch.autocast("cuda", dtype=f16):
            qkv = Wqkv(F.rms_norm(x, (d,))).view(B, L, H + 2 * Hkv, h).transpose(1, 2)
            q, k, v = qkv.split([H, Hkv, Hkv], dim=1)
            q = q.contiguous()
            k = k.repeat_interleave(H // Hkv, dim=1)
            v = v.repeat_interleave(H // Hkv, dim=1)
            if mode == "base":
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            elif mode == "symA":
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            else:
                s = (q @ k.transpose(-1, -2)).float() / h ** 0.5 + bias.float()
                o = s.softmax(-1).to(f16) @ v
            y = x + Wo(o.transpose(1, 2).reshape(B, L, H * h))
            gate, up = W1(F.rms_norm(y, (d,))).chunk(2, dim=-1)
            out = y + W2(F.silu(gate) * up)
        out.float().square().mean().backward()

    return step


ok_a = check_mask_grad()
torch.cuda.empty_cache()

res = {}
for mode, B in (("base", 16), ("base", 8), ("symA", 8), ("manual", 8)):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        t = bench(block_step(mode, B), 90)
        res[(mode, B)] = B * L / t
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"B: {mode:6s} B={B:2d}: {B * L / t:10,.0f} ток/с на блок, пик {peak:.2f} GiB")
    except RuntimeError as e:
        print(f"B: {mode} B={B} ошибка:", str(e)[:300])
torch.cuda.empty_cache()


def forget_bias(Fc):
    return torch.where(causal, Fc[..., :, None] - Fc[..., None, :], float("-inf")).half()


Bc = 8
logf = (-0.05 * torch.rand(Bc, H, L, device=dev)).requires_grad_()
btab = torch.zeros(H, 8, device=dev, requires_grad=True)
mb, mt, mj = ((torch.rand(Bc, L, L, device=dev) < 0.03) & causal).nonzero(as_tuple=True)
n_match = mb.numel()
idx = (mb.repeat_interleave(H), torch.arange(H, device=dev).repeat(n_match),
       mt.repeat_interleave(H), mj.repeat_interleave(H))
beta = torch.randint(1, 8, (n_match,), device=dev).repeat_interleave(H)
grad_out = torch.randn(Bc, H, L, L, device=dev, dtype=f16)

fb = torch.compile(forget_bias)
try:
    fb(logf.cumsum(-1)).float().sum().backward()
except Exception as e:
    print("C: torch.compile не сработал, используется eager:", str(e)[:200])
    fb = forget_bias


def c_step():
    bias = fb(logf.cumsum(-1)).index_put(idx, btab[idx[1], beta].half(), accumulate=True)
    bias.backward(grad_out)


t_c = bench(c_step, 30)
print(f"C: bias fwd+bwd {t_c * 1e3:.1f} мс на слой, B={Bc}, совпадений {n_match}")

if ("base", 16) in res:
    phi = res[("base", 16)] * BLOCK_FLOPS
    head = 6 * V * d / phi
    ref = 1.9 / (nL / res[("base", 16)] + head)
    for (mode, Bm), r in res.items():
        extra = 0.0 if mode == "base" else nL * t_c / (Bc * L)
        est = 1.9 / (nL / r + extra + head)
        mfu = est / 1.9 * MODEL_FLOPS / 65e12
        print(f"Итог: {mode:6s} B={Bm:2d}: ≈{est:9,.0f} ток/с на 2×T4, {est / ref:.2f}× от base B=16, MFU ≈{mfu:.1%}")
print("Итог A:", "grad(attn_mask) OK" if ok_a else "grad(attn_mask) не работает → ручное внимание")
