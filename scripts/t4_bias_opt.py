def _sym_fwd_eager(Fc, tab, bucket):
    hidx = torch.arange(Fc.shape[1], device=Fc.device).view(1, -1, 1, 1)
    b = tab[hidx, bucket[:, None].long()]
    return torch.where(causal, Fc[..., :, None] - Fc[..., None, :] + b, float("-inf")).half()


def _sym_bwd_eager(G):
    Gm = torch.where(causal, G.float(), 0.0)
    return Gm.sum(-1) - Gm.sum(-2)


_sym_fwd, _sym_bwd = torch.compile(_sym_fwd_eager), torch.compile(_sym_bwd_eager)


class SymBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Fc, tab, bucket, flat, hb):
        ctx.save_for_backward(flat, hb)
        ctx.tshape = tab.shape
        return _sym_fwd(Fc, tab, bucket)

    @staticmethod
    def backward(ctx, G):
        flat, hb = ctx.saved_tensors
        dF = _sym_bwd(G)
        g = G.reshape(-1)[flat].float()
        dtab = torch.zeros(ctx.tshape[0] * ctx.tshape[1], device=G.device).index_add_(0, hb, g).view(ctx.tshape)
        return dF, dtab, None, None, None


bucket = torch.zeros(Bc, L, L, dtype=torch.uint8, device=dev)
bucket[mb, mt, mj] = beta[::H].to(torch.uint8)
flat = ((idx[0] * H + idx[1]) * L + idx[2]) * L + idx[3]
hb = idx[1] * 8 + beta
tab = torch.randn(H, 8, device=dev)
tab[:, 0] = 0
tab.requires_grad_()

lf = logf.detach().clone().requires_grad_()
ref_b = forget_bias(lf.cumsum(-1)).index_put(idx, tab[idx[1], beta].half(), accumulate=True)
ref_b.backward(grad_out)
gF_ref, gT_ref = lf.grad.clone(), tab.grad.clone()


def run_new():
    lf.grad, tab.grad = None, None
    nb = SymBias.apply(lf.cumsum(-1), tab, bucket, flat, hb)
    nb.backward(grad_out)
    return nb


try:
    new_b = run_new()
except Exception as e:
    print("C2: torch.compile не сработал, используется eager:", str(e)[:200])
    _sym_fwd, _sym_bwd = _sym_fwd_eager, _sym_bwd_eager
    new_b = run_new()
fwd_err = (new_b.float() - ref_b.float()).nan_to_num(0, 0, 0).abs().max().item()
dF_err = ((lf.grad - gF_ref).abs().max() / gF_ref.abs().max()).item()
dT_err = ((tab.grad - gT_ref).abs().max() / gT_ref.abs().max()).item()
print(f"C2: fwd max|diff| {fwd_err:.2e}, dF rel.err {dF_err:.2e}, dtab rel.err {dT_err:.2e}")
del ref_b, new_b, lf
torch.cuda.empty_cache()


def c2_step():
    SymBias.apply(logf.cumsum(-1), tab, bucket, flat, hb).backward(grad_out)


t_c2 = bench(c2_step, 30)
print(f"C2: bias fwd+bwd {t_c2 * 1e3:.1f} мс на слой (было {t_c * 1e3:.1f})")
r_sym, r_base = res[("symA", 8)], res[("base", 16)]
head = 6 * V * d / (r_base * BLOCK_FLOPS)
est_base = 1.9 / (nL / r_base + head)
for name, tc in (("старый bias", t_c), ("новый bias", t_c2)):
    est = 1.9 / (nL / r_sym + nL * tc / (Bc * L) + head)
    print(f"Итог C2: symA, {name}: ≈{est:,.0f} ток/с на 2×T4, {est / est_base:.2f}× от base, MFU ≈{est / 1.9 * MODEL_FLOPS / 65e12:.1%}")
