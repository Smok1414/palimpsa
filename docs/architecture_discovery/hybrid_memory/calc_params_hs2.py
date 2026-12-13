"""HS-2 geometry arithmetic (pure counting; no training).

Derives parameter counts and forward FLOPs/token at the real-LM 10M ladder
geometry from palimpsa/model.py (Attention/Block/MLP shapes, GQA) and
palimpsa/hybrid.py + palimpsa/nontransformer.py (DeltaMixer shapes), then
cross-checks by building the three torch models on CPU and counting.
FLOP counter convention = HS-1 frozen counter (scripts/hs1_freeze.py)
generalized to GQA attention projections and T=1024 (training seq len):
  linear d->m: 2*d*m FLOPs/token; attention scores+AV: 4*T*H*hd per block
  (full-T upper form; causal realized ~half that term);
  delta core: 2*(3*H*dk^2 + 2*chunk*dk*H) MACs->FLOPs as in hs1_freeze;
  tied head: 2*V*d. Training FLOPs ~3x forward (ratio preserved).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# --- 10M ladder geometry: palimpsa/model.py LADDER + ladder_config ---
D, L, H, HKV, HD, V = 384, 6, 6, 2, 64, 32000
DFF_STD = 8 * D // 3  # 1024
CHUNK, T_TRAIN = 64, 1024
EMB = V * D


def base_block_params(dff):
    attn = D * H * HD + 2 * D * HKV * HD + H * HD * D  # wq + wk,wv + wo
    qk_norms = 2 * HD
    norms = 2 * D
    mlp = 3 * D * dff
    return attn + qk_norms + norms + mlp


def delta_extra_params():
    proj = 4 * D * H * HD          # wq,wk,wv,wo of DeltaMixer (dk=HD)
    gates = 2 * (D * H + H)        # beta_proj + decay_proj (weight+bias)
    conv = 3 * D * 4               # depthwise conv1d k=4, bias=False
    alpha = H                      # alpha_raw per head
    return proj + gates + conv + alpha


def nonemb_base(dff):
    return L * base_block_params(dff) + D  # + norm_f


def nonemb_hb(dff=DFF_STD):
    return L * (base_block_params(dff) + delta_extra_params()) + D


extra = delta_extra_params()
print(f"per-block: BaseStd(dff={DFF_STD})={base_block_params(DFF_STD)}  "
      f"delta-extra={extra}  HB-block={base_block_params(DFF_STD)+extra}")
print(f"BaseStd nonemb={nonemb_base(DFF_STD)} total={nonemb_base(DFF_STD)+EMB} "
      f"(auditor-skill reference: 9442944 / 21730944)")
print(f"HB      nonemb={nonemb_hb()} total={nonemb_hb()+EMB}")

# exact iso-param d_ff for BaseW: 3*D*d_dff = extra per block
exact = DFF_STD + extra / (3 * D)
print(f"iso-param BaseW exact d_ff = {DFF_STD} + {extra}/(3*{D}) = {exact:.4f}")
for dff in (1536, 1544, 1552):
    ne = nonemb_base(dff)
    print(f"  BaseW d_ff={dff}: nonemb={ne} diff_vs_HB={ne-nonemb_hb():+d} "
          f"({(ne-nonemb_hb())/nonemb_hb()*100:+.4f}%) total={ne+EMB}")
DFF_W = 1544


def flops_block_base(dff, T):
    proj = 2 * (D * H * HD + 2 * D * HKV * HD + H * HD * D)
    scores = 4 * T * H * HD
    mlp = 2 * 3 * D * dff
    return proj, scores, mlp


def flops_delta_extra(placebo=False):
    proj = 2 * 4 * D * H * HD
    gates_conv = 2 * (2 * D * H) + 2 * (3 * D * 4)
    if placebo:
        core = 2 * (4 * H * HD)
    else:
        core = 2 * (3 * H * HD * HD + 2 * CHUNK * HD * H)
    return proj, gates_conv, core


def flops_total(kind, T):
    head = 2 * V * D
    if kind == "BaseStd":
        return L * sum(flops_block_base(DFF_STD, T)) + head
    if kind == "BaseW":
        return L * sum(flops_block_base(DFF_W, T)) + head
    if kind == "HB":
        return L * (sum(flops_block_base(DFF_STD, T)) + sum(flops_delta_extra())) + head
    if kind == "HB_P":
        return L * (sum(flops_block_base(DFF_STD, T)) + sum(flops_delta_extra(True))) + head
    raise ValueError(kind)


for T in (64, 1024):
    F = {k: flops_total(k, T) for k in ("BaseStd", "BaseW", "HB", "HB_P")}
    print(f"T={T} forward FLOPs/token: {F}")
    print(f"  ratios vs BaseStd: " + ", ".join(f"{k}={F[k]/F['BaseStd']:.4f}" for k in F))
    print(f"  HB/BaseW={F['HB']/F['BaseW']:.4f}  HB_P/HB={F['HB_P']/F['HB']:.4f}")
p, s, m = flops_block_base(DFF_STD, T_TRAIN)
dp, dg, dc = flops_delta_extra()
print(f"T=1024 per-block Base proj={p} scores+AV(fullT)={s} mlp1024={m} sum={p+s+m}")
print(f"T=1024 per-block delta proj={dp} gates+conv={dg} core={dc} sum={dp+dg+dc}")
print(f"head/tok={2*V*D}")

# iso-FLOP steps for a 6638-step HB confirmatory (T=1024 counter)
r = flops_total("HB", T_TRAIN) / flops_total("BaseW", T_TRAIN)
print(f"iso-FLOP BaseF steps for 6638 HB steps: {round(6638*r)} (ratio {r:.6f})")

# KV / state footprint (decode, per sequence)
kv_elems_tok = L * 2 * HKV * HD
state_elems = L * H * HD * HD
conv_elems = L * 3 * D * 3
print(f"KV elems/token/seq={kv_elems_tok} ({kv_elems_tok*2} B fp16/token)")
for T in (1024, 4096):
    print(f"  KV @T={T}: {kv_elems_tok*T*2/2**20:.2f} MiB/seq fp16")
print(f"Delta state elems/seq={state_elems} fp32={state_elems*4/2**20:.4f} MiB/seq (fixed, T-independent)")
print(f"conv cache elems/seq={conv_elems} fp32={conv_elems*4/2**20:.4f} MiB/seq")

# token/step arithmetic at global batch 65536 (train.py defaults: micro16 x1024 x accum4)
GBT = 65536
for steps in (1526, 2885, 6638, 6801):
    tok = steps * GBT
    print(f"steps={steps} tokens={tok} D/N_vs_9.44M={tok/nonemb_base(DFF_STD):.1f} "
          f"D/N_vs_iso13.04M={tok/nonemb_hb():.1f}")

# ---- torch cross-check (build only, no training) ----
import torch
from palimpsa.hybrid import HybridConfig, HybridLM, count_params_hybrid
from palimpsa.model import Config, PalimpsaLM, count_params, ladder_config

torch.manual_seed(0)
std = ladder_config("10M", "base")
print("ladder 10M config:", std)
m_std = PalimpsaLM(std)
print("torch BaseStd total/nonemb:", count_params(m_std))
del m_std
cfgw = Config(vocab=V, d_model=D, n_layers=L, n_heads=H, n_kv_heads=HKV,
              head_dim=HD, d_ff=DFF_W, variant="base")
m_w = PalimpsaLM(cfgw)
print("torch BaseW   total/nonemb:", count_params(m_w))
del m_w
hb_cfg = HybridConfig(d_model=D, n_layers=L, n_heads=H, n_kv_heads=HKV,
                      head_dim=HD, d_ff=DFF_STD, vocab=V, chunk=CHUNK)
m_hb = HybridLM(hb_cfg)
print("torch HB      counts:", count_params_hybrid(m_hb))
x = torch.randint(0, V, (1, 8))
with torch.no_grad():
    y = m_hb(x)
print("HB forward smoke (1,8) logits:", tuple(y.shape), "finite:", bool(torch.isfinite(y).all()))
del m_hb
assert nonemb_hb() == 13037292, nonemb_hb()
print("assert HB nonemb == 13037292 OK")
