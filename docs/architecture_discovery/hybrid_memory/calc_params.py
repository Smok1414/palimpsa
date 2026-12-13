"""Parameter / FLOP / state arithmetic for hybrid candidates (pure stdlib).

Counts are DERIVED from palimpsa/model.py (Attention/Block) and
palimpsa/nontransformer.py (DeltaMixer/NTBlock) shapes, validated below
against the frozen P1-E protocol counts (runs/p1e/protocol.json):
TR tiny non-embedding 656768, A tiny 666784.
No torch import, no training: arithmetic only.
"""
import math

# --- tiny P1-E geometry (scripts/p1e_run.py:50-52) ---
D, H, DK, V = 128, 4, 32, 512
EMB = V * D  # tied embedding / LM head (counted once as parameters)


def tr_block(d_ff):
    proj = 4 * D * H * DK            # wq,wk,wv,wo (MHA: n_kv=H, p1e_run.py:129)
    qk_norms = 2 * DK                # RMSNorm(head_dim) weights, model.py:217-218
    norms = 2 * D                    # norm1+norm2
    mlp = 3 * D * d_ff               # SwiGLU w_gate,w_up,w_down
    return proj + qk_norms + norms + mlp


def delta_block(d_ff):
    proj = 4 * D * H * DK            # wq,wk,wv,wo (nontransformer.py:48-51)
    gates = 2 * (D * H + H)          # beta_proj+decay_proj with bias (52-53)
    conv = 3 * D * 4                 # depthwise conv k=4 on qkv, bias=False (54-55)
    norms = 2 * D                    # NTBlock norm1+norm2 (318-319)
    mlp = 3 * D * d_ff
    return proj + gates + conv + norms + mlp


def total(blocks):
    """blocks: list of per-block non-embedding counts."""
    return sum(blocks) + D  # norm_f


# validation against P1-E frozen counts
assert total([tr_block(256)] * 4) == 656768, total([tr_block(256)] * 4)
assert total([delta_block(256)] * 4) == 666784, total([delta_block(256)] * 4)
print("validation vs runs/p1e/protocol.json: TR4=656768 A4=666784 OK")

TR256, DE256 = tr_block(256), delta_block(256)
print(f"per-block: TR(d_ff=256)={TR256}  Delta(d_ff=256)={DE256}  diff={DE256-TR256}")
print(f"embedding(tied)={EMB}")

configs = {
    "TR4 (P1-E control)": [TR256] * 4,
    "A4 pure Delta (P1-E)": [DE256] * 4,
    "TR6 iso-depth control": [TR256] * 6,
    "H1-A 6blk TR TR D TR TR D (d_ff256)": [TR256, TR256, DE256, TR256, TR256, DE256],
    "H1-A 4blk TR D TR D (d_ff256)": [TR256, DE256, TR256, DE256],
}
for name, bl in configs.items():
    ne = total(bl)
    print(f"{name:42s} nonemb={ne:8d} total={ne+EMB:8d}")

# iso-parameter d_ff for H1-A 6-block vs TR6: delta blocks cheaper MLP by diff/(3*128)
diff = DE256 - TR256
print(f"H1-A6 vs TR6 nonemb diff = {2*diff} ({2*diff/total([TR256]*6)*100:.2f}%)")
print(f"  -> cut delta-block d_ff by {diff/(3*D):.1f} each: d_ff=256->{256-diff/(3*D):.0f} "
      f"gives diff {2*diff - 2*round(diff/(3*D))*3*D}")
# exact integer choice: d_ff_delta=250 -> per delta block saving 6*384=2304 (need 2504)
for dff in (249, 250, 251):
    ne = total([TR256, TR256, delta_block(dff), TR256, TR256, delta_block(dff)])
    print(f"  H1-A6 d_ff_delta={dff}: nonemb={ne} vs TR6={total([TR256]*6)} diff={ne-total([TR256]*6)}")

# --- H1-B parallel ---
def parallel_full_block(d_ff, headwise_gate=True):
    gate = D * H + H if headwise_gate else D * D  # sigmoid gate from norm1(x)
    return tr_block(d_ff) + (4 * D * H * DK + 2 * (D * H + H) + 3 * D * 4) + gate


def parallel_headsplit_block(d_ff, n_delta_heads=2):
    # Hert split: total qkvo projections unchanged (same shapes);
    # beta/decay only for delta heads; depthwise conv only on delta qkv channels;
    # headwise gate over all heads.
    n_attn = H - n_delta_heads
    gates = 2 * (D * n_delta_heads + n_delta_heads)
    conv = (3 * n_delta_heads * DK) * 4  # depthwise: 1 filter of len4 per channel
    gate = D * H + H
    return tr_block(d_ff) + gates + conv + gate


def parallel_scalar_alpha_block(d_ff):
    # per-head learned scalar gate alpha_h (4 params/block), applied to delta
    # branch output before its Wo; attn coefficient fixed at 1 (main spec, 03 sec.4)
    return tr_block(d_ff) + (4 * D * H * DK + 2 * (D * H + H) + 3 * D * 4) + H


for name, blk in [("parallel-full d_ff256", parallel_full_block(256)),
                  ("parallel-scalar-alpha d_ff256", parallel_scalar_alpha_block(256)),
                  ("parallel-headsplit 2+2 d_ff256", parallel_headsplit_block(256))]:
    for L in (4, 6):
        ne = total([blk] * L)
        print(f"H1-B {name} L={L}: per-block={blk} nonemb={ne} total={ne+EMB} "
              f"vs TR{L} diff={ne-total([TR256]*L):+d} ({(ne-total([TR256]*L))/total([TR256]*L)*100:+.1f}%)")

# iso-param d_ff for parallel-full L=4 to match TR4 budget
budget = TR256
extra_full = parallel_full_block(256) - TR256
dff_needed = 256 - extra_full / (3 * D)
print(f"parallel-full iso-param vs TR block: d_ff must drop 256->{dff_needed:.0f} (MLP crippled)")

# --- H1-C shared state ---
# 6 TR blocks + per-access delta projections to ONE shared state.
# Option C1: own projections per layer (params = TR6 + 6*delta-mixer-proj, state saved x1/6)
mixer_proj = 4 * D * H * DK + 2 * (D * H + H) + 3 * D * 4
ne_c1 = total([TR256] * 6) + 6 * mixer_proj
# Option C2: projections tied across depth (one mixer proj set reused 6x) + per-layer gate adapters (LoRA-free: beta/decay per layer)
ne_c2 = total([TR256] * 6) + mixer_proj + 6 * 2 * (D * H + H)
print(f"H1-C1 own-proj per layer: nonemb={ne_c1} vs TR6 diff={ne_c1-total([TR256]*6):+d} state=1 shared M")
print(f"H1-C2 tied proj:          nonemb={ne_c2} vs TR6 diff={ne_c2-total([TR256]*6):+d} state=1 shared M")

# --- state sizes (per sequence, decode) ---
for Lblks, label in [(4, "4 delta blocks"), (2, "2 delta blocks (H1-A)")]:
    elems = Lblks * H * DK * DK
    print(f"Delta state {label}: {elems} elems  fp32={elems*4/1024:.1f} KiB/seq  fp16={elems*2/1024:.1f} KiB/seq")
kv_per_token = 4 * 2 * H * DK  # 4 TR blocks? per-block KV: 2(K,V)*H*dk ; here per 4 blocks below
for ntr in (4, 6):
    e = ntr * 2 * H * DK
    print(f"Attention KV per token, {ntr} TR blocks: {e} elems/token -> @T=128: {e*128*2/1024:.0f} KiB fp16/seq; @T=1024: {e*1024*2/1024:.0f} KiB fp16/seq")
print(f"Shared-state H1-C: 1 x H*dk*dv = {H*DK*DK} elems fp32={H*DK*DK*4/1024:.1f} KiB (vs per-layer)")

# --- FLOPs per token (matrix proxy, forward; training ~3x) ---
# conventions: linear d->m = 2*d*m FLOPs/token. Attention scores+AV: 2*2*T*dk per head (causal avg T/2 in decode-train? report both full-T train form)
def flops_tr_block(T):
    proj = 2 * 4 * D * H * DK
    attn = 2 * 2 * T * H * DK  # QK^T and AV, full (non-causal-counted) T; causal ~half
    mlp = 2 * 3 * D * 256
    return proj, attn, mlp


def flops_delta_block(T, chunk=64):
    proj = 2 * 4 * D * H * DK
    # seq form per token per head: pred M^T k (dk*dv), corr outer (dk*dv), read M^T q (dk*dv) ~3*dk*dv MACs; chunkwise workspace extra O(Cs^2 dk + Cs dk^2)
    state_seq = 3 * H * DK * DK
    gates = 2 * 2 * D * H
    conv = 2 * 3 * D * 4
    mlp = 2 * 3 * D * 256
    return proj, state_seq, gates + conv, mlp


for T in (64, 128):
    p, a, m = flops_tr_block(T)
    pd, sd, gc, md = flops_delta_block(T)
    print(f"T={T}: TR block fwd/token proj={p} attn(fullT)={a} mlp={m} sum={p+a+m}")
    print(f"T={T}: Delta block fwd/token proj={pd} state(seq-form)={sd} gates+conv={gc} mlp={md} sum={pd+sd+gc+md} "
          f"(chunkwise workspace extra, uncounted: KK/QK Cs^2*dk/head + WY solve)")
    print(f"  head(F.linear tied)={2*V*D} per token, all arms")
