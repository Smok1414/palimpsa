# Revised mathematical specification

The first challenger is ordinary seven-layer GQA. Two optional six-layer models share one bridge at layer 5 (one-based). A layer remains downstream of the bridge in both models. That placement gives the readout bridge a chance to influence later addressing and is fixed before outcomes. Both variants have one probe head and two recipient heads per KV group. The one-phase variant computes all heads together. The two-phase variant splits the same heads between probe and refine. [Configurations](configurations.json)

## Backbone and common bridge

A block receives residuals $x_t\in\mathbb{R}^d$. For each token apply pre-RMSNorm, bias-free projections, and per-head Q/K RMSNorm with gain vectors shared across the respective head axis. With $H=3G, d=Hh, k=Gh$, query $j$ uses group $g=\lfloor j/3\rfloor$. The base query $q^0_{t,j}\in\mathbb{R}^h$ is normalized and unrotated. $K_{u,g}$ is normalized and then rotated at position $u$. $V_{u,g}\in\mathbb{R}^h$ is unrotated. Let $R_t$ denote the split-half RoPE rotation.

```text
A_j(q) = sum[u in J_t] V[u,g] softmax_u((R_t q)^T K[u,g] / sqrt(h))
p_g    = A_(3g)(q0[t,3g])
c      = concat_g(p_g - V[t,g])                      # k
b      = c / sqrt(1 + mean_i(c_i^2))                  # k
z      = W U b                                       # 2k
a      = 0.5 tanh(z)                                 # 2k
```

$J_t$ contains valid keys through the current token. The proposed training comparison uses causal packed-stream support across EOS. An explicitly selected document-isolated mode intersects $J_t$ with the same document and masks crossing targets in every arm. Probe/refine always use identical support. The correction slices of length $h$ are indexed by $2g+i-1$ for $j=3g+i, i\in\{1,2\}$. $U\in\mathbb{R}^{r\times k}$, $W\in\mathbb{R}^{2k\times r}$; both are bias-free. $U$ follows the ordinary linear initialization, and $W=0$.

- **One-phase readout bridge.** Compute the full $O_j=A_j(q^0_j)$ using one GQA call. Set $O'_{3g}=O_{3g}$ and $O'_j=O_j+a_j$ for recipients. Join the outputs in group order and apply the usual $W_O$. Within the layer, at fixed Q/K, the recipient logits and weights are independent of $c$. Across layers, the residual carries the transformed outputs.
- **Single-block Cascade, direction-only.** Compute the $G$ probes first. In the recipient heads use $O'_j=A_j(q^{dir}_j)$ with the construction below. Probe outputs enter $W_O$ unchanged. Both attention calls read the same K/V, projected once before the probe.
- **Ordinary GQA.** Use $O'_j=A_j(q^0_j)$ for every head. Each new layer can write new keys and values from its input residual. A probe-like read in layer $ell$ can influence a later query through the normal residual path. This already provides the two-stage information flow.

All blocks add $W_O\operatorname{concat}(O')$ to the residual, then the usual pre-norm SwiGLU residual. A final RMSNorm and tied embedding matrix produce logits. Packing and the training objective stay shared. For a scored label $y$, use CE plus $\lambda \operatorname{logsumexp}(logits)^2$ with $\lambda=10^{-4}$, average over scored positions in the optimizer update, and report plain NLL separately. For ragged masks, weight microbatches by scored-token count and skip all-ignored updates. A cache append projects the fresh rows once per layer, so K/V are content-identical to the full pass when rows share support and position convention. The bridge itself is token-local after its causal read and needs no persistent state. [Original equations](../05_MATHEMATICAL_SPECIFICATION.md)

### What a linear post-attention bridge would buy

At fixed Q/K let $S$ inject into recipient blocks and $P$ select probe blocks, so $PS=0$. For a linear bridge $B$ on centered evidence,

```text
W_O (O + S B (P O - V_t)) = W_O (I + S B P) O - W_O S B V_t.
```

The first term is exactly a new output projection. The second is token-local in this block because $V_t=W_V\operatorname{RMSNorm}(x_t)$. It represents a separate local path. This identity does not absorb the nonlinear bridge into $W_O$, and the existing SwiGLU can already use information in the attention residual. A representational gain from moving the nonlinearity earlier is an empirical question. One phase retains the original SDPA call graph and adds local reductions, two small GEMMs, and pointwise operations. Its wall time still requires measurement.

## Separating address direction from score scale

For each recipient with $n=\|q^0\|_2>0$, use $u=q^0/n$ and $v=a_j/\sqrt h$. Define:

```text
s       = ||u + v||_2
q_dir   = n (u + v) / s
q_temp  = s q0
q_both  = n (u + v) = s q_dir
```

Since $\|v\|_2\le 1/2$, $s\in[1/2,3/2]$. The argument of the normalization stays away from zero. Direction-only preserves $n$ exactly in real arithmetic. A positive $s$ rescales the complete dot-product score row with fixed K and mask, so it preserves the ordering and ties of keys. The temperature statement requires the stated bias-free GQA logits. Changes in score scale are a meaningful alternative explanation for the original additive bridge. Unlike a post-hoc temperature fit, all four interventions use the same host, evidence, weights and K/V. Use $q^0, q_{dir}, q_{temp}, q_{both}$ in paired diagnostics. Interventions involving $s$ in the normalized checkpoint are counterfactuals, since the trained model uses $q_{dir}$. When $n=0$, use $q^0$ in all four and report the count.

Keep this operation before RoPE, apply RoPE once, and compare actual post-cast vectors separately. At fixed K, a normalized directional change can alter entropy. Probe the log-odds and mass on the annotated supporting keys as well as final answers and any top-key switches. Top-key switches are useful for rejecting scalar rescaling, and are unnecessary when the relevant set gains weight and the answer responds appropriately. Throttle any claim of address learning if a norm-only or matched sham intervention explains the observed effect. [Independent review](../14_INDEPENDENT_ADVERSARIAL_REVIEW.md)

### Stability and gradient behavior

1. **Stable evidence.** Subtract in FP32 for half-precision probe and value. Finite FP16 operands have a representable FP32 difference. Compute the smooth map using $m=\max(1,\max_i|c_i|)$, $x=c/m$, and $b=x/\sqrt{(1/m)^2+\operatorname{mean}(x^2)}$. For $m>1$ at least one component of $x$ has magnitude one, so the denominator is safe even if the reciprocal squared underflows. For $m=1$ the denominator is at least one. This construction assumes finite $c$. Extreme opposing FP32 operands can overflow at subtraction itself and belong in the nonfinite-input check or FP64 oracle. Detaching the scale preserves the derivative of the exact smooth function. The normalized map has Jacobian norm at most one.
2. **Bounded query normalization.** To avoid overflow or squared-norm underflow in the reference, compute $u$ using $q^0/\max_i |q_i^0|$ and recover $n$ by multiplying the resulting norm by the scale. Use a safe denominator even on masked zero rows. Explicitly return the original zero query there. At zero the general direction update has directional limits, and finite gradients use the stated branch convention. For nonzero $q^0$, the derivative $\partial q_{dir}/\partial v$ has operator norm at most $n/s\le 2n$, and at $v=0$ equals $n(I-uu^T)$. Thus the bridge can begin learning an angular correction from the first backward through $W$.
3. **Precision and initialization.** Compute bridge GEMMs and pre-tanh checks in FP32 (FP64 for the reference), with explicit autocast control. Cast back to the attention/output working dtype only after checking the pre-cast values. Large trained weights and activation extrema can still produce a nonfinite preactivation, saturate tanh, or create poor gradients. The QK gains are learned. A norm bound relative to a base query and local Jacobian bounds do not certify whole-network stability. At $W=0$ the data gradient of $U$ is zero, whereas the gradient of $W$ can be nonzero if evidence and upstream sensitivity survive the relevant projection. The path is identical to the same-width GQA operator at initialization in real arithmetic. A full-width Base block also has 16 additional FFN channels.
4. **Centering and attribution.** At fixed probe scores $c_g=(1-\alpha_t)(\mu_{past}-V_t)$ whenever the past mass is positive. The shared shift cancels and singleton evidence is zero. A strong self-weight shortens the evidence gradient to the past. A diffuse past can make the local term dominate. Measure self mass and perturb just the bridge evidence while holding the host residual, uncentered probe output, and host K/V fixed. The trained bridge can exploit lexical and response-format shortcuts. The experiment must demand transfer before treating the bridge as a composition mechanism.

The actual CPU check used projected tensors with explicit causal support. Both operators passed FP64 gradcheck through Q/K/V/U/W, zero-bridge parity with fused grouped attention, and a sliced prefix append check. It also checked positive-scale key order, bounded recovery of $q_{both}$, the explicit zero-query case, and the FP32 extreme-value smooth calculation. End-to-end cache, AMP, and runtime remain implementation checks. [Results](validation.json) · [Auditable script](reproduction.md)

## Parameters and leading work

Per layer without a bridge, the matrices use $2d^2+2dk+3df$ parameters and the gains use $2d+2h$. Add the vocabulary matrix once and the final RMS gain. Both bridge variants add $kr+2kr=dr$ matrix parameters. In one layer remove $r/3=16$ FFN channels, which removes exactly $dr=18{,}432$ weights and matrix multiply-accumulates per position for the registered 10M geometry. The serial and one-phase bridges therefore match Base in weight count and leading matrix work. In all arms the total QK and AV contractions cost $4Nd$ FLOPs per eligible query/key pair, with one FMA counted as two FLOPs. The one-block split changes six sequential attention calls into seven, while seven-layer GQA uses seven full calls. The deeper model adds a KV bank at the extra layer and another FFN/residual update, with less FFN width in all layers.

| Model | Total / non-embedding params | Forward MFLOPs/slot at L=1024 | Train matrix proxy MFLOPs/slot | Prefill GFLOPs, last logits | Decode MFLOPs at L=1024 | FP16 KV MiB/request |
|---|---:|---:|---:|---:|---:|---:|
| Base / one-phase / single-block Cascade | 21,730,944 / 9,442,944 | 48.174 | 144.521 | 24.188 | 52.888 | 3.00 |
| Seven-layer GQA | 21,756,416 / 9,468,416 | 49.010 | 147.030 | 25.045 | 54.510 | 3.50 |
| Nine-layer GQA, original design reference | 21,724,416 / 9,436,416 | 50.517 | 151.550 | 26.588 | 57.588 | 4.50 |

For full segment length $L$, forward with all logits is $2P_{mat}+2Nd(L+1)$ per slot. Train proxy is three times forward. Prefill uses one vocabulary projection, while cached decode uses $2P_{mat}+4NdL$ for the inclusive prefix. Compact FP16 cache at length $L$ is $4NkL$ bytes before metadata. The rough FP32 parameter + gradient + Adam moment inventory is $16P$ bytes. Formula equalities exclude pointwise work, allocation, optimizer work, memory movement, kernel padding, and recomputation. A bank payload comparison does not measure traffic. Seven-layer GQA costs about 1.74% more on the full-segment training matrix proxy and 16.67% more compact KV than Base. Measured throughput, TTFT and decode latency can rank these models differently. [Configurations and exact arithmetic](configurations.json) · [Cost convention](../08_COMPUTATIONAL_ANALYSIS.md)
