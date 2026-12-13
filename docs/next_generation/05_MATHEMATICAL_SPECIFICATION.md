# Mathematical specification

## Conventions and parameters

Use column vectors below. Tokens `x_t∈{0,…,V−1}` occupy zero-based positions in each row; `s_t` is the contiguous segment ID, `p_t` the segment-local position and `m_t` the valid-token bit. `N` blocks, width `d`, head dimension `h`, `H=3G` query heads, `k=Gh=d/3`, `d=Hh`. For group `g∈[0,G)`, head `3g` probes and heads `3g+1,3g+2` refine. Use even-numbered blocks in one-based indexing. Dropout and linear biases are zero. There is no separate learned position or output embedding.

Parameters per block are `W_Q∈R^(d×d)`, `W_K,W_V∈R^(k×d)`, `W_O∈R^(d×d)`, `W_gate,W_Fup∈R^(f_l×d)`, `W_Fdown∈R^(d×f_l)`. Two pre-norm vectors have shape `[d]`. Q and K each have a learned `[h]` RMS scaling vector shared over their respective heads. A Cascade block has `U∈R^(r×k)` and `W∈R^(2k×r)`. Set `f_l=f_0−r/3` in those blocks and `f_l=f_0` elsewhere. The rank is a multiple of three. `E∈R^(V×d)` is tied, with a final learned RMS vector `[d]`.

For a vector `a∈R^u`, `RMS_γ(a)=γ⊙a / sqrt(ε+||a||²/u)`, `ε=10^-6`. Let `Rot(p)` rotate coordinate pairs `(i,i+h/2)` by `p·10000^(−2i/h)` for `0≤i<h/2`, using the standard `[cos,-sin;sin,cos]` orientation. It preserves Euclidean norm and `Rot(p)^T Rot(q)=Rot(q−p)`. Values are unrotated.

## Forward equations

`X_t^0=E[x_t]`. At block `l`, `a_t=RMS_{γ_1}(X_t^{l−1})`. Form normalized base queries `q^0_{t,j}=RMS_{γ_Q}((W_Q a_t)_j)`, keys `K_{t,g}=Rot(p_t) RMS_{γ_K}((W_K a_t)_g)` and raw values `V_{t,g}=(W_V a_t)_g`. For valid `t`, the eligible set is `J_t={u:u≤t, m_u=1, s_u=s_t}`. Define

```text
logit_j(u; q) = (Rot(p_t) q)^T K[u,g(j)] / sqrt(h),  g(j)=floor(j/3)
A_j(q) = Σ[u∈J_t] softmax_u(logit_j(·;q)) · V[u,g(j)]
```

In ordinary blocks `O_{t,j}=A_j(q^0_{t,j})`. In Cascade blocks

```text
O_p[t,g] = A_(3g)(q^0[t,3g])
c[t]     = concat_g(O_p[t,g] − V[t,g])                       # k
b[t]     = c[t] / sqrt(1 + ||c[t]||² / k)                     # k
δ[t]     = 0.5 * tanh(W (U b[t]))                            # 2k
q'[t,j]  = q^0[t,j] + slice_(2g+j−3g−1)(δ[t]),  j=3g+1,3g+2
O[t,3g]  = O_p[t,g]
O[t,j]   = A_j(q'[t,j]),  j=3g+1,3g+2
```

Each slice is length `h`, ordered `(g, within_refine_group)`. There is no second Q RMS normalization. A final RoPE transform occurs inside `A` once for each query. With `o_t=concat_j O[t,j]`, the rest is common:

```text
y_t   = X_t^(l−1) + W_O o_t
u_t   = RMS_{γ_2}(y_t)
X_t^l = y_t + W_Fdown(SiLU(W_gate u_t) ⊙ (W_Fup u_t))
z_t   = E RMS_{γ_f}(X_t^N)                                  # [V]
```

Zero padding residuals after each block (and on embedding). Pad queries have no semantic output; see the mask sentinel in the blueprint. For scored positions with target `y=tgt_t`, let `LSE=logsumexp(z_t)` and `loss_t=LSE−z_t[y]+10^-4 LSE²`. Average over the count of scored positions in the full optimizer update. Evaluate NLL with the regularizer removed. Differentiation of the regularized row gives `(1+2λ LSE)softmax(z_t)−one_hot(y)`, divided by the effective target count. Use shifted labels and ignore cross-document targets. No auxiliary loss is necessary. A future auxiliary objective would be a separate trained factor.

## What follows mathematically

**Causality and isolation.** The embedding is token-local. Induct over layers: if the input at each position only depends on the same-segment prefix, per-position projection and position-only rotation also satisfy that condition. Both attention calls only sample `J_t`. The bridge uses only position `t`'s first read and value. Residual, FFN and the head are token-local, so output `z_t` depends on at most `x_≤t` in that segment and predicts `x_(t+1)` whenever the target is eligible. The current token and its KV may be read. Cross-document loss masking is additional to attention isolation. Full forward and append-only decoding agree in real arithmetic by the same induction, because stored K/V of any earlier position depend only on its own prefix. Backend floating point can differ.

**Conditional addressing.** At fixed block input at `t` and fixed keys, ordinary same-layer read weights do not vary with earlier numerical values. For a probe group with causal probability `α_u`, `∂(O_p−V_t)/∂V_u = (α_u−1[u=t])I`. Let `D` be the Jacobian of the sliced bridge followed by `Rot(p_t)`. The variation of the second head's pairwise log-odds for keys `i,j` under a perturbation of probe-group `V_u` is `(K_i−K_j)^T D (α_u−1[u=t]) ΔV_u / sqrt(h)`. It can be nonzero, for example with positive probability on an earlier key, a nonzero projected direction, and distinct keys along that direction. This is a statement about one layer under interventions on projected tensors. It does not imply strict function-class inclusion at equal parameter budget against a full stack. Identical keys cannot be separated by the new query, and histories with identical probe summaries can induce the same correction.

For a concrete witness use one group and two visible positions. Set the current probe and base refine queries to zero. Hold current value at zero and let the previous value be `a e_1`, so the first read is `a e_1/2`. Choose `U,W` to transmit its first coordinate into the first refine head, and set the difference of the two rotated keys to `Rot(p_t)e_1`. When `a` varies, the refine log-odds vary as a nonconstant scaled `tanh`; ordinary GQA keeps the odds at one with the same zero base query. The rank of the local Jacobian of the full bridge evidence-to-query map is at most `r`, since all directions pass through `U`.

**Centering.** A common translation of every eligible value in a probe group, including `V_t`, leaves the correction and all refine attention probabilities invariant at fixed Q and K. It can still translate direct attention outputs. One eligible position has exactly zero centered evidence in real arithmetic. Identical values also give zero; distinct but canceling values can do the same. Centering blocks a particular constant-mode contribution, not generic shortcuts or state collapse.

**Bounds and gradients.** `||δ_slice||₂≤0.5√h`, giving `|Δlogit_i|≤0.5 ||K_i||₂≤0.5√h ||γ_K||∞`. The smooth map `b=c/(1+||c||²/k)^0.5` has tangential derivative `(1+||c||²/k)^−1/2` and radial derivative `(1+||c||²/k)^−3/2`; both are at most one. With finite parameters, the bridge Lipschitz bound is `0.5||W||₂||U||₂`. This does not bound learned scales or the entire depth's gradient. Tanh saturation can reduce gradients. Ordinary autodiff must flow through both attention reads, shared K/V, the subtraction and both factor matrices. `∂L/∂U=0` via the bridge on the first update with `W=0`; a nonzero `∂L/∂W` requires nontrivial first evidence and nonzero upstream signal. No fixed-point convergence claim is needed for two acyclic reads. A hypothetical extra round is a changed model.

**Reductions.** With zero bridge output the split computation exactly agrees with ordinary GQA at the same FFN width and weights in real arithmetic. Consequently a reference can compare the split and fused execution independently of learning. Since the first pass has `G` heads and the second has `2G`, the total query-key and probability-value matrix multiplies equal those of conventional `H`-head GQA on the identical support. Each modified block adds `kr+2kr=dr` matrix parameters while removing `3d(r/3)=dr` FFN weights. One token uses each added weight once. The cache stores precisely one K/V pair per group, layer and valid context position.
