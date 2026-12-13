# Mathematical specification

## Conventions and backbone

Let $x\in\{0,\ldots,V-1\}^{B\times T}$, $1\le T\le1024$. Use one-origin positions $t$ in sums and zero-origin $p=t-1$ for RoPE. A row is a causal packed stream: EOS is visible to later positions in its row, as in current plain Base. Rows are independent. Training windows have no padding. Evaluation accepts equal-length batches or right padding with per-row valid lengths; padding never updates live state, attends to valid future positions, contributes a scored logit, or becomes a cache entry. Implement equal-length buckets first. An independent request always starts with empty caches. [Base code](../../palimpsa/model.py) · [Loader](../../palimpsa/loader.py)

$E\in\mathbb R^{V\times d}$ is the only embedding/head matrix. Use column vectors $h^0_t=E_{x_t,:}^{\mathsf T}\in\mathbb R^d$ for equations. $N_\gamma(h)=\gamma\odot h/\sqrt{d^{-1}\sum_i h_i^2+\epsilon}$ with $\gamma\in\mathbb R^d$ and $\epsilon=10^{-6}$. Q/K norms use the head dimension in place of $d$. Every block has separate gains for its two input norms. For block input $h$ let $u=N_1(h)$. Odd blocks use

```text
Q = W_Q u reshaped to [B,T,H,h_head]      W_Q [d,d]
K = W_K u reshaped to [B,T,G,h_head]      W_K [k,d]
V = W_V u reshaped to [B,T,G,h_head]      W_V [k,d]
d = H h_head, k = G h_head, H = 3G, h_head = 64 in production shapes
q[t,j] = R[p] RMSNorm_Q(Q[t,j])          gamma_Q [h_head], shared across Q heads
k[s,g] = R[s-1] RMSNorm_K(K[s,g])        gamma_K [h_head], shared across KV heads
score[t,j,s] = dot(q[t,j], k[s,g]) / sqrt(h_head) for s <= t, otherwise -inf
o[t,j] = sum(s <= t) softmax_s(score[t,j,:])[s] * V[s,g], g = j // 3
m[t] = W_O concat_j(o[t,j]),             W_O [d,d]
```

$R[p]$ rotates split halves with angle $p\,10000^{-2i/h_{head}}$ for pair $i=0,\ldots,h_{head}/2-1$. Only valid keys are eligible. After either mixer, form $y_t=h_t+m_t$, $v_t=N_2(y_t)$, and $h'_t=y_t+W_D[\operatorname{SiLU}(W_Fv_t)\odot (W_Uv_t)]$, with $W_F,W_U\in\mathbb R^{f\times d}$, $W_D\in\mathbb R^{d\times f}$ and bias-free matrices throughout. Final logits are $z_t=E N_f(h^L_t)\in\mathbb R^V$, with independent final gain $[d]$.

## Ordered Window mixer

Let the block's width be $r$ and $W=128$. Write the three preactivations from $W_Iu_t\in\mathbb R^{3r}$, $W_I\in\mathbb R^{3r\times d}$.

```text
a_t = tanh(pre_a)     b_t = tanh(pre_b)     g_t = sigmoid(pre_g)       each [B,T,r]
I_t = [max(1,t-W+1), t], n_t = |I_t|
A_t = sum(i in I_t) a_i, B_t = sum(i in I_t) b_i
M_t = sum(i<j in I_t) (a_i ⊙ b_j + sigma b_i ⊙ a_j)
xi_t = M_t / n_t, s(xi) = xi / (1 + |xi|)                             each [B,T,r]
w_t = concat(A_t / n_t, B_t / n_t, g_t ⊙ s(xi_t))                     [B,T,3r]
m_t = W_S w_t                                                       W_S [d,3r]
```

$\sigma=-1$ is the lead and $\sigma=+1$ is the control. Each event row is projected once. A gate is always read for the current output and is never cached. The diagonal $i=j$ is absent. At a singleton, both modes return exactly zero pair feature in real arithmetic. The first-order lanes are ungated. Scaling the pair feature by $n$ keeps a single interaction at order $1/n$ before the bounded readout. Under independent zero-mean event coordinates, the pair sum has variance proportional to the number of pairs, so this scaling also keeps its standard deviation from growing with length. Correlated or biased features can still saturate the readout.

## Concatenation, prefix and eviction

A summary of an interval is $S=(A,B,M,n)$. Concatenating a left interval $X$ and a right interval $Y$ gives first-order sums and count by addition, and
$M_{XY}=M_X+M_Y+A_X\odot B_Y+\sigma B_X\odot A_Y$.
The cross term accounts for pairs with one index in each interval. For three intervals the expansion contains each internal term and each of the three ordered cross terms once with the same sign under either association. Zero is an identity. The operation is noncommutative for the signed mode and commutative for the symmetric mode. Its definition does not require a token-to-token learned transition.

For a vectorized batch let $(P_t,Q_t,R_t)$ be the full prefix summary, zero at $t=0$, then

```text
P_t = sum(i<=t) a_i       Q_t = sum(i<=t) b_i
R_t = sum(j<=t) (P_(j-1) ⊙ b_j + sigma Q_(j-1) ⊙ a_j)
k = max(0,t-W)
A_t = P_t - P_k           B_t = Q_t - Q_k
M_t = R_t - R_k - P_k ⊙ B_t - sigma Q_k ⊙ A_t
```

The final equation solves the concatenation identity for the suffix. A fused two-lane cumulative sum and a second cumulative sum implement this without a pair plane. For decode, keep chronological source pairs for at most $W$ positions and the three current summary vectors. For a full ring, remove the oldest $(a_o,b_o)$ on the left using updated $A'=A-a_o$, $B'=B-b_o$, $M'=M-a_o\odot B'-\sigma b_o\odot A'$. Decrement count. Append $(a,b)$ on the right using $M''=M'+A'\odot b+\sigma B'\odot a$, $A''=A'+a$, $B''=B'+b$ and increment count. With free slots the append uses the unchanged old summary. Read after insertion. Eviction never subtracts the oldest pair's self-product. Initial summaries, ring storage and count are zero.

## Causality and serving state

At fixed parameters the embedding at $t$ is a function of $x_t$. Assume every block input row $u_s$ depends only on $x_{:s}$. GQA at $t$ reads $s\le t$, and summary equations use only event rows $i,j\le t$. The gate, norms, residuals and FFN operate at their own position. This proves by induction that every output logit at $t$ is a function of $x_{:t}$. The loss can supervise it with $x_{t+1}$. Differentiation through later targets during training does not introduce a forward dependency. Batch rows are independent. Suffix subtraction algebra cancels older entries of this block's direct rolling statistic. An older token may still affect a newer event through previous GQA.

Cache for each request:

- At each ordinary block store compact post-QK-norm, post-RoPE K and unrotated V, respectively $[G,S,h_{head}]$, for $S$ accepted tokens. Each is projected from that block's input at the original position. Q, expanded heads and attention weights are ephemeral.
- At each window block store the FP32 ring $[W,2,r]$, FP32 summary $[3,r]$, a valid count and ring cursor. The source pairs are post-tanh. A prefilling pass seeds both the ring in chronological order and the summary after its final valid token. The ring's oldest index is zero after fully seeding chronological data. A partially seeded ring appends into successive free slots. A full ring updates the oldest slot then advances the cursor modulo $W$.
- Store an absolute next-position counter, valid length, per-layer mode and model/request association. Reject input above the supported context cap in the reference. To reproduce a rolling context policy after the cap, explicitly rebuild all state on the retained window with positions reset. Dropping oldest KV alone while keeping contextualized remaining rows has different semantics.

Full training forward, prefill and sequential decode agree in real arithmetic when input, positions, weights, mode, valid prefix, arithmetic and boundary policy agree. Prefill may emit only the last logit. To append a chunk, exact GQA uses support $s\le S_{old}+j$ for local query offset $j$ starting at zero. Generic upper-left rectangular causal masking is unsafe for that append. The portable reference chunk path is repeated single-token decode. A vectorized chunk implementation must seed every window block from the old summary and event tail or recompute the matching latest windows. A one-query unpadded full-prefix append needs no triangular mask. Request reorder, fork and batch shrink must move all layer banks/rings and counters together. Padded or reset requests must carry correct valid-length masks or be bucketed. Floating point order, AMP casts and SDPA kernels can change rounding, so verify error and evictions through the cap. [Checks](validation.json)

## Objective and backward

For scored positions $\mathcal I$, let $L_t=\log\sum_{j=0}^{V-1}\exp z_{t,j}$, $\lambda=10^{-4}$, and minimize $|\mathcal I|^{-1}\sum_{t\in\mathcal I}(L_t-z_{t,y_t}+\lambda L_t^2)$. Report pure CE in evaluation. The logit gradient is $[(1+2\lambda L_t)\operatorname{softmax}(z_t)-e_{y_t}]/|\mathcal I|$ for scored positions, zero otherwise. The tied matrix receives both the output outer products and input-lookup scatter additions. No additional objectives or heads. Use FP32 logsumexp and finite true targets.

For any matrix map $Wx$, $\bar W$ sums $\bar y x^{\mathsf T}$, and $\bar x\mathrel{+}=W^{\mathsf T}\bar y$. For RMSNorm set $\rho=\sqrt{\operatorname{mean}(x^2)+\epsilon}$ and $c=\bar y\odot\gamma$. Then $\bar x=c/\rho-x(x^{\mathsf T}c)/(d\rho^3)$ and $\bar\gamma\mathrel{+}=\bar y\odot x/\rho$. Use $h_{head}$ for the Q/K norm dimension. RoPE backward uses $R^\mathsf T$. On valid attention keys at one query/head, $\bar V_s\mathrel{+}=\alpha_s\bar o$, $\bar\alpha_s=V_s^{\mathsf T}\bar o$, $\bar\ell_s=\alpha_s(\bar\alpha_s-\sum_j\alpha_j\bar\alpha_j)$, $\bar q=\sum_s \bar\ell_s k_s/\sqrt{h_{head}}$ and $\bar k_s\mathrel{+}=\bar\ell_s q/\sqrt{h_{head}}$. Sum across shared KV heads and queries. For the SwiGLU product $p=\operatorname{SiLU}(e)\odot b$, apply $\bar e=\bar p\odot b\odot\operatorname{SiLU}'(e)$ and $\bar b=\bar p\odot\operatorname{SiLU}(e)$, with $\operatorname{SiLU}'(e)=\operatorname{sigmoid}(e)+e\operatorname{sigmoid}(e)(1-\operatorname{sigmoid}(e))$. All residual additions send their adjoint to both inputs.

For one window output let $(\eta_A,\eta_B,\eta_C)$ be the three slices of $W_S^{\mathsf T}\bar m_t$. Write $\mu_t=\eta_C\odot g_t\odot (1+|\xi_t|)^{-2}/n_t$, using the continuous softsign derivative at zero. For every $i\in I_t$, accumulate

```text
bar_a_i += eta_A / n_t + mu_t ⊙ [sum(j>i in I_t) b_j + sigma sum(j<i in I_t) b_j]
bar_b_i += eta_B / n_t + mu_t ⊙ [sum(j<i in I_t) a_j + sigma sum(j>i in I_t) a_j]
bar_g_t += eta_C ⊙ s(xi_t)
```

For every preactivation apply $1-a^2$, $1-b^2$ or $g(1-g)$ as appropriate and propagate into $W_I$ and the block norm. No gradient crosses an inference cache. In training, autograd of the vectorized prefix algorithm implements the same derivatives in real arithmetic. Prefix-sum backward is a reverse cumulative sum; indexed prefix reads accumulate adjoints with scatter-add. Avoid materializing the displayed per-window gradient expressions.

## Stability and expressivity

Use baseline initialization: gains are one, matrices are zero-mean Gaussian with standard deviation 0.02 except attention output, window output, and FFN down matrices, which use $0.02/\sqrt{2L}$. Independently initialized event projections permit signed-path gradients whenever context and downstream sensitivity permit. Gate logits start near zero in typical normalized inputs. Log quantiles before and after tanh, and for the pair state before and after softsign. On finite valid event values, $|A|,|B|\le n$, $|M|\le 2{n\choose2}$ and $|z|\le n-1$ per channel. Softsign bounds the gated readout by 1, with derivative in $(0,1]$. A single target's derivative through $s(M/n)$ to one input event coordinate is at most $(n-1)/n$, and mean derivatives are $1/n$. Swapping adjacent rows at fixed gate changes only their shared ordered pair. The signed readout moves by at most $4/n$ because softsign is 1-Lipschitz, while the symmetric readout is invariant. Many targets can add gradients to a source and projection norms can amplify them. The bound is local to one output feature.

Project with the configured dtype, convert event/gate preactivations to at least FP32, and keep cumulative sums, products, rolling state and divisions in FP32, or FP64 for the reference. Check preactivation finiteness during debug and sampled telemetry. Normalization uses FP32 reductions. Global prefixes can reach $|R|\le T(T-1)$ per channel, and subtraction can amplify relative error for a small tail statistic. Decode eviction and append also accumulate cancellation error. At $T=1024$ the bounds avoid FP32 overflow and give no relative-error guarantee near zero. The fallback for failed tolerances is short block-local summaries merged with their intersecting suffixes, and optional periodic ring resummarization with measured cost and explicit phase semantics. Keep fallback out of the initial matched graph. [CPU stress](validation.json)

With scalar projected A=$(1,0)$, B=$(0,1)$ and a common terminal zero event, A-then-B and B-then-A have matching first totals and gate. The symmetric statistic is $+1$ in both, while the signed statistic is $+1$ and $-1$. ABBA and BAAB, with the same terminal event, both have totals $(2,2)$ and zero signed statistic. The witness and collision apply to frozen event rows and are compatible with both backbones learning additional order features elsewhere.
