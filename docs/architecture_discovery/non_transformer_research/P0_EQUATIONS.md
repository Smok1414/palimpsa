# P0 equations and clean-room record (09_EXPERIMENT_PLAN.md item 7)

Implementation: `palimpsa/nontransformer.py`. Tests:
`tests/test_t14_nontransformer_p0.py` (24 tests, fp64 seq-vs-chunk equivalence).

## Candidate A — coupled gated delta-rule matrix memory (DeltaMixer)

Equations transcribed from paper text only:
- DeltaNet update: Ding et al./Yang et al., "Parallelizing Linear Transformers with the
  Delta Rule over Sequence Length", arXiv:2406.06484 (abstract + HTML §2.2 as fetched
  in the 2026-12-10 audit).
- Gated form: Yang, Kautz & Hatamizadeh, "Gated Delta Networks", arXiv:2412.06464
  (abstract; scalar decay composed with delta rule). Project's own summary of the
  gated equation: `docs/decisions.md` 2026-11-21 entry.

Code consulted: **none** for A. The official NVIDIA GatedDeltaNet repository is under
NVIDIA Source Code License-NC (verified on its repo page during the audit) and was not
opened for code; FLA Triton kernels were not used. Chunkwise algorithm derived in-repo:

```
State M in R^{dk x dv} per head.  khat = k/||k||_2, beta_t,w_t in (0,1)^H scalars.
M_t = w_t (I - beta_t khat_t khat_t^T) M_{t-1} + beta_t khat_t v_t^T     (decay does not scale current write)
y_t = M_t^T (q_t/sqrt(dk))
```

Chunkwise (chunk=64): with cumulative decay `W_i = prod_{j<=i} w_j` inside the chunk and
scaled state `Mtilde_i = M_i/W_i`, scaled targets `T_i = v_i/W_i`, the decay-free delta
recurrence is solved per chunk by the strictly-lower triangular system
`(I + L) U = beta * (T - K M0)`, `L[i,j] = beta_i (k_i . k_j)` for `j<i`;
outputs `y_i = W_i [M0^T q_i + sum_{j<=i} (q_i . k_j) U_j]`;
chunk-end state `M = W_last (M0 + K^T U)`. Validated against the sequential loop in fp64
to <1e-9 (forward) / <1e-7 relative (gradients), regimes: T in {1,37,64,65,130}, duplicate
keys, beta saturated {0,1}.

Design choices fixed for P0 (not in §10, recorded here): beta bias init 0 (sigmoid 0.5);
decay bias init from per-head half-lives log-spaced 16..512 tokens
(`w_h = 2^{-1/hl_h}`); depthwise causal conv kernel 4 (no bias) + SiLU on q,k,v;
mixer core in fp32 under `autocast(enabled=False)` (fp16 autocast otherwise overflows
on scaled chunk quantities — measured NaN, fixed by the autocast-off core).

## Candidate B / control C0 — gated linear recurrence (GatedLinearMixer)

Anchors (abstracts fetched 2026-12-10): HGRN arXiv:2311.04823 (forget-gate lower bound
increases with layer); HGRN2 arXiv:2404.07904 (outer-product state expansion, parallel
form). Licence of the HGRN2 repo was not verified in the audit; **no code consulted** —
equations below are this project's design in that class.

```
f_t = 0.8 + 0.2*sigmoid(W_f x_t)   per key-channel (B);  C0: f = exp(decay_log) fixed per channel
M_t = diag(f_t) M_{t-1} + k_t v_t^T ,   y_t = RMSNorm_v(M_t^T q_t)   (read normaliser per section 10)
```

Chunkwise: cumulative log-decay `Lam = cumsum(log f)` per chunk;
`Khat = k/exp(Lam)`, `Qhat = q*exp(Lam)`; masked `Qhat Khat^T V` plus initial-state term
`M0^T Qhat`; chunk-end state `diag(exp(Lam_last)) (M0 + sum_j Khat_j v_j^T)`.
Q/K RMSNorm per head (Palimpsa convention). Init: B forget bias from per-channel
half-lives log-spaced 4..4096 (through the 0.8 lower bound); C0 `decay_log` init
`log 2^{-1/hl}` same grid.

## Common skeleton / semantics

Pre-norm RMSNorm blocks (RMSNorm from `palimpsa/model.py`), SwiGLU MLP (bias=False,
Palimpsa MLP shapes), tied embedding/head, final RMSNorm. State semantics (frozen in
§10): zero at each 1024-token training window start; no reset at EOS inside a window;
decode carries state across EOS. `d_ff`: A=832, B=704, C0=832 (iso-parameter band;
recounted in code, §09 P0 item 4). Init: 2D params N(0,0.02), output projections
scaled by `1/sqrt(2L)` (Palimpsa `reset_parameters` convention).

Deviations from §10 sketch, recorded: (1) §10 B lower bound was written 0.9 — implemented
0.8 so the half-life-4 init (lambda=0.841) is representable; (2) §10 A's equation is
transposed relative to papers' S^T convention — implementation fixes M in R^{dk×dv}
with `y=M^T q` throughout (mathematically the same family); (3) B/C0 read gained the
explicit RMSNorm normaliser that §10's B equation denoted by `/normaliser`.

## Addendum 2026-12-10 — C0 bounded-decay fix (P1 precondition)

Failed version (archived at `runs/p0_nontransformer/nontransformer_unbounded_c0.py.bak`):
`f = exp(decay_log)` unconstrained below ⇒ learned decay_log → −∞ on some channels ⇒
per-chunk cumulative decay F → 0 ⇒ `Khat = k/F` explodes (state RMS 3e24→3e35 in smoke;
loss stayed finite only because the read RMSNorm cancels scale). Fix (same parameter
count, same init grid as B, still input-independent — no new capability):

```
f_c = 0.8 + 0.2 * sigmoid(theta_c)   in (0.8, 1) for every channel c, theta learned per channel
theta_c init: logit((lambda_c - 0.8)/0.2), lambda_c = 2^{-1/hl_c}, hl log-spaced 4..4096
```

The considered alternative `exp(-softplus(theta))` is bounded above by 1 but not below
(theta→+∞ ⇒ f→0), so it does not by itself remove the explosion; the sigmoid-affine form
guarantees `F_cum >= 0.8^64 ≈ 6.3e-7` per chunk (`1/F <= 1.6e6`, fp32-safe) for *all*
theta, including extremes (tested at theta=±60). Requalification:
`tests/test_t15_c0_bounded.py` (boundedness, extremes, fp64 seq/chunk grad equivalence)
+ identical smoke (seed 555, 344 steps): RMS medians 379→456, ratio 1.20, no abort
(`runs/p0_nontransformer/c0_requalify.json`).
