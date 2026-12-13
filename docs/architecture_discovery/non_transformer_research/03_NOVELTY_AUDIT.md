# 03 — Novelty audit for H1, H2, H3

Method: for each hypothesis, the minimal mathematical statement was fixed first, then
matched against verified prior art (arXiv abs/HTML pages fetched 2026-12-10; cluster C
audit). "Overlap" means the same update/read equations up to renaming. Verdicts use
three grades: **prior art** (same mechanism exists), **narrow gap** (a specific
formulation not found in checked sources — not proof of global novelty), **renaming risk**.

## H1 — Event-Driven Predictive Memory

Minimal statement: memory write strength `g_t ∈ [0,1]` is a learned function of the
incoming token (its predicted informativeness); tokens with `g_t≈0` do not update memory.

| Prior art | Overlap |
|---|---|
| Skip RNN (Campos et al. 2017, arXiv:1708.06834) | Hard binary version: `h_t = h_{t-1}` if skip gate fires, else RNN update; budget penalty on update count. Direct ancestor at state level. |
| DeltaNet (Yang et al. 2024, arXiv:2406.06484, HTML §2.2 verified) | Soft differentiable descendant: write strength `β_t = σ(W_β x_t)` multiplies the associative write; `β_t→0` = no write. Learned end-to-end from LM loss. |
| Titans (Behrouz et al. 2024, arXiv:2501.00663, HTML §3.1 verified) | Importance = surprise: per-token learned gates θ_t, η_t, α_t scale a gradient-magnitude write `S_t=η_tS_{t-1}−θ_t∇ℓ`, plus data-dependent forgetting `(1−α_t)`. |
| Mamba selective SSM (2023) / GDN (2024) | Input-dependent Δ_t / decay+β gates modulate retention and write per token — selectivity is the mechanism's headline. |
| ARMT (Rodkin et al. 2024, arXiv:2407.04841) | Segment-granular event writes into an associative matrix (chunk-level importance gating). |
| PheromoneLM (Fu et al. 2026-12-01, arXiv:2612.00773) | Write strength modulated by key-direction frequency (online ridge) — anti-frequency importance gating on a matrix memory, 89.56M params. |
| ACT for RNNs (Graves 2016, arXiv:1603.08983) | Different axis (compute depth per token, not write gating) — counterexample to "difficulty-adaptive allocation is new", not the same mechanism. |
| Phased LSTM (Neil et al. 2016) | Clock-driven sparse updates: event = time phase, **not** content importance. Useful boundary case showing H1's content-gating is the specific claim — and it is already covered by the rows above. |

**Verdict (split by gate function — the three are different mechanisms):**
(a) gate from `x_t` only (β_t): prior art (DeltaNet/GDN). (b) gate from the *current*
retrieval error, e.g. `||S_{t-1}k̂_t − v_t||` — computable before the write at
`O(dk·dv)` cost equal to the write itself: prior art in substance (the delta update
already applies this error vector; Titans' surprise is its gradient-norm sibling) —
walling the write behind this gate saves no FLOPs. (c) gate from *predicted future
usefulness* (value-of-information): **narrow unproven gap** — no checked source states
it. Its training problem is severe (04 §H1): the loss never rewards a skipped write
whose value would only appear hundreds of tokens later, so gradient signal for the
gate is delayed and high-variance. Note H1's strongest form in 04 (gate also sees
`S_{t-1}`) is *not* matched against (a)'s prior art alone — it falls under (b)/(c).
**Renaming risk: high** —
any implementation that computes `β_t` from `x_t` and multiplies a delta/write term is
DeltaNet/GDN with a new name. H1 is therefore **excluded as a standalone own-architecture
claim**; its soft form is already inside Candidate A (§10) as the β gate, and its hard
form is a falsifiable ablation only if A passes P1.

## H2 — Multi-Timescale Nonlinear Dynamics

Minimal statement: coupled states `S^fast, S^med, S^slow` with different update rates
and *nonlinear cross-coupling* (fast writes into slow, slow modulates fast), all
nonlinear recurrences.

| Prior art | Overlap |
|---|---|
| Clockwork RNN (Koutnik et al. 2014, arXiv:1402.3511) | Direct ancestor: modules at fixed per-module clock rates, hierarchically coupled nonlinear RNNs. Tested 2014 at tiny scale; never at LM scale in checked sources. |
| Hierarchical Multiscale RNN (Chung et al. 2016, arXiv:1609.01704) | Learned soft boundaries gate updates between layers at different timescales without boundary supervision — closest classic to nonlinear coupled multi-timescale. |
| Phased LSTM (2016) | Per-neuron learned periods/phases = heterogeneous timescales inside one nonlinear cell. |
| HGRN (Qin et al. 2023, arXiv:2311.04823) / HGRN2 (2024, arXiv:2404.07904) | Timescale separation achieved *linearly*: layer-monotone forget-gate lower bounds (HGRN), outer-product state expansion (HGRN2). Counterexample to "nonlinear coupling is needed for timescale separation". |
| RG-LRU in Griffin (De et al. 2024, arXiv:2402.19427); RetNet per-head γ; RWKV-6 per-channel w; S4D/Mamba log-spaced Δ | Per-channel/head multi-timescale *linear* decays are standard practice. |
| BASED (2024) / Hymba (2024) | Two-timescale splits by module/head (exact-local + compressed-global; attention heads + SSM heads) — hybrid, hence outside the §2 hard constraint for the main architecture, but prior art for the decomposition idea. |
| FoX (Lin et al. 2025, arXiv:2503.02130) | Per-head learned forget rates = multi-timescale decay inside attention; strong control showing decay alone can yield gains attributed to recurrence. |

**Verdict: prior art in every decoupled/linear form; narrow gap only for the literal
nonlinear-coupled form at LM scale** — no verified source combines nonlinear
cross-timescale coupling with an associative memory in an LM. Scope qualification:
only *per-token* coupling destroys associative-scan/chunkwise forms; coupling at chunk
boundaries (slow state updated per chunk, gates modulated by previous chunk's slow
state) remains chunkwise-trainable — so "NO-GO" here is a cost/evidence deferral for
the per-token form, not an impossibility claim for all coupled forms (R7). The honest sequence is therefore:
(i) test whether *timescale separation itself* helps at equal budget — that is exactly
Candidate B vs control C0 (§10, §09 P1/P2); (ii) only if B wins, test coupling as the
next ablation. **H2-as-stated (nonlinear coupled) is NO-GO for immediate implementation**;
its linear skeleton is Candidate B.

## H3 — Predictive Error-Correcting Memory

Minimal statement: predict the memory's response, compute an error, and write a
correction proportional to that error into an associative memory.

| Prior art | Overlap |
|---|---|
| DeltaNet (2024, HTML-verified equation) | **Exact match**: `S_t = S_{t-1} − β_t(S_{t−1}k_t − v_t)k_tᵀ`. Prediction `S_{t−1}k_t`, error `(S_{t−1}k_t − v_t)`, correction along `k_t`; equivalently one SGD step on `½‖Sk_t−v_t‖²` (Widrow–Hoff/LMS lineage, as the paper itself notes). |
| Gated DeltaNet (2024) | Same update + learned scalar decay gate (rapid erasure). The closest published H1+H3 composite. |
| Titans (2024, HTML-verified) | `∇‖M(k_t)−v_t‖²` with momentum and learned decay — the same correction for a nonlinear (MLP) memory, plus `S_t` surprise state. |
| Kronecker Delta Rule / KronLSTM (Hartl et al. 2026, arXiv:2610.26834) | Error-correcting revision of an associative matrix along a single chosen direction (Kronecker-structured). |
| PheromoneLM (2026, arXiv:2612.00773) | Recursive least squares (online ridge) on a matrix memory — the closed-form sibling of the delta rule. |
| TTT layers (Sun et al. 2023/24) | State = model weights updated by one self-supervised GD step per token; TTT-Linear collapses toward the delta/linear-attention family. |
| Predictive coding (PredNet review, Rane et al. 2019/20, arXiv:1906.11902) | Hierarchical prediction-error propagation, but errors live in feature/pixel units, not in a token→value associative matrix — different mechanism; evidence for LM transfer absent. |
| GDN-2 / EDA / OSDN (2026 frontier) | Decoupled erase+write gates (GDN-2, arXiv:2605.22791), pre-write erasure step (EDA, arXiv:2606.26560), preconditioned delta step (OSDN, arXiv:2605.13473) — the delta-update class is actively iterated in 2026 with independent instability reports (02 §3). |

**Verdict: prior art — the strongest of the three.** H3 as stated *is* the delta rule.
**Narrow gap (audit synthesis):** predict the *state change* `ΔS_t` with a
dynamics model and correct with a *state-space* error, rather than correcting retrieval
error `(Sk−v)`. No checked source states this formulation, and the predictive-coding
literature warns that top-down prediction gains often fail to scale (02/04). It is a
research question, not an architecture. **H3 is excluded as a novelty claim**; as a
mechanism it is tested honestly by Candidate A, which implements the published
coupled-gate delta update and must beat C0 under §05/T6+T10 and the §09 gates.

## Summary

| Hypothesis | Novelty verdict | Disposition in §10 |
|---|---|---|
| H1 Event-driven predictive memory | Prior art for x-only gates, hard skips, and current-error/surprise gates (Skip RNN → Δβ → Titans). Narrow unproven gap: future-value gating only. | No standalone candidate. Soft form = β gate inside A; hard form only as post-A ablation |
| H2 Multi-timescale nonlinear dynamics | Prior art in linear/decoupled form (CW-RNN→HGRN2/RG-LRU). Narrow gap: nonlinear coupling + associative memory at LM scale; per-token coupling forces sequential training, chunk-boundary coupling does not. | Linear skeleton = Candidate B. Per-token nonlinear form: NO-GO now (cost deferral), revisit only if B wins |
| H3 Predictive error-correcting memory | Prior art — exact DeltaNet equation. Narrow gap: state-change prediction ≠ retrieval-error correction (no checked instance, no LM evidence). | No novelty claim. Mechanism tested as Candidate A (GDN-1 class) |

Nothing in this audit supports calling any of H1–H3 a new architecture. What remains
legitimate — and is the subject of §09/§10 — is an empirical question: do these
*known* mechanisms, implemented cleanly in pure PyTorch at 10M, beat a plain recurrent
control and approach the Transformer baseline at iso-token/iso-FLOP? That question is
open, falsifiable, and cheap to answer at screen scale. It does not need a novelty claim.
