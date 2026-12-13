# 10 — Final recommendation

Decision requested from the owner. **No implementation, training, or GPU/paid launch
was started for this report, and none is authorised by it.** Each future launch needs
its own «ок» with hours/dollars (rules 2, 10, 17).

## Verdict on the three hypotheses (as own-architecture claims)

| Hypothesis | Verdict |
|---|---|
| H1 Event-driven predictive memory | **NO-GO as a novel mechanism** — prior art (Skip RNN 2017 hard form; DeltaNet β_t soft form; Titans surprise gating; PheromoneLM 2026). Narrow unproven gap (pre-write predicted-value sparse gating) is not implementable as a first candidate: credit assignment + pure-torch FLOPs problem (04 §H1). |
| H2 Multi-timescale nonlinear dynamics | **NO-GO in the nonlinear-coupled form now** — prior art in all linear/decoupled forms (Clockwork RNN → HGRN2/RG-LRU); the coupled form destroys chunkwise parallelism (02 §4, 04 §H2) with no LM-scale evidence. Its linear skeleton survives as Candidate B. |
| H3 Predictive error-correcting memory | **NO-GO as a novel mechanism** — mathematically identical to the DeltaNet update (HTML-verified equation, 03 §H3), with Titans/KronLSTM/ridge siblings. The mechanism itself remains worth *testing* (Candidate A) — testing is not a novelty claim. |

## Recommended candidates for further checking (maximum three; two proposed, third slot NO-GO)

**Classification (binding):** Candidates A and B below are *control-class* mechanisms in
the sense of task §2 (linear-attention/DeltaNet family are permitted as controls, not
automatically an own architecture). This report claims **no own-architecture novelty**
for either. What is proposed is an empirical check of known mechanisms; if either passes
every gate in §09, the result would justify designing a novel component on top — that
design is a separate future decision, not authorised or implied here. The novelty
verdicts on H1–H3 above stand regardless of the check outcomes.

Both candidates are **known mechanisms implemented clean-room from published equations**
(no copied code — GDN code is NVIDIA-NC, 02 §3; HGRN2 licence not verified in this
audit, so equations-only as well). Both share the Palimpsa skeleton (tokenizer, tied
embedding, RMSNorm, SwiGLU FFN, seq 1024, S2 training protocol) so that the *mixer* is
the only variable, and both are judged against a plain recurrent control C0 and the
existing Base reference under §09.

### Candidate A — Coupled gated delta-rule matrix memory (GDN-1 class)

Update per head, with parameterisations fixed here as design choices (P0 must freeze
these exact forms before any code):

```
k̂_t = k_t / ||k_t||_2        (L2 per head — design choice; NOT Palimpsa's RMSNorm QK-norm)
β_t = sigmoid(W_β x_t) ∈ (0,1)^H        scalar write/erase gate per head
w_t = sigmoid(W_w x_t) ∈ (0,1)^H        scalar decay per head
M_t = w_t (I − β_t k̂_t k̂_tᵀ) M_{t-1} + β_t k̂_t v_tᵀ        (M in R^{dk×dv}; decay does not scale the current write)
y_t = M_tᵀ q_t ,  q_t scaled by 1/sqrt(dk)
short depthwise causal conv (kernel 4) + SiLU on q,k,v before the recurrence
```

Stability note: the classical LMS-type bound needs effective `β_t·||k̂||² < 2`; with
L2-normalised keys `||k̂||²=1`, so `β_t∈(0,1)` satisfies it per-token — this is why
L2 (not RMSNorm) is specified. State dtype (fp32 vs fp16) is decided by the P0 drift
test (§09), not assumed.

Source equations: DeltaNet arXiv:2406.06484; Gated DeltaNet arXiv:2412.06464.
Why this one: strongest verified recall-at-fixed-state evidence among pure recurrent
options (DeltaNet/GDN lines in 02 §3; Zoology/Based show write-only states are the weak
class — erase-then-write directly addresses interference); it is the honest
operationalisation of H3 (+H1's soft gate) with a falsifier (T6/T10 + macro NLL).
Weaknesses: chunkwise-WY backward is the main implementation risk (P0 gradcheck gate);
2026 instability reports concern the *decoupled* GDN-2 variant — A deliberately uses the
coupled scalar-β form plus state-norm abort (R5). Rationale stated plainly: GDN-2's
author-reported numbers are *better* than GDN-1 (Wiki ppl 15.90 vs 16.40, 02 §3), so
choosing GDN-1 is a risk judgement (competitor instability diagnoses + NC licence +
Triton-first implementations), not a quality ranking — if P0 shows the coupled form
trains stably and fast, revisiting GDN-2-class decoupling is a separate decision;
correction overwrites superseded facts (T6 dual-question scoring decides whether that
is fatal, 04 §H3).

### Candidate B — Multi-timescale gated linear recurrence with state expansion (HGRN2 class)

Proposed recurrence (design fixed here; HGRN2-class inspiration, not a claim of exact
HGRN2 replication — exact equations must be transcribed from the paper into the P0
equations note, §09 item 7):

```
f_t = lower + (1−lower)·sigmoid(W_f x_t)     per-channel forget gate, lower=0.8 (P0 implementation; allows half-life-4 init λ=0.841)
        (channel half-life init log-spaced 4..4096 tokens, as in Palimpsa FoX init)
M_t = diag(f_t^{(k)}) M_{t-1} + v_t k_tᵀ     expanded matrix state, dk=dv=64 per head
        (decay applied per key-channel; no erase term)
y_t = M_t q_t / (normaliser_t + eps)         linear-attention-equivalent read
```

Training: cumulative-decay chunkwise parallel form (diagonal decay ⇒ associative scan
over chunks), chunk size 64 (same as A, frozen here so workspace FLOPs are comparable).

Source anchors: HGRN arXiv:2311.04823 (layer-monotone forget lower bounds);
HGRN2 arXiv:2404.07904 (outer-product state expansion without extra parameters,
parallel form). Scale-adjacent evidence at abstract level only: a 70M–7B scaling-law
study including HGRN2 (arXiv:2406.16690, retrieved via the 2026-12-10 audit fetches).
Why this one: cheapest credible pure-PyTorch training path in the audit (parallel form
is the design point; no WY backward, no inner-loop differentiation — contrast R7);
directly tests whether *timescale separation at equal budget* helps (H2's surviving
core) against C0. Weaknesses: additive write has **no erase term** — noisy/contradictory
writes accumulate (T10 is its danger task); diagonal-core recall ceiling (Zoology/Based
caveat applies); benefit may reduce to "decay tuning", which FoX-style controls warn
about — hence C0 fixed-decay control at equal state (defined in §09).

**Control C0 (single definition, governs all files):** same trunk skeleton as B
(`d_ff=832` for C0 vs 704 for B, solely so C0's non-embedding count 9,301,248 also lands
in the ±2% band after removing the forget projection; verified arithmetic in P0),
mixer = fixed per-key-channel decay `λ` (learned log-decay parameters,
half-life init log-spaced 4..4096, *no* input-dependent gate), additive write
`M_t = diag(λ) M_{t-1} + v_t k_tᵀ`, read `M_t q_t` (no expansion normaliser beyond eps).
Same state shape, same projections. C0 differs from B only by input-dependent decay.

### Third slot — NO-GO / deferred

Nonlinear cross-timescale coupling (H2 literal) and hard event-skip gating (H1 literal):
both fail the P0 throughput/parallelism economics today and have no LM-scale anchor.
Revisit only if B wins its gates (then coupling is the next ablation) or A wins (then
hard-sparse β is the next ablation). Hyena/long-convolution was also considered: easiest
pure-torch implementation (FFT), but the strongest *independent negative* evidence in the
audit targets exactly this class (Zoology: gated-conv recall gap, 70M attention > 1.4B
gated-conv on recall) — it would be a control for implementation ease, not a candidate
for quality; excluded under the §2 hard constraint priority on memory-bearing mechanisms.

## Preliminary 10M configurations (derived arithmetic — recount mandatory at P0)

Common: `L=6, d=384, H=6, dk=dv=64`, tied embedding `32,000×384 = 12,288,000`,
seq 1024. Mixer projections `q,k,v,o`: `4·384·384 = 589,824`/layer. Norms per layer
(input RMS ×2 + q/k RMS ×2 heads-worth): `4·384 = 1,536`. `d_ff` differs per arm by
±1–2 steps of 64 **solely** to land non-embedding parameters inside ±2% of Base
(9,254,085–9,631,803); the step is frozen at the P0 recount. Note vs Base this bundle
also drops RoPE, replaces GQA (2 KV heads) with full-width qkvo projections, and cuts
`d_ff` from 1024 — arms A/B/C0 share one skeleton among themselves, but a P2 win/loss
*against Base* is a system-level comparison, while isolation of the mixer effect is
only against C0 (project A1–A3 convention, HANDOFF §2).

| Quantity | A (gated delta) | B (HGRN2-class) | Base (existing) |
|---|---|---|---|
| Mixer extras /layer | β+decay proj `2·384·6=4,608`; depthwise conv on q,k,v `3·384×4=4,608`; norms `1,536` → `10,752` | forget proj `384·384=147,456`; norms `1,536` → `148,992` (decay params in C0: `384`) | — |
| `d_ff` (param-matching) | 832 | 704 | 1024 |
| Non-embedding params (derived) | 9,354,240 (−0.94%) | 9,298,944 (−1.53%) | 9,442,944 |
| Total params (derived) | 21,642,240 (−0.41%) | 21,586,944 (−0.66%) | 21,730,944 |
| Forward FLOPs/token (derived) | ≈43.9 MF (trunk lin ≈18.7M + head 24.58M + state ops ≈0.6M) | ≈43.8 MF (gate proj inside trunk count; exp/cumprod outside matmul count) | 48.174 MF matrix proxy* |
| Training FLOPs/token (derived) | ≈131.7 MF matmul + chunkwise-WY workspace at frozen chunk=64 (P0 measures; range to be replaced by measurement) | ≈131.4 MF matmul + cumulative-decay workspace | 144.521 MF matrix proxy* |
| Decode state /sequence | matrix state `6·6·64·64=147,456` elems (0.56 MiB fp32 / 0.28 MiB fp16) + conv cache `6·3·384·3=20,736` elems | matrix state 147,456 elems (same shape, derived identically) + decay state negligible | KV cache `1536·T` elems; smaller than fixed state for T<96, 1.57M elems (3.0 MiB fp16) @T=1024 |
| Training tok/s (T4) | **unmeasured — P0 decides; abort < 18,872** | **unmeasured — P0 decides; abort < 18,872** | 37,743 (`runs/kaggle/s2_2/summary_s2-2.json` via HANDOFF §5) |

\* Matrix-FLOP proxy excluding norms/softmax/CE/exp work
(`docs/next_generation/08_COMPUTATIONAL_ANALYSIS.md` lines 5–13, table line 19;
derived in `docs/decisions.md` 2026-11-30). Candidate ranges are DERIVED from the
stated shapes at chunk=64, not measurements; P3 iso-FLOP budgets must be recomputed
from P0-measured tok/s, and wall-time verdicts govern on disagreement (§09 P3).
Document-boundary semantics (design decision, frozen here): training windows are
independent sequences — state is zero at each 1024-token window start and does **not**
reset at EOS inside a window (mirroring Base, whose attention crosses documents within
a window); decode carries state across EOS within one generated sequence, like a KV
cache. P0 tests chunk-boundary state passing under exactly this semantics.

All candidate numbers above are arithmetic derivations from the stated shapes, labelled
as such; none is a measurement or a quality forecast. This report makes **no point
prediction** of ΔNLL for either candidate — the literature (02 §3, R1) does not support
one at 1/100th scale, and Palimpsa's own history (GQA-7: −0.0074 macro at −12.5% speed)
shows how small real margins are.

## Concrete NO-GO conditions (pre-registered in §09; restated for the decision)

Candidate A and B each independently STOP if any holds:
1. P0: chunkwise≠sequential (outputs or grads, all regimes in §09), or T4 tok/s <
   0.5× Base median under the §09 profile protocol, or peak memory >13 GiB at
   micro-batch 16, or state-norm abort rule fires (§09).
2. P1: fails to beat C0 on the decisive synthetic tasks T3 or T10 (both candidates;
   T4 is secondary for B) with paired CI excluding 0 after Holm within P1's
   confirmatory family. P1 failure after its one allowed variant pass (§09) is final.
3. P2 iso-token: macro NLL > C0 − 0.010, or > Base + 0.005, **or any per-domain harm
   guard fires** (Δ vs C0 > +0.010 in any domain, or Δ_web vs Base > +0.005), or
   generation checks worse than C0 beyond the operational thresholds in §09
   (repetition +2 pp / code pass@1 −3 of 128). One labelled recipe-variant retry
   (exactly one of LR or warmup changed; counted in the Holm family) allowed; then final.
4. P3 iso-FLOP: iso-token win inverts at equal measured time (Δ vs C0 ≥ 0 excluding a
   win) — advantage was compute. Wall-time verdict governs over analytic FLOPs (§09).
5. P4 (3 seeds): mean Δ vs C0 > −0.010, or any seed Δ vs C0 ≥ 0, or mean Δ vs Base >
   +0.005, or a per-domain guard fires on the seed-mean. Note honestly: with n=3,
   "all seeds < 0" is a sign test at p=0.125 — weak evidence by itself; §09 therefore
   additionally requires |mean Δ| > 2·SE_seed, else seeds 4–5 are run before any GO.
6. Transfer failure at any gate: synthetic win with macro ΔNLL ≥ 0 vs C0 ⇒ NO-GO as LM
   architecture (§05 §3), regardless of synthetic scores. A floor-failed (INCONCLUSIVE)
   synthetic task never waives this: macro criteria must still pass on their own.

## Reconciliation with the 2026-11-21 decision ("GDN is not in the plan")

`docs/decisions.md` 2026-11-21 excluded GDN from the S2 program for four reasons:
(1) it does not answer the SymA-vs-Base question; (2) pure-PyTorch chunkwise WY on T4
estimated at 0.5–0.75× speed with fp16 cumulative-decay risks; (3) fixed-state recall
gap vs full attention at 1k context (Zoology); (4) quota budget for 2–3 weeks.
That decision concerned the S2 program and stands for it. The present proposal is a
*separate* non-transformer line (task §2), so reason (1) does not apply; reasons
(2)–(4) are carried as explicit, measurable gates rather than ignored: P0 must *measure*
pure-torch WY speed/memory on T4 (prior estimate 0.5–0.75× ⇒ P0 abort at <0.5× is the
floor of that range, and §07 hour estimates are recomputed from the measured speed
before P2 — at 0.5× the P2 arm costs ≈7.2–8.3 h, not 3.6–4.1 h); fp16 state risk is the
P0 drift test with an fp32-state fallback; recall at ≤1k is exactly P1/P2's T1/T3.
If P0 lands inside the prior estimate without beating it, the owner should expect a
NO-GO recommendation for A at P0/P3 on iso-FLOP grounds. Clean-room evidence: P0 files
an equations note (paper sections used; for A, no NVIDIA-NC code consulted — equations
from arXiv:2412.06464/2406.06484 text only; HGRN2 licence checked on its repo page at
P0, equations-only if copying is not clearly permitted).

## Decision requested

Approve proceeding to **P0 only** (local correctness/profile work, no Kaggle quota, no
cost; a ≤30-min T4 profile inside P0 needs its own «ок» + live quota check), **or**
stop here. P1–P6 each return to the owner with measured numbers before any spend.
