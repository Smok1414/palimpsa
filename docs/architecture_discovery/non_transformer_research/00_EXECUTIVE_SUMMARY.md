# 00 — Executive summary (non-transformer architecture research v0.2)

Date: 2026-12-10. Scope: research only. **Nothing was trained, implemented, or launched;
no GPU quota or credits were spent; no account was accessed.** Companion files 01–10 in
this directory contain the evidence; section references below point to them.

## Bottom line

1. **All three hypotheses fail as novelty claims** (split verdicts in 03). H3 (predictive
   error-correcting memory) is mathematically the DeltaNet update — verified
   equation-for-equation (03 §H3). H1 (event-driven predictive memory) is prior art as
   x-only gates (DeltaNet β_t), hard skips (Skip RNN 2017), and current-error/surprise
   gates (Titans); only future-value gating is unclaimed, and it is unproven with a
   severe credit-assignment problem (03 §H1, 04 §H1). H2 (multi-timescale nonlinear
   dynamics) is prior art in every linear/decoupled form (Clockwork RNN 2014 →
   HGRN2/RG-LRU 2024); only per-token nonlinear coupling is unclaimed, and it destroys
   chunkwise-parallel training — a cost deferral, not an impossibility proof
   (03 §H2, 04 §H2).
2. **Two known mechanisms deserve a cheap, gated empirical check at 10M** — control-class
   mechanisms in task-§2 terms, *not* own-architecture claims — because the falsifiable
   core survives: (A) coupled gated delta-rule matrix memory (GDN-1 class, clean-room),
   (B) multi-timescale gated linear recurrence with state expansion (HGRN2 class).
   Third slot: NO-GO/deferred. Reconciled with the 2026-11-21 "GDN not in plan" entry
   in 10 (its speed/recall objections become P0/P1 gates) (10 §Recommendation).
   Preliminary 10M configurations, derived FLOPs/memory, and per-candidate NO-GO
   conditions are in 10; the staged plan with stop gates P0–P6 is in 09.
3. **No quality advantage is predicted.** Audited literature sits at 0.1–2.9B params /
   15B–3.1T tokens (R1); independent evidence (Zoology, Based) says fixed-state models
   are weakest exactly at associative recall (R2). Palimpsa's own margins at 10M are
   ~0.007–0.022 nat (01 §2). The program in 09 is designed so that a negative answer
   costs a 10M screen (≈4 session-h), not a 30M/100M campaign.

## Where Palimpsa stands (01)

HANDOFF.md (2026-11-23) is stale; `docs/decisions.md` through 2026-12-10 governs.
SymA vs Base at 1.30B tokens, seed 1: macro NLL 2.590697 vs 2.612190 (Δ=−0.021493),
G2c `continue` (`runs/kaggle/s2_4/summary_s2-4.json`). G3 (30M, 3 seeds) not run.
Closed, scope-limited NO-GOs (not re-runnable as-is): training-free depth recurrence,
single-source constraint repair (tested implementation), H1 sparse-routing on frozen
Base (tested configuration), long-context Gates 0–0.3 on B_d435. Ordered Windows is
*not* closed — it was kept out of the 30M control with endpoint files unavailable
locally (01 §4).
Binding lessons carried into every design here: ℓ is literal-match only; teacher-forced
NLL gains did not transfer to generation (SFT v1.2); benchmark floors make tests
uninformative; equal tokens ≠ equal compute (SymA/GQA-7 ≈0.87× Base speed); all
architecture conclusions to date are one training seed.

## Compute in one paragraph (06, 07)

Kaggle T4×2 (30 quota-h/week, last verified readbacks 2026-12-05 and 2026-12-10 both
00:00 used; live remainder **not verified** in this audit) covers the 10M screen inside
one week and a 3-seed 10M confirmation in 22–25 session-h — but under worst-case
per-GPU quota counting that is 43–49 quota-h, so plan on ≥2 weeks until a paired
readback settles the convention (06 §A, 07); the full 30M study (9 arm-seeds) needs
≈97 GPU-h at Base-class speeds and ≥3 quota weeks worst-case. Modal Starter includes $30/month compute
(Model APIs excluded; payment method required by Modal's billing terms; balance
unverified) ≈ 35 T4-class hours or ≈12 A100-40 hours/month at 2026-12-10 fetched
prices — token figures beyond the T4 proxy are refused until a smoke profile exists.
SWM's reported $55 is **excluded from available budget**: the provider policy as reported
by the user excludes minors, no account was accessed, and marketplace prices/V100 speeds
are unverified. AMD credits: application submitted, activation NOT verified, zero budget
value. Local RTX 2050 remains for profiles/evals only.

## What stops what (09 gates, abbreviated)

P0 correctness/profile (chunkwise≡sequential gradcheck; abort if T4 <18,872 tok/s) →
P1 synthetic trainable screen (must beat plain recurrent control C0) → P2 10M iso-token
0.435B (must beat C0 by ≥0.010 macro and stay within +0.005 of Base) → P3 iso-FLOP →
P4 3 seeds → P5 30M controlled (separate decision; split across quota weeks) → P6 100M
(separate decision after P5 GO). Synthetic wins without natural-text transfer are NO-GO
by pre-registered rule (05 §3).

## Decision requested

Approve P0 (local work, $0, no quota; its optional ≤30-min T4 profile returns for a
separate «ок» with a live quota check), or stop the non-transformer line here with the
NO-GO verdicts on record. Implementation of any candidate before P0/P1 evidence exists
is explicitly not recommended.
