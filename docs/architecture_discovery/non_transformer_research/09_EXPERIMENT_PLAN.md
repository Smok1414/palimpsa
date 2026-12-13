# 09 — Experiment plan (gated; nothing here is authorised yet)

Status: plan only. Every GPU/paid step below requires the owner's explicit «ок» for
that specific launch with hours/dollars stated (AGENTS rules 2, 7, 10, 17) and, for
Kaggle, a live quota readback covering the session estimate including finalisation
(rule 15). Local RTX 2050 work follows rule 14. No step may be skipped silently;
a failed gate stops the candidate, not the whole program.

Arms referenced: **A** = coupled gated delta-rule matrix memory (GDN-1 class, §10);
**B** = multi-timescale gated linear recurrence with state expansion (HGRN2 class, §10);
**C0** = plain single-state recurrent control: fixed per-key-channel learned decay
(λ init log-spaced half-lives 4..4096 tokens, no input-dependent gate), additive write,
same trunk/state shape/projections as B (definition in §10; this is the only C0).
**Base** = existing Palimpsa
GQA Transformer; the seed-1 Base at 0.435B already exists (`B_d435`, §01) under the
identical protocol/data order and is reused as the seed-1 reference without rerun.

## P0 — Correctness and profile (no training run; local, then short T4 profile)

Acceptance criteria (all must pass before any training token is spent; item 6's
bounded smoke train is the single stated exception, capped below):
1. Sequential reference vs chunkwise-parallel forward: max abs diff < 1e-9 (fp64,
   random weights, all gates active) and gradient agreement < 1e-7 relative, in each
   regime: seq ∈ {1 (decode step), 37 (seq<chunk), 64, 65 (chunk remainder), 1024},
   including duplicate-key and saturated-gate (β→0/1) cases.
2. Causal masking/streaming equivalence: token-by-token decode == full forward;
   chunk-boundary state passing tested under the §10 document semantics (state zero
   at window start, no reset at EOS inside a window).
3. fp16-state drift test (decision rule, not just reporting): on a fixed probe set,
   run 1024-step unrolls with fp16 vs fp32 state; if next-token argmax flips exceed
   1% of scored positions, fp32 state is mandatory for that candidate (costed in
   §10 memory) — fp16 state is otherwise allowed. A 16K-token decode drift number is
   reported either way (R6).
4. Exact parameter recount from code (unique total / non-embedding / active per token)
   must land within ±2% non-embedding of Base (9,442,944) after at most two `d_ff`
   ±64 adjustments (§10 corrected counts are the starting point); frozen before P2.
   Init schemes frozen here: qkvo default PyTorch init at fixed seed; decay half-lives
   log-spaced 4..4096; β/forget gate biases at sigmoid≈0.5 initialisation.
5. Measured training tok/s: local RTX 2050 (micro 2, profile only — no
   `torch.compile` on native Windows, so this profile does **not** exercise the
   Kaggle path) and one short Kaggle T4 profile at micro-batch 16 (≤30 min, separate
   «ок»), protocol: median tok/s over steps 100–500 after 50 warmup steps, evals off,
   same metering as `train.py` summaries. **Abort a candidate if T4 tok/s < 0.5 ×
   Base 10M median (18,872 tok/s vs 37,743)** — the floor of the 2026-11-21 prior
   estimate (0.5–0.75×, `docs/decisions.md`); §07 hours are recomputed from the
   measured speed before P2 is requested. **Abort also if peak allocated memory at
   micro-batch 16 exceeds 13 GiB** (T4 usable ≈15.4 GiB). Data-order integrity: the
   profile logs a hash of the first training batch; P2 launch must reproduce the
   seed-1 B_d435 first-batch hash (same seed/micro-batch) or pairing is broken and
   the launch aborts.
6. Stability smoke (bounded exception to "no training tokens"): ≤2,000 steps at
   micro-batch 2 on local RTX 2050 (≈4.1M tokens, synthetic+real mix fixed in the
   P0 log), state-norm abort: rolling median of `||S||` over 100-step windows must
   not exceed 10× the first-window median for 3 consecutive windows (R5).
7. Clean-room record: `P0_EQUATIONS.md` filed in repo listing, per candidate, the
   exact paper sections equations were transcribed from, repo pages consulted, and
   licences checked (A: no NVIDIA-NC code consulted; B: HGRN2 repo licence checked
   at P0 — equations-only unless copying is clearly permitted).

## P1 — Synthetic trainable screen (local GPU/CPU only)

Tiny models (≤3M non-embedding), trained from scratch on synthetic distributions only,
training sequence length 1024. Tasks: T1 (k=8/32), T3 (distances 256/512, n_pairs
32/128), T9 (copy/shift), T10 (m=0/1/2); T4 secondary for B. Arms: A, B, C0 × 3 seeds.
Equal parameters (±2%), equal training tokens, equal state elements.
**Advance rule**: candidate must beat C0 on the primary metric of T3 or T10 with paired
CI excluding 0 (Holm across P1's confirmatory family = {T1,T3,T9,T10} × 2 candidates).
Trade-off stated openly: a tiny-scale failure is treated as NO-GO for spending 10M
compute (cheap falsification first), accepting the R1 risk that rankings can change
with scale — the owner may override this gate explicitly, with the override recorded
in `docs/decisions.md` before P2.

## P2 — 10M iso-token screen (Kaggle T4 ×2, seed 1)

Protocol identical to S2 (micro-batch 16, LR 3e-3 WSD, mix 60/25/15, seq 1024,
0.435B tokens/arm. Hours are **recomputed from each arm's P0-measured tok/s** in the
launch request (at Base speed ≈3.6 h/arm, at the 0.5× abort boundary ≈7.2 h/arm —
placeholder speeds from §07 must not be quoted as candidate costs). Arms A, B, C0 in parallel
pairs; Base seed-1 reference reused. **Notebook pre-commit check (mandatory, added
2026-12-11 after the v19 incident where an inherited second cell re-ran): before
Save & Run, verify in the editor tree that exactly the intended cell(s) exist — no
inherited cells, no duplicated run commands, no foreign experiments in the draft.**
Endpoints: macro NLL (1,953 windows/domain),
per-domain NLL, T1/T3/T9/T10 probe-mode scores on the trained checkpoints
(§05 qualification gates apply), repetition + greedy code subset.

**Advance rule (all required)**: (i) macro NLL ≤ C0 − 0.010; (ii) macro NLL ≤ Base + 0.005;
(iii) per-domain harm guards: no domain Δ vs C0 > +0.010, and Δ_web vs Base ≤ +0.005
(borrowed from G2a/G3, correctly labelled per-domain); (iv) decisive synthetic win
(T3/T10) reproduced in probe mode — a floor-INCONCLUSIVE task does not waive the macro
criteria and never counts as a win; (v) free-generation thresholds (operational units):
repetition rate ≤ C0 + 2 pp and greedy code pass@1 ≥ C0 − 3/128. LR is fixed at 3e-3
for all arms in P2 (iso-protocol; candidate-specific LR is *not* tuned here).
One recipe-variant retry per candidate is allowed (exactly one of LR or warmup
changed, pre-declared in the launch note, counted as an additional claim in the Holm
family); a second failure is final.

## P3 — 10M iso-FLOP arm

Same arms, token budgets scaled so that analytic training FLOPs (02 §1 counting,
including head) are equal across arms; the slower arm receives fewer tokens.
Report macro NLL at equal FLOPs and at equal wall-time (from P0/P2 tok/s).
Analytic chunkwise-workspace FLOPs are estimates (02 §3: no audited source reports
FLOPs/token), so **if the analytic-FLOP and wall-time verdicts disagree, the
wall-time verdict governs the NO-GO** — measured time is the one number that cannot
be modelled away.
**NO-GO rule**: a candidate whose P2 iso-token win inverts at iso-FLOP (Δ vs C0 ≥ 0
with CI excluding a win) is NO-GO — its advantage was compute, not mechanism.

## P4 — 10M confirmation, 3 seeds

Fresh seeds 2 and 3 for A/B/C0 **and Base reruns** (paired-seed comparisons require the
control on the same seeds; seed-1 Base already exists). 3 seeds × 4 arms × 0.435B.
Report per-seed macro NLL, mean ± SD, paired seed-level differences (n=3: report all
values; seed-level CIs at n=3 are weak — "all seeds < 0" is a sign test at p=0.125 and
is labelled as such, never as a CI decision), Holm across the two candidate claims.
Budget (recomputed from P0 speeds at launch time; placeholders here at Base-class
speeds): 4 arms × 3 seeds × 0.435B ≈ 43–49 GPU-h ≈ 22–25 T4×2 session-h — but under
worst-case per-GPU quota counting (§07) that is 43–49 quota-h, i.e. **split across
≥2 quota weeks** with verified checkpoints either way.
**GO to 30M requires**: mean Δ(candidate−C0) ≤ −0.010, all 3 seeds Δ<0, |mean Δ| >
2·SE_seed (if this fails, run seeds 4–5 for candidate+C0+Base before any GO — budgeted
contingency, not an optional extra), mean Δ(candidate−Base) ≤ +0.005, per-domain harm
guards on seed-means (as P2), seed SD of Base macro ≤ 0.016 (if larger, seed noise
alone exceeds the effect sizes claimed — STOP and rethink, do not proceed on n=3),
and P1/P2 synthetic wins intact. Anything else is NO-GO for that candidate.

## P5 — 30M controlled experiment (separate decision)

Winner candidate vs C0 vs Base, 3 seeds, 0.8B tokens/arm — **9 arm-seeds** (no 30M
3-seed Base exists to reuse; G3 was never run). At measured 30M Base-class speeds
(23,199 tok/s → ≈10.7 GPU-h/arm-seed, ×1.12) the Base arm alone is ≈32 GPU-h for
3 seeds; placeholder total at Base-class speeds for all arms ≈97 GPU-h, and more at
candidate speeds (from its own P0-style 30M profile). **Must split across ≥3 Kaggle
quota weeks** under worst-case counting (§07) with resume verification (rule 15), or
use Modal Scenario 2 with owner-set workspace budget ≤ the AGENTS rule-11 first-stage
cap unless the owner raises it explicitly.
Endpoints as P4 plus T11 length curve. This is the G3 analogue: GO to any 100M
discussion requires the P4 rule re-satisfied at 30M with 3 seeds.

## P6 — 100M (explicitly out of scope of any current approval)

Requires: P5 GO, a measured 100M tok/s profile, a fresh budget in §07 terms
(1.3B tokens ≈25–49 GPU-h DERIVED bracket today), and a separate owner decision
mirroring the historical "G3 GO allows only a separate phase-2 decision" rule
(HANDOFF §1). Nothing in this report authorises it.

## Statistics and reporting (fixed)

- Primary NLL intervals: paired bootstrap over validation documents/windows
  (10,000 replicates) for Δ(candidate−control) per seed; seed-level mean±SD and
  per-seed values always shown alongside (R3).
- Synthetic: paired bootstrap over layouts/worlds; Holm correction within each gate's
  confirmatory family, enumerated in that gate's text (P1: {T1,T3,T9,T10}×2 candidates,
  incl. any declared variant pass; P2/P4: the two candidate claims). Exploratory
  endpoints are labelled exploratory and never enter a GO rule.

- Noise floor: no win declared when |Δ| ≤ max(2·SE, 0.008 nat) on macro NLL.
- Every run writes summary JSON + metrics + config hash + code revision; numbers enter
  `docs/decisions.md` with file paths before any claim is repeated. Thresholds in this
  file may be changed only by a dated decisions entry made **before** the affected run.
