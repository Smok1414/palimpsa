# 07 — Compute budget (three scenarios)

Date: 2026-12-10. All speeds below are **measured on the project's own runs** (file
cited) or explicitly labelled DERIVED ESTIMATE with the formula shown. No GPU was
launched for this report (§9/§12 of the task: no GPU runs for a pretty table, no quota
or credit spend). Overhead factor ×1.12 for evals/checkpoints is the measured Kaggle
factor used in `docs/cloud_runbook.md` lines 68–70.

## 1. Measured throughput anchors (training, median tok/s)

| Hardware | Model | tok/s | Micro-batch | Source |
|---|---|---|---|---|
| Kaggle T4 (per GPU) | 10M Base | 37,743 | 16 | `runs/kaggle/s2_2/summary_s2-2.json` via HANDOFF §5 |
| Kaggle T4 | 10M SymA | 32,680 | 16 | same |
| Kaggle T4 | 10M B_long_b / S_long_b | 36,887 / 33,202 | 16 | `runs/kaggle/s2_4/summary_s2-4.json` lines 119, 151 |
| Kaggle T4 | 30M Base / SymA (probe) | 23,199 / 18,679 | 16 | HANDOFF §5 (session-2 probe) |
| Local RTX 2050 4GB | ~10M Base / GQA-7 (profile) | 16,663 / 14,797.5 | 2 | `runs/gqa7/rtx2050_profile/summary.json` via `docs/decisions.md` 2026-11-30 |

New non-transformer candidates have **no measured speed** — recurrent/chunkwise
kernels in pure PyTorch are typically slower per token than SDPA at seq 1024 until
profiled. Every hour figure for a candidate below uses the Base/SymA speed of the same
size as a *planning placeholder* and must be replaced by a measured short profile
before any launch decision (§09 gate P0). Planning on placeholder speeds is a stated
risk, not a hidden assumption.

Derived hours (formula: hours = tokens / tok_s / 3600 × 1.12), computed 2026-12-10:

| Run | Tokens/arm | At 10M Base speed | At 10M SymA speed | At 30M Base speed | At 30M SymA speed |
|---|---|---|---|---|---|
| 10M screen (§09) | 0.435B | 3.59 h | 4.14 h | — | — |
| 10M long (D/N 60 parity) | 1.30B | 10.72 h | 12.38 h | — | — |
| 30M controlled (S3 parity) | 0.80B | — | — | 10.73 h | 13.32 h |
| 30M per 1B tokens | 1.0B | — | — | 13.4 h | 16.6 h |

100M DERIVED ESTIMATE (no measurement exists): scaling 10M Base tok/s by total
parameters (21.73M → 100M) at equal efficiency gives ≈8,200 tok/s; larger models
usually reach better hardware utilisation, so a factor 1.0–2.0× is bracketed. At
8.2k–16.4k tok/s: 1.3B tokens ≈ 25–49 GPU-h; 3B tokens ≈ 57–114 GPU-h. This bracket
is wide because it is an extrapolation — it must be replaced by a measured 100M
profile (short, §09) before any 100M commitment. Note 100M × D/N 60 (≈5B non-embedding
tokens) is outside every scenario below.

Checkpoint/storage anchors: a carried 10M S2 checkpoint file is 260,855,327 bytes
(Base, incl. optimizer state) — `summary_s2-4.json` lines 50–56. Budget ≈0.26 GB per
retained 10M checkpoint, ≈1–1.5 GB per 30M checkpoint (DERIVED, same bytes/param
≈12 B/param), plus log/metrics negligible. Kaggle version-chain storage and Modal
Volumes (1 TiB free/month) are non-binding at these sizes; SWM workspace storage is
documented free (06 §C).

## 2. Scenario 1 — Fully free (Kaggle T4 ×2 + local)

Available: 30 quota-h/week (session wall hours; see 06 §A for the counting-convention
note), sessions ≤12 h, split/resume mandatory above that. Live remainder NOT VERIFIED
at audit time — every launch still needs a fresh readback + «ок» (rules 7, 15, 17).

| Stage | GPU-h (per arm-seed) | Session plan | Affordable? |
|---|---|---|---|
| 10M screen: 2 arms (candidate + recurrent control) × 0.435B, 1 seed | ≈3.6–4.1 h each | Both arms in parallel on T4×2 ≈ 4.1 session-h | Yes, well inside one week |
| 10M confirmation: finalists × 3 seeds × 0.435B (6 arm-seeds) | ≈22–25 GPU-h total | 3 paired sessions ≈ 12–13 session-h sequential | Yes under session-counting; under worst-case per-GPU counting (below) ≈22–25 quota-h — still one week, no margin. Full P4 with Base+C0 reruns (12 arm-seeds, §09) ≈43–49 quota-h worst-case → split ≥2 weeks |
| 30M controlled: 2 arms × 3 seeds × 0.8B (6 arm-seeds) | ≈64–80 GPU-h total | 3 paired sessions ≈ 32–40 session-h | **No — exceeds one weekly quota.** Split across ≥2 weeks with verified resumable checkpoints (rule 15), or reduce to 2 seeds for screening and 3rd seed only for the winner. Full P5 (§09: winner+C0+Base, 9 arm-seeds) ≈97 GPU-h at Base-class speeds → ≥3 quota weeks worst-case |
| 100M final: 1.3B tokens, 1 seed | ≈25–49 GPU-h (estimate) | 3–5 resumable ≤12 h sessions | Only across 1–2 full weeks doing nothing else; 3B tokens (57–114 GPU-h) needs 2–4 weeks |

Recovery overhead on Kaggle: resume-from-verified-checkpoint is already implemented
and exercised (SHA-256 chain markers, HANDOFF §7); budget +0.3 h per session restart
for staging/eval catch-up (planning allowance, labelled as such).

**Quota-counting ambiguity (conservative rule):** §06 §A shows session-hour counting
(HANDOFF §7, corroborated by the GQA-7 v16 readback +3:51 counter for a 3 h 51 min
session) vs per-GPU counting (v18 readback's conservative bound). Until a fresh paired
pre/post readback settles it, **launch checks (rule 15) must use the worst case:
quota-h ≈ 2 × session-h for T4×2 paired sessions**, and affordability statements above
must be read under both conventions. Candidate hours in this scenario use measured
Base/SymA placeholder speeds only — recompute from P0 measurements before any request
(at the 0.5× P0 abort boundary, a 0.435B arm costs ≈7.2–8.3 h, double the placeholder).

## 3. Scenario 2 — Free + Modal Starter ($30/month included compute)

Verified prices 2026-12-10 (06 §B). With a representative container (GPU + 4 CPU cores
+ 16 GiB RAM; CPU/mem charged on max(request, actual)):

| Modal GPU | All-in $/h (4 CPU + 16 GiB) | Hours purchasable with $30 | Tokens purchasable* |
|---|---|---|---|
| T4 | $0.857 | ≈35.0 h/month | at Kaggle-T4 speeds: 10M ≈3.7–4.3B tokens (DERIVED, ÷1.12 overhead; same-GPU proxy) |
| L4 | $1.017 | ≈29.5 h/month | speed unmeasured on Modal |
| A100-40GB | $2.505 | ≈12.0 h/month | speed unmeasured on Modal — no honest token figure |
| A100-80GB | $3.005 | ≈10.0 h/month | unmeasured |
| H100 | $4.607 | ≈6.5 h/month | unmeasured |

\* Token conversion for T4-on-Modal assumes the same tok/s as Kaggle T4 for the same
code — an explicit proxy, flagged because software stack, clocks, and preemption differ.
A100/H100 token figures are deliberately absent: quoting $/1B tokens without a measured
Modal smoke profile would repeat the exact error HANDOFF §10 warns about
("speed ratios were assumptions until measured"). The prepared smoke script exists
(`scripts/cloud/modal_app.py`, runbook §B, ≈$1.0 for 10 min) but was never run.

What $30/month actually buys in plan terms: roughly one extra week of T4-class compute
per month, or ≈12 A100-40 hours. It does **not** make a 3-seed 30M controlled study
(64–80 GPU-h) free within one month on A100-class hardware; on T4-class it covers
about half. Prerequisites that cost owner actions, not money: Modal account with a
payment method on file (required by Modal billing docs), workspace budget set **before**
first run, data uploaded to a Volume by the owner (rule 9), per-launch «ок» with
hours/dollars (rules 4, 10, 17). Emergency stop: `modal app stop` (runbook §B).

## 4. Scenario 3 — Free + Modal + SWM (CONDITIONAL, currently excluded)

SWM $55 is **not counted as available** (06 §C: provider policy as reported by the user
excludes minors; no lawful-use confirmation exists). Arithmetic only, at the historical
user-reported offer prices (2026-11-23, unverified live):

- 1× V100 32GB @ $0.09/h: $55 ≈ 611 offer-hours before boot/copy-billed minutes.
- 2× V100 32GB @ $0.14/h: $55 ≈ 393 pod-hours.
- V100 tok/s for this codebase: **never measured** (prepared 15-min smoke ≈ $0.10 in
  runbook §A was never run). Token affordability therefore cannot be stated.
- Budgets on SWM are alerts only; a balance can go slightly negative; hard protection
  requires idle-guard + script-side time cap + owner monitoring. Third-party Vast.ai
  hosts see uploaded code/data (privacy consequence noted in runbook §A).

If the age/policy question is resolved compliantly by the owner/provider, Scenario 3
dominates on raw hours but still needs the smoke measurement before any token promise.

## 5. Maximum affordable tokens (summary, per month steady-state)

| Resource | 10M tokens/month | 30M tokens/month | 100M tokens/month |
|---|---|---|---|
| Kaggle only (30 session-h/wk ≈ 130/month, 2 arms parallel) | ≈27–32B presented (DERIVED: 130×3600 s × measured tok/s ÷ 1.12, summed over both streams; range = SymA-speed…Base-speed) | ≈16–19B (same derivation at 30M speeds) | ≈6.9–13.7B (same derivation at the §1 bracket speeds) |
| + Modal Starter $30 (T4 proxy, single stream) | +≈3.7–4.3B | +≈2.1–2.6B | +≈0.9–1.8B (bracket speeds) |
| + SWM $55 (conditional) | unknown (no V100 speed) | unknown | unknown |

These are ceilings under perfect utilisation; real plans must subtract queue waits,
failed sessions, eval overhead beyond ×1.12, and the multi-seed/controlled-arm
multipliers in §09. The binding constraint for this research program is not raw
tokens — it is **controlled comparisons**: 3 seeds × 2 arms at 30M/0.8B already
exceeds one Kaggle week (Scenario 1), which is why §09 stages gates before scale.
