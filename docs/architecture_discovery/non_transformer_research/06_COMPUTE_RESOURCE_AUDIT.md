# 06 — Compute resource audit

Audit date: 2026-12-10. Method: public pricing/documentation pages fetched directly
today (Modal, swm) + project records. **No account was accessed, no login attempted, no
session started, no credit spent.** Live balances that require account access are marked
NOT VERIFIED — this report does not treat them as available budget. Binding project
rules referenced: AGENTS.md rules 1–19 (per-launch «ок», no tokens/passwords, browser
BLOCKED → stop and ask, quota check live before every Kaggle launch, free Kaggle quota
including renewals usable for approved research under rule 15).

## A. Kaggle (primary free GPU resource)

| Item | Status | Source |
|---|---|---|
| Hardware | GPU T4 ×2 per session (single T4 absent from menu), TPU v5e-8 also listed, None. Max session 12 h (HANDOFF §8) | `docs/architecture_discovery/01_RESOURCE_AUDIT.md` (2026-12-05 editor inspection); `runs/kaggle/depth_recurrence_v18_20261210/readback.json` (accelerator "GPU T4 x2") |
| Weekly quota | 30 GPU-hours/week. **Live remainder NOT VERIFIED in this audit** (requires the owner's browser session; rule 8: check only when user says «проверь») | HANDOFF §7–8 |
| Last verified readbacks | 2026-12-05: editor showed 00:00 used / 30 h. 2026-12-10 (v18 launch): pre-launch readback 00:00/30 h; session wall 1193.1 s; post-run counter not re-read | `docs/decisions.md` 2026-12-05, 2026-12-10; `runs/kaggle/quota_check_20261205/quota_readback.json` |
| Quota counting convention | HANDOFF §7: counted per session wall hour (2-GPU session = 1-GPU session). Corroborated by GQA-7 v16: 3 h 51 min session, counter 00:08 → 03:59. The v18 readback conservatively derives "≤0.66 quota-h if per GPU-hour, 0.33 if per session-hour" — the per-session-hour reading matches the GQA-7 readback; treat per-GPU counting as the conservative bound until a fresh paired readback settles it | HANDOFF §7; `docs/decisions.md` 2026-11-30 (Kaggle v16 results); v18 `readback.json` |
| Cost | $0 (free quota only; rule 15 excludes paid Kaggle compute / payment methods) | AGENTS rule 15 |
| Persistence | Private notebook version chain (`palimpsa-s2`) + dataset `palimpsa-tokens-v1`; checkpoints carried with SHA-256 verification; verified working in S2-4 chain (`runs/kaggle/s2_4/summary_s2-4.json` lines 5–47) | HANDOFF §7 |
| Constraints | Internet off in sessions; data never published; splits >12 h into resumable sessions with verified parent checkpoint (rule 15). Queue waits 1–4 h reported (HANDOFF §7) — wall-clock latency, not quota | HANDOFF §7 |

## B. Modal

Fetched 2026-12-10 from https://modal.com/pricing and https://modal.com/docs/guide/billing.

| Item | Verified value | Source |
|---|---|---|
| Starter plan included compute | **$30/month free compute credits**; $0/month plan fee; 3 seats; 10 GPU concurrency | Pricing page, Starter column |
| What the $30 covers | Compute only (Functions/Sandboxes billed per second: GPU, CPU, memory). **Model APIs are NOT covered**: billed per token from the first request (since 2026-09-01), even with unused compute credit. This report never uses Model APIs (§8 of task) | Pricing page FAQ "What does my included usage cover?" |
| Payment method | **Required**: billing docs state "you must have a payment method on file in order to use Modal". Usage above credits is auto-charged monthly / at thresholds. The agent never enters payment data (rules 1, 9); only the account owner can satisfy this | https://modal.com/docs/guide/billing |
| Hard spend limits | Workspace-level budget exists per billing docs; **environment-level budgets are Team/Enterprise only** (Starter: "Not included" in pricing comparison table). A workspace budget must be set by the owner **before** any run and treated as a backstop, not a guarantee — combined with the rule-11 pattern (script prints spent/left, hard time cap, emergency stop). Existing prepared scripts: `scripts/cloud/modal_app.py` (smoke/train/stop/estimate), runbook `docs/cloud_runbook.md` §B | Pricing page comparison table; billing docs §Budgets |
| GPU prices (per second → per hour, computed) | T4 $0.000150/s = **$0.54/h**; L4 $0.000206 = $0.74/h; A10 $0.000275 = $0.99/h; L40S $0.000553 = $1.99/h; A100-40GB $0.000608 = **$2.19/h**; A100-80GB $0.000747 = $2.69/h; H100 $0.001192 = $4.29/h; H200 $0.001386 = $4.99/h; RTX PRO 6000 $0.000942 = $3.39/h; B200 $0.002081 = $7.49/h; B300 $0.002497 = $8.99/h | Pricing page "Resource costs" (fetched 2026-12-10). Note: project runbook priced A100-40 at $0.000583/s on 2026-11-23 — price moved; use today's fetched values |
| CPU/memory | CPU $0.0000131/core/s ($0.0472/core-h); memory $0.00000222/GiB/s ($0.0080/GiB-h); charged on max(requested, actual), minimums 0.125 core / 128 MiB | Pricing page |
| Storage/egress | Volumes $0.09/GiB-month with 1 TiB/month free included; egress $0.04/GiB beyond included 1 TiB (Starter) | Pricing page |
| Account balance today | **NOT VERIFIED** (no account access). $30/month is the plan allowance, not a confirmed personal remainder; prior spend, plan, and card status unknown to this audit | — |
| Billing mechanics that cost money | Billed during container load + processing + 60 s linger after last input (configurable); containers scale to zero; Functions are preemptible by default (rare interruptions per FAQ) — checkpointing mandatory | Pricing page FAQ |

**Program spending cap (binding, AGENTS.md rule 11):** the Modal *first stage* is capped
at $8 with script-side spent/remaining printout and an emergency-stop command
(`docs/cloud_runbook.md` §B). The $30/month plan allowance is not a spending
authorisation; any use beyond the first stage needs the owner to raise the cap
explicitly and a fresh «ок» with hours/dollars (rules 10, 17). Workspace budget must be
set by the owner before the first run (see table above).

## C. SWM GPU Cloud — EXCLUDED from available budget (owner-reported age restriction)

The user reports $55 in the wallet on https://cloud.swmgpu.com/app and reports that the
service policy does not intend the service for users under 18; the user is a minor.
(The public billing/workspaces docs fetched for this audit contain no age term — the
restriction is owner-reported and unverified here; exclusion is the safe treatment
until the owner confirms a compliant route.) **This audit
did not log in, did not bypass any restriction, and fetched only the public docs pages
named in the task.** Until the owner confirms a lawful, provider-compliant way to use
the service, the $55 is a *potential* resource only and is **not** counted in any
available-budget scenario in §07. Scenario 3 in §07 is arithmetic-only and conditional.

Public docs fetched 2026-12-10 (https://cloud.swmgpu.com/docs/billing and /docs/workspaces):

| Item | Documented term |
|---|---|
| Pricing model | Prepaid wallet, no subscription/invoice. Board price = provider rate **+ 25% platform margin** (40% for creator-revenue-share workspaces); price fixed for the pod's life. New accounts: $5 starter credit on email confirmation (30 days); smallest top-up $5 |
| Billing granularity | Charged **per minute** against the hourly rate, checked ~1×/minute. Meter runs from provider instance creation to confirmed teardown — **boot and file-copy-back time is billed**. Workspace off = charged nothing. Storage of workspace files included free, on or off |
| Launch minimums | ≥ $1 wallet **and** enough balance for 30 min at the selected rate |
| Overrun behaviour | At $0 balance running workspaces auto-power-off (files copied to storage); because metering is periodic, balance can end **slightly below zero** before power-off completes |
| Budgets | **Alerts only** — daily/weekly/monthly figures show on the billing page; they do not stop workspaces or block launches. Hard stops must come from the idle guard and the user's own script-side time cap |
| Workspace/pod/storage | Workspace persists across power cycles (files + installed frameworks restored); GPU can be changed by powering off and on with a different card; one pod per workspace at a time; standard workspaces auto-sync two-way to object storage; pod disk is temporary |
| Live marketplace offers/prices | **NOT VERIFIED** (requires the board/account; not accessed). Historical user-reported figures in HANDOFF §8 (2026-11-23): 1× V100 32GB $0.09/h, 2× V100 $0.14/h per offer as a whole, offers via Vast.ai hosts. These are user-reported, 17 days old at audit date, and exclude boot/copy billed minutes |
| Bring-your-own-credentials | Own RunPod/Vast/AWS/GCP/Lambda credentials can be stored; instances then bill to the provider + $0.10/h swm orchestration fee from the wallet (bypasses the 25% margin) — noted for completeness; requires provider accounts, out of scope here |

Conditional arithmetic (only if use becomes compliant): $55 / $0.09 h⁻¹ ≈ 611 offer-hours
(1×) or $55 / $0.14 ≈ 393 pod-hours (2×) at the historical user-reported prices, minus
boot/copy/upload billed minutes and minus any price drift. V100 training throughput for
this codebase was never measured (smoke test in `docs/cloud_runbook.md` §A was prepared
but never run), so no token figure can be derived honestly today.

## D. AMD Developer Cloud — credits NOT available

- Application submitted (user statement; also HANDOFF §8: user joined AMD AI Developer
  Program, applied for $100 credits, expected within 3 business days after approval,
  valid 30 days after activation, card required).
- Personal activation/balance: **NOT VERIFIED**. AGENTS rule 19: "expected, do not use
  until the user confirms". Public offer terms ($100, 30-day window, linked card) are
  recorded in `docs/architecture_discovery/01_RESOURCE_AUDIT.md` row "AMD AI Developer
  Program" with source URLs; this audit did not re-verify them (no account access).
- Technical unknowns if activated: ROCm/PyTorch compatibility, whether SDPA-with-mask
  grad and `torch.compile` paths work on ROCm for this codebase (HANDOFF §8 lists exactly
  these checks). Zero budget value until activation is confirmed by the user.

## E. Other resources (from the 2026-12-05 public-doc audit, not re-verified today)

Full table with sources: `docs/architecture_discovery/01_RESOURCE_AUDIT.md`. Items with
owner history: Molab (owner-reported $30, product identity unresolved), GPUwerk ($5
historical, expiry unknown), Lightning AI (free-tier "up to" hours unverified), Google
TPU Research Cloud (applied, unknown), Colab Free (variable GPU, transient disk),
Hugging Face ZeroGPU (time-sliced inference spaces, not a private training worker).
None is counted as available budget in §07: entitlements, balances, and country/age
eligibility are unverified, and several conflict with the no-publication rule.

## F. Local hardware

RTX 2050 4 GB, Ryzen 5 7535HS, 16 GB RAM, Windows 11 (+WSL2), per task §11 and HANDOFF.
Measured local training throughput already on record: GQA-7 profile (micro-batch 2)
Base 16,663 / GQA-7 14,797.5 tok/s, peak 1.31/1.34 GiB (`runs/gqa7/rtx2050_profile/summary.json`
via `docs/decisions.md` 2026-11-30); Ordered-Windows profile Base 11,206 tok/s
(`docs/decisions.md` 2026-11-30). `torch.compile` is unavailable on native Windows
(HANDOFF §10). Local GPU is for prototypes, profiles, and evals — not for 30M/100M
controlled runs (VRAM and throughput; see §07).
