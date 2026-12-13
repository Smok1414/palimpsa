# Stage S2 (10M) — plan, approved 2026-11-21 with changes

Approved changes:
- G2a rule (see Stop criteria).
- The resume check stays as it is; T9 is the main evidence.
- Execution: committed versions ("Save & Run All") of a separate private notebook; each version's output is attached as input of the next. A trial chain with a tiny file comes before S2-1.
- Scripts always exit with code 0, write a status file, and save checkpoints every 30 min and at the end.
- From the browser, only metrics.jsonl, logs and summaries may be downloaded; never checkpoints. No Kaggle token.
- After each gate, wait for the user's "ok".

Numbers come from `python scripts/plan_s2.py` (run table, session schedule, train.py arguments with `--commands`).
Speeds are from session 2 (real loop, one T4, micro-batch 16): Base 39,039 tok/s, SymA 32,559 tok/s. FoX, A2 and A3 are assumed to run at the SymA speed (same SymBias path; not measured).

## Fixed settings (all S2 runs)
- 10M ladder model; seed 1 (G2 is a one-seed screen); sequence 1024; global batch 65,536 tokens; micro-batch 16 (accumulation 4).
- AdamW (0.9, 0.95), wd 0.1, eps 1e-8; clip 1.0; z-loss 1e-4; fp16 + GradScaler; chunked loss; `expandable_segments`.
- WSD schedule:
  - **warmup 200 steps** (13.1M tokens) in every run;
  - constant LR, then linear decay to 0 over the last 15% of the run's `--steps`.
- Validation: 1953 windows × 1024 tokens per domain (≈2M tokens; val sizes are 2.06–2.44M), domains web / code / math, macro mean.
  - Long runs: every 250 steps.
  - Sweep and ablations: every 1000 steps plus the end.
  - Decay branches: at the end only.
- Checkpoints every 30 min. Stable checkpoints are kept at steps 5642 and 11283, the start points of the decay branches.

## Runs
Step counts: 0.1B = 1526 steps, 0.435B = 6638 (D/N = 20), 0.87B = 13275 (D/N = 40), 1.3B = 19836 (D/N = 60). Decay starts at `int(0.85 · steps)`.

| Run | Variant | Seed | LR | Tokens | Steps | T4-h | Quota-h (half a 2-GPU session) |
|---|---|---|---|---|---|---|---|
| sweep_B ×3 | base | 1 | 1.5e-3 / 3e-3 / 6e-3 | 3 × 0.100B | 0–1526 | 3 × 0.75 | 1.13 |
| sweep_S ×3 | symA | 1 | 1.5e-3 / 3e-3 / 6e-3 | 3 × 0.100B | 0–1526 | 3 × 0.90 | 1.35 |
| B_long (a+b) | base | 1 | η_B | 1.300B | 0–19836 | 2.95 + 7.45 | 5.20 |
| B_d435, B_d870 | base | 1 | η_B | 0.065B + 0.131B | 5642–6638, 11283–13275 | 0.49 + 0.95 | 0.72 |
| S_long (a+b) | symA | 1 | η_S | 1.300B | 0–19836 | 3.54 + 8.93 | 6.24 |
| S_d435, S_d870 | symA | 1 | η_S | 0.065B + 0.131B | 5642–6638, 11283–13275 | 0.58 + 1.14 | 0.86 |
| A1 FoX | fox | 1 | η_S | 0.435B | 0–6638 | 3.84 | 1.92 |
| A2 SymA+RoPE (never cut) | symA_rope | 1 | η_S | 0.435B | 0–6638 | 3.84 | 1.92 |
| A3 ℓ+RoPE | ell_rope | 1 | η_B | 0.435B | 0–6638 | 3.84 | 1.92 |
| 30M speed probe (Base, SymA) | base, symA | 1 | 3e-3 | 2 × 20 steps | — | 2 × 0.03 | 0.03 |
| **Total** | | | | **4.90B** | | **42.5** | **≈22.4 with session overhead** |

- η_B and η_S are the LRs chosen by the sweep.
- A1 and A2 use η_S because they are compared with SymA. A3 uses η_B because it is compared with Base.
- With the same seed, all runs see the same batches: the data order depends only on (seed, step, micro).
- Decay branches start from the stable checkpoint of the long run with `--decay-start` and the shorter `--steps`. Their LR schedule is identical to a standalone run of that length. Because of that, the standalone A1–A3 at 0.435B and the 0.435B branches of Base and SymA are directly comparable. This is why warmup is fixed in steps, not 1% of each run.

## Order (2 runs in parallel per session, one per T4)
| Session | GPU0 | GPU1 | Quota-h | Gate after it |
|---|---|---|---|---|
| S2-1 | 30M Base speed probe → sweep_B 1.5e-3, 3e-3, 6e-3 | 30M SymA speed probe → sweep_S ×3 | 2.8 | LR choice |
| S2-2 | B_long_a (0 → 5642) → B_d435 | S_long_a → S_d435 | 4.2 | G2a |
| S2-3 | A1 → A3 | A2 → S_long_b (first ≈3.8 h, clean stop) | 7.8 | G2b |
| S2-4 | B_long_b (5642 → 19836) | S_long_b (rest) → S_d870 → B_d870 | 7.6 | G2c, then G2 |
| **Total** | | | **22.4** | |

- Total ≈22.4 quota-h. The quota page shows 00:34 / 30 h used this week (2026-11-21), so S2 fits in the current week.
- The coarse `budget.py` estimate (24.0) is slightly higher: it evaluates every run every 250 steps and uses a 0.9 utilisation factor.
- Work for the next gate fills idle GPU time (S_long_b in S2-3). If the gate says STOP, that work is dropped. It costs no extra quota, because the session runs to the end of the longer queue anyway.
- B_d870 can start once B_long_b has passed step 11283, about 2.9 h into S2-4. On GPU1 it starts at about 6.2 h.

## LR choice (after S2-1)
- Per variant, pick the LR with the lowest final validation macro loss (after decay).
- If two LRs are within 0.005 nat, pick the smaller one.
- Exclusions: a run that is non-finite or has more than 1% GradScaler-skipped steps is excluded.
- If the best LR is at the edge of the grid, one more point beyond the edge is run (0.1B, ≈0.8 T4-h) before S2-2:
  - best at 6e-3 → add 1.2e-2;
  - best at 1.5e-3 → add 7.5e-4.

## Stop criteria
Per run, checked from the logs after each session:
- non-finite loss: train.py stops the run;
- more than 1% skipped steps: stop and report;
- after warmup, a logged loss more than 0.3 nat above the running minimum that does not recover within 100 steps: stop and report;
- throughput below 85% of the plan (two processes share the CPU): report and re-plan before the next session.

Program gates. All Δ are SymA − Base in nat/token on validation after decay. A STOP ends S2, and S3 is not started.
- **G2a** (after S2-2, D/N = 20), changed by the user on approval: STOP only if Δ_macro ≥ 0, or any domain has Δ > +0.010.
  - −0.005 < Δ_macro < 0 is not a STOP: continue to G2b. On one seed the noise is up to 0.012.
  - A STOP here saves ≈15 quota-h of S2 and all of S3.
- **G2b** (after A1 and A3): STOP if ℓ helps in neither setting: (SymA − A1) > 0 and (A3 − Base) > 0, macro at D/N = 20.
- **G2c** (after S2-4): STOP if r10 = Δ_macro(D/N = 60) / Δ_macro(D/N = 20) < 0.4, or any domain has Δ(D/N = 60) > +0.010.
- G2 passes only if G2a, G2b and G2c pass. S3 and the candidates A4/A5 still need a separate "ok".
- Quota: a session does not start if the remaining weekly quota is below the estimated quota cost for that session, including checkpoint and output finalization (owner update, 2026-12-05).

## Loss spike at step 13 (smoke runs) and the S2 warmup
What was seen:
- The smoke runs used `--warmup 10` and peak LR 3e-3. This was chosen so that a 50-step test reaches the peak. The peak was reached at step 10, after 0.66M tokens.
- 10M SymA: loss 10.42 → 7.51 by step 12, then 8.07 at step 13 (grad norm 3.26 against 0.6–0.9 before), back below 7.5 by step 17.
- Both SymA runs (split and uninterrupted) spike at step 13 by the same amount, so the spike is caused by the schedule, not by noise. The CUDA non-determinism between the runs grows from ≤2e-5 (steps 6–9) to 0.084 (step 17) right after the spike.
- 10M Base shows a smaller bump: 7.66 → 7.78 at step 13.
- The 100M runs, also with warmup 10, show the same pattern after peak LR: SymA 8.21 (step 10) → 8.60 (step 15); Base 8.10 → 8.26–8.29.

Mechanism (hypothesis, not measured):
- With Adam, a consistent gradient moves each weight by about the LR per step. At 3e-3 against an initial weight scale of 0.02, that is about 15% of the weight scale per step.
- The peak was reached at the end of the fast initial descent, while the loss surface was still sharp, so the step overshot. Gradient clipping does not limit this, because Adam normalises the gradient scale away.
- A longer warmup lets the sharpness drop before the LR peaks (Gilmer et al. 2021; Kalra & Barkeshli 2024).
- Why SymA's bump is larger than Base's is not established.

S2 warmup:
- **200 steps (13.1M tokens) in every S2 run**: 20× the smoke warmup and 1.0% of the 1.3B run, as in section 7.1.
- It is fixed in steps so that branches and standalone runs share one schedule (see above). In the 0.1B sweep it is 13% of the run; this is accepted so that the sweep's schedule matches the main runs.
- The 6e-3 sweep point tests whether 200 steps are enough at the high end.
- The spike check in the stop criteria above is reported for every run.

## 30M speed probe (start of S2-1, ≈1.5 min)
- 30M Base on GPU0 and 30M SymA on GPU1 at the same time.
- Settings: micro-batch 16 (falls back to 8 on OOM), global 65,536 tokens, 20 steps, warmup 10, 8 eval windows. Command: `--stage 30M --variant base|symA --steps 20 --micro-batch 16 --global-batch-tokens 65536 --warmup 10 --log-every 2 --eval-every 1000000 --eval-windows 8 --ckpt-minutes 1000`.
- Result: median tok/s over steps 11–20 and peak memory. These replace the 30M interpolation in `budget.py` (`--base-30m`, `--symA-ratio-30m`) and set the S3 micro-batch.

## Execution on Kaggle (needs a decision)
- Sessions of 2.8–7.8 h. The Kaggle limit is 12 h per session. The 35-minute test-session limit does not fit.
- Checkpoints must survive between sessions (S2-2 → S2-3 → S2-4). An interactive draft session loses `/kaggle/working` when it stops.
- Proposal:
  - S2 runs as committed versions ("Save Version → Save & Run All") of a separate private notebook that holds only the S2 cell.
  - Committing runs every cell, so the session-1/2 notebook cannot be used without deleting its cells.
  - Each version's `/kaggle/working` is kept as version output. The next version attaches the previous output as input and resumes from it (`--resume <input>/.../ckpt.pt`).
- Not yet verified on this account: carrying output over as input. Planned check: S2-1 writes its metrics, and S2-2 reads them back from the attached input before any checkpoint depends on it.

## Resume check on CUDA (agreed 2026-11-21)
- Criterion: after the resume, the loss may differ from the uninterrupted run by no more than two identical uninterrupted runs differ from each other on the same steps. Implemented in `scripts/kaggle_session2.py::resume_check`.
- Session 2:
  - after-resume difference, steps 26–35: max 0.0239 (step 27);
  - the noise on steps 26–35 was not measured, because only one uninterrupted run reached those steps.
  - Nearest reference: steps 18–25 max 0.0507, step 25 alone 0.0483.
  - Per-step data: `runs/kaggle/session2_resume_steps.json`.
- The main evidence for resume stays T9: deterministic CPU, weights equal to ≤ 1e-6.
