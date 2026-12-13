# 05_BENCHMARK_RESULTS

Source: `runs/depth_recurrence/local_full_1gpu/dr_local_full_20261206/summary.json`
(`lambada*`, `python*`), item-level files `B_1300_lambada.json`, `B_1300_python.json`,
`S_1300_lambada.json`, `S_1300_python.json`. Decoding fixed for every arm: greedy
(`temperature=0`, `top_k=0`, `top_p=1.0`, `repetition_penalty=1.0`), no KV-cache.
Sections below are **measured confirmatory** (LAMBADA unseen subset, Python confirmatory set)
except where labelled exploratory (Python 32-prompt set, cached multiple-choice tasks).

## LAMBADA (free greedy generation, full n = 5,153)

Independent unseen subset = 4,541 items (excludes the 500 session-2 items and 128 previously
scored indices; 612 exploratory overlaps). Exact final-word match.

| Model | T | all | unseen | teacher-forced mean logp |
|---|---:|---:|---:|---:|
| B_1300 | 1 | 16.96% (874) | 16.87% (766) | −6.3596 |
| B_1300 | 2 | 6.77% (349) | 6.78% (308) | −8.1711 |
| B_1300 | 3 | 1.14% (59) | 1.15% (52) | −10.6582 |
| S_1300 | 1 | 16.40% (845) | 16.56% (752) | −6.3206 |
| S_1300 | 2 | 9.66% (498) | 9.95% (452) | −7.5186 |
| S_1300 | 3 | 4.33% (223) | 4.47% (203) | −9.0113 |

Paired exact McNemar + bootstrap CI (percentage points):

| Arm | all Δ | all 95% CI | all p | unseen Δ | unseen p | unseen Holm |
|---|---:|---|---:|---:|---:|---:|
| B T=2 | −10.19 | [−11.06, −9.31] | 2.6e−132 | −10.09 | 6.3e−115 | 1.25e−114 |
| B T=3 | −15.82 | [−16.83, −14.83] | 9.8e−235 | −15.72 | 3.7e−206 | 7.46e−206 |
| S T=2 | −6.73 | [−7.47, −6.02] | 9.9e−82 | −6.61 | 2.1e−71 | 4.18e−71 |
| S T=3 | −12.07 | [−12.98, −11.16] | 6.9e−170 | −12.09 | 1.3e−149 | 2.53e−149 |

All changes are significant losses. Accuracies are free-generation; the teacher-forced logp
column is reported separately and is not used as a capability claim.

## Python execution tasks (greedy generation + isolated subprocess execution, pass@1)

Exploratory set: the 32 `scripts/depth_tasks.py` prompts (previously used). Confirmatory set:
128 fresh tasks, `PY_EXEC_SEED=20261207`.

| Model | T | exploratory | confirmatory |
|---|---:|---:|---:|
| B_1300 | 1 | 3/32 | 1/128 |
| B_1300 | 2 | 0/32 | 0/128 |
| B_1300 | 3 | 0/32 | 0/128 |
| S_1300 | 1 | 3/32 | 7/128 |
| S_1300 | 2 | 0/32 | 0/128 |
| S_1300 | 3 | 0/32 | 0/128 |

Paired confirmatory: B T=2 and T=3 vs T=1 −0.78 pp, 95% CI [−2.34, 0.00], p = 1.0 (Holm 1.0);
S T=2 and T=3 vs T=1 −5.47 pp, 95% CI [−10.16, −1.56], p = 0.0156 (Holm 0.0156, significant loss).
Exploratory: −9.38 pp for every arm, p = 0.25 (too few passes to decide).

Executed/syntax-valid counts change with T (e.g. B confirmatory T=2: 105 syntax-valid, 24 executed,
0 passed), but no arm produces a single passing task at T>1. There is no positive downstream
signal anywhere; on S_1300 the confirmatory loss survives Holm correction.

## Cached multiple-choice tasks (exploratory, teacher-forced candidate likelihood)

**Exploratory.** ARC-Easy (2,376), ARC-Challenge (1,172), HellaSwag (10,042), PIQA (1,838),
MathQA (4,475), ArithMark-3 (1,000) on the RTX 2050 (completed 2026-12-10, batch 8, fp16 autocast,
full-sequence without KV-cache; source `runs/depth_recurrence/local_mc_results/summary.json` and
per-item `B_1300_mc_hits.json` / `S_1300_mc_hits.json`, log
`runs/depth_recurrence/logs/local_mc_final_20261210.log`). These sets were used in earlier Palimpsa
experiments, so they are exploratory only, and `acc`/`acc_norm` here are candidate likelihoods,
never free generation. The frozen protocol lists six tasks; the finalization task named five
(ARC-Challenge excluded), and ARC-Challenge was run by the same frozen runner for completeness.
Two earlier attempts on 2026-12-06 failed with CUDA OOM (batch 32, and batch 8 after two tasks);
the cause was caching-allocator fragmentation across exact-length buckets (peak allocated
< 0.6 GB while reserved grew past the 4 GB card), fixed by releasing the cache between buckets
with no change to scoring. Accuracies below were recomputed from the item-level hits files and
match `summary.json` exactly; B_1300 T=1 ARC-Easy/ARC-Challenge/HellaSwag also reproduce the
partial 2026-12-06 log lines (0.4259/0.3906, 0.1869/0.2261) and an isolated probe run.

`acc` / `acc_norm` in % (teacher-forced candidate likelihood):

| Task | n | B T=1 | B T=2 | B T=3 | S T=1 | S T=2 | S T=3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ARC-Easy | 2,376 | 42.59 / 39.06 | 39.56 / 37.16 | 38.34 / 35.56 | 44.11 / 39.10 | 39.90 / 37.54 | 37.16 / 34.89 |
| ARC-Challenge | 1,172 | 18.69 / 22.61 | 19.54 / 23.46 | 19.03 / 24.40 | 18.00 / 22.01 | 17.41 / 22.95 | 18.52 / 22.70 |
| HellaSwag | 10,042 | 26.86 / 27.44 | 26.75 / 27.17 | 26.21 / 26.41 | 26.72 / 27.58 | 26.62 / 27.12 | 26.39 / 26.65 |
| PIQA | 1,838 | 58.11 / 56.58 | 57.73 / 56.15 | 56.42 / 55.93 | 58.38 / 56.04 | 56.96 / 54.95 | 56.09 / 54.13 |
| MathQA | 4,475 | 21.94 / 21.90 | 20.74 / 21.52 | 20.38 / 20.94 | 21.41 / 21.70 | 20.96 / 21.74 | 20.72 / 21.43 |
| ArithMark-3 | 1,000 | 35.80 / 35.80 | 34.20 / 34.30 | 33.50 / 33.40 | 34.50 / 34.90 | 34.20 / 34.20 | 33.60 / 33.50 |

Paired deltas vs T=1 (bootstrap CI + exact McNemar, uncorrected; exploratory): no task, model or
scoring rule shows a significant improvement at T=2 or T=3. ARC-Easy declines significantly in
both models and both scorings (e.g. S T=3 raw −6.94 pp, 95% CI [−8.63, −5.35], p = 1.7e−17);
HellaSwag T=3 `acc_norm` declines equivalent to about −1 pp in both models; PIQA and MathQA show
small declines, significant in some arms (e.g. B MathQA raw T=2 −1.21 pp, CI [−2.08, −0.34]).
ARC-Challenge `acc`/`acc_norm` wobble within noise (all CIs include zero) at near-chance levels.
The direction agrees with the confirmatory NLL/LAMBADA/Python result; as exploratory
teacher-forced likelihood it cannot overturn the pre-registered NO-GO, and it contains no
positive signal that would qualify the verdict.
