# 00_EXECUTIVE_SUMMARY

**Experiment:** pure training-free depth recurrence on frozen 10M checkpoints.
**Question:** does re-applying `model.blocks[2:4]` T=2 or T=3 times (same weights, no adapters,
no training, no KV-cache) improve a trained transformer?
**Verdict: NO-GO** (`09_FINAL_VERDICT.md`). Clear degradation, not noise.

## Key numbers

Primary NLL on 5,999,616 target tokens per arm (4,360 documents, 1,953 windows × 3 domains):

| Arm | macro NLL | Δ vs T=1 | paired 95% CI |
|---|---:|---:|---|
| B_1300 T=1 | 2.612190 | — | — |
| B_1300 T=2 | 2.814399 | +0.202210 | [+0.200378, +0.204097] |
| B_1300 T=3 | 3.299085 | +0.686895 | [+0.680857, +0.692988] |
| S_1300 T=1 | 2.590697 | — | — |
| S_1300 T=2 | 2.741053 | +0.150356 | [+0.148803, +0.151969] |
| S_1300 T=3 | 3.069284 | +0.478587 | [+0.474546, +0.482605] |

Positive Δ = worse. The pre-registered criterion required at least a 0.005 nat improvement; every
arm worsens, every CI excludes zero, every domain regresses by far more than 0.01 nat.

Downstream: LAMBADA free accuracy 16.96% → 6.77% → 1.14% (B) and 16.40% → 9.66% → 4.33% (S);
independent unseen subset losses are Holm-significant. Python confirmatory pass@1 1/128 → 0 → 0 (B)
and 7/128 → 0 → 0 (S, Holm p = 0.0156). No independent confirmatory gain exists.

Exploratory (teacher-forced multiple-choice, completed 2026-12-10;
`runs/depth_recurrence/local_mc_results/summary.json`): ARC-Easy, HellaSwag, PIQA, MathQA and
ArithMark-3 (plus ARC-Challenge from the frozen six-task runner) show no significant gain at
T=2/T=3 in either model; most deltas are small declines, ARC-Easy significantly so. This
exploratory block cannot overturn the confirmatory NO-GO and contains no positive signal
(`05_BENCHMARK_RESULTS.md`).

Compute: T=2 executes 8 blocks (+33% FLOPs), T=3 10 blocks (+67%); throughput falls to 78%/64% (B)
and 84%/57% (S) of T=1 locally, and to 81%/67% (B) and 73%/62% (S) on Kaggle T4. NLL improvement
per additional FLOP is negative on both platforms.

## What was verified

- Architecture: blocks live in `model.blocks`; central block `blocks[2:4]`; no `model.layers`.
- Correctness: 10/10 technical checks passed for both models and all T (logits T=1 bit-exact,
  NLL T=1 exact, parameter pointers unchanged, causality, batch independence, no KV accumulation,
  no NaN/Inf; `03_CORRECTNESS_TESTS.md`).
- T=1 full-validation NLL matches the historical Kaggle evaluation of both checkpoints.
- Input and checkpoint SHA-256 verified before and after; manifest written.

## Limitations

Single training seed per checkpoint; document-level bootstrap measures sampling uncertainty
conditional on fixed weights, not training-seed variance, and there is no independent
second-seed reproduction. Stage-1 full-sequence inference without KV-cache; performance numbers
describe that setting on one local GPU and one Kaggle T4 session each, with shared-GPU timing
noise at the tail. The result concerns training-free recurrence only (`blocks[2:4]`, T=2/T=3,
these two checkpoints), not recurrence trained with the loop or through learned
bridges/adapters, which were not tested.

## Artifacts

- `runs/depth_recurrence/local_full_1gpu/dr_local_full_20261206/summary.json` (+ `SHA256SUMS.txt`,
  per-document `*_T*_docs.npz`, item-level LAMBADA/Python files, `perf_run_*.json`)
- `runs/depth_recurrence/cpu_correctness_results.json`
- Kaggle T4 x2 rerun (v18, successful, 1193.1 s): `runs/kaggle/depth_recurrence_v18_20261210/palimpsa-s2.log`
  and parsed `compact_summary.json`; readback in `readback.json` next to them. T4 NLL reproduces the
  local run to 6 decimal places. The cell body executed twice in that one session (duplicated
  notebook cell; audit in `02_IMPLEMENTATION.md`/`06_PERFORMANCE.md`); both executions give
  identical eval numbers and the second overwrote the first, so nothing is double-counted.
- Exploratory MC: `runs/depth_recurrence/local_mc_results/summary.json` (+ item hits, manifest),
  log `runs/depth_recurrence/logs/local_mc_final_20261210.log`.
- Frozen protocol: `runs/depth_recurrence/protocol.md`, `criteria.json`,
  `hypothesis_and_falsification.md`
- Reports: this directory, `00`–`09`.
