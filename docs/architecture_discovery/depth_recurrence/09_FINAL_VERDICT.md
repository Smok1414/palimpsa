# 09_FINAL_VERDICT

## NO-GO

Pure training-free weight-tied depth recurrence of `model.blocks[2:4]` (T=2, T=3) on the frozen
checkpoints `B_1300` and `S_1300` does not pass any of the pre-registered success criteria and
significantly degrades every measured capability. This is a clear negative result, not
"NO CLEAR DIFFERENCE" and not "INCONCLUSIVE".

## Criterion check (pre-registered, unchanged)

| Arm | macro ΔNLL | improvement ≥ 0.005 | paired 95% CI upper < 0 | max domain Δ ≤ 0.01 | Independent downstream gain |
|---|---:|---|---:|---|---|
| B T=2 | +0.2022 | FAIL | FAIL (+0.2041) | FAIL (+0.2102) | none (LAMBADA −10.1 pp, Python p=1) |
| B T=3 | +0.6869 | FAIL | FAIL (+0.6930) | FAIL (+0.7796) | none (LAMBADA −15.7 pp, Python p=1) |
| S T=2 | +0.1504 | FAIL | FAIL (+0.1520) | FAIL (+0.1599) | none (LAMBADA −6.6 pp, Python −5.5 pp) |
| S T=3 | +0.4786 | FAIL | FAIL (+0.4826) | FAIL (+0.4989) | none (LAMBADA −12.1 pp, Python −5.5 pp) |

Technical correctness gate: PASSED (10/10 checks, both models, all T;
`runs/depth_recurrence/cpu_correctness_results.json`). Source and checkpoint SHA-256 unchanged.
T=1 reproduces the historical checkpoints exactly (2.612190 / 2.590697 vs 2.612189860481904 /
2.590696794550422, `runs/kaggle/s2_4/summary_s2-4.json`).

## Conclusion

For these two 10M-scale checkpoints, extra passes through the central block are strictly harmful
in language modeling, free generation and code execution, while costing 33–67% more forward FLOPs.
The parameter count stays constant, but parameter efficiency is not compute efficiency and neither
translates into quality here.

Scope of the verdict: training-free, weight-tied, full-sequence inference, single training seed,
no adapters or bridges. It does not evaluate recurrence trained jointly with the loop, which would
be a different method and a separate experiment.

## Exploratory multiple-choice block (does not change the verdict)

The cached teacher-forced MC tasks (ARC-Easy, ARC-Challenge, HellaSwag, PIQA, MathQA,
ArithMark-3; `05_BENCHMARK_RESULTS.md`, `runs/depth_recurrence/local_mc_results/summary.json`)
were completed during finalization and are exploratory only. No task shows a significant gain
at T=2/T=3 in either model; ARC-Easy declines significantly. By the frozen protocol this block
cannot overturn the confirmatory NO-GO above, and it does not qualify it.

## Limitations

- One training seed per checkpoint (seed 1); no independent second-seed reproduction was run.
  Confidence intervals cover document sampling conditional on fixed weights, not seed variance.
- Performance was measured in Stage-1 full-sequence inference without KV-cache, on one RTX 2050
  and one Kaggle T4 x2 session; tail latencies on the shared local GPU are noisy.
- Only the tested training-free configuration was evaluated: `blocks[2:4]` repeated with the
  original weights at T=2/T=3, no adapters, bridges or additional training. Trained recurrence
  (looped pretraining or learned bridges) is a different method and is neither supported nor
  refuted by this verdict.

## Status

Experiment closed. No further variants of T will be added, and no thresholds were changed.
The answer to "does training-free depth recurrence (`blocks[2:4]`, T=2/T=3) help these
models?" is no.

Independent confirmation on a second platform: the Kaggle T4 x2 rerun (v18, 2026-12-10,
`runs/kaggle/depth_recurrence_v18_20261210/compact_summary.json`) reproduces every macro NLL,
delta and bootstrap CI of the local run to 6 decimal places, with the same downstream collapse.
The verdict does not depend on the RTX 2050.
