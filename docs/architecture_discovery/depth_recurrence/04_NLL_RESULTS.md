# 04_NLL_RESULTS

Primary next-token NLL on the frozen validation split: 1,953 windows × 1024 per domain,
4,360 documents, 5,999,616 target tokens per arm. Source:
`runs/depth_recurrence/local_full_1gpu/dr_local_full_20261206/summary.json` (per-document arrays in
`*_T*_docs.npz`). RTX 2050, fp16 autocast forward, fp32 cross-entropy, fp64 accumulation,
batch 16, identical windows for every T.

T=1 reproduces the historical Kaggle evaluation of the original checkpoints:
- B_1300 macro 2.612190 vs `runs/kaggle/s2_4/summary_s2-4.json` B_long_b 2.612189860481904;
- S_1300 macro 2.590697 vs S_long_b 2.590696794550422.

## Per-domain NLL

| Model | T | macro | web | code | math |
|---|---:|---:|---:|---:|---:|
| B_1300 | 1 | 2.612190 | 3.516564 | 1.816517 | 2.503489 |
| B_1300 | 2 | 2.814399 | 3.709782 | 2.026710 | 2.706706 |
| B_1300 | 3 | 3.299085 | 4.119202 | 2.596142 | 3.181910 |
| S_1300 | 1 | 2.590697 | 3.501405 | 1.789651 | 2.481034 |
| S_1300 | 2 | 2.741053 | 3.661339 | 1.935849 | 2.625972 |
| S_1300 | 3 | 3.069284 | 3.983360 | 2.288563 | 2.935929 |

## Paired deltas vs T=1 (document-level bootstrap, 10,000 replicates, seed 20261206)

| Arm | macro Δ | 95% CI | web Δ | code Δ | math Δ |
|---|---:|---|---:|---:|---:|
| B T=2 | +0.202210 | [+0.200378, +0.204097] | +0.193218 | +0.210193 | +0.203217 |
| B T=3 | +0.686895 | [+0.680857, +0.692988] | +0.602638 | +0.779625 | +0.678421 |
| S T=2 | +0.150356 | [+0.148803, +0.151969] | +0.159933 | +0.146198 | +0.144938 |
| S T=3 | +0.478587 | [+0.474546, +0.482605] | +0.481955 | +0.498911 | +0.454895 |

Positive Δ = worse NLL. Every arm worsens in every domain; every CI lies entirely above zero.

## Against the pre-registered LM criteria

| Arm | improvement ≥ 0.005 | CI upper < 0 | max domain Δ ≤ 0.01 | Result |
|---|---|---|---|---|
| B T=2 | −0.2022 (FAIL) | +0.2041 (FAIL) | +0.2102 (FAIL) | FAIL |
| B T=3 | −0.6869 (FAIL) | +0.6930 (FAIL) | +0.7796 (FAIL) | FAIL |
| S T=2 | −0.1504 (FAIL) | +0.1520 (FAIL) | +0.1599 (FAIL) | FAIL |
| S T=3 | −0.4786 (FAIL) | +0.4826 (FAIL) | +0.4989 (FAIL) | FAIL |

No arm passes any of the three criteria. The direction is clear degradation, not
"NO CLEAR DIFFERENCE".

## Per-arm evaluation time (same run, seconds)

| Model | T=1 | T=2 | T=3 |
|---|---:|---:|---:|
| B_1300 | 376.92 | 572.46 | 559.74 |
| S_1300 | 694.91 | 787.33 | 937.93 |

These are NLL + full LAMBADA + Python tasks per arm, not NLL alone.
