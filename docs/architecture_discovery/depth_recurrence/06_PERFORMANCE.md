# 06_PERFORMANCE

Platform: RTX 2050 4 GB, fp16 autocast, full-sequence inference without KV-cache.
Source: `runs/depth_recurrence/local_full_1gpu/dr_local_full_20261206/summary.json` →
`performance` (3 independent subprocess launches, warmup 5, 32 synchronized measurements each,
median and p95 of the pooled raw measurements).

## Unique parameters and executed blocks

| Model | Unique params (all T) | Blocks T=1 | T=2 | T=3 |
|---|---:|---:|---:|---:|
| B_1300 | 21,730,944 | 6 | 8 | 10 |
| S_1300 | 21,745,056 | 6 | 8 | 10 |

Parameter count is unchanged; compute is not.

## Throughput, B=16 × L=1024 (tokens/s, median)

| Model | T=1 | T=2 | T=3 | T=2 / T=1 | T=3 / T=1 |
|---|---:|---:|---:|---:|---:|
| B_1300 | 83,345.5 | 65,435.2 | 53,515.1 | 78.5% | 64.2% |
| S_1300 | 17,967.2 | 15,002.4 | 10,250.1 | 83.5% | 57.0% |

## Batch=1 latency (ms, median)

| Model | T | prefill L=512 | decode, full sequence, L=512→543 |
|---|---:|---:|---:|
| B_1300 | 1 | 17.558 | 17.543 |
| B_1300 | 2 | 26.929 | 25.284 |
| B_1300 | 3 | 27.153 | 26.923 |
| S_1300 | 1 | 24.593 | 31.423 |
| S_1300 | 2 | 37.649 | 39.874 |
| S_1300 | 3 | 52.185 | 48.572 |

Prefill measurements on this shared consumer GPU are noisy at the tail (e.g. S T=2 p95
224.19 ms vs median 37.65 ms); medians are reported, p95 in the summary file.

## Memory (peak allocated, throughput workload)

| Model | T=1 | T=2 | T=3 |
|---|---:|---:|---:|
| B_1300 | 1.259 GB | 1.259 GB | 1.259 GB |
| S_1300 | 2.780 GB | 2.780 GB | 2.780 GB |

Activation memory does not grow with T because passes are sequential; S_1300 needs more memory
than B_1300 at every T (symbolic ℓ index and bias tensors).

## Analytic FLOPs, B=16 × L=1024 (GFLOP, forward)

| Model | T=1 | T=2 | T=3 | MFLOP/token T=1 | T=2 | T=3 |
|---|---:|---:|---:|---:|---:|---:|
| B_1300 | 789.28 | 918.15 | 1047.02 | 48.17 | 56.04 | 63.90 |
| S_1300 | 789.73 | 918.75 | 1047.78 | 48.20 | 56.07 | 63.94 |

Dispatch-counter FLOPs (PyTorch `FlopCounterMode`) are recorded per arm in `perf_run_0.json`.

## NLL improvement per additional FLOP

Negative in every arm. Per additional executed block:

| Arm | ΔNLL per extra block |
|---|---:|
| B T=2 | +0.1011 |
| B T=3 | +0.1717 |
| S T=2 | +0.0752 |
| S T=3 | +0.1196 |

i.e. each extra block costs ~33% (T=2) or ~67% (T=3) more forward FLOPs and makes NLL worse.
No efficiency claim in either direction is made from the unchanged parameter count.

## Kaggle T4 x2 rerun (v18, 2026-12-10)

Same protocol on Tesla T4 x2, fp16 autocast. Source:
`runs/kaggle/depth_recurrence_v18_20261210/compact_summary.json` (parsed from the downloaded
Kaggle log `palimpsa-s2.log`; full log kept next to it). Machine runtime of the committed
session: 1193.1 s. The cell body executed twice sequentially in that session (both
`DEPTH_RECURRENCE_DONE 0`, identical eval numbers); output files are from the second execution.
Audit: the two summary blocks in the log have `elapsed_seconds` 591.32 (first) and 572.6 (second)
with bit-identical macro NLL in every arm; the local cell file contains a single invocation, so
the duplication was a duplicated notebook code cell in committed v18 (see `02_IMPLEMENTATION.md`).
The 1193.1 s wall is one session (0.33 session-hours, at most 0.66 quota-hours per-GPU counting);
the second execution overwrote the first execution's files under the same `run_id`, and
`compact_summary.json` is parsed from the second (last) block, so no result is double-counted.
The post-run quota counter was not re-read (see `readback.json` next to the log).

Throughput, B=16 × L=1024 (tokens/s, median of 3 independent perf processes):

| Model | T=1 | T=2 | T=3 | T=2 / T=1 | T=3 / T=1 |
|---|---:|---:|---:|---:|---:|
| B_1300 | 162,161.9 | 131,376.1 | 108,416.3 | 81.0% | 66.9% |
| S_1300 | 57,478.8 | 42,128.8 | 35,770.9 | 73.3% | 62.2% |

Batch=1 latency (ms, median):

| Model | T | prefill L=512 | decode, full sequence |
|---|---:|---:|---:|
| B_1300 | 1 | 8.622 | 8.936 |
| B_1300 | 2 | 11.376 | 11.273 |
| B_1300 | 3 | 14.390 | 13.993 |
| S_1300 | 1 | 10.859 | 13.331 |
| S_1300 | 2 | 13.828 | 14.914 |
| S_1300 | 3 | 17.022 | 18.257 |

Peak allocated memory is identical to the RTX 2050 run (B 1.259 GB, S 2.780 GB at every T);
analytic FLOPs are hardware-independent and unchanged. NLL on T4 reproduces the local run to
6 decimal places (macro deltas and bootstrap CIs identical), so the negative
improvement-per-FLOP conclusion holds on both platforms. T4 and RTX 2050 timings are reported
separately and never mixed.
