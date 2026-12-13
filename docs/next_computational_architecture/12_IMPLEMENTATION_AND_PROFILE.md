# Ordered Windows implementation and local profile

2026-11-30. **Implementation and short local profiling are complete.** Base, OW-Signed and OW-Symmetric share the same loader, output head and serving interfaces. The local 10M results support further evaluation of the implementation. The functional benchmark gate still lacks a sensitive generative math and program suite. A sustained T4 or quality result remains open.

## Implementation and validation

- Base retains its checkpoint keys and legacy stage hierarchy. Fresh OW runs use `--variant ow_signed` or `--variant ow_symmetric`. The separate `ow-100M` stage selects width 960 for a shape-matched Base or OW experiment. The legacy Base `100M` stage still uses width 768. Meta parameter inventories matched the registered 10M, 30M and 100M geometries. Four actual archive checkpoints loaded strictly in the calibration, including Base and SymA before and after SFT. [Model](../../palimpsa/model.py) · [Training](../../palimpsa/train.py) · [Configurations](configurations.json) · [Readback](../../runs/ordered_windows/benchmark_dev_20261130/benchmark.json)
- Training runs two vectorized prefix scans over FP32 event features, with autograd through the unchanged pair statistic. The excluded prefix is a slice padded by zeros. This realizes the same indices as prefix gather and avoids gather's scatter-add adjoint. Decode keeps compact GQA banks, a fixed FP32 event ring and three FP32 summary vectors per OW layer. GQA keys use fixed absolute positions and visibility. Chunk append uses repeated single-query decode, so each query sees its actual prefix. Padded prompts are bucketed using their valid lengths. Cache forks own their mutable state. We use one model instance and fixed model weights throughout a request. [Mixer](../../palimpsa/ordered_windows.py) · [Cache](../../palimpsa/cached.py)
- `scripts/generate.py --cached` enables caching for compatible Base/OW checkpoints. At the context cap it prefills the cropped context again, matching the old sampler's position reset and context semantics. For legacy symbolic or gated configurations, the sampling CLI continues to use their original path. The profile measures in-cap serving only. [Sampler](../../palimpsa/sampling.py) · [CLI](../../scripts/generate.py)
- The fast suite covers brute-force pair arithmetic, FP64 numerical gradients, counterfactual order, causal prefixes, batch isolation, prefill and chunk boundaries, ring wraps, cache forks, padding exclusion, context limits, cached sampler and mixed-precision logits/gradients. During test development, the unscaled FP16 gradient comparison underflowed in Base and both OW arms. The parity test now uses the same type of loss scaling and unscaling as the training path. The model equations and legacy tests stayed fixed. [Tests](../../tests/test_ordered_windows.py) · [Fast test log](../../runs/ordered_windows/rtx2050_real_20261130/fast_tests.log)

At 10M on real local token windows, max absolute FP16-autocast versus FP32 logit differences were 0.00234, 0.00220 and 0.00219 in Base, OW-Signed and OW-Symmetric. The last eight cached versus uncached FP16 logits had a max absolute difference of 0.00195 in each arm. All top-1 IDs agreed in those comparisons. These are observations on one sampled sequence per arm after the short profile. The FP32 stress test compares a 1,024-position scan and incremental ring against brute-force FP64 features with cancellation, a high-magnitude prefix and repeated evictions. Both modes satisfy the absolute feature tolerance of 0.0006 in the test. [Local numerics](../../runs/ordered_windows/rtx2050_real_20261130/profile.json) · [Stress fixture](../../tests/test_ordered_windows.py)

## Local RTX 2050 training-work profile

The two runs each used four warmup steps plus 16 timed steps per arm, microbatch 2 and context 1,024. Both used FP16 autocast and FP32 parameters, the current chunked CE, GradScaler, AdamW and synchronized timing. The first used identical seeded synthetic IDs. The second used preloaded paired windows from the local token streams and reversed arm order. The staged-batch compute timing includes zeroing, forward, backward and optimizer. Loading and evaluation are outside the timed loop. These are short local runs on the same GPU. [Synthetic raw profile](../../runs/ordered_windows/rtx2050_20261130/profile.json) · [Real-token raw profile](../../runs/ordered_windows/rtx2050_real_20261130/profile.json)

| Arm | Synthetic tok/s | Real-token tok/s | Real-token peak allocated / reserved MiB | Real-token backward peak allocated MiB without optimizer |
|---|---:|---:|---:|---:|
| Base | 11,840 | 11,206 | 1,253.35 / 1,280 | 1,088.61 |
| OW-Signed | 11,687 | 11,639 | 1,252.32 / 1,276 | 1,089.43 |
| OW-Symmetric | 10,966 | 11,005 | 1,249.87 / 1,274 | 1,087.02 |

No nonfinite gradient steps were observed during timed steps in either run. The backward inventory stored about 475 MiB for Base versus 472 MiB for both OW modes, including saved weight storage. The similar measured peaks show that simply replacing GQA FLOPs with a scan does not remove much training memory in this implementation. Full logits, optimizer state, saved casts and intermediates matter alongside the ring or KV payload. The theory's inventory used microbatch 16 for 10M. The local runs use microbatch 2 and have a different device/backend and measurement scope. [Memory accounting](07_SCALING_AND_COMPUTATIONAL_COST.md) · [PyTorch telemetry](../../runs/ordered_windows/rtx2050_real_20261130/profile.json)

The real-token OW-Signed pair state had absolute p99 at most 2.51 before softsign, and zero measured entries with absolute softsign at least 0.9. OW-Symmetric saturated about 26.8%, 71.1% and 77.4% of entries at layers 2, 4 and 6 under the same telemetry. This is a substantial activation-distribution difference between sign twins despite the equal graph. The direction follows the symmetric sum retaining coherent positive terms that can cancel in the signed mode. It needs logging in every later study and is a competing explanation for a future signed-versus-symmetric quality difference. It did not justify changing the registered operator. [Saturation readback](../../runs/ordered_windows/rtx2050_real_20261130/profile.json)

## Serving

The focused profile rotated arm order across 21 requests per shape. All three used resident FP16 weights, compact caches and the same greedy argmax and host-ready timing. Prefill measures logits from device-resident IDs. TTFT includes first-token argmax and host transfer. Decode emits 16 more token steps with per-step host-ready latency. The local PyTorch trace identified the efficient SDPA family for every arm. Earlier sequential profiles additionally cover batch one at lengths 128 and 512. [Interleaved raw data](../../runs/ordered_windows/rtx2050_interleaved_20261130/serving.json) · [Full six-shape pilot](../../runs/ordered_windows/rtx2050_real_20261130/profile.json)

| Batch × prompt | Arm | Prefill median ms | TTFT median / p95 ms | Decode tok/s | Decode p95 ms |
|---|---|---:|---:|---:|---:|
| 1 × 1,008 | Base | 13.72 | 13.69 / 14.46 | 79.39 | 13.90 |
| | OW-Signed | 13.93 | 14.02 / 15.22 | 89.89 | 14.57 |
| | OW-Symmetric | 13.64 | 13.84 / 14.82 | 90.16 | 13.68 |
| 4 × 128 | Base | 13.85 | 13.90 / 18.63 | 297.11 | 15.93 |
| | OW-Signed | 13.89 | 13.95 / 17.43 | 330.89 | 15.43 |
| | OW-Symmetric | 13.32 | 13.35 / 15.75 | 336.76 | 14.67 |
| 4 × 512 | Base | 21.02 | 21.43 / 22.01 | 304.91 | 14.20 |
| | OW-Signed | 21.58 | 21.78 / 22.76 | 346.76 | 14.42 |
| | OW-Symmetric | 21.77 | 21.84 / 22.67 | 352.38 | 12.91 |
| 4 × 1,008 | Base | 40.15 | 40.41 / 41.24 | 307.21 | 14.00 |
| | OW-Signed | 41.25 | 41.15 / 43.97 | 353.70 | 12.33 |
| | OW-Symmetric | 40.96 | 40.99 / 44.28 | 355.18 | 12.38 |

The 10M theory predicts 4.90% less training matrix work, 10.00% less matrix work for a full prefill with last-only logits, 8.92% less for full-prefix decode and a cache payload drop from 3.00 to 1.88 MiB per request. Measured OW-Signed training tok/s changed by −1.29% on synthetic data and +3.86% on real data. The interleaved decode throughput improved by 11.37%–15.13%, while median prefill was slightly higher across the focused shapes. The highest interleaved p95 latency ratio for OW-Signed was 1.066. Some initial sequential samples exceeded the proposed 1.10 limit, so tail-latency measurements depend on run conditions. Profile results support an in-cap cached decode improvement on this workstation. Sustained throughput and p95 assumptions still need longer measurement, and the checkout does not contain a cloud measurement of either OW mode. [Theory](configurations.json) · [Runtime measurements](../../runs/ordered_windows/rtx2050_interleaved_20261130/serving.json)

## Benchmark calibration and readiness

The dev calibration uses native Base and SymA at the historical 1.30B endpoint and their two local v1 SFT derivatives. ARC-Easy, SciQ with and without support, and MathQA cleared the fixed choice sensitivity screen. They remain likelihood-based metrics. For Base, removing SciQ support reduced normalized accuracy from 62.11% to 40.23%. NLL is also active. Both native models and both SFT derivatives passed zero of the eight new restricted program completions. The best strict composed arithmetic result was one of 32 matched pairs, and single-step exact numeric completion scored zero of 16 throughout. All three generated suites are excluded from the primary score. The held-out generators cover eight expression families. Reference programs passed the separate hidden tests offline. Calibrated language likelihood supports screening. Functional generative transfer requires a more sensitive output contract and a subsequent dev-only calibration. [Benchmark code](../../scripts/ow_bench.py) · [Calibration and eligibility](../../runs/ordered_windows/benchmark_dev_20261130/benchmark.json) · [Dev cases](../../runs/ordered_windows/benchmark_dev_20261130/generated_cases.json)

The six bounded training-work profiles total 120 optimizer attempts. No checkpoint was written for them. Paid services, Kaggle access and production-length training were outside this local run.

Held-out execution requires an explicit checkpoint list and `--calibration` pointing to the frozen dev report. The runner applies its eligibility flags and checks tokenizer and choice datasets against the calibration digests.

## Reproduction

Use a fresh output path for every invocation from the project directory.

~~~powershell
rtk proxy C:/Python314/python.exe -B -m pytest -q -m "not slow" -p no:cacheprovider
rtk proxy C:/Python314/python.exe -B scripts/ow_profile.py --out runs/ordered_windows/repro_local --local-data data/tokens --order ow_symmetric ow_signed base
rtk proxy C:/Python314/python.exe -B scripts/ow_profile.py --out runs/ordered_windows/repro_serve --interleaved-serving --serving-repeats 21
rtk proxy C:/Python314/python.exe -B scripts/ow_bench.py --out runs/ordered_windows/repro_dev
~~~
