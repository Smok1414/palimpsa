# Training cost, memory and the price of a decision

All long-training numbers in this document are estimates. Historical local 16K measurements are frozen inference. The T4 reference is a sustained 1K Base training median of 36,904 targets/s, microbatch 16, and 6.12 GiB peak allocated over the worker. A separate short 1K profile measured 40,302 targets/s, 5.09 GiB allocated and 5.53 GiB reserved. These are different runs. The new independent arms propose microbatch two throughout. T4×2 runs one arm per device. The two memories do not combine. [Sustained run](../../runs/gqa7/t4_train_v16_readback.json) · [Short profile](../../runs/gqa7/t4_profile_v15_readback.json) · [RTX inference](../../runs/h1_20261202/profile.jsonl)

## Useful contractions

Let n be blocks, d width, f FFN width, k compact KV width, V vocabulary. Count one multiply-add as two FLOPs. Matrix parameters including the tied output projection are Pₘ=n(2d²+2dk+3df)+Vd. For all-position logits, QK and AV together cost 4d per allowed pair per block. There are L(L+1)/2 causal pairs. With the two adjoints per forward GEMM the **useful training matrix FLOPs per target** are approximately 6Pₘ + 6nd(L+1). Whole-sequence attention is quadratic, per-target attention linear in L. Norms, z-loss, softmax, optimizer, copies, recompute and SDPA padding/rectangular work are excluded. If a kernel computes full squares, the attention part approaches twice the ideal causal component. Counts agree with the repository's 1K convention. [Reference formulas](../next_computational_architecture/07_SCALING_AND_COMPUTATIONAL_COST.md) · [30M accounting](../../runs/scale30m/local_20261201/summary.json)

| Physical targets L | 10M MFLOP/target | 10M vs 1K | 30M MFLOP/target | 30M vs 1K | 10M / 30M compact FP16 KV per stream |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 144.52 | 1.00 | 333.58 | 1.00 | 3 / 6.75 MiB |
| 2,048 | 158.68 | 1.10 | 365.43 | 1.10 | 6 / 13.5 MiB |
| 4,096 | 186.99 | 1.29 | 429.13 | 1.29 | 12 / 27 MiB |
| 8,192 | 243.61 | 1.69 | 556.53 | 1.67 | 24 / 54 MiB |
| 16,384 | 356.86 | 2.47 | 811.33 | 2.43 | 48 / 108 MiB |

Compact KV bytes = 2(K,V) × 2(FP16 bytes) × n·L·k. This accounts for resident **decode** state only. The forward Base path explicitly repeats KV to Q head count in training. GQA neither divides QK computation by three nor reduces vocabulary logits. [Model](../../palimpsa/model.py)

## Equal-token arm estimates at 10M

Budget B=512 updates × 32,768 targets = 16,777,216 inputs with a shifted target each. PF refers to 10¹⁵ FLOPs for the whole arm. Start from the measured v16 throughput and assume that effective useful FLOP/s is η times the reference's, with η=1 or 0.4 as two illustrative scenarios. Hours = B/(36,904×3,600) × F(L)/F(1K) / η. Neither scenario is a measured bound. Add an explicit startup, checkpoint and evaluation allowance. The first feasibility run must replace these numbers before a full launch. Peak ranges below are also conditional estimates derived below.

| Arm | MFLOP/target | PF / arm | T4 training worker-h (η=1..0.4) | Approx. peak GiB envelope at micro 2 |
|---|---:|---:|---:|---:|
| D1 fixed 1K | 144.52 | 2.425 | 0.126–0.316 | 1.2–2.2 |
| D2 fixed 2K | 158.68 | 2.662 | 0.139–0.347 | 1.7–2.8 |
| D4 fixed 4K | 186.99 | 3.137 | 0.163–0.408 | 2.8–3.9 |
| Progressive 1K→2K→4K | 169.29 | 2.840 | 0.148–0.370 | 2.8–3.9 at 4K |
| Mixed, same 25/25/50 target shares | 169.29 | 2.840 | 0.148–0.370 | 2.8–3.9 at 4K |
| P4 fixed PI at 4K | 186.99 | 3.137 | 0.163–0.408 | 2.8–3.9 |
| Eight-slot recurrence, four 1K segments | ≤147.01 proxy | 2.466 proxy | 0.128–0.321 scenario | about 2.9–4.0 plus unroll overhead |
| D2 near-only / far-mix supervision, each | ~158.68 | ~2.662 | 0.139–0.347 each | 1.7–2.8 |
| Memory reset twin, same graph | ~147.01 | ~2.466 | 0.128–0.321 scenario | match intact graph allocation |

Memory estimate for contractions uses (1,040/1,024)F(1,040) and projects all internal slot positions. Slots add elementwise operations and serial launches which are outside that bound on useful matrix work. All four segments receive gradient through state, so graphs for early segments remain live until backward. For the reset twin retain equivalent graph bookkeeping for memory measurements and report any optimization. A more efficient classifier on text-only positions slightly reduces useful work. For the eight-slot 30M arm the analogous proxy is approximately 339 MFLOP/target. A 30M continuation at fixed 4K and B targets costs about 7.20 PF before overhead. The historical 30M 1K Base probe measured 23,199 targets/s. Using the same η sensitivity model, B targets cost 0.20–0.50 worker-h at 1K, 0.22–0.55 at 2K and 0.26–0.65 at 4K on one T4. The 4K estimate is B/(23,199×3,600)×429.13/333.58 divided by η. These are conditional continuation costs; any initial 30M pretraining has a separate budget. [30M speed probe](../../runs/kaggle/s2_1/summary_s2-1.json) · [Reference configuration](../scale30m/configuration.json)

## What determines the training peak

FP32 parameters, gradients and Adam moments cost approximately 16P bytes: 0.324 GiB for 10M and 0.750 GiB for 30M before AMP cast copies, temporaries, states and CUDA context. An FP16 logits tensor alone costs 2·b·L·32,000 bytes; at b=2 and L=4,096 that is 0.488 GiB, and its backward gradient can occupy another such tensor. Chunked CE avoids a full FP32 logits copy, but its row chunks and saved tensors remain. At 10M a single materialized FP16 score tensor at b=2,6 heads,4K would cost 384 MiB **per layer**; at 16K one such tensor is 6 GiB. An efficient SDPA kernel matters more here than compact inference KV. [CE and KV implementation](../../palimpsa/model.py)

For a planning envelope only, reserve an assumed 0.60 GiB fixed portion of the 5.09 GiB historical profile and scale the rest by physical tokens per microbatch: E=0.60+(5.09−0.60)·(bL/16,384). Use the historical difference 6.12−5.09≈1.03 GiB as an illustrative headroom term. Round E and E+1.03 in the table. For memory, substitute b·4·1,040 for bL as a rough retained-activation scenario. This heuristic assumes efficient attention, common dtype and approximately linear activation storage. It cannot guarantee fit, even inside the table. The CUDA allocator, CE chunk size, 4K kernel selection, number of simultaneously live tensors and serial unroll can change the result. Record allocated, reserved **and device-level** peaks, with train/eval separated. The RTX 2050 4 GiB lacks comfortable 4K training headroom; use local frozen eval with batch one and last-only/chunked scoring. Treat T4 16 GiB as a per-device ceiling and require a measured safe training shape. [RTX training reference](../../runs/scale30m/local_20261201/summary.json) · [T4 profile](../../runs/gqa7/t4_profile_v15_readback.json)

## Cost of the next decision

- **Frozen calibration.** No cloud credits. Start locally, with a small dev set and batch-one inference. For planning, 256 pairs × 2 worlds × 2,048 tokens = 1.05M prefix tokens per family, condition and model, before controls, natural NLL and free generation. Record these separately. The observed 16K serving speed cannot price 2K evaluation reliably. Use the first slice's elapsed time to quote the full evaluation.
- **First training pair.** Simultaneous 1K/2K uses the slower worker's projected 0.14–0.35 h; sum ≈0.27–0.66 device-h. A proposed session envelope of **0.75 h** allows ~0.40 h beyond the slower scenario for setup, checks and checkpoint I/O. Full behavioral scoring is a separate budget. On free Kaggle this is $0 paid. As a conservative accounting scenario if both cards are charged, 0.75×2 = 1.50 quota-h required before entering that session. Check actual accounting and fresh quota only at approval. Hearing a gate decision does not launch another session.
- **Counterfactual supervision.** Two D2 arms, 0.28–0.69 aggregate training device-h plus evaluation; reuse a qualified D2 natural-only result only if manifest, seed and restart match. **PI.** P4 adds 0.16–0.41 device-h if D4 already exists. Otherwise cost both arms, 0.33–0.82. **Memory.** Single-document comparison requires Dense-4K plus intact and reset recurrence: ~0.42–1.05 aggregate device-h in the same throughput scenarios, spanning at least two waves on two cards. Serial execution may cost more. All figures exclude equal-time repeats, extra seeds and evaluation.
- **Quota repricing.** Separately approve any future local GPU work and Kaggle training/profiling as applicable. If the measured curve forecasts more than the stated envelope, stop and reprice. No paid alternative is needed for the proposed screen. For a different provider compute charge as device-hours × quoted device rate plus storage/CPU; no paid launch is proposed.

## Equal training time

Fix a wall budget H per worker **before** running confirmation. Include data, optimizer, AMP skips, mandatory checks and checkpoint writes under the same policy; record offline final evaluation separately. Use measured per-arm step time to choose Nₐ complete updates fitting H and train independent continuations with warmup/decay fractions rescaled to Nₐ. Report realized time and exposure Nₐ×32,768 for each arm. Target ≤5% elapsed-time mismatch; outside this tolerance the equal-time comparison remains unresolved. Prefer a matched terminal decay to comparing a fully decayed checkpoint to one from a stable phase. Also show quality-versus-cumulative-time curves. One conditional equal-time illustration at identical effective FLOP/s: D2 processes ~91% of D1 targets (144.52/158.68). The actual ratio requires measurement. [Historical timing caution](../../runs/gqa7/t4_train_v16_readback.json)
