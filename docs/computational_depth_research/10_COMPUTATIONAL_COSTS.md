# Accounting for depth on RTX 2050 and Kaggle T4

## Definitions

Let d = width, k = h_kv·d_head, m = SwiGLU intermediate width, V = vocabulary, T = causal context, and A = executed block applications. Assume query width d. One dense GQA/SwiGLU block uses W = 2d²+2dk+3dm matrix parameters. Unique trunk parameters include one W per stored block plus all norms, gates and biases. Tied embeddings use Vd storage and the output GEMM still executes Vd weights per scored token. An input embedding lookup is not a full matrix multiply.

With multiply-add counted as two FLOPs, per position averaged over a full causal window: forward matrix FLOPs ≈ 2(AW+Vd)+2Ad(T+1). This counts useful causal pairs; a backend can execute work above that number. Train full BPTT proxy ≈ 3× the forward total. A no-grad prefix instead pays its forward once, with the suffix paying its forward and backward. Count activation recomputation, auxiliary heads and teacher targets separately. Decode at prefix length S: ≈ 2(AW+Vd)+4AdS. Prefill when scoring only the last logit: T[2AW+2Ad(T+1)]+2Vd. For a fixed shared bank, remove skipped K/V projections from W for consumers, not their QK/AV cost.

Compact resident KV bytes = 2·b·B·S·k·J for J independent banks and bytes b per element. Weight sharing does not imply K/V equality: W_K h₁ = W_K h₂ only if their difference lies in ker(W_K), and V and positional convention have separate conditions. Phase-varying projections and missing exits can add more constraints. A purely positionwise loop can add zero temporal K/V groups, provided it neither creates new historical banks nor mutates the semantics of later lookups.

## Worked decoder budgets

T=1,024, V=32,000, batch=1 for cache, fp16 compact K/V. Loop example repeats a subset of stored blocks one extra time with exact separate caches. This is arithmetic for a reference test, not a model proposal.

| Target | d / stored blocks / kv heads / FFN | Unique trunk | Executed blocks plain → repeat | Train MFLOP/slot plain → repeat | KV MiB plain → repeat |
|---|---|---:|---:|---:|---:|
| 10M | 384 / 6 / 2 / 1024 | 9.443M | 6 → 8 | 144.52 → 168.12 | 3.00 → 4.00 |
| 30M | 576 / 9 / 3 / 1536 | 31.863M | 9 → 12 | 333.58 → 407.90 | 6.75 → 9.00 |
| 100M target | 960 / 10 / 5 / 2560 | 98.325M | 10 → 13 | 833.18 → 1027.84 | 12.50 → 16.25 |

The last geometry comes from the independent audit, not the older stage named “100M” in code. [Audited configurations](../next_generation/model_configurations.json) · [Independent calculation](../next_generation/14_INDEPENDENT_ADVERSARIAL_REVIEW.md).

At 10M, weight storage for all 21.731M parameters is ~41.45 MiB at FP16 and ~331.59 MiB for FP32 params+grad+two Adam moments. This excludes autocast copies, activations, allocator, and vocabulary buffers. At B=16 and T=1,024 a single fp16 logits tensor consumes 1,000 MiB. At 100M geometry FP32 state alone is near 1.92 GiB. A single unfused attention plane per head and every retained round can overwhelm either GPU. Flash/SDPA changes intermediate storage and backend eligibility; manual GQA repeats can allocate extra memory despite the compact formula.

## Empirical calibration and proposed measurements

At 435M, v16 worker durations 12,084.81/13,819.121 seconds include actual training with regular evaluation and I/O. The measured long-run throughput ratio is 32,280/36,904 ≈0.875, versus 0.930 in the short profile. Multiplying endpoint by the median ratio gives ~380.5M GQA-7 targets in Base time, only a rough surrogate; elapsed worker ratio yields ~380.4M. An equal-time estimate needs matched training-phase cost counters and a separately decayed endpoint. For example, at ratio ~0.875, the standard 15% decay for an equal-time ~11.6k-step endpoint would start near 9.9k steps, earlier than the saved 10,496 GQA-7 point from the short-profile plan. Do not start a retroactive decay from that later state and call it the same schedule. No continuation is part of this research. [Long run](../../runs/gqa7/t4_train_v16_readback.json) · [Short profile](../../runs/gqa7/t4_profile_v15_readback.json).

Fixed-throughput-per-FLOP thought experiment: scaling relative to 10M v16 Base median yields 3.27/3.81 h (plain/repeat) at 10M, 7.56/9.24 h at 30M, and 18.88/23.29 h at 100M for just 435M targets. These are linear scenarios, not speed predictions, and 435M is progressively less exposure per parameter. A single uninterrupted session may be insufficient. Budget from measured steady throughput plus full validation, checkpoint I/O, resume overhead and terminal branches. Report per-arm GPU-hours and quota accounting separately. The $55 credit is excluded from execution.

RTX 2050 (4 GB): CPU references and small micro-batches, selective recomputation, same token ordering when comparing branches. Kaggle T4 (16 GB each): FP16 autocast plus FP32 reductions and GradScaler; one independent worker per card when appropriate. Do not assume BF16/FP8 Blackwell kernels, PyTorch compile, packed dynamic routing or specialized SSM kernels are available. Record backend and peak allocated/reserved GiB. At B=1 and B=4 report TTFT and tokens/s across S=128/512/1,024 and identical decode sampling. Include output-head calls and tokens-to-correct-answer. [Measured 10M runtime](../../runs/gqa7/t4_train_v16_readback.json).
