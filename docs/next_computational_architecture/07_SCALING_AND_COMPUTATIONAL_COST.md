# Scaling and computational cost

The designs target non-embedding counts. The 10M and 30M widths follow the repository. The proposed 100M geometry uses width 960 and 10 blocks because the historical stage named 100M has about 75.5M non-embedding parameters. The proposed shape follows the prior scale audit and keeps three Q heads per KV group. It is a design choice, with no estimated scaling optimum. [Current ladder](../../palimpsa/model.py) · [Prior audit](../computational_depth_research/10_COMPUTATIONAL_COSTS.md) · [Exact configurations](configurations.json)

| Scale | $d$ / blocks / Q:KV heads | Base FFN | Ordered FFNs, even blocks | Lead trunk / total | Base trunk / total | Tied embedding and head |
|---|---|---:|---|---:|---:|---:|
| 10M | 384 / 6 / 6:2 | 1,024 | 1,120 / 1,120 / 1,088 | 9,442,560 / 21,730,560 | 9,442,944 / 21,730,944 | 12,288,000 |
| 30M | 576 / 9 / 9:3 | 1,536 | 1,664 × 4 | 31,862,080 / 50,294,080 | 31,862,592 / 50,294,592 | 18,432,000 |
| 100M | 960 / 10 / 15:5 | 2,560 | 2,784 × 3, 2,752 × 2 | 98,294,080 / 129,014,080 | 98,325,440 / 129,045,440 | 30,720,000 |

The symmetric arm has the exact lead counts. Unique and active trainable scalars are equal over a scored forward because there is no sparse dispatch, and the vocabulary is fully projected. The input lookup touches one token row. For normal scoring every matrix of the trunk and output head has one forward execution per position. Cache reads and scan operations reuse activations, with zero extra weight executions. Backward pays input- and weight-gradient contractions. Checkpoint recomputation, if enabled later, adds the recomputed forward work. Attention matrix weights per full mixer are $2d^2+2dk$, ordered mixer weights are $6dr$, SwiGLU weights are $3df$, and $r=k=d/3$. Each block has $2d$ RMS gains, full GQA adds $2h$ QK gains, and final normalization adds $d$. Base matches dense matrix counts exactly at 10M and 30M and nearly at 100M due to 32-channel alignment. The 10M Base trunk difference is 384 gains. [Independent meta counts](validation.json)

## Forward, backward and dependency depth

Count a multiply-add as two FLOPs. Let $A$ be the number of full attention blocks, $J$ the ordered block count, $P_m$ the total matrix-weight count including $Vd$, and $T=1024$. Useful causal pair count is $T(T+1)/2$ per block and row. Matrix work per position for all-logits forward is $2P_m+2Ad(T+1)$. The forward and backward train proxy is three times that work (two adjoint contractions for each GEMM, QK and AV included). Prefill with just the final logit costs $2T(P_m-Vd)+2AdT(T+1)+2Vd$. Decode for a single accepted token with inclusive prefix length $S$ costs $2P_m+4AdS$, with cached K/V. These are useful contractions, before any kernel tile padding, softmax, norms, optimizer, CE, casts or data movement. Profile actual kernel work and report implementation overhead separately.

The explicit scan graph also pays at most $20Jr$ elementary arithmetic operations per position in idealized forward, plus $3Jr$ tanh/sigmoid evaluations. Breakdown per channel is two prefix additions, four signed pair construction and scan operations, seven operations for window extraction, and seven for output normalization, softsign and gating. Initial terms and fixed-sign folding can reduce that count. The full-ring decode costs $19Jr$ elementary operations and $3Jr$ nonlinear evaluations, excluding scalar indexing and count. Autograd of the scan performs three lane-wise reverse scans and linear-size elementwise VJPs and gather/scatter adjoint work, $O(JTr)$ including backward. A planning allowance of $80Jr$ simple arithmetic operations per training position covers forward and backward of the normalized mixer with fused signs and shared count reciprocals. This operator-graph estimate excludes nonlinear implementations and memory traffic. An eager scan can execute extra work in each backend and allocate several buffers. The table reports the scan units separately. Report recomputation, softmax, CE and per-step AdamW with profile counters at any empirical work match.

| Geometry | Full-logits forward MFLOPs/position | Train matrix proxy MFLOPs/position | Prefill GFLOPs | Decode MFLOPs at 1,024 | Scan arithmetic/position, forward |
|---|---:|---:|---:|---:|---:|
| 10M Base | 48.174 | 144.521 | 24.188 | 52.888 | 0 |
| 10M Ordered | 45.812 | 137.436 | 21.770 | 48.169 | 7,680 |
| 10M GQA-7 | 49.010 | 147.030 | 25.045 | 54.510 | 0 |
| 30M Base | 111.192 | 333.577 | 76.149 | 121.799 | 0 |
| 30M Ordered | 106.469 | 319.407 | 71.312 | 112.361 | 15,360 |
| 100M Base | 277.728 | 833.184 | 221.540 | 297.370 | 0 |
| 100M Ordered | 267.827 | 803.480 | 211.401 | 277.647 | 32,000 |

The output projection alone pays 24.576 / 36.864 / 61.440 MFLOPs per scored logit at the three scales. Its three-times train contribution is 73.728 / 110.592 / 184.320 MFLOPs per scored target. CE forward/backward adds $O(V)$ elementary operations and exponentials per position, with a backward exponential recomputation under the current loss. The historical z penalty adds one scalar square and per-row scale in backward using the same log-normalizer. Extra vocabulary GEMMs and auxiliary prediction heads cost zero in this design. [Loss implementation](../../palimpsa/model.py)

| Scale | Blocks / mixer + FFN residual barriers | Lead full GQA / window calls | Lead dependent prefix scans in prefill | Lead / Base serial dense projection depth |
|---|---:|---:|---:|---:|
| 10M | 6 / 12 | 3 / 3 | 6 | 24 / 24 |
| 30M | 9 / 18 | 5 / 4 | 8 | 36 / 36 |
| 100M | 10 / 20 | 5 / 5 | 10 | 40 / 40 |

Each block has two dense projection stages inside each sublayer. Q/K/V and the two FFN inputs may run or fuse together, while each output depends on their results. Scans are sequential dependencies within a mixer and can parallelize across positions internally. At decode they become the eviction, append and read path with no prefix scan. These counts do not equate one scan, one SDPA, and one GEMM in latency. The final vocabulary projection adds one common serial stage. Eager kernels may launch separate operations for each projection, reduction or cast.

## Cache and memory

At batch one, compact resident KV is $4AkS$ bytes at FP16/BF16. A lead ring pays $4J(2W+3)r$ bytes in FP32 plus metadata, even when a fixed-capacity ring is only partly full. Sum over requests and add paged allocator overhead, request counters and staging separately. For the 10M lead, at full length the ring plus KV is about 63% of Base's compact payload. At short lengths a preallocated ring can be more expensive. Report cache traffic including repeat-interleaved GQA work tensors and ring read/write cost. [Cache equations](05_MATHEMATICAL_SPECIFICATION.md)

| Scale | Base KV MiB | Lead KV MiB | Lead window state MiB | Lead total payload MiB | Lead FP16 weights MiB |
|---|---:|---:|---:|---:|---:|
| 10M | 3.00 | 1.50 | 0.379 | 1.879 | 41.45 |
| 30M | 6.75 | 3.75 | 0.759 | 4.509 | 95.93 |
| 100M | 12.50 | 6.25 | 1.581 | 7.831 | 246.08 |

The training inventory below books selected live tensors. Use $16P$ bytes for FP32 weights, gradients and two Adam moments. For $BT$ slots assume half-precision residual/linear saved copies of $5d+3f$ per block. Add a GQA book of $2(2d+2k)+4H$ bytes per slot for query/output, compact K/V and FP32 attention row normals. In an ordered block book $18r$ FP32 elements per slot for bounded source/gate, three prefix lanes, gathered left prefixes, window summaries, and output and work buffers, including $2r$ for softsign. Also book $3r$ half-precision output cast elements. Autograd may save views or additional copies and current residuals can remain FP32 under autocast. The book excludes expanded K/V, RoPE buffers, allocator slack, transient intermediates, CUDA context, Adam temporaries, and kernel workspaces. Add one FP16 full-logit tensor, potentially a second full-size logit gradient, and a nominal 1,024-row FP32 CE chunk. The current CE chunks reductions and still stores full logits. The estimates assume separate vocabulary GEMM and CE.

| Scale / micro | Lead FP32 training state GiB | Base / lead activation ledger GiB | One logit tensor GiB | Base / lead booked total with one logit GiB | Base / lead with two GiB |
|---|---:|---:|---:|---:|---:|
| 10M / 16 | 0.324 | 1.104 / 1.489 | 0.977 | 2.526 / 2.912 | 3.503 / 3.888 |
| 30M / 8 | 0.749 | 1.242 / 1.627 | 0.488 | 2.602 / 2.987 | 3.090 / 3.475 |
| 100M / 4 | 1.922 | 1.150 / 1.551 | 0.244 | 3.439 / 3.840 | 3.683 / 4.084 |

10M micro 16 matches the sustained T4 record; the larger micros are accounting examples for new independent runs. All arms within any such run use the same micro. At 10M, v16 Base/GQA-7 both peaked at 6.12 GiB allocated on one T4 per arm, illustrating the gap between the ledger and a measured peak. The 4 GB RTX 2050 is suitable for local inference and small isolated tests. The 100M lead ledger can already exceed 4 GiB with logit gradients, so the context-and-micro training budget cannot be inferred from a 10M local run. T4 feasibility needs a real proof of fit, provision for saved activation traffic and matching SDPA backend across arms. [Run record](../../runs/gqa7/t4_train_v16_readback.json) · [Project hardware](../../HANDOFF.md)

## Timing calibration

V16 Base/GQA-7 long-run 36,904/32,280 tok/s corresponds to 0.87470 throughput, a 12.53% reduction, or about 14.33% more time per token. The short v15 ratio was about 0.930. The v16 useful matrix proxy increases by only 1.74%. This gap is a reason to use both short and sustained measurements and keep actual train time as the main budget. The older 10M S2 table also shows A2 at 29,800 tok/s versus Base at 37,743 in their matched recipe despite relatively few extra weights. [V16](../../runs/gqa7/t4_train_v16_readback.json) · [V15](../../runs/gqa7/t4_profile_v15_readback.json) · [Historical Base](../../runs/kaggle/s2_2/summary_s2-2.json) · [A2](../../runs/kaggle/s2_3b/summary_s2-3b.json)

At 10M, 435,027,968 targets at 36,904 tok/s correspond to 3.27 h of throughput arithmetic. Observed v16 Base worker elapsed time was 3.36 h including regular evaluation and I/O. For sensitivity only, the lead matrix ratio 0.951 implies 3.11 h if throughput scales inversely with matrix FLOPs. If the lead suffers the same throughput ratio as GQA-7, it takes 3.74 h for training at that sustained rate. Neither is a hardware prediction. At higher scales the same constant-FLOP-rate thought experiment suggests about 7.24 h for 30M lead and 18.21 h for 100M lead at the same 435M exposure. Actual time can be much different, and the exposures per non-embedding parameter shrink with scale. Use the measured model-to-Base ratios, worker time, exact data/accumulation convention, checkpointing, evaluation and device overhead to price any future run. [Inputs and arithmetic](configurations.json)
