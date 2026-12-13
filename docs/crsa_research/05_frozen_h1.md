# Frozen GQA screen

## Setup

The runner loads `runs/local_10m/B_d435/ckpt.pt`, freezes its weights and intervenes only in the fourth Transformer block. The other blocks use Base GQA. The model was trained at 1,024 tokens. All longer results measure frozen RoPE extrapolation. See the checkpoint digest, step, geometry and precision in each JSONL header.

The routed block retains original RoPE K and original V. Each KV group shares a page route across its three Q heads. The local region contains the last 128 tokens plus the fringe of up to 31 tokens in the oldest partial page. Static, flat, H1 and oracle all take `min(4, eligible_pages)` remote pages of 32 tokens. Static takes age-stratified midpoint pages. Flat and H1 use the same two normalized representatives per leaf and average the initial 32 pre-RoPE coordinates across Q heads before normalizing the query. The H1 frontier has width four. If the frontier exhausts, it fills remaining slots with the earliest eligible pages and counts every fill. Dense reads the whole causal prefix and Local-only reads the local region. Those two reference arms define the ends of the budget comparison.

The index is anchored to the start of each request. The bit decomposition of the eligible page count determines its disjoint root cover. Only completed nodes wholly inside that cover can be visited. Decode updates the unfinished page and merges completed siblings. Intermediate node ties use heap ID, while representative ties use fixed candidate order. The offline oracle selects pages by the sum of dense attention mass across the group's Q heads. The gather uses original K/V and one softmax over the union of local and remote tokens. The index supplements the full KV allocation.

## Measurements

- Validation uses paired, non-overlapping documents within each domain and nested token ranges across lengths. Each row gives the validation document and offset, token count, NLL, NLL quartiles and routing accumulators. The last document per domain is recorded as a fixed repeat slice. The bootstrap resamples paired documents. The evaluation favors documents that can supply a contiguous 16K segment, so the sample supports screening at long lengths and only descriptive uncertainty.
- Required pages are the KV-group teacher's top eligible pages at the matched cap. The total mass metric includes all local mass. The primary remote metric averages retained/available distant mass over individual Q heads with at least 0.10 distant mass. The readout also records the fraction of this cohort retaining under 0.10, tree visits, fill rate and selected-page overlap with Flat.
- The fact task mixes synthetic access-code needles and held-out SciQ support with validation-web filler. Evidence is inserted at three relative depths, stays outside the local region and is compared with a paired Dense prompt retaining the original filler. Both tasks use four distinct first-token answer choices. Short intact and short no-evidence controls measure basic model sensitivity. These are forced-choice probes of evidence use, with exact source-page coverage tracked separately.
- Serving uses one request at a time in FP16 on the RTX 2050. Prefill builds the cache and returns only the last logits. TTFT includes selecting the first token and synchronizing the GPU. Decode replays an identical sequence of continuation tokens for all arms, with a device synchronization at each measured token. Arms are interleaved after a warmup. The early timing shapes share the host with the checkpoint's CPU precision probe. Use same-shape comparisons for the timing conclusions. Allocated memory is PyTorch's end-to-end peak. Reserved memory shows the allocator high-water mark in the shared process.
- FLOP data comes from PyTorch dispatch counters in a separate untimed pass. It includes observed matrix products and the SDPA dispatcher formulas, with full rectangular dimensions for fused attention. It includes router and oracle matrix products. Scalar arithmetic, non-arithmetic kernels and kernel-internal padding or causal tile skipping lie outside that count. The oracle runtime includes its exhaustive teacher pass.

## Quality and latency

Each context has 12 validation samples, four per domain. The NLL deltas below use the same tokens and are in nat/token. See the [full comparison](../../runs/h1_20261202/comparison.csv) and [validation rows](../../runs/h1_20261202/quality.jsonl).

| Arm | Δ NLL 1K | Δ NLL 4K | Δ NLL 8K | Δ NLL 16K | 16K teacher page recall | 16K total mass | 16K remote cohort mass |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense GQA | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 100.00% | 100.00% | 100.00% |
| Local-only | +0.00094 | −0.10015 | −0.25206 | −0.47867 | 0.00% | 41.35% | 0.00% |
| Static | +0.00052 | −0.09513 | −0.24445 | −0.46504 | 4.41% | 42.62% | 2.56% |
| Flat | +0.00061 | −0.09512 | −0.24349 | −0.46522 | 4.33% | 42.58% | 2.54% |
| H1 | +0.00048 | −0.09676 | −0.24582 | −0.46815 | 3.97% | 42.24% | 1.98% |
| Oracle | +0.00035 | −0.05810 | −0.17128 | −0.34397 | 100.00% | 54.68% | 24.03% |

At 1K, H1 retains 36.26% of distant cohort mass against 32.44% for flat and 31.41% for static. Its advantage over static has a paired 95% bootstrap interval of +2.57 to +7.34 pp. At 16K, the interval is −0.64 to −0.51 pp. H1 retains about 78% of flat's cohort mass at 16K, below the protocol's provisional 90% bar. Flat itself retains roughly a tenth of the oracle's attainable distant mass. The index keeps the full real page budget without fallback in these runs. Tree/flat selected-page overlap falls from 63.67% at 1K to 17.74% at 16K. That locates a gap at the descriptors/group-query stage and an additional gap from propagation and bounded tree search. The two effects inside the tree were measured jointly.

Local-only beats every routed arm on NLL at 4K, 8K and 16K. Maximizing retained teacher mass via the oracle also leaves higher long-context NLL than H1 or local-only. The 16K H1-minus-Dense bootstrap interval is [−0.537, −0.371], and the fixed repeat slice gives −0.521. Lower NLL is consistent with suppressing long-context attention in the frozen checkpoint. The evidence-use task tests retrieval separately.

| Arm at 16K | Prefill tok/s | Decode tok/s | Median TTFT (ms) | Decode p95 (ms) | Peak allocated (MiB) | Prefill dispatch GFLOP | Decode dispatch MFLOP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense GQA | 49,929 | 63.3 | 328.4 | 26.5 | 258.5 | 2,783.16 | 194.45 |
| Local-only | 50,743 | 72.8 | 323.1 | 16.0 | 258.5 | 2,374.85 | 169.53 |
| Static | 37,906 | 65.3 | 432.5 | 20.3 | 258.5 | 2,378.07 | 169.73 |
| Flat | 41,697 | 59.3 | 393.2 | 24.6 | 259.5 | 2,379.15 | 169.86 |
| H1 | 4,556 | 13.6 | 3,596.4 | 102.3 | 259.5 | 2,378.41 | 169.75 |
| Oracle | 11,812 | 58.0 | 1,387.3 | 27.7 | 439.4 | 2,482.76 | 182.31 |

At 16K the eager tree incurs roughly an 11× prefill slowdown, 4.7× decode slowdown and 3.9× p95 decode latency against dense. The prefill dispatch count falls by about 14.5%. The implementation runs fixed rounds of batched frontier sorting, candidate gathering and routing-score matmuls, including padded or inactive rows. The routing math savings therefore coexist with a launch-heavy implementation. PyTorch peak allocated memory is about 1 MiB higher. All Base layers still allocate complete K/V. These are end-to-end measurements of this implementation. See the [serving samples and operator counts](../../runs/h1_20261202/profile.jsonl).

Nsight captured the executed FP16-input, FP32-accumulation Tensor Core operations for prefill and decode across all six arms and four lengths. In prefill, Dense/H1 measured 25.67/30.85 GFLOP at 1K, 155.86/166.94 at 4K, 488.97/485.35 at 8K and 1,596.23/1,485.90 at 16K. That is a 6.9% decrease at 16K. Decode at 16K was 9.69/8.08 GFLOP for the two arms. The operator-shape counts and hardware counts cover different work and include different padding. Exact scalar SASS counters were unavailable in application-range replay. [1K hardware counts](../../runs/h1_20261202/ncu_tensor_1k.csv) · [4K hardware counts](../../runs/h1_20261202/ncu_tensor_4096.csv) · [8K hardware counts](../../runs/h1_20261202/ncu_tensor_8192.csv) · [16K hardware counts](../../runs/h1_20261202/ncu_tensor_16384.csv) · [Scalar counter diagnostic](../../runs/h1_20261202/ncu_range_probe.csv)

## Distant facts

The short Dense calibration scores 7/8 with access-code evidence versus 2/8 without it, and 8/8 with SciQ support versus 4/8 without support. With evidence moved outside the local window, Dense scores 3/8, 2/8, 1/8 and 1/8 on needles. Its matched no-evidence scores are 1/8, 2/8, 1/8 and 1/8. With SciQ, all six arms and the no-support Dense control score 3/8, 2/8, 3/8 and 2/8. At 4K and above, adding evidence leaves every paired Dense answer's correctness unchanged on both tasks. At 16K H1 returns zero evidence pages in either task for every answer query. It scores 2/8 on needles, equal to local-only. Oracle reaches the annotated page in two of eight SciQ prompts at 16K and the forced-choice score remains 2/8. These small samples show a short-prompt evidence signal and weak distant sensitivity in this checkpoint. See the [per-prompt results](../../runs/h1_20261202/facts.jsonl).

## Correctness and precision

The CPU tests compare bounded search to an independent scalar traversal, compare fixed-route Q/K/V gradients to a dense FP64 masked reference, and check route/prefix invariance, cache chunking, fork/reorder, capacity, page uniqueness and visit caps. The gradient check covers the selected-token operator. Discrete route IDs are held fixed. See the [CPU checks](../../runs/h1_20261202/cpu_checks_final.log).

On the trained checkpoint all six arms repeat bit-exactly at 704 tokens in FP16. Replacing the suffix changes the inspected prefix logits by exactly zero on CPU and CUDA. Truncating at a different length can change FP16 kernel rounding. CUDA H1 FP16 minus FP32 NLL is +0.000138 on that probe. The FP16 cache check around page closures agrees on 7/7 argmaxes at 1K, 4K and 8K and 6/7 at 16K. One group changes its selected page set at 8K. At 16K the selected page sets agree on all inspected positions and the differing top prediction has a full-forward margin of 0.00586. The same 16K probe in FP32 agrees on all routes and predictions with maximum logit difference 8.59e-6. This identifies FP16 full/cached sensitivity separately from causal index correctness. [CPU precision](../../runs/h1_20261202/precision_cpu.jsonl) · [CUDA precision](../../runs/h1_20261202/precision_cuda.jsonl) · [FP16 route check](../../runs/h1_20261202/cachecheck_h1_fp16_routes.jsonl) · [FP32 route check](../../runs/h1_20261202/cachecheck_h1_fp32_routes.jsonl)

## Decision

**NO-GO for H1 30M training.** Local-only yields lower NLL on the long real-text slices. The long Dense controls and annotated page checks show weak evidence use. The representative scorer leaves most of the teacher mass available to the oracle, and the tree further reduces distant recall beyond 1K. This eager implementation also loses on end-to-end latency. A length-matched Dense control with a measured distant-evidence effect and a stronger flat selector are the next evidence needed to revisit H1.

## Reproduction

Run from the project root. Use a fresh output directory to preserve previous runs.

```powershell
rtk proxy C:/Python314/python.exe -m pytest -q tests/test_h1_research.py -p no:cacheprovider
rtk proxy C:/Python314/python.exe -m scripts.h1_frozen --run precision --device cpu --output runs/h1_repeat/precision_cpu.jsonl
rtk proxy C:/Python314/python.exe -m scripts.h1_frozen --run profile --output runs/h1_repeat/profile.jsonl
rtk proxy C:/Python314/python.exe -m scripts.h1_frozen --run quality --output runs/h1_repeat/quality.jsonl
rtk proxy C:/Python314/python.exe -m scripts.h1_frozen --run facts --output runs/h1_repeat/facts.jsonl
rtk proxy C:/Python314/python.exe -m scripts.h1_frozen --run precision --output runs/h1_repeat/precision_cuda.jsonl
rtk proxy C:/Python314/python.exe -m scripts.h1_frozen --run cachecheck --output runs/h1_repeat/cachecheck.jsonl
rtk proxy C:/Python314/python.exe -m scripts.h1_report runs/h1_repeat
```

For the same hardware counter on each length, profile the NVTX prefill and decode ranges in separate processes. This records executed FP16-input, FP32-accumulation Tensor Core math operations, including tile overhead.

```powershell
foreach ($shape in 1024, 4096, 8192, 16384) {
    rtk proxy ncu --replay-mode app-range --nvtx --nvtx-include regex:H1_.* `
        --metrics sm__ops_path_tensor_src_fp16_dst_fp32.sum --cache-control none --csv `
        --log-file "runs/h1_repeat/ncu_tensor_$shape.csv" C:/Python314/python.exe `
        -m scripts.h1_frozen --run counters --lengths $shape
}
rtk proxy C:/Python314/python.exe -m scripts.h1_report runs/h1_repeat
```
