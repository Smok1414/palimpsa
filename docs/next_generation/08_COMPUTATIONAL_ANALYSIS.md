# Computational analysis

## Counting convention

All values are theoretical unless explicitly identified as historical measurements. Two FLOPs per multiply-add. `P_mat` includes all applied dense matrices including the tied vocabulary projection once for each scored position; it excludes norm gains. `B` is micro-batch size, `L` slots per row, `M` eligible (query,key) pairs summed across rows, and `J` the number of rows requested from the vocabulary projection. For an uninterrupted length-`L` segment, `M=L(L+1)/2` per row. With document isolation it is `Σ_s n_s(n_s+1)/2` over all contiguous valid segments. A masked dense kernel may compute extra pairs and padded positions.

For an unpadded batch the dominant forward arithmetic is

```text
F_forward = 2 B L (P_mat−Vd) + 2 J Vd + 4 N d M
```

`4d` FLOPs per eligible pair per layer covers Q·K and probability×V over all query heads. For dense matrix contractions, a rough forward+backward training model is `3 F_forward`, covering value and weight/input gradients or gradients to both attention operands. Kernel recomputation of attention scores, checkpointed layers, normalizations, softmax, SiLU, bridge smooth/tanh, packing, CE reductions, updates and AMP bookkeeping add work. Embedding lookup forward is indexing and its backward is scatter-add; these are outside the formula. Treat the result as a matrix FLOP proxy, not a measured total. Use the sum of executed pair operations or a separately labeled dense upper-geometry count `B L²` when kernel behavior is unknown. Never report the ratio for eligible pairs as realized speedup.

Prefill with only final logits has `J=B`. One cached decode step per request with inclusive prefix size `s` and one full output head costs `2 P_mat + 4 N d s` leading forward FLOPs. There is no new KV needed for either sub-pass beyond this token's group entries. Production needs append-in-place, an `O(Nk)` update per token, avoiding cloning a complete cache at each step. Two reads may visit the same memory twice even if cache payload is identical. Generating `A` tokens from prompt length `P` requires one prefill and `A−1` further model steps for the first `A` predictions, with increasing `s` and separately counted sampling/host work. Compare identical prompt bytes, output limits and actual generated tokens, including EOS.

| Stage | Forward Mflop/position | Train Mflop/position | Train Gflop/sequence | Prefill Gflop, final logits | Decode Mflop at `s=1 / 1024` | FP16 KV MiB/request |
|---|---:|---:|---:|---:|---:|---:|
| 10M | 48.174 | 144.521 | 147.989 | 24.188 | 43.460 / 52.888 | 3.00 |
| 30M | 111.192 | 333.577 | 341.582 | 76.149 | 100.586 / 121.799 | 6.75 |
| 100M | 277.728 | 833.184 | 853.180 | 221.540 | 258.086 / 297.370 | 12.50 |

The table uses a single full 1,024-token segment, all positions scored for the first three columns, and binary MiB for cache measured at length 1,024. `KV_bytes=4 N s k` for FP16 K and V, plus two int64 values per compact request (length and next position in the reference inventory). Shapes or allocator metadata and temporary decode masks are separate. No persistent bridge state. Prefill/train full attention remains `Θ(N L² d)` for a single long document, activation storage depends on the kernel, decode remains `Θ(N s d)` for its attention contractions, and cache grows as `Θ(N s k)`. Projections remain substantial at the project's lengths. [Integer calculations](model_configurations.json)

## Training memory model

The reference follows project AMP with FP32 parameters, gradients and AdamW moments. At steady state budget `4P` for weights, `4P` for gradients and `8P` for the two moments, plus tensor metadata, scalars and optimizer work buffers. AMP can retain an additional low-precision cast inventory approximated by `2P`; actual lifetime/backend matters. Pure FP16 inference weight payload is `2P` without optimizer state. This is different from AMP inference that holds FP32 base weights. Reserve RAM for validation windows, memory mapping, dataloader and checkpoint serialization; total RSS must be sampled on the 16 GB host.

| Stage | Weights FP32 MiB | Gradients MiB | AdamW moments MiB | Weights+grads+moments MiB | FP16 inference weights MiB |
|---|---:|---:|---:|---:|---:|
| 10M | 82.90 | 82.90 | 165.79 | 331.59 | 41.45 |
| 30M | 191.86 | 191.86 | 383.72 | 767.43 | 95.93 |
| 100M | 492.27 | 492.27 | 984.54 | 1,969.08 | 246.13 |

Saved activations are a tensor-inventory proxy. Estimate per layer, per input slot `8d + 2(6d+4f_l+2k+2d)+8H` bytes for two FP32 stream snapshots, normalized inputs/Q/output/staging, four half FFN intermediates, compact and expanded KV, and two FP32 stats per head. Some views reuse storage and other kernels retain different buffers. Add `8d` per slot outside blocks for embedding/head intermediates. A Cascade layer budgets another `4(2k+2(d−k)) + 2(k+r+d−k)` bytes/slot for FP32 bridge arithmetic and temporary half precision intermediates. Sum across layers and multiply by `B L`. An explicit boolean segment mask adds `B L²` bytes when unexpanded. A dense fallback that retains one FP32 score/probability plane per head per layer would add `4 B N H L²` as a reference inventory; multiple planes or a different dtype change it. CUDA contexts, allocator fragmentation, temporary buffers, gradient order, cache copies, optimizer temporaries and intermediate expansions mean the inventory is neither a peak measurement nor a bound.

The existing loss chunks the FP32 reduction but materializes full FP16 logits and their gradients. Budget `4 B L V` bytes for those two tensors and at least `4 C V` for one FP32 work tile at `C=128` rows. Multiple live tiles and head casts can add memory. Head checkpointing or a true tiled vocabulary projection changes that term; count recompute and compare against the same head path in all arms. Layer checkpointing roughly adds the recomputed forwards and trades storage for time.

| Stage | Proposed local `B` | Saved activation proxy MiB | FP16 logits + gradients MiB | One FP32 score plane/layer in dense fallback, all layers MiB | Fused inventory subtotal MiB at local `B` |
|---|---:|---:|---:|---:|---:|
| 10M | 2 | 238.88 | 250 | 288 | 879.54 |
| 30M | 1 | 263.70 | 125 | 324 | 1,268.68 |
| 100M | 1 | 492.66 | 125 | 600 | 2,849.49 |

Subtotal adds the weights/grads/moments, one optional full FP16 cast, activation proxy, explicit unexpanded mask and one FP32 CE tile. It excludes the dense fallback term. These are static estimates and do not certify that even the small profiles fit. For context, Base historically measured 6.12 GiB peak at micro 16; trial-time process and accounting differ from this model. [JSON profiles for micro 1–16](model_configurations.json) · [Historical T4 measurement](../../runs/kaggle/s2_2/summary_s2-2.json)

## Hardware decisions

- **RTX 2050 and 16 GB host.** The 10M and 30M local micro settings are plausible short profiles if segmented SDPA works efficiently. Treat 100M as inference/short CPU/reference design first. At that size the FP32 resident state and runtime headroom make 4 GB training speculative even at micro 1; consider identical checkpointing across arms only after profiling. Require measured reserved and peak allocated memory, available VRAM and stable repeated steps before offering a run. Stop on system paging or unsupported fast paths that violate the gate.
- **T4.** Test low micro-batches and actual segmentation first. A 10M fresh micro 16 comparison requires a successful shared-profile path before any historical pairing. New independent 30M/100M studies may use smaller equal micros across arms. Start 100M profiling at micro 1; use larger memory only after local proof and approval. Each model uses one GPU and one process.
- **Cloud.** The approximately $55 is the user's resource envelope, not a commitment. Both provider caps and a current verified quote apply. Given a measured end-to-end speed `u` and `D` planned tokens, estimate `D/(3600u)` GPU-hours plus any time excluded from the measurement (staging, validation, serialization, restarts). Record per-worker GPU-hours and Kaggle quota-hours separately. Multiply device and host times by verified rates and include storage/egress where applicable. Report cost and hard time limit, then obtain action-specific approval. [Project cloud runbook](../cloud_runbook.md) · [Standing rules](../../AGENTS.md)
