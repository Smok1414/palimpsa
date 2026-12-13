# Scaling configurations

Values are exact arithmetic on [model_configurations.json](model_configurations.json). Nominal labels treat the decoder as the scale target. The tied vocabulary matrix is counted once and remains active when producing full-vocabulary logits. Active counts below are unique trainable scalars participating over a normal scored token, including the full output matrix, with no routing or structural pruning. A zero gradient for some scalars or tokens does not remove them from the model. The same matrices serve all positions at that depth; weights are independent across layers. No extra weight executions are hidden behind the active count.

| Stage | Width / layers | Q / KV heads × head dim | FFN regular / Cascade | Rank / Cascade blocks (1-based) | Unique total = active total | Non-embedding = active non-embedding | Tied vocabulary |
|---|---|---|---|---|---:|---:|---:|
| 10M | 384 / 6 | 6 / 2 × 64 | 1,024 / 1,008 | 48 / 2,4,6 | 21,730,944 | 9,442,944 | 12,288,000 |
| 30M | 576 / 9 | 9 / 3 × 64 | 1,536 / 1,512 | 72 / 2,4,6,8 | 50,294,592 | 31,862,592 | 18,432,000 |
| 100M | 960 / 10 | 15 / 5 × 64 | 2,560 / 2,520 | 120 / 2,4,6,8,10 | 129,045,440 | 98,325,440 | 30,720,000 |

Each layer has `2d²+2dk` Q/K/V/O weights and `2d+2h` norm weights. Its ordinary SwiGLU uses `3df_0`. A Cascade layer uses `3d(f_0−r/3)` plus `kr+2kr = dr` in the bridge. Add the final `d` norm and `Vd` tied weights. `P_mat = Vd + N(2d²+2dk+3df_0)` counts matrix weights applied once per scored token. The table excludes optimizer and cache buffers from parameter counts. Padding or scoring only the final prefill position reduces projection executions, while all model weights remain resident.

**Concrete 10M example.** Each Cascade block swaps 18,432 FFN weights for 18,432 bridge weights. With three modified blocks, 55,296 scalars change jobs. The full baseline and Cascade retain identical total, non-embedding and dense GEMM counts. [Machine-readable arithmetic](model_configurations.json)

## Baseline configurations

| Arm | Definition | Counting |
|---|---|---|
| Historical Base | Repository checkpoints and original packed-stream code. Fresh Base comparison uses the same layer shapes and the common new boundary protocol. | Shape-matched Base has exactly the Cascade count at all proposed geometries. |
| Historical / fresh SymA | Published project configuration in repository. For new paired training preserve its ℓ + FoX / no-RoPE mechanism and apply the common document mask. | Same shapes except `N H(d+8)` extra scalars for forget projection, bias and ℓ table. Totals 21,745,056 / 50,341,896 / 129,190,640 when using these geometries. Time and workspace measured separately. |
| Strong modern Transformer | Pre-RMSNorm, QK norm, RoPE, GQA, SwiGLU, tied embeddings and an elementwise sigmoid gate between SDPA and `W_O`, chosen before results. | Per layer add `d²` gate weights and reduce `f_0` by `d/3`; widths 896 / 1,344 / 2,240. Unique and leading matmul counts match Cascade exactly. |
| Narrow parallel | Same FFN widths as Cascade, no bridge, ordinary parallel GQA. | Smaller by `floor(N/2) d r`; controls the effect of reallocating FFN width. |
| Token-local bridge | Same graph and shapes as Cascade; replace its bridge input `O_p−V_t` with `V_t` (smooth normalization and bounded update retained). Still return the raw probe output. | Identical parameters, score arithmetic and GQA calls. This isolates evidence dependence against a learned local Q correction. Measure the optimized local variant separately if removing its serial dependency. |

The modern gate is already representable by the existing A5 code. Use the explicit listed widths instead of assuming `ladder_config` always compensates exactly, since it rounds to multiples of 32. [A5 implementation](../../palimpsa/model.py) · [Gated Attention paper](https://arxiv.org/html/2505.06708)

## Scale rationale

The repository's historical `100M` is width 768, 12 layers, 75,518,208 non-embedding / 100,094,208 total by applying the same Base formula. Here width 960 and 10 layers yield about 98M non-embedding without changing three queries per 64-dimensional KV group. This is a different geometry selected to be consistent with the nominal decoder scale, not a scaling-law optimum. The historical geometry is a reasonable future cheaper control if the target is 100M **total**. Keep the primary hypothesis at the familiar 10M and 30M geometries. A tiny debug shape for causal and gradient tests is not an inferential rung. If the 30M model lacks sufficient data exposure at the permitted budget, stop with a resource-limited conclusion. [Historical ladder](../../palimpsa/model.py) · [Feasibility](08_COMPUTATIONAL_ANALYSIS.md)
