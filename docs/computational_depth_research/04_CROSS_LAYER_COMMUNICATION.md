# Cross-layer and cross-loop communication

Distinguish rereading earlier depth at the **same token** from reading another **token position** through a bank built at another depth. For a causal computation node (r, l, t), any sequence-facing path must read only s ≤ t, including through routing, normalization and buffer construction. For same-token depth reads, use only preceding nodes in the explicit unroll.

| Design | Equation and information path | Resource and failure model |
|---|---|---|
| DenseFormer | zₗ,ₜ = Σⱼ≤ₗ aₗⱼ hⱼ,ₜ. Learned scalar coefficients share across tokens | Θ(L²) coefficients and Θ(BTL²d) naïve work. Dilated reads reduce this. Token KV length is unchanged; activation lifetime and bandwidth grow |
| Block AttnRes | At token t, scores qₗᵀ RMSNorm(vⱼ,ₜ) over completed block summaries and current partial sum; weighted values become the next sublayer input | Static qₗ, content-dependent coefficients, O(Ld) query parameters plus normalizers. With m sources per read, O(BTLmd) work. Depth buffer is per processed token/chunk, not a new historical K/V bank by itself |
| Rank-r messages | mₜ = U hₜ; readout Wmₜ with U∈ℝʳ×ᵈ, W∈ℝᵈ×ʳ | 2dr weights and ~4dr FLOPs/token per encode/decode pair; O(BTr) per retained message. Null space and noise can destroy exact intermediate information |
| CLA | Qₗ from its own state, K,V from a designated earlier layer in the group | Replacing each duplicate K/V projection removes 2d·h_kv·d_head weights. Shared storage saves installed KV groups; same attention reads still pay QK and AV, and may reread bytes |
| YOCO / causal encoder-decoder | Encoder constructs bank Z; downstream layers compute Attn(Qₗ, K(Z), V(Z)) | A fixed bank allows round-independent global cache when explicitly designed. An extra global read still scans the prefix. Bottleneck: an omitted detail never enters the decoder's shared bank |
| KV replay | Kᵣ,Vᵣ taken from a scheduled earlier round for designated consumers | Cuts resident rounds but changes the forward operator unless designed that way. At inference-only replay, severe degradation is observed in the reported study |

[DenseFormer](https://arxiv.org/html/2402.02622) · [AttnRes](https://arxiv.org/pdf/2603.15031) · [CLA](https://arxiv.org/html/2405.12981) · [YOCO](https://arxiv.org/abs/2405.05254) · [KV Replay](https://arxiv.org/html/2611.19446).

~~~mermaid
flowchart LR
  A[Early causal token state] --> W[Write K and V]
  W --> M[Shared prefix bank]
  A --> S[Current workspace]
  S --> Q[Make round-specific query]
  Q --> R[Read evidence]
  M --> R
  R --> N[Updated workspace]
  N -. Optional causal rewrite .-> W
~~~

## Empirical discrimination

In CLA §3, at a comparable 20,480 bytes/token, the reported 1B GQA2 baseline scores 13.52 PPL versus 13.48 for GQA4-CLA2. At more aggressive sharing settings PPL can worsen. These are approximately matched-training-compute runs, with slight savings from removing projections. In causal encoder-decoder experiments at 90/150/340M trunk, the identically sized decoder loop recovered 16/27/40% of the encoder loop's improvement at the stated setting. At 150M, looped dense and looped CED reached 0.8461 and 0.8468 BPB with 48 and 8 KB resident **global** KV per token under last-round KV caching. Compare local cache separately. The encoder versus decoder comparison controls loop placement work more tightly than comparing either with an unlooped model. [Causal encoder-decoder §5](https://arxiv.org/html/2611.13378).

KV Replay Table 2 shows baseline looped PPL 31.204; evaluating a standard loop with stride-3 replay raised it to 180.065, while matched stride-3 replay training yielded 31.095. This is evidence for training with the deployed topology. The corresponding reasoning scores are modest and the result does not show replay universally preserves quality. [KV Replay §4](https://arxiv.org/html/2611.19446).

In Palimpsa, separate tests should freeze or perturb the bank, then independently vary the reader and the message path. A win after changing both provides no evidence which changed the computation. Start with simple batched matmuls on RTX/T4. Count all branch histories, transient copies and actual loads; do not assume a fused depth kernel.

YOCO's prefill can skip cross-decoder processing for old prompt positions because later steps consume the global bank constructed upstream, rather than their cross-decoder outputs. Cross-decoder work is still needed to score those positions in a training loss. Its cache bound counts both the global sequence and the self-decoder state, with a local-window factor if that state uses local attention. The published large latency wins use contexts far beyond Palimpsa's 1,024-token reference. [YOCO §§2.3, 4.4](https://arxiv.org/html/2405.05254).
