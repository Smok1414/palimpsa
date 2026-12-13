# Architecture atlas

Research index, 2026-11-29. This is a map into the detailed companion notes, not a claim of exhaustive full-paper replication. Original-paper reports are author claims, not independent confirmations. Equations omit projections, normalization, batch and kernel costs unless specified. No architecture is selected. Code not verified does not imply code does not exist. Palimpsa stage labels denote approximate non-embedding size; resource fit and quality must be measured. Machine-readable records are in [architecture_catalog.json](architecture_catalog.json).

## 1. Multi-head attention

- Paper: [primary source](https://arxiv.org/abs/1706.03762); code: not verified.
- Principle: softmax(QK^T/sqrt(h))V.
- Cost and memory: O(L²Hh), naive scores O(HL²); KV O(LHh).
- Evidence and limits: General Transformer evidence; tiny controlled benefit untested. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Base uses GQA. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: low; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 2. Multi-query attention

- Paper: [primary source](https://arxiv.org/abs/1911.02150); code: not verified.
- Principle: Share K,V across query heads.
- Cost and memory: KV O(Lh), query-head attention remains quadratic.
- Evidence and limits: Decode efficiency depends on kernel; quality is task-dependent. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Compare existing grouped KV. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: low; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 3. Grouped-query attention

- Paper: [primary source](https://arxiv.org/abs/2305.13245); code: not verified.
- Principle: Share K,V within head groups.
- Cost and memory: KV O(LGh); score arithmetic O(L²Hh).
- Evidence and limits: Uptraining results are not a tiny model guarantee. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Existing model expands K,V in SDPA. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: low; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 4. Multi-head latent attention

- Paper: [primary source](https://arxiv.org/abs/2405.04434); code: not verified.
- Principle: Compress KV to latent with separate positional key.
- Cost and memory: KV O(L(r+p)); reconstruction costs extra.
- Evidence and limits: Large MoE evidence; no isolated tiny claim. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Compare GQA only if cache dominates. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 5. Differential attention

- Paper: [primary source](https://arxiv.org/abs/2410.05258); code: not verified.
- Principle: [softmax(Q1K1ᵀ)-λ softmax(Q2K2ᵀ)]V.
- Cost and memory: Two maps; exact FLOPs depend on head design.
- Evidence and limits: Large-model author claims; signed cancellation risk. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Test binding and paraphrase. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: medium; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 6. Forgetting attention

- Paper: [primary source](https://arxiv.org/abs/2503.02130); code: [repository](https://github.com/zhixuan-lin/forgetting-transformer).
- Principle: Add cumulative log forget gates to causal logits.
- Cost and memory: Quadratic attention; dense bias may consume quadratic memory.
- Evidence and limits: Original claims and local one-seed results are distinct. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: FoX and SymA use this score term. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: medium; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 7. Attention output gate

- Paper: [primary source](https://arxiv.org/abs/2505.06708); code: [repository](https://github.com/qiuzh20/gated_attention).
- Principle: sigmoid(Wg x) multiplied by attention output.
- Cost and memory: Headwise O(dH) weights; elementwise O(dHh).
- Evidence and limits: Large-model author study; tiny gains unverified. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: A5 candidate exists without training evidence. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: low; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 8. Linear attention

- Paper: [primary source](https://arxiv.org/abs/2006.16236); code: not verified.
- Principle: S_t=S_prev+φ(k_t)v_tᵀ; normalized read with φ(q_t).
- Cost and memory: O(Lrv), O(rv+r) state per head.
- Evidence and limits: Fixed state interferes; not generally exact softmax. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Evaluate retrieval versus ell and document resets. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: medium; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 9. Local sparse attention

- Paper: [primary source](https://arxiv.org/abs/2004.05150); code: not verified.
- Principle: Attend to selected local and global positions.
- Cost and memory: O(LwHh) with real sparse kernel; mask alone may remain dense.
- Evidence and limits: Longformer is mostly bidirectional; causal design needed. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Can lose distant exact binding. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: medium; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 10. RoPE

- Paper: [primary source](https://arxiv.org/abs/2104.09864); code: not verified.
- Principle: Rotate Q and K with relative-position dot product.
- Cost and memory: O(LHh) rotation; no large position table.
- Evidence and limits: Length extrapolation depends on setup. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Used by Base and A2/A3. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: low; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 11. ALiBi

- Paper: [primary source](https://arxiv.org/abs/2108.12409); code: not verified.
- Principle: Headwise linear distance penalty.
- Cost and memory: Dense implementation may allocate O(HL²) bias.
- Evidence and limits: No guarantee for arbitrary extrapolation. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Compare with RoPE and FoX separately. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: low; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](03_ATTENTION_MECHANISMS.md) for analysis and source context.

## 12. Mamba selective SSM

- Paper: [primary source](https://arxiv.org/abs/2312.00752); code: [repository](https://github.com/state-spaces/mamba).
- Principle: Input-dependent state transitions and reads.
- Cost and memory: O(Ldn) structured mixer and O(dn) state, excluding projections.
- Evidence and limits: Recall and context learning can suffer; optimized scan required. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Compare same-token binding and hardware time. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](04_RECURRENT_AND_HYBRID_MODELS.md) for analysis and source context.

## 13. Mamba-2

- Paper: [primary source](https://arxiv.org/abs/2405.21060); code: [repository](https://github.com/state-spaces/mamba).
- Principle: Chunked structured state-space duality.
- Cost and memory: Linear in L for fixed state; chunk workspace adds cost.
- Evidence and limits: Independent matched-data comparison at 8B does not prove tiny wins. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Hybrid attention and resets need testing. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](04_RECURRENT_AND_HYBRID_MODELS.md) for analysis and source context.

## 14. RWKV

- Paper: [primary source](https://arxiv.org/abs/2305.13048); code: not verified.
- Principle: Receptance-gated exponentially weighted state.
- Cost and memory: Linear recurrent mixer in L; O(Ld²) projections.
- Evidence and limits: Versions differ in state and kernels. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Measure suffix retrieval and short-context latency. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](04_RECURRENT_AND_HYBRID_MODELS.md) for analysis and source context.

## 15. RetNet

- Paper: [primary source](https://arxiv.org/abs/2307.08621); code: not verified.
- Principle: S_t=γS_prev+k_tv_tᵀ, read qᵀS.
- Cost and memory: O(Lrv) mixer, O(rv) state per head.
- Evidence and limits: Parallel form may allocate quadratic intermediates. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Compare context recall and interference. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: medium; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](04_RECURRENT_AND_HYBRID_MODELS.md) for analysis and source context.

## 16. xLSTM

- Paper: [primary source](https://arxiv.org/abs/2405.04517); code: not verified.
- Principle: Exponentially gated scalar or matrix recurrent memory.
- Cost and memory: Matrix state O(rv); projections and activations extra.
- Evidence and limits: Numerical stability and scans matter; tiny-scale benefit unverified. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Possible attention hybrid with additive state cost. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](04_RECURRENT_AND_HYBRID_MODELS.md) for analysis and source context.

## 17. Griffin

- Paper: [primary source](https://arxiv.org/abs/2402.19427); code: [repository](https://github.com/google-deepmind/recurrentgemma).
- Principle: Alternates gated recurrence and local attention.
- Cost and memory: Linear in L at fixed state and window plus projections.
- Evidence and limits: Large-model setting; unoptimized reference. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Compare full attention at measured T4 cost. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](04_RECURRENT_AND_HYBRID_MODELS.md) for analysis and source context.

## 18. Gated DeltaNet

- Paper: [primary source](https://arxiv.org/abs/2412.06464); code: [repository](https://github.com/fla-org/flash-linear-attention).
- Principle: Gated matrix memory plus delta-rule error correction.
- Cost and memory: O(rv) write/read per head per token; scan overhead.
- Evidence and limits: Fixed capacity, correlated-key interference. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Test overwritten bindings, full-attention hybrid is prior art. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](04_RECURRENT_AND_HYBRID_MODELS.md) for analysis and source context.

## 19. Hyena

- Paper: [primary source](https://arxiv.org/abs/2302.10866); code: not verified.
- Principle: Long implicit convolution and input gating.
- Cost and memory: FFT O(dL log L) plus projections/workspace.
- Evidence and limits: Zoology finds recall failures in tested gated convolutions. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Measure short-context runtime and retrieval. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](04_RECURRENT_AND_HYBRID_MODELS.md) for analysis and source context.

## 20. TTT layers

- Paper: [primary source](https://arxiv.org/abs/2407.04620); code: not verified.
- Principle: Update per-sequence learner weights on self-supervised loss.
- Cost and memory: Inner update and differentiating it add compute/state.
- Evidence and limits: Paper experiments exceed first two nominal stages; kernel support unverified. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Needs strict sequence reset and causal tests. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](06_MEMORY_MECHANISMS.md) for analysis and source context.

## 21. Universal Transformer

- Paper: [primary source](https://arxiv.org/abs/1807.03819); code: not verified.
- Principle: Repeatedly apply shared attention block.
- Cost and memory: Unique weights shrink; repeat FLOPs and activations scale with iterations.
- Evidence and limits: Not proof for equal-compute tiny decoder. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Compare shared and untied layers fairly. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: medium; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](05_REASONING_AND_COMPUTATIONAL_DEPTH.md) for analysis and source context.

## 22. Adaptive Computation Time

- Paper: [primary source](https://arxiv.org/abs/1603.08983); code: not verified.
- Principle: Learn per-item halting probabilities and ponder cost.
- Cost and memory: Batch latency depends on actual longest execution and routing.
- Evidence and limits: Character language modeling gains were limited in original study. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Compare fixed depth at measured time. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: medium; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](05_REASONING_AND_COMPUTATIONAL_DEPTH.md) for analysis and source context.

## 23. Recurrent-depth latent reasoning

- Paper: [primary source](https://arxiv.org/abs/2502.05171); code: [repository](https://github.com/seal-rg/recurrent-pretraining).
- Principle: Iterate shared block and inject input in continuous state.
- Cost and memory: Repeat FLOPs grow with loops; KV can require per-iteration caches.
- Evidence and limits: 3.5B model/800B training tokens, no small-model evidence. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Probe query-suffix signal; equalize train and inference compute. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](05_REASONING_AND_COMPUTATIONAL_DEPTH.md) for analysis and source context.

## 24. Mixture of Depths

- Paper: [primary source](https://arxiv.org/abs/2404.02258); code: not verified.
- Principle: Route selected tokens to expensive blocks.
- Cost and memory: Ideal FFN O(ρLd²), attention O((ρL)²d), plus routing.
- Evidence and limits: Sequence-wide top-k is not causal at decode; authors use predictor. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Test causality and hardware gather cost. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](05_REASONING_AND_COMPUTATIONAL_DEPTH.md) for analysis and source context.

## 25. Coconut

- Paper: [primary source](https://arxiv.org/abs/2412.06769); code: [repository](https://github.com/facebookresearch/coconut).
- Principle: Feed hidden states back as latent thought inputs.
- Cost and memory: Each thought consumes model pass and cache space.
- Evidence and limits: Curriculum and extra training affect reported result. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Compare visible scratchpad at equal computation. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](05_REASONING_AND_COMPUTATIONAL_DEPTH.md) for analysis and source context.

## 26. Hierarchical Reasoning Model

- Paper: [primary source](https://arxiv.org/abs/2506.21734); code: [repository](https://github.com/sapientinc/HRM).
- Principle: Coupled fast and slow recurrent states refine structured answers.
- Cost and memory: Iteration count and activation storage drive cost.
- Evidence and limits: Puzzle-specific training is not evidence of a general pretrained LM. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Use as research probe, not direct model replacement. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](05_REASONING_AND_COMPUTATIONAL_DEPTH.md) for analysis and source context.

## 27. Tiny Recursive Model

- Paper: [primary source](https://arxiv.org/abs/2510.04871); code: [repository](https://github.com/SamsungSAILMontreal/TinyRecursiveModels).
- Principle: Small recursive state repeatedly refines structured solutions.
- Cost and memory: Compute grows with iterations and attempts.
- Evidence and limits: Puzzle results do not demonstrate general language or coding capability. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Requires separate language evaluation. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](05_REASONING_AND_COMPUTATIONAL_DEPTH.md) for analysis and source context.

## 28. Memorizing Transformer

- Paper: [primary source](https://arxiv.org/abs/2203.08913); code: not verified.
- Principle: Approximate nearest-neighbor search over past KV memory.
- Cost and memory: Exact O(Md) search and storage; ANN index adds cost.
- Evidence and limits: Leakage and storage budgets critical; tiny project fit unverified. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Separate private retrieval under strict boundary controls. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](06_MEMORY_MECHANISMS.md) for analysis and source context.

## 29. Fast-weight associative matrix

- Paper: [primary source](https://arxiv.org/abs/2102.11174); code: not verified.
- Principle: W_t=W_prev+v_tk_tᵀ, read W_tq_t.
- Cost and memory: O(rv) state and read/write per head.
- Evidence and limits: Finite capacity and interference; delta update alters overwrite. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Probe value swaps and distractors. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: medium; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](06_MEMORY_MECHANISMS.md) for analysis and source context.

## 30. Modern Hopfield memory

- Paper: [primary source](https://arxiv.org/abs/2008.02217); code: [repository](https://github.com/ml-jku/hopfield-layers).
- Principle: Associative read X softmax(βXᵀq).
- Cost and memory: O(Md) exact storage and read.
- Evidence and limits: Equivalent to attention in relevant formulation; no free capacity. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: May duplicate attention. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: medium; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](06_MEMORY_MECHANISMS.md) for analysis and source context.

## 31. Titans

- Paper: [primary source](https://arxiv.org/abs/2501.00663); code: not verified.
- Principle: Update per-sequence neural memory using surprise-related gradients.
- Cost and memory: Update FLOPs and stream-specific state depend on schedule.
- Evidence and limits: Large-context author results are not tiny resource proof. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Compare simpler fixed-state and full-attention controls. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](06_MEMORY_MECHANISMS.md) for analysis and source context.

## 32. Engram

- Paper: [primary source](https://arxiv.org/abs/2601.07372); code: not verified.
- Principle: Hashed n-gram embeddings with contextual gate.
- Cost and memory: Fixed hash lookup but table memory and bandwidth scale with size.
- Evidence and limits: 27B MoE results do not establish small-model transfer. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Static literal memory differs from ell score prior. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](06_MEMORY_MECHANISMS.md) for analysis and source context.

## 33. MeMo

- Paper: [primary source](https://arxiv.org/abs/2605.15156); code: [repository](https://github.com/arunv3rma/MeMo).
- Principle: Separate trained memory model queried by frozen executive.
- Cost and memory: Separate model, corpus processing and multiple inference calls.
- Evidence and limits: Corpus-independent lookup excludes training and storage cost. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Whole-system resource fit is unverified. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](06_MEMORY_MECHANISMS.md) for analysis and source context.

## 34. Factorized embedding

- Paper: [primary source](https://arxiv.org/abs/1909.11942); code: [repository](https://github.com/google-research/ALBERT).
- Principle: E=AB with rank r and compatible tied output.
- Cost and memory: Vr+rd instead of Vd; output computation and rank constraint remain.
- Evidence and limits: ALBERT encoder result does not validate decoder quality. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Tied embedding is large share of current model. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: medium; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](07_PARAMETER_EFFICIENCY.md) for analysis and source context.

## 35. Switch MoE

- Paper: [primary source](https://arxiv.org/abs/2101.03961); code: not verified.
- Principle: Router selects expert FFN for each token.
- Cost and memory: Total O(EM), active O(kM); router and resident optimizer extra.
- Evidence and limits: Sparse dispatch may lose on one small GPU. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Measure real throughput and per-expert data. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](07_PARAMETER_EFFICIENCY.md) for analysis and source context.

## 36. SwiGLU

- Paper: [primary source](https://arxiv.org/abs/2002.05202); code: not verified.
- Principle: W_down[SiLU(W_gate x)⊙W_up x].
- Cost and memory: About 3dd_ff weights and multiplies per token.
- Evidence and limits: Baseline already uses this; not a novel intervention. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Current MLP in all variants. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: low; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](07_PARAMETER_EFFICIENCY.md) for analysis and source context.

## 37. BitNet b1.58

- Paper: [primary source](https://arxiv.org/abs/2402.17764); code: not verified.
- Principle: Quantization-aware ternary weight training.
- Cost and memory: Master weights, optimizer, scales and kernels add storage.
- Evidence and limits: Theoretical ternary bit count is not actual T4 speed. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Require measured memory, quality and latency. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](07_PARAMETER_EFFICIENCY.md) for analysis and source context.

## 38. Liquid LFM2

- Paper: [primary source](https://arxiv.org/abs/2511.23404); code: not verified.
- Principle: Gated short convolution with selected GQA layers.
- Cost and memory: Local mixing O(Lwd), plus attention and projection.
- Evidence and limits: Large-scale training and post-training confound individual mechanism. Independent replication at Palimpsa scale is not established here.
- Project and compatibility: Convolution plus attention already prior art. Integration is a hypothesis, not proof of benefit.
- PyTorch difficulty: high; fit and quality at 10M, 30M and 100M are unverified. See [detailed notes](04_RECURRENT_AND_HYBRID_MODELS.md) for analysis and source context.

## Follow-up catalog entries

The later follow-up adds Latest Exact Match Attention, Latent Lattice, recurrent KV replay, recursive depth with factorized embeddings, and Sparse Delta Memory to `architecture_catalog.json`. Their selected source checks and cost limitations appear in `15_FRESH_HYBRIDS.md`–`18_EXACT_MATCH_AND_RECALL.md`. This section is an index update; it does not assert their superiority or novelty.
