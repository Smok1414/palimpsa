# Limits of small language models

## Distinct bottlenecks

| Bottleneck | What is established | What to test in Palimpsa |
|---|---|---|
| Data and objective | Cross-entropy trains conditional token probabilities. A gain on common tokens can dominate an average even when exact execution rarely succeeds. TinyStories changed the data distribution and demonstrated coherent language in very small models | Diagnostic pairs with identical prompts and budgets: indirect answer CE, supported answer likelihood, free generation, and verifier success |
| Sequential dependence | Finite-precision communication bounds give explicit hard tasks under assumptions on attention/depth/width. These are proofs for specified functions and model classes, not impossibility results for natural-language reasoning | Hold training difficulty fixed and extrapolate serial dependencies independently of input length and vocabulary |
| Work state | A vector projection of rank r has a null space if r < d. It inevitably loses some directions, while task-sufficient statistics may still fit in r dimensions | Sweep communication rank and swap latent sources across matched counterfactuals. A linear probe alone does not distinguish a readable signal from a causally used signal |
| Optimization | In an unroll, sensitivity multiplies step Jacobians. Large singular values, saturation and nonnormal transients can create failure even if a local eigenvalue diagnostic looks benign | Track per-round grad norms, change in held-out loss and logits, and intervention response. Compare full/truncated BPTT with identical forward computation |
| Capacity | Tying creates a strict parameterization constraint for an otherwise identical untied unroll. An untied model can instantiate tied weights; arbitrary untied transitions are not generally representable by that same tied cell at fixed width | Same-state cell with phase signals versus true separate matrices. Measure role changes with Jacobians or output interventions, not centroids alone |
| Hardware | A serial chain is on the critical path. Reducing unique weights reduces optimizer state and can reduce weight traffic, but does not reduce an executed GEMM by itself | Separately profile train, prefill, decode and tokens-to-correct-answer |

[Representational Strengths and Limitations](https://arxiv.org/abs/2306.02896) · [CoT expressivity](https://arxiv.org/abs/2310.07923) · [TinyStories](https://arxiv.org/abs/2305.07759) · [Chinchilla](https://arxiv.org/abs/2203.15556).

## Knowledge versus processing

An operational separation is a store/read path M and a recurrent transition F. Measure recall before processing, then test a transformation with both original and counterfactual facts supplied directly. A local bank may be learned lookup, token KV, or projected workspace. Sparse tables buy many stored values per executed operation, provided indexing and transfer are cheap. Neither that equation nor a successful recall probe proves a biological or semantic split. A small model can still lack the abstractions, verification signal or coverage needed to exploit a correct read. Exact token lookup is especially sensitive to paraphrase and hash collisions.

Sharing a transition does permit distinct computations. Conditioning F with a phase, different input sources, or activation gates changes the composed operator even with fixed matrices. For ReLU, for example, the effective local Jacobian includes a phase-dependent activation mask. Hypothesis: at this scale fewer shared primitives arranged in useful states generalize better than wider dedicated transforms. Competing hypotheses are harmful interference and bad bandwidth allocation. [Engram](https://arxiv.org/abs/2601.07372) · [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) · [ALBERT](https://arxiv.org/abs/1909.11942).

## Why a longer run is insufficient as an explanation

More tokens can improve world knowledge and pattern coverage. They can also reinforce shortcuts if equivalent supervised examples supply no pressure to refine state. Weak exact scores may reflect unavailable primitives, corrupted inputs, tokenization of numbers, teacher-forced versus free-running mismatch, or few held-out examples. Conclude a depth bottleneck only when a controlled change in computation rescues transferable tasks under both exposure and resource controls. No theorem gives a 10M, 30M or 100M parameter threshold for reasoning.
