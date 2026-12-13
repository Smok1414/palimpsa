# Primary evidence register

Scope: 48 distinct primary research works. **M** means selected methods, tables or author experimental sections were inspected. **A** means their primary abstract or author overview was checked for the indicated mechanism. A mark is a reading-depth label, not an evidence grade or a full-paper replication. The analysis distinguishes author-reported comparisons from Palimpsa measurements. Where a paper's HTML and abstract carry revised titles, the stable identifier is authoritative.

| # | Primary work | Scope | What it contributes |
|---|---|:---:|---|
| 1 | [Universal Transformers](https://arxiv.org/abs/1807.03819) | M | Depth-shared attention, time signals, token halting; translation and controlled algorithmic results. |
| 2 | [Scaling by Thinking in Continuous Space (Huginn)](https://arxiv.org/abs/2502.05171) | M | §§3–4, sampled recursion, truncated gradients, 2/4/2 stack, conditional loop scaling. |
| 3 | [Scaling Latent Reasoning via Looped Language Models (Ouro)](https://arxiv.org/abs/2510.25741) | A | Knowledge versus manipulation controls, deep supervision and exit at larger scales. |
| 4 | [LoopFormer](https://loopformer.github.io/) | M | Time and step-size conditioning plus short/long trajectory consistency. |
| 5 | [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) | M | §§3.3–4 and appendix E, middle-cycle tying, batching regime and throughput tradeoff. |
| 6 | [Depth-Recurrent Attention Mixture (Dreamer)](https://arxiv.org/abs/2601.21582) | M | §3.7 and reasoning comparisons, matching by FLOPs, parameters and memory under authors’ accounting. |
| 7 | [Squeezing More from Limited Data with Recursive Transformers](https://arxiv.org/abs/2608.26973) | M | §§5.3–7, Appendix F, factorized vocabulary map and extra-epoch compute control. |
| 8 | [Loop Before You Leap](https://arxiv.org/abs/2611.06206) | M | §§4–5 and Table 9, matched inference compute and limits in small data. |
| 9 | [Closing the Loop](https://arxiv.org/abs/2610.00673) | M | §§3–5 and Appendix I outline, same-data baselines, exit stability and conversion with stepwise LoRA. |
| 10 | [Architectures and KV Replay for Depth-Recurrent Language Models](https://arxiv.org/abs/2611.19446) | M | Tables 1–3, trained replay versus inference-only cache replacement. |
| 11 | [Looping Deeper Without Growing the KV Cache](https://arxiv.org/abs/2611.13378) | M | §5 and Table 1, equally costly encoder/decoder placement and persistent global KV. |
| 12 | [DenseFormer](https://arxiv.org/abs/2402.02622) | A | Learned weighted layer averages as static depth read control. |
| 13 | [Attention Residuals](https://arxiv.org/abs/2603.15031) | M | Technical report, §5 scaling curves and depth buffer costs; performance matched by loss fit. |
| 14 | [Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981) | M | §§2–3, KV lifetime, projection savings, near training-compute match and PPL tradeoffs. |
| 15 | [You Only Cache Once](https://arxiv.org/abs/2405.05254) | M | §§2.3 and 4.4, shared cross-decoder global KV and exact earlier-position prefill shortcut. |
| 16 | [Hyper-Connections](https://arxiv.org/abs/2409.19606) | A | Multiple streams and adjustable depth/width routing. |
| 17 | [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880) | M | Doubly stochastic constraint on the residual stream mixing operator. |
| 18 | [Delta Attention Residuals](https://arxiv.org/abs/2605.18855) | M | Delta sources/remapping as redundancy control; compare source definitions directly. |
| 19 | [Highway Networks](https://arxiv.org/abs/1505.00387) | A | Carry and transform gates as a residual alternative. |
| 20 | [ReZero](https://arxiv.org/abs/2003.04887) | M | Zero-initialized residual scalar and deep-network training. |
| 21 | [Deep Equilibrium Models](https://arxiv.org/abs/1909.01377) | M | Implicit fixed-point solve and implicit differentiation; count solver iterations separately. |
| 22 | [Adaptive Computation Time](https://arxiv.org/abs/1603.08983) | A | Differentiable ponder objective with threshold and remainder. |
| 23 | [Mixture-of-Depths](https://arxiv.org/abs/2404.02258) | M | Fixed per-layer token capacity versus dynamic path; reported training FLOP/time comparison. |
| 24 | [Confident Adaptive Language Modeling](https://arxiv.org/abs/2207.07061) | M | Quality-calibrated per-token early exit and missing-state concerns. |
| 25 | [SkipDecode](https://arxiv.org/abs/2307.02628) | A | Batch/cache-compatible decode layer skipping. |
| 26 | [Depth-Adaptive Transformer](https://arxiv.org/abs/1910.10073) | A | Early exits in encoder-decoder generation and confidence estimation. |
| 27 | [Training Large Language Models to Reason in a Continuous Latent Space (Coconut)](https://arxiv.org/abs/2412.06769) | M | Feedback of final hidden vectors and curriculum; reports math and planning. |
| 28 | [Think before you speak](https://arxiv.org/abs/2310.02226) | M | Pause tokens as sequence-work baseline. |
| 29 | [Let's Think Dot by Dot](https://arxiv.org/abs/2404.15758) | A | Filler tokens provide computation on controlled algorithmic tasks. |
| 30 | [Show Your Work](https://arxiv.org/abs/2112.00114) | A | Supervised scratchpads as dependency-depth and objective control. |
| 31 | [Quiet-STaR](https://arxiv.org/abs/2403.09629) | A | Sampled per-position internal rationales, heavy training cost. |
| 32 | [Hierarchical Reasoning Model](https://arxiv.org/abs/2506.21734) | M | Two update rates and puzzle supervision, limited direct LM transfer. |
| 33 | [Less is More: Recursive Reasoning with Tiny Networks (TRM)](https://arxiv.org/abs/2510.04871) | M | §4 and Tables 1–2, state count, gradient horizon, depth and per-task architecture. |
| 34 | [Simpler Tiny Recursive Models](https://arxiv.org/abs/2611.23677) | M | Single state with jittered exponential updates; authors give compute-matched puzzle comparisons. |
| 35 | [ALBERT](https://arxiv.org/abs/1909.11942) | M | Embedding factorization and parameter sharing, encoder setting. |
| 36 | [Dynamic Layer Tying for Parameter-Efficient Transformers](https://arxiv.org/abs/2401.12819) | M | RL selects a tying policy during training, distinct from per-input routing. |
| 37 | [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) | A | Sparse learned key/value lookup adds stored capacity without dense application of all weights. |
| 38 | [Conditional Memory via Scalable Lookup (Engram)](https://arxiv.org/abs/2601.07372) | M | Exact conditioned lookup and allocation between static memory and compute, large MoE controls. |
| 39 | [End-To-End Memory Networks](https://arxiv.org/abs/1503.08895) | A | Shared embeddings and repeated attention over external memory. |
| 40 | [Key-Value Memory Networks](https://arxiv.org/abs/1606.03126) | M | Distinct addresses and values with recurrent query update, closest comparator for same-bank refinement. |
| 41 | [Representational Strengths and Limitations of Transformers](https://arxiv.org/abs/2306.02896) | A | Restricted attention representation bounds and constructions. |
| 42 | [The Expressive Power of Transformers with Chain of Thought](https://arxiv.org/abs/2310.07923) | A | Extra autoregressive steps under formal assumptions. |
| 43 | [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) | A | Empirical compute/parameter/data scaling; out-of-regime extrapolation caveat. |
| 44 | [TinyStories](https://arxiv.org/abs/2305.07759) | A | Curated synthetic data changes coherence at very small model size. |
| 45 | [Can You Learn an Algorithm?](https://arxiv.org/abs/2106.04537) | A | Progressive recurrent training and hard-instance extrapolation. |
| 46 | [Transformers Can Do Arithmetic with the Right Embeddings](https://arxiv.org/abs/2405.17399) | M | Digit-relative positions as representation control against depth explanations. |
| 47 | [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737) | M | Auxiliary token heads change objective and compute; size-dependent gains. |
| 48 | [GQA](https://arxiv.org/abs/2305.13245) | A | Shares KV across heads rather than depth; relevant exact decoder baseline. |

## Additional primary technical sources

- [Introducing Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) and the [release model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) cover placement, compute-equivalent loss and deployed model details. The [variable-loop model card](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/) identifies limitations of cross-checkpoint comparisons.
- [Goodfire’s original Inkling analysis](https://www.goodfire.com/research/interpreting-inkling-2-mini) traces the cross-loop readers. Correlations, interventions and mechanistic hypotheses have distinct evidentiary value.
- [vLLM’s Inkling implementation report](https://vllm-project.github.io/2026/11/20/inkling2-mini.html) documents inference engineering and deployment-specific kernels.

## Local primary artifacts

The [Palimpsa evidence chapter](01_PALIMPSA_LESSONS.md) links run summaries and notes. For repository experiments earlier than GQA-7, see the [historical audit](../architecture_research_v2/01_PALIMPSA_EXPERIMENT_AUDIT.md) and [decisions log](../decisions.md). Absolute metric levels across those and v16 are not interchangeable.
