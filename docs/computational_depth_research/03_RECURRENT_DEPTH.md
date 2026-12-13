# Recurrent depth and loop placement

A reference causal unroll is E = P(X), S₀ = init(E), Sᵣ₊₁ = Fθ(Sᵣ,E,eᵣ), logits = C(Sᴿ) W_vocabᵀ. The state is [B,T,d]; eᵣ is optional round conditioning. If prelude/core/coda have U/K/C block objects, unique depth is U+K+C and executed depth U+RK+C. Training with full BPTT retains round activations or recomputes them. No-grad prefix saves backward work but still executes its forward calls. Causal token-parallel teacher forcing remains possible when every use of E and S is prefix-safe.

~~~mermaid
flowchart LR
  X[Prefix tokens] --> P[Prelude]
  P --> R1[Shared core round 1]
  P --> R2[Shared core round 2]
  R1 -- Workspace --> R2
  R2 --> C[Coda and output head]
  R1 -. KV for round 1 .-> K[Decode cache]
  R2 -. KV for round 2 .-> K
~~~

| Line of work | Operator / evidence | Transfer limit |
|---|---|---|
| Universal Transformer | Same self-attentive transition over token states across depth, with position/time signals and optional token-wise ACT. Algorithmic tasks, translation and language modeling demonstrate feasibility | Original experiments depend on task and recipe. The conditional universality argument uses idealized scaling assumptions; no equal T4 time guarantee |
| Huginn | Prelude/core/coda 2/4/2, original text reinjection, sampled rounds, truncated backward. Authors describe ~3.5B total, mean training recurrence 32 (132 applications) in their major run. Test-time curves show task-dependent saturation | The big run does not isolate recurrence from data and compute. Optimal round counts and approximation errors can differ by prompt |
| Ouro | Shared recurrent stack with deep supervision and learned exit. Authors report controlled knowledge versus manipulation improvement. Deep heads and exits must be included in training cost | Billion-scale text model and its objectives. Separate one checkpoint across budgets from against-baseline end-to-end latency |
| LoopFormer | Conditions on trajectory time and step size, aligns coarse/fine routes via shortcut consistency. Trains for multiple execution budgets | Teacher/long route and comparison losses add work. A few well-calibrated fixed exits are a cheaper control |
| Dreamer | One recurrent layer mixes sequence, depth and sparse expert attention; authors report ~3× fewer training tokens for the same reasoning accuracy on their matched comparisons up to ~2B | Model changes several operators and uses sparse experts. FLOP/parameter/model-memory matching in §3.7 is stronger than equal-size curves, and does not measure T4 wall time |
| Loop Before You Leap | 100M-word BabyLM study with multiple seeds. Additional eight-loop configuration fell to 55.36 BLiMP against roughly 70–71 for other single-seed multimodal variants in Appendix L experiment discussion/Table 9 | More loops changed gradient truncation and visual cycling too, so the drop does not identify a single cause |

[Universal Transformer](https://arxiv.org/abs/1807.03819) · [Huginn §3–4](https://arxiv.org/html/2502.05171) · [Ouro](https://arxiv.org/abs/2510.25741) · [LoopFormer](https://loopformer.github.io/) · [Dreamer](https://arxiv.org/html/2601.21582) · [BabyLM study](https://arxiv.org/html/2611.06206).

## Inkling 2 Mini

The released model uses 6 prelude, 12 shared middle and 6 coda decoder layers. Three middle passes imply 48 applications of 24 weight-bearing layers. Authors distinguish 26.4B stored, 3.4B active by counting unique activated capacity, and 5.4B active weight applications after counting repeats. The prelude is an anchor for every pass. Later passes also receive a gated message from the preceding pass. Block depth reads mix preceding block outputs, while cross-loop reads can feed different sublayer inputs separately. A schematic interface is Rᵣ = Fθ(E + gᵣ Mᵣ₋₁), with this sum representing the dependency graph rather than the implementation's exact read-weight formula. A closed previous-pass message gate at conversion makes deterministic core passes equivalent when all other inputs agree. It preserves model function in that condition and multiplies executed work if all identical passes are actually run.

Authors report early-middle looping ahead of late looping on 27/28 evaluations in the placement experiment, and estimate no-loop equal-loss compute factors of 1.51–1.91× versus 1.24–1.36× at the specified 2k-step comparison. The two loop placements use equal training compute. The loss-equivalent factors come from fitted comparisons to a baseline. They are distinct from measured latency or equal-compute coding gains. The research variant, trained at variable depths, supports cleaner inference sweeps; its later training differs from released Inkling. MoE pruning, distillation, RL, hybrid attention and NVFP4/MXFP8 are scale/recipe confounds. [Primary architecture and study](https://thinkingmachines.ai/news/inkling-2-mini/) · [Model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) · [Research variant](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/) · [Cross-loop reader analysis](https://www.goodfire.com/research/interpreting-inkling-2-mini).

Goodfire's appendix gives a finer decomposition. For each reader s in {Q,K,V,MoE}, normalize the two completed prior-round block sums, then form m_s = Σ_j softmax_j(u_sᵀv̂_j/√d) v̂_j. With r=64, z=P[N(x);N(m_s)], the input is x′ = (1−tanh(Fz))⊙x + tanh(Gz)⊙m_s. The stated P,F,G shapes imply 4dr matrix weights for one independent gate set, plus d for one query. Multiply by the number of independently stored sets only after checking actual sharing. Bounding keep/gain coefficients does not bound the whole state Jacobian. The K/V readers receive loop-dependent inputs, so their projected states generally differ by round even with tied projection weights. This is richer than a scalar reinjection and can carry both a write and a read path. [Goodfire appendix](https://www.goodfire.com/research/interpreting-inkling-2-mini).

The transferable questions are which state survives a loop, which layer writes it, and whether the round should revisit evidence. Per-round cache identity must be tested from actual source topology. For scheduling and deployment, rely on measured FP16 PyTorch behavior, as the published vLLM fast paths and low-bit hardware are different. [vLLM implementation notes](https://vllm-project.github.io/2026/11/20/inkling2-mini.html).

## Implicit depth and stability as distinct problems

A DEQ solves S*=Fθ(S*,E). At a regular fixed point, implicit differentiation solves (I−J_F)ᵀv=∇_S loss and uses vᵀ∂F/∂θ. A contraction on an invariant complete set gives convergence of fixed-point iteration; a finite trained recurrence need not satisfy any such condition. The DEQ result on PTB at 20M trunk reports PPL 57.1 and 1.2 GB for DEQ-TrellisNet versus 57.0 and 8.5 GB for the 60-layer reference with auxiliary loss, under the paper's memory settings. Both forward and backward solve work must be counted; an iterative solver is not a drop-in shortcut for T4 latency. [DEQ §5](https://arxiv.org/html/1909.01377).

Closing the Loop's Appendix B documents early collapse toward a dense regime. The main paper also varies warmup, exit regularization, input reinjection and conversion adapters. Its positive same-data 1.4B comparison is valuable, while equal parameter count alone cannot attribute the gains to reuse at fixed executed compute. [Closing the Loop §§3–5, Appendices B and I](https://arxiv.org/html/2610.00673).
