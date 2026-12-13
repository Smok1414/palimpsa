# Adaptive computation and when it saves time

## Halting and fixed-capacity routing

ACT takes pᵣ=σ(wᵀsᵣ+b), then chooses the first N with Σᵣ≤ᴺpᵣ≥1−ε, respecting the cap. Use pᵣ for r<N, and remainder 1−Σᵣ<Npᵣ at the final step to form a weighted state. A ponder term penalizes N plus remainder. It shapes compute allocation but the threshold itself is discontinuous. When implementation runs all padded positions to the maximum depth, fewer active tokens may mean essentially unchanged latency.

Mixture of Depths computes a scalar score per position, selects k positions per layer, gathers, applies expensive transforms, then scatters updates. On an ideal compacted block with only selected Q/K/V, token projections/FFN scale with k and pair count roughly with k², plus router and layout work; if all past keys remain readable the attention term instead approaches kT. The authors report matching quality at equivalent training FLOPs/time and faster sampling in some settings. Causal decoding cannot use ranks defined by future tokens. Use a prefix-safe predictor or online capacity policy and establish exactly which policy defines the model at train and inference. [ACT](https://arxiv.org/abs/1603.08983) · [MoD](https://arxiv.org/html/2404.02258).

~~~mermaid
flowchart LR
  X[Current causal state] --> G[Exit confidence or next-round value]
  G -->|Exit| Y[Readout]
  G -->|Continue| R[Gather and run next round]
  R --> G
  R --> K[Write cache according to policy]
~~~

## Exit and recursion evidence

- CALM calibrates early exits to a sequence-level quality constraint. Deployment must handle missing states at skipped depths and pay for confidence computation. Depth-Adaptive Transformer showed early prediction in translation. Neither establishes raw LM reasoning quality at 10M.
- SkipDecode uses a batching-compatible skip policy to avoid the usual missing past KV problem. Dynamic per-token skipping of arbitrary layers demands an explicit cache contract for later tokens.
- MoR couples shared depth with routing and KV sparsification. The authors compare middle-cycle versus other sharing layouts at 135M/360M base scales. Their 360M-scale serving study at 16.5e18 training FLOPs reports up to 2.06× throughput at maximum batch using continuous depth-wise batching, with a quality tradeoff. This is distinct from single-stream latency on T4.
- A fixed 1/2/3-round curve costs no dynamic routing. A sequence-level early exit or a two-bucket policy can preserve large GEMMs. Show the oracle curve and deployable calibration before asking a token-level router to discover it.

[CALM](https://arxiv.org/abs/2207.07061) · [Depth-Adaptive Transformer](https://arxiv.org/abs/1910.10073) · [SkipDecode](https://arxiv.org/abs/2307.02628) · [MoR §§3.3–4](https://arxiv.org/html/2507.10524).

Calibration should predict **expected improvement of another round** at a given cost, not confidence alone. Record by frequency, domain and problem length. Use paired answer outcomes, latency p50/p95 and expected active work. A policy that saves time mostly by exiting early on easy punctuation may be good for throughput while yielding no extra reasoning capacity.

The CALM oracle isolates a cache failure mode. In its CNN/DM setup, copying hidden state and projecting it with each skipped layer's own weights preserved ROUGE-L near 38.3, while copying projected K/V directly dropped to 23.02. Cached tensors can have the right shape and still encode the wrong projection. [CALM §3.3.1](https://arxiv.org/html/2207.07061).
