# Research opportunities — hypotheses, not a proposed final architecture

## H1: recover ℓ without requiring a literal final query

Evidence: project experiments show literal-match channel usefulness and sharp format dependence (see `01` and `runs/local_10m/binding_bench/format_transfer/summary.json`). Hypothesis: a learned representation or explicitly carried query representation can route to an exact-match address even when the literal query key is not at the prediction position. A pure lexical copy or multi-hop/attention-head composition is prior art; novelty is unverified. Challenge: avoid an experimenter-supplied oracle cue, preserve causality and prevent learning one benchmark's punctuation.

Test baseline, ell alone, candidate bridge alone and bridge+ell under matched sizes and training. Stratify exact syntax, paraphrases, lexical remapping, key collisions, varied distance, crossed record/query format and genuine natural contexts. Ablate or randomize bridge after training and train corresponding no-bridge baselines. Measure full-vocabulary generation, not only gold-restricted logits, ordinary loss, throughput and memory. A paired interaction that disappears on unseen task families or after accounting for compute falsifies broad claims.

## H2: output gating is complementary to address bias

Palimpsa A5 provides an untrained optional output gate (`palimpsa/model.py`). Gate after attention affects what is written to the residual stream; FoX changes scores before normalization and ℓ supplies a token-specific logit bias. These are functionally distinct but may be redundant. [Gated Attention](https://arxiv.org/abs/2505.06708) is large-scale evidence, not a result for these models. Test a matched-cost gate with and without ℓ, recording gate distribution and language/functional tasks. A speed loss larger than quality gains at equal wall time rejects practical benefit.

## H3: reusable compute, not free depth

Repeat an existing block or a small subset, preserving an untied equal-FLOPs control. Evaluate additional iterations only if training supports varying loop counts; hold prompt and evaluation compute fixed in the primary comparison and measure marginal quality per extra operation. Check caching and stability. [Recurrent depth](https://arxiv.org/abs/2502.05171) already studies this broad direction; uniqueness must be established for a specific implementation and task.

## H4: reserve exact global addressing and replace some local mixing

A small gated convolution or recurrent mixer could handle local patterns while periodic full attention retains content-based recall; prior hybrids already exist (see `04`, [LFM2](https://arxiv.org/abs/2511.23404), [Zoology](https://arxiv.org/abs/2312.04927)). The contribution would be an economical controlled study in this specific setting, not the combination itself. Evaluate task lengths and collision-sensitive retrieval, trainable and activation counts, and actual kernel time; if context is short, dense attention may remain faster.

## H5: trade embedding rank for decoder capacity

With tied factorization (`07`), test whether rank-constrained lexical representation frees parameters for a useful wider computation trunk. Compare both fixed total parameters and fixed trunk size; keep tokenizer fixed and stratify rare tokens, code and multilingual text where data allows. A decrease in raw-byte likelihood or functional tasks despite apparent total-size savings is a substantive negative result. ALBERT is clear prior art; no novelty claim.

## Priority and interpretation

These hypotheses are ranked for interpretability and feasibility, not evidence of superior performance. H1 and H2 directly build on existing interventions, H3 tests a capacity/compute tradeoff, H4 risks specialized kernels and H5 risks rank bottlenecks. None should be combined into a final design before isolated experiments. The protocol in `12` describes preregistration and approval boundaries. No claim of unexplored literature is made without a dedicated novelty search.

## Follow-up evidence and prior-art correction

See `15_FRESH_HYBRIDS.md` through `18_EXACT_MATCH_AND_RECALL.md` for papers missed in the first snapshot. In particular, [RecursiveGPT](https://arxiv.org/abs/2608.26973) already combines factorized embeddings with recurrent depth under a limited-data setup; H3 and H5 together are not novel. [Who Asks, Who Answers](https://arxiv.org/abs/2611.01909) studies query construction by recurrent state before a softmax read, directly relevant prior art for H1, but studies much larger trained models. [Latest Exact Match Attention](https://arxiv.org/abs/2609.25802) finds a language-loss penalty from wholesale learned hard-match attention in its setup. [Eliciting Recall](https://arxiv.org/abs/2611.32969) finds a training-signal tradeoff with ordinary LM loss and prompt-dependent retrieval; it does not overturn Palimpsa's negative pilots. Recurrent KV cache sharing must be trained/evaluated with compatible topology, as tested by [KV Replay](https://arxiv.org/abs/2611.19446). None of these observations establishes a new Palimpsa architecture winner.
