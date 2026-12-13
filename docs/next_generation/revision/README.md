# Palimpsa next-generation revision

2026-11-30 · **Start with ordinary seven-layer GQA as the first challenger to Base. Defer Cascade training.** The first question is whether one additional ordinary block buys useful quality at nearly the same parameter count and acceptable serving cost. A one-phase bridge and a norm-preserving, single-block Cascade form a conditional second comparison. Both require a sensitive benchmark and a reason to pay for the remaining architectural uncertainty.

The new checkpoint calibration found zero correct counterfactual pairs on the composed task and the explicit one-hop question for each of four archived native checkpoints, across two prompt templates with 64 pairs each. The few successes on the literal or cued controls were format-specific. This probe cannot decide whether a second attention pass would help. The broad archive remains useful for measuring loss and benchmark variance, and the old exact-binding suite can serve as a mechanism diagnostic. [Measured results](validation.json) · [Scope and next gate](experiments.md)

| Review issue | Revision decision |
|---|---|
| Deeper ordinary GQA | Accept the mechanism argument. An earlier block can write evidence used by the next block's query, keys, or values. The dense stack has a different function class and resource profile from a split block. Match the one-block revision against a seven-layer GQA. Keep nine-layer GQA only as a reference for the earlier three-bridge design. [Q/K/V composition](https://transformer-circuits.pub/2021/framework/index.html) |
| One-phase bridge | Keep it as a conditional rival. It combines evidence already retrieved by parallel heads. The current block's address distributions are unchanged, and later blocks may use its output. A linear cross-head term is largely a reparameterization of the usual output projection. Preserve the shared bounded nonlinearity so the comparison tests placement of the same signal. |
| Query direction vs. temperature | Accept the confound. Use a correction with a bounded norm relative to the base query, then restore the base norm. A change in the highest-ranked key is sufficient evidence against a strictly positive scalar rescaling at fixed keys. A useful direction change may instead change the mass on a relevant set without changing top-1. |
| Numerical stability | The FP32 counterexample demonstrates a real failure outside the ordinary finite FP16 probe/value range. Scale the finite bridge input before squaring, and check preactivations and casts. Correct offset masking is an implementation requirement already recognized in the original blueprint. |
| Simplification and cost | Move from three modified blocks to one, keep the same total head and weight budget as Base, and reserve the optional mechanisms for a single paired comparison. Centering has an exact invariance and a plausible shortcut through the local value. Keep it fixed for the first comparison and test that shortcut with interventions. |
| Training exposure | Treat 16.8M and 67.1M as early optimization checkpoints. The historical 435M scale is a later screen if the endpoints have enough signal. Its adequacy remains empirical. A practical gate under a few seeds cannot establish broad superiority. |
| Novelty | Treat the query operator as an adaptation of multi-hop KV reading. The open question is whether placing a dependent read inside one causal GQA block pays for its serial execution and smaller FFN. [Key-Value Memory Networks](https://arxiv.org/html/1606.03126#S3.SS1) |

- [Mathematics and accounting](mathematics.md)
- [Machine-readable configurations](configurations.json)
- [Implementation and acceptance checks](implementation.md)
- [Checkpoint calibration and experimental protocol](experiments.md)
- [Measured validation](validation.json) and [reproduction code](reproduction.md)

The original [Cascade design](../00_FINAL_VERDICT.md), [adversarial review](../14_INDEPENDENT_ADVERSARIAL_REVIEW.md), and [historical S2 plan](../../s2_plan.md) provide provenance. The revision is a research proposal. Existing weights were evaluated locally and the operators were checked on CPU. Training and cloud usage for this revision are zero.
