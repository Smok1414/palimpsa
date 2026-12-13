# Compatibility of mechanisms

Entries are research hypotheses, not measurements. Costs and interactions depend on implementation. The individual mechanisms and literature are in `03`–`08`; proposed falsification is in `12`.

| Pair | Potential complement | Conflict or duplication | Essential control |
|---|---|---|---|
| RoPE + exact suffix ℓ | Relative position plus lexical identity | Exact-channel shortcut; dense bias may disable fast kernel | Base, RoPE+ℓ, FoX, all three; matched templates and semantic transfer |
| FoX + ℓ | Content-dependent recency plus repeated context address | Both affect same softmax logits; gates may suppress remote match | Crossed gates and distance/recency, nonzero and zero ℓ strata |
| attention output gate + ℓ | Separate query-dependent output scaling from lexical score | Redundant gating and extra parameters; output may collapse to zero | Matched-width ungated baseline; log head utilization and throughput |
| short convolution + occasional global attention | Local mixing and exact long-range retrieval | Layers removed reduce retrieval frequency; convolution bandwidth may dominate | Equal total FLOPs, retrieval at varied distance, domain loss |
| recurrent depth + attention | Reuse nonlinear computation and preserve addressing | Per-iteration KV states/activations; repeated operation costs FLOPs | Equal-compute untied deeper and shallow alternatives; vary loops at test |
| recurrent depth + ℓ | Persistent repeat of an interpretable prior | Reapplying same biased score amplifies surface shortcut | No ℓ, first-only, last-only, each-loop; matched weights and runtime |
| recurrent state + sparse attention | Compact online aggregate plus content addressability | State overwrite and mismatch between attention/state reset; parallel kernel constraints | Ablate both pathways and use counterfactual rebinding |
| factorized embeddings + tied head | Reinvest vocabulary storage into computation | Lower rank constrains both input and output and may impair code/rare words | Fixed total size and fixed decoder size arms; bytes and rare-token loss |
| MoE + shared depth | More total expert capacity without duplicating shared dense block | Sparse token dispatch per loop magnifies overhead and load imbalance | Router collapse, active/total/optimizer memory and same wall time |
| external retrieval + internal memory | Recall facts beyond context alongside contextual working memory | Data contamination, staleness, duplicate knowledge and retrieval compute | Identical corpus and index; blank/stale/shuffled retriever |
| semantic retrieval + lexical exact cue | Surface-robust queries alongside precise identifiers | Semantic similarity may pick wrong entity; exact cue can overwhelm soft matching | Renaming, near collisions, negation, distractors, lexical cues masked |
| SFT + any architecture | Format and instruction behavior can improve | Objective/format mismatch, language forgetting, uneven answer supervision | Matched SFT examples/targets and functional generation vs native parents |

No pair is known to be novel merely because it appears in this table. Verify nearby literature and establish an explicit differentiator before claiming novelty. Not all combinations are feasible within the budget; prioritize single changes before factorial interactions.
