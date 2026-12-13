# Failure modes and falsification

| Failure mode | Diagnostic | Interpretation and action for a future protocol |
|---|---|---|
| Repeated identity or repeated nuisance | Per-round logit and task changes; replace post-first-round state with its earlier value or interpose a sham round | If behavior persists after intervention, the removed round is not necessary for that task. Remove or simplify it |
| Collapse, drift or limit cycle | Test round counts outside train support; log cosine and norm differences at lags 1 and 2; estimate JVP gain on multiple directions | Convergence in representation space need not mean answer correctness. Compare appropriately initialized residual scales |
| Tying interference | Gradient cosine across roles and per-round update tests with equal shape and untied clone | Interference can be optimization or beneficial regularization. Probe phase gates and validate off-distribution |
| Gradient truncation bias | Compare full versus truncated at identical forward states and objective, track exact short-unroll gradient relative error | Repeat no-grad forwards still cost time. The truncated gradient is not the original full gradient |
| Lost evidence in a frozen bank | Supply oracle evidence, edit K/V source only, track changed answers on contrast pairs | Evidence missing from bank is an architectural bottleneck for later exclusively bank-dependent readers |
| KV replay discrepancy | Prefix full vs incremental logits for prefill, single and chunk append; repeat for each exit and routing pattern | Cache reinterpretation changes model unless proved. Test offset causal masks and mixed round policies |
| Router leaks future | Substitute suffix while holding prefix constant; compare routing and logits | Global sequence top-k defines a noncausal training decision without a prefix-safe implementation |
| Memory traffic offsets savings | Profile real kernel launches, gather/scatter, p95 and quota; compare cached versus uncached | A theoretical work/capacity win can fail deployment. Separate batch and single-user cases |
| Gains from additional vocabulary scoring | Report heads evaluated and loss weights; disable interim losses with work budget held constant | Deep supervision trains a different objective and repeated heads can dominate the smallest stage |
| Shortcut or floor | Calibration on historical checkpoints; answer swap, format transfer, held-out length/skill families, random-choice baseline | Do not spend quota on tasks that never distinguish controls or rely on a single binding template |
| Data and terminal schedule confound | Matched prefix, held-out corpora, equal-time independently decayed endpoints | Do not treat intermediate high-LR checkpoints as terminal results |
| Adaptation overfits easy or frequent positions | Stratify exit by rarity, domain, position and task difficulty; audit p95 not just mean | A faster policy can be unsafe for task quality even if its global NLL stays similar |

Proof obligations before training include exact tensor and parameter counts, differentiation against an explicit reference, causal-prefix invariance, cache equivalence at fixed semantics, reproducibility on FP64 CPU, finite FP16 at the target scale, and per-unit resource accounting. Outcomes in this table are prospective.
