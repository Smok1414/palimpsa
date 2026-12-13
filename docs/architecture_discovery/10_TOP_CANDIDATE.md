# Candidate for the first experiment

**Single-source constraint repair asks one narrow question.** Can a small causal decoder learn to represent a provisional claim and earlier observations so that temporarily ignoring one erroneous source improves a later answer, while the original evidence remains available for another question?

Imagine two independent reports that a register holds 4 and an intermediate guess that it holds 9. Properly encoded narrow intervals intersect at 4 after the guess is omitted. A later question asking “what was the guess?” should still return 9 if the *system* preserves evidence. The solver guarantees the first property for these intervals. It supplies no addressable transcript read for the second question. If every active query always re-intersects the same boxes, it may be impossible to report the rejected value through this path. Later layers, the query and contextual encodings would have to recover it. Scoring both questions is consequently essential.

## What counts as progress

1. **Algorithm.** Agreement-first projection under at most one row omission is exact. A conflict coordinate supplies at most two suspects. Exhaustive CPU checks and a counterexample are in the [proof](06_MATHEMATICAL_ANALYSIS.md).
2. **Learned representation.** Require source IDs that follow the erroneous statement across position swaps and aliases. Check whether “clean” rows really have a common feasible point under the same trained writer. Compare against a robust mean, independent trimming and a disable-repair intervention. The CPU arithmetic did not test this property.
3. **Useful behavior.** A correct output should change with the true evidence, survive an unrelated distractor and permit recovery of the original assertion. Free answers and verifier success on unseen task families must clear controls at equal elapsed time. Language-model quality and actual generation speed remain open.

## Performance expectations

At 10M trunk the largest risk is representation learning. At 30M and 100M a wider encoder might express role and confidence better, but requiring agreement in every coordinate can make repair *less* likely. A larger model also pays for more endpoint traffic. There is no empirical basis for predicting positive NLL deltas or percentage-point gains at any size.

| Target trunk | Total / unique active | Dense applications/token | Predicted dense forward / training | Estimated temporal decode state | First question |
|---|---:|---:|---:|---:|---|
| 10,027,008 | 22,315,008 | 22,315,008 | 44.63 / 133.89 MF per token | 4.406 MiB | Can a small writer create usable, source-coherent constraints? |
| 29,933,568 | 48,365,568 | 48,365,568 | 96.73 / 290.19 MF per token | 11.109 MiB | Does the useful fraction of repairs survive extra dimensions? |
| 99,975,168 | 124,551,168 | 124,551,168 | 249.10 / 747.31 MF per token | 26.812 MiB | Can measured throughput and memory justify the scale? |

The full implementation estimate is 3–6 engineering days plus shared evaluation. Expected device speed is conditional on scan efficiency; even the optimistic linear-algebra scenario omits the decode ring scan. Use the short representation experiment first. [Cost derivation](07_COMPUTATIONAL_COSTS.md) · [Failure review](08_FAILURE_ANALYSIS.md) · [Next experiment](11_EXPERIMENT_PLAN.md)
