# Evidence nearest to the target scales

“Small” below separates trunk parameters, total parameters, and the parameter count of the untied reference. Words, unique tokens and presented training positions are different denominators.

| Study | Comparison that can actually be used | Where it stops |
|---|---|---|
| Palimpsa 9.44M trunk | Six versus seven applications, comparable trunk size, same 435M presented targets and training recipe. Full validation improvement, slower realized speed, normalized task differences inconclusive | No matched time terminal checkpoint, no multiple seeds, and a different FFN width |
| TinyStories | Extremely small models acquire coherence in a curated synthetic domain. Useful as evidence that data design changes the viability threshold | Restricted distribution and domain-specific scoring; no compute-matched broad reasoning inference |
| RecursiveGPT | Across 10M/100M word budgets, 13M–1.2B models cover multiple corpora. §5.3/Appendix F use extra dense epochs to match FLOPs. Those replays degraded the reported standard runs | Data scarcity plus relatively available compute. Factorized embedding, objective and tuning must be isolated. Extra dense compute spent on fresh data or different width remains a separate control |
| Loop Before You Leap | Three seed, 100M-word setup. 12-layer stack repeated four times beats the 48-layer dense reference by 5.4 BLiMP pp at matched inference compute, about one point and uncertain versus the 12-layer parameter reference | Looped condition reinjects embeddings. Multimodal penalty remained comparable. Inference work matching cannot substitute for training FLOP or wall-time matching |
| Looped causal encoder-decoder | The 90M trunk condition enters Palimpsa's range. Same recurrent work, different placement and bank semantics; encoder loop recovers more BPB gain. 150M study is a useful adjacent comparison | Most evidence is language modeling at billions of tokens and long-context regimes. Resident global KV excludes local states and does not determine decode speed |
| MoR | 135M base geometry as an adjacent probe; paper includes a 360M serving experiment with measured batching benefits | Unique count differs after tying. Continuous depth batching and maximum-batch comparisons do not predict our small-batch regime |
| HRM and TRM | Millions of parameters can support iterative correction on controlled grid tasks. Within TRM, state and gradient ablations are informative | Neither broad text pretraining nor causal code generation. Domain-specific supervision, recurrence and approximate executed depths confound cross-paper comparisons |
| Abacus arithmetic and Schwarzschild et al. | Positional cues and progressive recurrent training can materially change extrapolation on algorithmic tasks | Demonstration on specified tasks. A gain may come from representation or training distribution, even with unchanged transition |

[TinyStories](https://arxiv.org/abs/2305.07759) · [RecursiveGPT](https://arxiv.org/html/2608.26973) · [Loop Before You Leap](https://arxiv.org/html/2611.06206) · [CED](https://arxiv.org/html/2611.13378) · [MoR](https://arxiv.org/html/2507.10524) · [TRM](https://arxiv.org/html/2510.04871) · [Arithmetic](https://arxiv.org/abs/2405.17399) · [Easy-to-hard](https://arxiv.org/abs/2106.04537).

## Evidence ranks

First ask for paired same-data, same-optimizer controls and explicit measurement of equal-time endpoints. Next best is equal executed FLOPs with exposure reported, then equal exposure or equal inference depth, then a within-checkpoint inference sweep, then demonstrations at another scale/task. This ordering assumes the target decision is quality per training/deployment time. For a weight-memory deployment constraint, a fixed byte-budget ranking is separately appropriate. Publish every curve with its budget axis and uncertainties across examples and seeds.

An illustrative negative control comes from arithmetic embeddings Table 2. In all-OOD sorting the looped setup improves identifying the minimum element from 49.73% to 68.51%, while full exact string match declines from 4.48% to 2.60%. A local computation can improve while the complete algorithm worsens. The paper also compares input injection separately. [Arithmetic Table 2](https://arxiv.org/html/2405.17399).
