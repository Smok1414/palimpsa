# Open research questions and decisive comparisons

Each question describes a computation, the closest control, and a result that would weaken the hypothesis. These are investigations rather than architecture choices.

| # | Open question | Discriminating comparison | Observation that weakens it |
|---:|---|---|---|
| 1 | Is uncertainty dominated by missing stored evidence or by inability to transform correct evidence? | Supply oracle facts to both models, independently perturb required intermediate consequences | Both still fail single-step primitive or exact format tests |
| 2 | What is the smallest message that preserves a reusable intermediate? | Fixed compute rank sweep, same-token rank projection versus unconditional skip plus width-matched dense | Transfer is unchanged under source-swap or falls with any useful compression |
| 3 | Can successive rounds specialize with a shared operator? | Fixed tying, phase-only modulation, and equal-work untied clone with role interventions | Effects reduce to scalar temperature or learned positions |
| 4 | Which information should be rewritten, and which should remain anchored? | Freeze or refresh the K/V writer with matched number of reads and state width | Refresh adds cost and leaves transfer/readout unchanged |
| 5 | Is a memory read needed every round? | All-attention loop versus alternated read/positionwise operations at equal compute | Local rounds fail serial tasks when read count drops by one |
| 6 | Can iteration edit a candidate while preserving evidence it already used? | Distinct evidence/working/answer paths versus width-matched single stream; replace only the proposed-answer vector | No error recovery after controlled wrong proposals, or correct answers are overwritten at the same rate |
| 7 | Are new rounds useful because gradients are assigned to intermediate states? | Same forward trajectory with terminal-only, local readout, and matched auxiliary CE | Improvement vanishes after head FLOPs or data are matched |
| 8 | Can recurrence improve generalization by reducing lookup memorization? | Shared/untied matched executed geometry over held-out compositional families and fixed vocabulary control | Gain only appears on repeated token patterns or same templates |
| 9 | Is a selective round policy better than allocating an extra layer to every token? | Oracle marginal benefit first, then causal routing versus a fixed-rate and random-budget policy | Oracle advantage is too small, or gains vanish in actual compacted runtime |
| 10 | Can layer or round cache groups be merged by understanding their semantics? | Train with sharing topology, compare post-hoc replay, log equality error and long-prefix transport | Cache shrinks but reread cost or global accuracy worsens beyond preset guard |
| 11 | Does an output head consume capacity better used as workspace? | Tied dense versus low-rank factorized vocabulary path, with trunk compute reallocation as a distinct condition | Rare number/code likelihood and generation deteriorate despite average NLL gain |
| 12 | Which signal predicts whether to write, read, or stop? | Compare token entropy, residual change norm and expected verifier gain at matched caps; use calibration split only | Gain occurs only with a noncausal oracle or collapses under shift |

Use arithmetic with independent length and format extrapolation, program execution with held-out families, and supported factual composition as separate families. Record reasoning target metrics, grounded retrieval and domain NLL. Avoid optimizing all design decisions against one dataset. Claims of novelty require comparing the operator and causal graph against the [source register](13_SOURCES.md), including memory networks, read/write models and loop sharing.

For questions 6 and 12, include a strong, cheap verifier where one exists (arithmetic equality or restricted program execution). Count its cost and separately assess self-detection. The SCORE study found that a stronger verifier materially changed self-correction outcomes even for its 7B and 13B models. This motivates a control, without assuming the result transfers to this scale. [SCORE](https://aclanthology.org/2024.findings-acl.924/).
