# What Palimpsa has measured

## Backbone and comparisons

The plain decoder uses pre-RMSNorm, Q/K RMSNorm, RoPE, GQA, SwiGLU and tied 32k vocabulary weights. In the compiled experiment, plain Base has width 384, six blocks and FFN width 1,024, while GQA-7 uses seven blocks and FFN width 832. The respective trunk counts are 9,442,944 and 9,468,416. The source repeats K/V heads for SDPA. Compact cache estimates in this study are a proposed decode layout, so they are not runtime measurements of the present training code. [Backbone](../../palimpsa/model.py) · [Protocol](../gqa7_runbook.md).

| Experiment | Observed | Limits for this study |
|---|---|---|
| S0, S1 and S2 LR | S0 validated attention-mask gradients on T4; S1 diagnostic tightened the retrieval hypothesis; LR sweep picked 0.003 for the original pair | Historical throughput and checkpoint layouts differ from the new pair. A floor in a synthetic control weakens the original S1 result |
| S2 at about 435M | Base 2.73089, A1 2.72554, A3 2.71245, SymA 2.70807, A2 2.69667 macro NLL on historical slices | One seed. RoPE and forget paths differ across some comparisons. Do not subtract these scores from v16 |
| S2-4 | At the historical 1.30B endpoint, Base 2.61219 and SymA 2.59070, with the improvement retaining about 94% of the 435M macro gap | Positive likelihood result. Archived multiple-choice scores and repetition diagnostics do not establish broad gains |
| Binding interventions | A3's exact behavior depended on the final-query match row; shifts in syntax, key distance and lexicon materially changed outcomes. Fresh fixed-table and mix5/answer8 controls exposed negative transfer or floors | Retrieval on a familiar template conflates matching, format and answer priors. Causal access to a feature does not show that the model can use it out of distribution |
| Dialogue SFT and controls | v1 improved selected instruction/code checks; both arms failed all 16 examples from two held-out code families. v1.2 reduced assistant CE but failed fresh generative checks in the recorded run | Baseline/adapter, supervision, output contract and reference-prefix vs free-run behavior must be separated |
| Cascade | Reference operator and backward/cache tests exist. Shared-bank refinement changes the second query; it does not write new memory. Variant without a second attention call is a relevant ablation | No trained Cascade estimate; rank, serial calls, narrower FFN and unchanged bank are independent concerns |
| Base/GQA-7 v16 | At exactly 435,027,968 targets, full macro NLL 2.78254/2.77517 across 6,686,720 targets. Median 36,904/32,280 tok/s. Both peaked at 6.12 GiB allocated | One seed. Reallocated trunk, so depth and FFN capacity move together. Normalized benchmark changes range from −0.94 to +1.42 pp and do not clear paired tests |
| v15 versus long-run v16 | Matched T4 profile had 40,302/37,491 tok/s vs the sustained-run medians above | Short runs are feasibility probes, not accurate estimates of the ratio over the whole schedule |

[Historical audit through SFT with per-artifact references](../architecture_research_v2/01_PALIMPSA_EXPERIMENT_AUDIT.md) · [S2-4 summary](../../runs/kaggle/s2_4/summary_s2-4.json) · [Decision log and local follow-ups](../decisions.md) · [Cascade audit](../next_generation/14_INDEPENDENT_ADVERSARIAL_REVIEW.md) · [v15 profile](../../runs/gqa7/t4_profile_v15_readback.json) · [v16 train](../../runs/gqa7/t4_train_v16_readback.json) · [v16 eval](../../runs/gqa7/t4_eval_v16_readback.json).

## What remains unidentified

GQA-7 did not test recurrence. SymA did not test whether a representation can preserve an intermediate result across multiple transformations. No result above identifies the marginal return per stage or shows that a score difference came from reasoning. Treat reference-token likelihood as a separate outcome from generalization. For a new candidate, pair data and prompt order, keep score definitions fixed, and log both architecture and objective changes. At comparable compute, pair terminal decays and use measured work, not a checkpoint number inferred from a short benchmark.
