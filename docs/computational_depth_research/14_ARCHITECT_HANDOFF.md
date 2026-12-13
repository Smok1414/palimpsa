# Handoff to the architecture designer

**Objective.** Propose a compute organization for a causal LM around 10M, 30M and 100M non-embedding weights that improves verifier-scored, transferable behavior at a credible time budget. Bring a hypothesis with an obvious way to refute it. The empirical baseline is plain Palimpsa Base, with GQA‑7 as a depth/FFN allocation comparator and a slowed-throughput warning.

## Work product for the next stage

1. Specify the causal DAG with token time, nominal depth, loop time and memory lifetime marked independently. Give tensors, initialization, state writes and state reuse, exact caching rules and gradient paths. Spell out what changes when a second pass runs. Include a count or upper bound for every new projection and new read.
2. State what architecture component accounts for a possible gain, then give a no-op/sham, equal-work untied unroll, and an equal-stored-parameter dense reference. Where the operator changes storage or heads, add an isolated control. Consider a fresh-data dense budget if recurrence competes with exposure. A single baseline cannot satisfy all these counterfactuals simultaneously.
3. Derive end-to-end train FLOPs and output-head/auxiliary cost, compact and realized cache, activation memory, and minimum serial stages. State if training, prefill, batch-one decode or correctness per answer is the main objective. Validate equations before profiling.
4. Freeze a validation grid: web/code/math NLL, supported versus erased evidence, mathematical composition with canonical answers and unseen lengths, and code execution with unseen families. Keep ARC/HellaSwag as supporting outcomes. Report uncertainty over paired examples and across seeds separately, with no family leakage.
5. Plan an inexpensive sequence of gates. CPU derivative and cache references, then locally measured same-shape smoke/profile. A later 16.8M or 67.1M screen can expose mechanical failures and big NLL regressions but is too early to adjudicate broad reasoning. If separately authorized and resources fit, compare full endpoints around the 435M reference with a terminal LR decay for each applicable time budget. Replicate promising effects before scaling.
6. For any equality of budget, report both active work and observed seconds including required head calls. For 30M and 100M first measure fit and throughput instead of assuming a token schedule. The training, data and inference claims all require independent evidence.

## Reading order for design

Read [experiment audit](01_PALIMPSA_LESSONS.md), [cross-layer communication](04_CROSS_LAYER_COMMUNICATION.md), [costs](10_COMPUTATIONAL_COSTS.md), and the [open questions](12_RESEARCH_OPPORTUNITIES.md). Use the [failure matrix](11_FAILURE_MODES.md) as a spec checklist. The nearby negative results for replay, recurrence length, and more supervision are just as useful as successful configurations. The [catalog](mechanism_catalog.json) lists tradeoffs without a priority or selection. No architectural commitment is recorded here.
