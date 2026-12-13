# Palimpsa architecture discovery

**CPU gate outcome · 2026-12-05. Stop before GPU profiling.** All four fitted readers scored zero on the development two-answer endpoint. The single-source reader fell back to its original query on every held-out one-error question across all three seeds. The study identifies a failure to learn the token intervals in this configuration and leaves the broader architectural comparison inconclusive. [CPU report, metrics and recovery checks](../../runs/constraint_repair_cpu_20261205/REPORT.md)

**Decision · 2026-12-05. Test single-source constraint repair on frozen text features before allocating GPU time.** This design offers a falsifiable way for a small decoder to revise an intermediate answer while keeping the observations available. The leading objection is already visible on CPU: a handful of encoding mistakes distributed across sources can destroy the repair certificate. There is currently no measured gain in language modeling, reasoning or generation speed for any candidate.

| Candidate | Computation | Reason to keep it in the comparison |
|---|---|---|
| Scoped recurrence | Save the parent state and recover it when a nested scope closes | Tests whether explicit restoration helps with shadowing in code |
| Single-source constraint repair | Intersect learned intervals and test whether excluding one original observation restores joint consistency | Distinguishes a coherent correction from fixing each coordinate by dropping a different fact |
| Dyadic contrast memory | Compare adjacent time intervals at several scales | A cheap control for changes in direction and timescale |
| Finite-state belief filters | Compose small stochastic transitions while retaining several possibilities | Smallest predicted decode state; useful for ordered operations |
| Tied causal message passing | Refine a local workspace at doubling lags with shared weights | Clean test of parameter reuse with a known hard limit on context |

**What was actually verified.** On CPU the constraint reader matched exhaustive deletion on 1,920 small instances. With one wrong row the distinguished deletion restored feasibility in 300/300 clean trials. Adding 1% independent extra coordinate corruption to the other rows reduced that to 101/300. At 5% it fell to 0/300. These are geometric results for a specified generator, not measurements of text understanding. The read never changes stored inputs, but correctly answering a later question about a rejected fact remains unproved. [Proof, code and results](06_MATHEMATICAL_ANALYSIS.md)

**What would change the decision.** The smallest informative learned comparison uses a frozen Base encoder and four CPU readers. Require improvement against the strongest of the robust and sham controls on two held-out families, preservation of the original source in free answers, and acceptable clean-input behavior. Stop if the benefit occurs only with hand-encoded boxes or forced choices. Even a positive result authorizes only consideration of the next gate. [Experiment plan](11_EXPERIMENT_PLAN.md)

**What it would cost.** The leading 10M design stores 10,027,008 trunk and 22,315,008 total weights, all active. Its dense forward applies 22,315,008 weights per token, about 44.63 MFLOPs. A simple streaming implementation retains 4.406 MiB per sequence and can read all of it for each generated token. Memory traffic could overturn any dense-arithmetic advantage. Engineering estimate for the full reference and profile is 3–6 person-days plus shared evaluation. The screen is smaller and needs no cloud. [All designs and three sizes](07_COMPUTATIONAL_COSTS.md)

**Resource decision.** On 2026-12-05 the private Kaggle editor showed 00:00 used of 30 weekly GPU hours. The first representation experiment remains local CPU-only. A later approved GPU profile uses free Kaggle quota after a fresh check. The owner's historical swm, Molab and GPUwerk balances carry no spending authority. [Provider audit](01_RESOURCE_AUDIT.md)

| Read next | Contents |
|---|---|
| [Project evidence](02_RESEARCH_FINDINGS.md) · [Existing architectures](03_EXISTING_ARCHITECTURES.md) · [Fundamental limitations](04_FUNDAMENTAL_LIMITATIONS.md) | What earlier runs and primary sources establish |
| [Five design specifications](05_NEW_ARCHITECTURES.md) · [Mathematics](06_MATHEMATICAL_ANALYSIS.md) · [Costs](07_COMPUTATIONAL_COSTS.md) | Causal dataflow, pseudocode, state, parameter and hardware accounting |
| [Adversarial review](08_FAILURE_ANALYSIS.md) · [Comparison matrix](09_COMPARISON_MATRIX.md) · [Top candidate](10_TOP_CANDIDATE.md) | Why the strongest claim is vulnerable and which control could replace it |
| [Experiment plan](11_EXPERIMENT_PLAN.md) · [Source register](12_SOURCES.md) | Decision thresholds, metrics, evidence and provenance |
