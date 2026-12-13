# Palimpsa sparse attention research

Research memo, 2026-12-02. The control is the existing Palimpsa-30M Base GQA. Recommendations in this memo are research proposals.

**Recommendation.** Test a **causal dyadic page router** on frozen GQA first. Store original per-token KV, index completed pages by cheap content representatives, and give each query a fixed local window plus a small number of retrieved old pages. Use ordinary RoPE GQA over their union. A bounded tree walk makes routing logarithmic in prefix length under fixed budgets. The main empirical question is whether it finds old keys that matter on a small model. Use a flat page scan as a calibrated reference and a capped suffix index as the fallback research direction.

| Document | Contents |
|---|---|
| [Literature and code](01_literature.md) | SubQ evidence audit, ten research directions, public implementations, mechanism comparison |
| [Mathematics and cost](02_math_and_cost.md) | Causal selection, approximation bounds, end-to-end complexity and numerical estimates at all four lengths |
| [Architecture hypotheses](03_hypotheses.md) | Six proposed designs, including the exact lead algorithm, its index and failure modes |
| [Palimpsa decision protocol](04_palimpsa_protocol.md) | Frozen routing screen, hardware feasibility, matched quality and runtime experiments, promotion gates |

## What survives the Ordered Windows result

The supplied v17 result places Base ahead of both OW arms in web, code and math NLL. The local diagnosis records the user-reported, rounded macro values of 2.782, 2.848 and 2.861 for Base, Signed and Symmetric, and about a 17.5% Signed generation gain. The checked local v17 directory contains submission artifacts, and the original endpoint readback with timing shape was unavailable in this audit. Keep v16's independently archived Base result separate. [OW evidence and provenance](../scale30m/ordered_windows.md) · [v17 preflight](../../runs/kaggle/ow_study_20261130/preflight.json) · [v16 full eval](../../runs/gqa7/t4_eval_v16_readback.json)

Frozen historical Base span edits put the largest tested cohort losses on distant repeats. They also show that middle-layer proximity and useful local token weighting can coexist. This supports keeping token-level GQA weighting and testing remote retrieval directly. It gives a prior for layer placement with a different model and training contract. [Frozen diagnosis](../scale30m/ordered_windows.md) · [435M layer 4 and weighting slice](../../runs/scale30m/gqa_context_B_d435_456_20261202.json)

## What the proposal buys

- **Addressability.** Every old token remains in a reachable leaf page. Retrieval can expose its original KV at any distance within the stored prefix. A fixed-budget router can still miss that page, and restricted softmax can still lose distributed evidence.
- **Compute.** Scoring all page summaries per query at constant page size is still quadratic across a prefix. The bounded tree walk changes the search complexity. The whole decoder remains quadratic while any fixed number of unrestricted dense layers is retained. [Derivation](02_math_and_cost.md)
- **Memory.** Full token KV storage stays linear. Decode can read fewer KV bytes while allocating slightly more persistent memory for the index. Regular page loads, launch count, temporary gathers and backend support determine the observed crossover. [Costs and shapes](02_math_and_cost.md)
- **Experiment.** At 1,024 the modeled whole-forward arithmetic savings for changing one layer are under 1%. Use that length for correctness, short-context quality and baseline overhead. Treat 4,096 as the first realistic performance screen and 8,192–16,384 as the principal scaling checks. [Arithmetic and assumptions](02_math_and_cost.md#palimpsa-30m-worked-example)

In this memo, published evidence means a result, algorithm or implementation visible in a primary source. All Palimpsa candidate budgets, thresholds and arithmetic projections are proposals or estimates. The study records no new Palimpsa benchmark or training results.
