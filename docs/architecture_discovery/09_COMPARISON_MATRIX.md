# Comparison and choice

| Design | Stored evidence and revision | Mathematical advantage | Structural cost / weakness | Strongest cheap challenger | Decision |
|---|---|---|---|---|---|
| A · Scoped recurrence | Restore the pre-scope parent when a nested scope closes | Reset removes arbitrary child interference within the cap | Requires a correct scope boundary; a wanted child result can disappear | Same vector state and gates with sham boundaries | Reserve for code shadowing if semantics justify markers |
| B · Single-source constraint repair | Read projected answer after removing at most one coherent source, retaining the ring | Exact, diagnosable certificate under valid axis-aligned boxes | Multiple bad rows disable repair; witness learning and bytes moved can dominate | Matched Huber consensus and independently trimmed coordinates | First CPU discriminator |
| C · Dyadic contrast memory | Reweight earlier contrasts while preserving their prefix sums | Parallel, cheap sensitivity to direction and timescale | Constant levels invisible in contrast; scale and precision sensitivity | Same-band symmetric means / learned FIR | Low-cost temporal control |
| D · Finite-state belief filters | Propagate several latent interpretations through stochastic transitions | Associative ordered composition, extremely small generation state | Contraction erases distinctions; four states per head | Diagonal or commuting transitions at equal state bytes | Reserve for ordered finite-state tasks |
| E · Tied message passing | Recompute a local candidate using an immutable anchor and past round states | Repeated nonlinear work without new weights | Three serial updates, strict 7L past-token reach | Equal-work untied and fixed dilated convolution | Short-context comparator only |

At the 10M trunk target, A–D each execute 22,315,008 dense weights per token including the vocabulary head, E executes 25,853,952. The estimated persistent state is smallest for D (0.009 MiB) and largest for B (4.406 MiB). This comparison concerns storage versus a read capability, not measured quality. [All 15 shapes, FLOPs, memory and engineering estimates](07_COMPUTATIONAL_COSTS.md)

B ranks first **for information gained from a cheap experiment**. Its outputs can be checked against exact exhaustive deletion and its likely failure can be measured without pretraining. For batch-one low-memory decoding, D has a better prior. For factual retrieval across unmarked prose there is no demonstrated winner. The ordinary GQA Base remains the measured reference.
