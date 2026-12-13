# Reusing parameters without erasing roles

Let W_l be an operator at nominal depth l. Four useful controls form different function classes.

| Class | Parameterization | Count / runtime |
|---|---|---|
| Untied | W_l free | L·mn weights for L maps ℝⁿ→ℝᵐ. L GEMMs |
| Shared | W_l=W_shared | mn weights. Still L GEMMs; gradient contributions across uses add |
| Phase modulation | W_l(x)=D_out,l W_shared D_in,l x | mn+L(m+n) trainable weights for free diagonal vectors. O(m+n) extra ops per use. Cannot emulate arbitrary untied matrices; changes gains and interacts with intervening nonlinearities |
| Shared with low-rank deltas | W_l=W_shared+A_lB_l | mn+Lr(m+n) weights. ~2r(m+n) extra FLOPs/token/use when applied separately; materializing full matrices can undo storage gains |
| Indexed dictionary of matrices | W_l = Σ_k α_lk U_k, or hard selection | Kmn+LK scalar mixing coefficients for static mix. Dense dynamic combination pays for all active experts unless efficient materialization/kernel. Hard selection has load-balance and derivative issues |

With L=6 and m=n=384, a single shared square matrix has 147,456 parameters compared with 884,736 untied. Six rank-8 deltas add 36,864 parameters, yielding 184,320. This is one hypothetical map, excluding all other components. On T4/RTX, a rank-8 activation path can cost disproportionate launch overhead. Test fused or batched execution only after correctness. If work fits into a larger shared GEMM, scaling gates on existing outputs may be cheaper.

ALBERT shares layers and factorizes embeddings in an encoder. Dynamic Layer Tying learns a tying layout during training via an RL controller; its selection overhead and training parameter trajectory matter. A fixed middle-cycle, a fixed contiguous share, and a scale-conditioned share provide cleaner initial comparisons. RecursiveGPT combines embedding factorization and recursion in fixed-corpus experiments, so include each independently. MoR supports placement-dependent tying conclusions in its own regime. [ALBERT](https://arxiv.org/abs/1909.11942) · [Dynamic Layer Tying](https://arxiv.org/abs/2401.12819) · [RecursiveGPT](https://arxiv.org/html/2608.26973) · [MoR](https://arxiv.org/html/2507.10524).

A shared rank-r embedding/output factor E=A B takes r(V+d) weights and scores logits with ~2r(V+d) rather than 2Vd FLOPs/token, assuming both projections are executed. It restricts logit variation to a subspace of dimension at most r, and normally leaves a V-wide CE reduction. Treat factorization as a separate storage/readout factor, with matched tokenizer and a rare-token/code regression test. Sparse learnable lookup, PKM and Engram change storage and reads rather than simply sharing compute. Their gains depend on memory distribution, lookup and locality. [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) · [Engram](https://arxiv.org/abs/2601.07372).

Dynamic Layer Tying Table 1 gives an example of storage gains alongside a time regression. On Wiki-103 it reports 142M final trainable parameters versus 1.6B, PPL 22.35 versus 22.32, and 4,010.5 versus 3,609.5 seconds per epoch. The controller and still-executed layers matter. ALBERT Table 2 likewise varies architecture and total parameters substantially; its 12M base averages 80.1 versus 82.3 for 108M BERT Base. Neither comparison licenses claiming unchanged quality from tying alone. [Layer Tying Table 1](https://arxiv.org/html/2401.12819) · [ALBERT Table 2](https://arxiv.org/html/1909.11942).

Engram's original study reallocates expert storage to a hash-addressed n-gram table, projects retrieved vectors and gates the result against the current hidden state. Its author comparison uses 26.7B stored and 3.8B activated trunk weights for either sparse arm, 262B training tokens, and reports validation loss 1.622 for Engram versus 1.634 for MoE. The 5.7B table is storage, while lookup, projection and gate are executed. This is strong evidence for their allocation at that scale. It leaves open whether a small exact table gives enough reliable retrieval to repay its storage and distribution bias. [Engram Table 1](https://arxiv.org/html/2601.07372).
