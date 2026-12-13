# Adversarial review

## A. Ordered Windows

**Correctness and expressivity.** Concatenation of sufficient statistics is associative, including for the sign-control arm. At fixed source projections, one signed statistic separates A-then-B and B-then-A with identical counts and a common current token. ABBA and BAAB collide in the direct two-event channels. Dense GQA with positions or the contextual source can already separate many of these cases, and success on this witness establishes only local expressivity. [Proof and counterexample](05_MATHEMATICAL_SPECIFICATION.md)

**Training and stability.** All projections learn by ordinary CE. The signed state may collapse if the projections become collinear. Length scaling assigns an isolated pair weight $1/n$ before softsign and can still suppress sparse evidence. Training gradients can favor the means or the residual. Finite windows bound the local Jacobian and remove unconstrained repeated matrix products. FP32 prefix subtraction and saturation in write or read gates remain practical risks.

**Novelty and cost.** The order algebra is known. The proposed allocation to causal decoder blocks is testable at 10M and keeps the same operator at 30M and 100M. Replacing score contractions cuts proxy FLOPs and KV, but eager scans can be bandwidth-bound and may slow T4. Batch-one decode may be launch-bound. Stop if it loses to the commutative twin or a simple stencil at equal runtime, or if removal of full GQA stages harms exact evidence use. Accept A for feasibility because the sign flip produces a close mechanistic control and the CPU witness is falsifiable.

## B. Lagged feature stencil

**Correctness and expressivity.** Each indexed row is causal, and shifted rows remain independent until gated reduction. A stack grows its receptive field by sums of available offsets. A single layer cannot identify an event at a missing lag through this path. It could merely learn a punctuation convolution. Randomly stretch gaps at fixed semantic answer and test lags beyond the train identities.

**Training and stability.** The derivative for a fixed source is a gated finite sum. Learned large weights or gates saturated at zero can still cause spikes or dead lags. Exact repeated offsets can collapse onto lag zero. Test gating against fixed per-channel taps and compare gradient and utilization by lag. A lag-local shuffle is a matched sham for stimulus order.

**Novelty and cost.** Input-conditioned causal FIR and gated convolutions are close precedents. Pure shifts and pointwise gates run on the local CPU/GPU and T4 as ordinary operations, with possible $O(T|J|r)$ materialization. Decode stores up to 64 prior source rows and makes $|J|$ reads per token. Width scales to 30M and 100M on paper, while memory traffic scales with width and tap count. Keep as reserve because of simple backward/cache and a separate question about selective positions.

## C. Complement-preserving workspace

**Correctness and expressivity.** The inverse of a coupling step is $v=v'-g(u')$ then $u=u'-f(v)$. Exact preservation holds for its latent pair under real arithmetic. The narrower readout can still lose directions. A residual bypass and standard FFNs already preserve routes for original features and can learn an equivalent update on many tasks. Require a gain over an untied, width-matched local MLP with the same readout and executed work.

**Training and stability.** The triangular Jacobians have unit determinant individually, but large singular values and small inverse singular values can coexist. FP16 reconstruction may amplify roundoff. Shared $f,g$ can learn near-identity updates or conflict across roles. Full backprop avoids an approximation and pays activation storage. T4 can run the GEMMs, but several small GEMMs per token may be slower than one regular SwiGLU. The extra serial dependency persists at 30M and 100M.

**Novelty and disposition.** Additive coupling and reversible residual networks are established. The separate read-only bypass and small shared primitives would need a task advantage beyond preservation by ordinary residuals. Defer because the benefit over a local depth control is less isolated and the runtime case is weaker. [Reversible residual networks](https://arxiv.org/abs/1707.04585)

## D. Token-conditioned transport

**Correctness and expressivity.** Composition of affine maps is associative. Row stochasticity implies an infinity-norm bound, shared across the modes being compared. Noncommuting $P_t$ can express soft state permutations. A contraction with $\lambda<1$ limits dependence on old states by $\lambda^\Delta$, while repeated stochastic mixing can collapse distinct states toward a common direction. A hard event sequence whose answer depends on a distant transition is a direct counterexample to easy transfer.

**Training and cost.** Long-range gradients decay, and large logits can freeze transitions. Small $ℓ\times\ell$ groups cost $O(\ell^2)$ for a decode update and up to $O(\ell^3)$ per group merge in training. A naive scan or expanded matrix tensor has poor launch and memory behavior on the target GPU. At 30M and 100M either stay with small groups and limited communication or pay more for larger groups. Require a diagonal affine scan and matched local attention control.

**Novelty and disposition.** This falls into the gated state-space, linear RNN and operator-product design space. Row-stochastic transport is a simplifying constraint. Defer because a fair T4 prototype would hinge on implementation quality and addressable evidence is easily lost between anchors. [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [PaTH](https://arxiv.org/abs/2505.16381)

## E. Deferred low-rank binding

**Correctness and expressivity.** The product is a nonlinear token-local coupling of two causal reads. If their attention weights attend to the wrong fact, the product can amplify a spurious correlation. With one common address family, both banks may carry effectively the same information. Conditioning a later block's addresses is already possible through an ordinary residual update. Compare to an equal-work FFN that receives the same readouts, and independently swap each bank at fixed scores.

**Training and cost.** Product gradients are proportional to the opposite projected factor. Zero or near-zero branches can starve the other factor, and unbounded products can create outliers. Standard small initialization and bounded factors improve the risk, and a one-layer T4 profile is straightforward. Halving value width can impair the bottleneck it aims to solve. Additional dense work and temporary states scale directly with rank at 30M and 100M.

**Novelty and disposition.** Bilinear fusion and gated MLPs have extensive precedent. The placement is close to the rejected-or-deferred one-phase bridge question, whose weakest interpretation is simply a differently placed local nonlinear readout. Defer because A provides an operator-level order contrast and B offers cleaner hardware risk. [Previous bridge analysis](../next_generation/revision/mathematics.md)
