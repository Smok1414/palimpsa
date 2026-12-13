# Five causal decoders

These are designs for a controlled comparison. Each replaces the temporal computation throughout the decoder. The common tokenizer, prediction head and token-wise nonlinear map make architecture costs comparable. Symbols A–E identify rows throughout the study.

## Common interface

For vocabulary V=32,000, embed the current token with E[V,d]. Every layer has its own matrices. Let e=N(x) with parameter-free RMS normalization and epsilon 1e-5. The mixer below returns y. Set z=x+y and x'=z+F₂ GELU(F₁ N(z)), with F₁[m,d], F₂[d,m]. Logits are E N(x_final). All dense maps have no bias. Read position t after consuming token t to predict t+1. Train with ordinary next-token cross-entropy. Window padding, missing states and document starts are explicit. Reset all temporal state at document boundaries and pair this convention in controls. At EOS predict using the current document, then clear before the next input. No cross-example carry. NLL comparisons with historical packed runs therefore require a fresh paired control.

## A · Scoped recurrence

**Flow.** Token → retain/write coefficients → affine update on a selected parent → current state → output projection. A delimiter can protect the pre-scope state across an arbitrarily noisy child within the depth limit.

Use d-vectors a=σ(Ge), v=tanh(Ue), b=(1−a)⊙v. Ordinary tokens use parent t−1. On an opening marker, save the previous state then apply the ordinary update. On a matched closing marker, restore the saved state as parent and apply the closing token's own affine update. Use O sₜ for y. For an exact restore ablation, give close tokens the identity transition. Store up to eight snapshots plus the live vector. A depth counter tracks ignored inner opens until they close. Unmatched closes act as ordinary tokens. Use one bracket class, exact standalone ASCII parenthesis tokens from the fixed vocabulary, with no lookahead. This choice predicts poor transfer when punctuation is fused in a BPE token.

~~~text
parent = prior_state
if exact_open: push_if_room(prior_state)
if matching_close: parent = pop_if_stored_else_prior()
s = a * parent + b
return O(s)
~~~

Teacher forcing precomputes the parent forest from token IDs on CPU. Compose affine maps along ancestors by pointer doubling, then project every resulting state in parallel. Work O(T d log T) per layer outside projections, decode O(d) elementwise. The recursive path from a popped branch vanishes in that layer, although other layers may encode it in the current input. Closest precedent is persistent Stack LSTM. **Falsifier:** real boundaries fail to outperform frequency- and depth-matched sham boundaries on held-out shadowing, or punctuation perturbations erase the gain. [Stack LSTM](https://aclanthology.org/P15-1033/)

## B · Single-source constraint repair

**Flow.** Token → one bounded box plus source position → window of endpoint witnesses → consistent projection of the current proposal → output. Every repair is hypothetical and read-only. Each retained constraint comes from an entire token row.

Let c=tanh(Ce), r=softplus(Re), q=tanh(Qe). Row t writes l=max(−1,c−r), u=min(1,c+r) coordinatewise. For the last Wᵢ=min(512,32·2ⁱ) positions at zero-based layer i, intersect these boxes. If feasible, project q to the intersection. If infeasible, try omitting one whole row as derived in [the proof](06_MATHEMATICAL_ANALYSIS.md). Project to the nearest remaining feasible box by squared Euclidean distance, breaking ties by earliest omitted position. If none works, use q. Return O h. The inner repair has zero learned parameters. It never deletes a row from future reads. All four projections are dense d×d.

~~~text
write ring[position % W] = (lower, upper)
S = top_two_lower_and_upper_with_source_IDs(active_window)
if consistent(S): h = clamp(q, bounds(S))
else:
    consider the two witnesses of the first conflicting coordinate
    h = nearest_valid_projection_after_one_omission(S, q, fallback=q)
return O(h)
~~~

Train by segmented prefix/suffix top-two scans on width-W blocks aligned at the document start. A sliding window uses at most two disjoint summaries. An aligned full block is taken once. The suffix contributing to a query ends strictly before that query. Decode reference recomputes extrema from the raw ring. Old endpoints fall out after W steps. Ties use position order with *distinct* source IDs. **Falsifier:** the answer advantage disappears against per-coordinate trimming or a plain robust statistic at equal time. A high fallback rate can disqualify it much earlier. [Robust set membership](https://webperso.ensta.fr/jaulin/paper_sauce_automatica.pdf) · [Query2Box](https://snap.stanford.edu/query2box/)

## C · Dyadic contrast memory

**Flow.** Projected token → running sums → difference of adjacent time intervals → query-conditioned band gain → output. Intermediate evidence lives in a ring of prefix sums. A query can change the sign or strength attributed to a contrast while the samples stay fixed.

With v=Ue and pₜ=pₜ₋₁+v in FP32, assign coordinate i the scale j=1+(i mod 6), a=2ʲ⁻¹. Set Dᵢ=(pₜ−2pₜ₋ₐ+pₜ₋₂ₐ)ᵢ/a, zero prefix before the document. Let y=O(tanh(Qe)⊙D). Protect the most recent 65 prefix vectors per layer. The direct token residual supplies the current level. Prefix cumsum and fixed shifts parallelize across tokens. A long session needs a common rebase of ring entries to limit cancellation, with parity against the unreduced FP64 definition checked before timing.

~~~text
append(prefix + U(e))
for each fixed scale group: contrast = (now - 2*middle + old)/halfwidth
return O(tanh(Q(e)) * concatenate(contrasts))
~~~

Per token O(d) state reads and update, work O(Td) overall apart from GEMMs, with optional O(65d) maintenance at a rebase. One impulse outside the widest window is invisible to this layer. **Falsifier:** an equal-band symmetric mean or learned fixed finite impulse response filter matches it on reversed trends and original evidence queries. [Multiresolution convolutional memory](https://proceedings.mlr.press/v202/shi23f.html)

## D · Parallel finite-state belief filters

**Flow.** Token → small stochastic transition matrices → distribution over latent states → output. Alternatives survive as probability mass. Subsequent inputs can move mass back toward earlier interpretations.

Split d channels into H=d/4 heads, n=4 states per head. Generate H×n×n logits with one map from e and softmax each row. Start each head at the fixed first basis vector. For row vector p, pₜ=pₜ₋₁ Mₜ. Return O concat(pₜ). Train from a balanced prefix product of the matrices, in FP32. Decode by vector–matrix multiplication. Matrix products associate and generally do not commute.

~~~text
M = row_softmax(reshape(U(e), [H,4,4]))
belief = previous_belief @ M
return O(flatten(belief))
~~~

Matrix generator costs 4d², output d². Training scan O(THn³) work with a work-efficient scan, decode O(Hn²), state Hn values. Distributions can merge permanently, and stochastic transitions cannot separate two identical prior beliefs under identical future inputs. **Falsifier:** diagonal or commutative transitions match held-out ordered composition at equal latency. [Rational recurrences](https://aclanthology.org/D18-1152/)

## E · Tied causal message passing at doubling lags

**Flow.** Immutable current input and past peer state → shared transition → wider past neighborhood on each round → output. Revising the local workspace leaves the anchor e intact throughout the three rounds.

Take w₀(t)=eₜ, aₜ=P eₜ. For j=0,1,2 use wⱼ₊₁(t)=tanh(aₜ+Q wⱼ(t)+R wⱼ(t−2ʲ)), zero before document start. Return w₃. P,Q,R are independent d×d maps per layer. R and Q recur across rounds. All positions in a round run in parallel.

~~~text
w = e
anchor = P(e)
for lag in (1,2,4): w = tanh(anchor + Q(w) + R(causal_shift(w, lag)))
return w
~~~

Decode needs rings of 1, 2 and 4 inputs for the respective rounds. A layer reaches seven prior positions. The total receptive field at L layers is at most 1+7L. This is a hard exclusion for long-range recall; increasing width alone cannot help. **Falsifier:** uncoupled rounds, fixed local convolution or an untied short convolution meet its short-composition score at the same cost. [Dilated recurrent networks](https://arxiv.org/abs/1710.02224)
