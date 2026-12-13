# 04 — Hypothesis analysis (mathematics, trainability, information preservation)

Each hypothesis is formalised in its strongest defensible form, then attacked
(task §14: try to prove the ideas wrong). Novelty verdicts are in 03; this file covers
whether the mechanisms *can work* and what breaks first. Falsifiers are those of
task §5, unchanged, mapped to tasks in 05 §4.

## H1 — Event-driven predictive memory

Strongest form: state `S` (matrix), per-token write gate

```
g_t = σ(u·φ(x_t, S_{t-1})) ∈ [0,1],   S_t = Decay(S_{t-1}) + g_t · Write_t
```

with the claimed benefit that low-information tokens (function words, predictable
continuations) cost no write capacity while informative tokens write fully.

Attack 1 — *the gate has no local teacher.* LM loss rewards `g_t` only through future
predictions that depend on what was written at `t`. For a needle token whose value is
queried 800 tokens later, the gradient path to `g_t` is long, sparse, and shared with
every intervening token's gate. Soft gates trained this way are exactly what DeltaNet's
`β_t` and Titans' `θ_t` already learn — and published behaviour is `β_t` bounded away
from 0 (writes happen every token), i.e. the learned solution does not use sparsity.
A *hard* gate (Skip-RNN style) adds STE/REINFORCE variance on top.

Attack 2 — *importance is not locally computable.* The tokens that matter later are
often locally surprising in the wrong direction: a random-looking ID/name (a needle in
05/T1) has high surprisal but so does noise; a mundane token (`key =`, a delimiter)
has low surprisal yet determines binding structure. Any gate `g(x_t)` available before
the write sees the same ambiguity; Titans' post-hoc gradient magnitude has the same
blind spot — it measures "how wrong was the memory about this token", not "will this
token be queried". 05/T10 (noisy duplicates) is designed to punish exactly this:
a high-surprise corrupted record earns a *larger* write than the clean record it
contradicts. Pre-registered consequence: if H1's gate cannot beat plain causal gating
(β_t from x_t, Candidate A) on T10, the "predictive" part of H1 is falsified.

Attack 3 — *capacity saving is not free.* Bounded memory (task §5 question) is achieved
by decay/interference anyway in every fixed-state model; gating writes trades one
interference source for another (missed writes). At equal state size the comparison is
empirical, which is why the §5 falsifier compares at equal memory **and** FLOPs against
a recurrent baseline that also gates softly (Candidate A's β gate; C0 is the
fixed-decay, ungated control defined in §10). A hard-skip variant additionally
saves FLOPs only if the write is actually skipped in the kernel — in pure-PyTorch
chunkwise training a per-token mask does not reduce matmul sizes, so the FLOP claim
fails at implementation level unless writes are block-sparse structured.

Trainability verdict: soft form trains (it is GDN/Titans practice); hard/predictive
form has no verified LM-scale success and a structural credit-assignment problem.
Information preservation: no guarantee exists; worst case is silent loss of rare-token
bindings, visible only on T1/T3 far queries — hence those tasks gate P1/P2.

## H2 — Multi-timescale nonlinear dynamics

Strongest form (three coupled states):

```
F_t = f_F(F_{t-1}, x_t, M_{t-1}, S_{t-1})     fast,  writes every token
M_t = f_M(M_{t-1}, pool(F), x_t)              medium, updates on block scale
S_t = f_S(S_{t-1}, pool(M), x_t)              slow,  rare updates
reads mix all three nonlinearly
```

Attack 1 — *parallelism collapse.* Every verified fast-training algorithm in 02 §4
(FFT conv, chunkwise WY/SSD, associative scan, cumulative-decay forms) requires the
recurrence to be (bi)linear in the state or block-separable. Nonlinear cross-coupling
`f_F(·, S_{t-1})` makes the recurrence sequential in t with no exact chunkwise form:
training cost becomes 1024 sequential small steps × L layers (R7). At Palimpsa
micro-batch 16×1024 this is the difference between matmul-bound and launch-bound
training — plausibly several× slower (labelled plausibility, to be replaced by the P0
measurement if ever attempted). The hypothesis must repay that with recall gains on
T3/T11; nothing in the audited literature shows nonlinear coupling doing so at LM scale
(CW-RNN/HMS-RNN are 2014–2016 tiny-task results).

Attack 2 — *gradient timescales fight.* Slow states receive useful gradient only
through long paths (vanishing/exploding risk, the original LSTM motivation); fast
states dominate short-range loss and can starve slow-state learning (the slow pathway
is a gradient side-branch). HMS-RNN-style learned boundary gates mitigate but do not
remove this; HGRN's monotone lower bounds achieve separation *without* coupling,
which is why Candidate B tests separation first.

Attack 3 — *information bottleneck moves, not vanishes.* Three states of total size
`|S|` carry the same bits as one state of size `|S|` (R14); coupling can route
information better (e.g. slow state stores bindings, fast state handles local syntax)
— that routing claim is the testable core, and it is exactly what T4 (state tracking
with mixed operator rates) + T3-long + macro NLL measure in §05. The §5 falsifier
(no long-range recall **and** NLL gain vs single-state at equal budget) is the right
bar and is adopted unchanged for B; the nonlinear-coupled variant inherits it plus the
P0 throughput abort (≥0.5× Base tok/s), which it is unlikely to pass.

Trainability verdict: linear/decoupled form trains well (B). Nonlinear coupled form:
trainable in principle (it is just an RNN), unproven at LM scale, and structurally
expensive. Information preservation: slow-state forgetting is the failure mode —
a slow state that updates rarely also *corrects* rarely; stale bindings persist
(see H3 Attack 2 for the dual problem).

## H3 — Predictive error-correcting memory

Strongest form (the published one, 03): `ŷ = S_{t-1} k_t` (prediction),
`e = v_t − ŷ` (error), `S_t = Decay(S_{t-1}) + β_t e k_tᵀ` (correction).

Attack 1 — *stability is conditional.* For the normalised-key case the delta update is
stable only for an effective step size bounded by the key geometry (classically
β·‖k‖² < 2 for LMS-type convergence); learned β_t from a sigmoid projection does not
guarantee this per token under fp16 — one reason implementations normalise keys and
keep state in fp32 (R6). The 2026 GDN-2 instability reports (02 §3) show the decoupled
variant can amplify state norms exponentially; coupled scalar-β (Candidate A) is the
conservative member of the family, with P0/P2 state-norm monitoring and an abort rule.

Attack 2 — *correction destroys the original.* An error-correcting write for key `k`
overwrites the previous association for `k`. When the new write is itself wrong
(noisy duplicate, 05/T10) or when a later question asks for the *original* value
(05/T6 second question — the constraint-repair lesson), pure delta memory has no
representation of "what it used to hold". Decay-plus-delta mitigates (old value fades
rather than replaced) but the trade-off is intrinsic: faster correction = faster
forgetting of superseded facts. T6 scores both questions for this reason; improving
corrected answers by destroying originals counts as FAIL.

Attack 3 — *contradictions are indistinguishable from updates.* Given two conflicting
writes for the same key with no reliability cue, delta memory converges to a
φ-weighted compromise (last-write-biased under decay) — behaviourally reasonable, but
the task §5 questions (contradiction handling, old-fact preservation) have no
mechanism-level answer inside H3; they must be supplied by gating/decay policy, i.e.
by H1/H2 components. This dependence is why A bundles β+decay rather than testing a
bare delta rule.

Attack 4 — *the "predict state change" variant is a different, unproven mechanism.*
Predicting `ΔS_t` from a dynamics model and correcting in state space (03 narrow gap)
is predictive-coding-like; the verified review evidence (PredNet critique) is that
top-down prediction gains did not scale beyond synthetic data, and no checked LM
source implements this on an associative memory. It cannot be the basis of a 10M
candidate in this program.

Trainability verdict: the delta form trains (extensive LM-scale practice, 02 §3).
Main risks are stability (Attack 1) and silent information destruction (Attack 2),
both directly instrumented in §09 (state-norm abort, T6/T10 dual scoring).
Transfer: H3's §5 falsifier requires improvement to *transfer to natural text*; a
conflict-resolution win on synthetic data with flat macro NLL is a NO-GO (§05 §3).

## Cross-hypothesis conclusion

All three hypotheses, in their strongest published forms, reduce to mechanisms inside
already-audited families (gated delta memory; gated linear recurrences). Their
remaining narrow gaps are either unproven (H1 pre-write sparse gating, H3 state-change
prediction) or expensive (H2 nonlinear coupling). The falsifiable core that survives
adversarial analysis is: **does timescale-separated gating (B) or error-correcting
gated memory (A) beat a plain recurrent control at equal state/FLOPs, and does the win
transfer to natural-text NLL?** §09 is built to answer exactly that, cheaply, with
pre-registered NO-GO exits at every gate.
