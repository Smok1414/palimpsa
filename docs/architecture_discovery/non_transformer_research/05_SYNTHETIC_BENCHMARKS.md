# 05 — Synthetic benchmark design

Status: design only. Nothing here was run for this report (§12 of the task forbids
training/GPU use at this stage). Generators do not exist yet except where noted as
reusing `palimpsa/synth.py` / `scripts/bench_binding*.py`.

## 1. Binding design rules (from paid-for local lessons, 01 §3–5)

1. **Two modes, never conflated.**
   - *Probe mode*: frozen LM trained on natural text, zero-shot candidate scoring and
     free generation. Tests transfer. Floor risk is real (long-context Gates 0–0.3).
   - *Trainable mode*: small model trained from scratch on the synthetic distribution
     (S1/MQAR style). Tests mechanism capacity at equal parameters/FLOPs. A trainable-mode
     win with no probe/NLL transfer does **not** support an LM claim — this is the
     pre-registered transfer requirement for H3 and applies to all candidates.
2. **Qualification gate per task.** The near-evidence / short-distance control must
   reach its threshold (stated per task) on the *baseline* arm; otherwise the task is
   INCONCLUSIVE for that checkpoint, not a candidate failure, and not a candidate pass.
3. **Template disjointness.** Train/validation/test splits are disjoint in: lexicon
   (keys, names, values), templates (surface forms), and generator seed streams.
   A *world pair* (same layout, counterfactual gold assignment) is generated together
   and scored paired; both halves must be correct for pair accuracy. Gold answers are
   balanced over positions and over format cells (the v1 format-pilot confound,
   `docs/decisions.md` 2026-11-25, must not recur).
4. **Seeds.** Master generator seed 20261210; per-task streams derived and recorded in a
   frozen manifest (generator code hash, seed, lexicon hash, counts) before any model
   sees test data. Test sets are generated once, hashed, and never regenerated with a
   different seed after results.
5. **Statistics (fixed now).** Primary interval: 95% paired bootstrap over whole
   documents/layouts (10,000 replicates), matching project practice. Across the 11
   tasks: Holm correction. Across training seeds (finalists: 3 seeds): report mean ±
   SD, paired seed-level differences, and per-seed values; item-level CIs never pooled
   across seeds as if independent. Noise floor inherited from gate G3 as a template:
   do not declare a win when |Δ| < max(2·SE, 0.008 nat/token) on NLL endpoints.
6. **Baselines for every task.** (i) Palimpsa Base GQA Transformer at matched total
   parameters (reference only — it is a control, not a candidate); (ii) a plain
   fixed-decay single-state recurrent control C0 (§10 definition) at matched state
   size and FLOPs (the §5
   falsification comparisons are against this arm); (iii) trivial heuristics
   (last-record, first-record, majority) computed from the generator — if a heuristic
   scores high, the task is broken and must be fixed before use.

## 2. Task catalogue

Common output contract unless stated: candidate-choice pair accuracy (both counterfactual
halves correct) and individual accuracy; free-generation exact match reported alongside.
Chance levels stated per task.

| # | Task | Generator (sketch) | Splits / sizes | Primary metric | Qualification (near control) | Falsification use |
|---|---|---|---|---|---|---|
| T1 | Exact Variable Binding | `k` key→value records, shuffled order, distractors; queries in ≥3 surface forms (exact, paraphrase, distant suffix). Reuses `bench_binding` layout logic with disjoint lexicon. | test: 1,000 world pairs × 2 forms; k ∈ {8, 32} | Pair accuracy (chance 1/64 at k=8, 8 candidates) | Exact-form near pairs ≥ 50% for at least one arm | H-capacity: candidate < recurrent baseline −5 pp (paired CI excludes 0) → capacity NO-GO at that k |
| T2 | Multi-Value Binding | Each key bound to 3 values; query asks for the set; order shuffled; one value later contradicted (see T6 cell). | test: 1,000 pairs; k ∈ {8, 16} | Exact-set pair accuracy + set-F1 | Single-value subset accuracy ≥ 50% | Tests whether fixed state stores >1 value/key or collapses to last value (heuristic control exposes collapse) |
| T3 | Long-Range Recall | MQAR-style (`synth.mqar`): n_pairs key→value, fillers of tunable length/distance, then queries. Distances 256 / 1k / 4k / 16k tokens. | trainable mode: 200k sequences; probe mode: 1,000 layouts per distance | Query accuracy vs n_pairs × distance curve | Distance-256 accuracy ≥ 80% trainable mode | H1/H2: no advantage over single-state recurrent baseline at equal state+FLOPs at any distance → respective hypothesis falsified on recall |
| T4 | State Tracking | Register machine: ops `set/add/xor/swap/shift` over 4 registers; sequence length 16/64 ops; query final register or full state. | test: 2,000 sequences per length; values from disjoint bank | Exact final-state accuracy; per-step accuracy | Length-16 accuracy ≥ 80% for baseline arm | Compositional state update; failure at length 16 = implementation/learning problem, stop task |
| T5 | Nested Scope | Push/pop scopes with shadowing (`x=1; {x=2; {x=3} → x=2}; → x=1`), depth ∈ {2,3,5}, distractor assignments between. | test: 1,500 programs per depth | Answer accuracy per query position (inner/after-pop) | Depth-2 ≥ 80% | Tests state restoration vs overwrite; scoped-recurrence prior art noted in discovery `05_NEW_ARCHITECTURES.md` A — a plain overwrite control must fail after-pop queries |
| T6 | Conflict Resolution | Fact stated, later contradicted either (a) with explicit correction marker, (b) bare overwrite, (c) two conflicting sources with reliability cue. Query asked twice: corrected value and original value (the constraint-repair lesson: both questions, `architecture_discovery/10_TOP_CANDIDATE.md`). | test: 1,000 triples per condition | Corrected-answer accuracy; original-answer retention accuracy | No-conflict control ≥ 90% | H3 core test: mechanism must improve corrected answers on (a)/(b) **and** retain original on request, on unseen lexicon; improving only by destroying the original is a FAIL |
| T7 | Temporal Reasoning | Events with timestamps/durations; queries: before/after, nth event, duration arithmetic, `event X relative to Y`. | test: 1,500 layouts; numbers from disjoint ranges | Exact accuracy per query type | Single-interval comparisons ≥ 90% | Guards against position-only shortcuts: include shuffled presentation order with same timestamps |
| T8 | Compositional Generalization | Two-hop relations A→B→C; train split covers each hop separately, test pairs are unseen A→B→C compositions (pair-disjoint, template-disjoint). | trainable mode primary; probe: 1,000 test compositions | Two-hop exact accuracy (one-hop control ≥ 80% required) | One-hop ≥ 80% | A candidate that only memorizes pairs fails here even if T1 passes |
| T9 | Algorithmic Reasoning | Copy / reverse / shift-by-k / sort-small-list over token alphabets (Zoology-style copy included via `synth.copy`). | test: 1,000 per sub-task, lengths 16/64/256 | Exact-sequence accuracy | Length-16 ≥ 90% | Separates compression-friendly dynamics from exact-copy capacity |
| T10 | Noisy Memory Recovery | T1 layout + m ∈ {1,2,4} corrupted records (wrong value, duplicated key with wrong value, contradictory pair with cue). Query targets a clean record. | test: 1,000 pairs per m | Pair accuracy vs m; recovery = accuracy drop from m=0 | m=0 ≥ 50% | H1/H3: selective/error-correcting write should degrade gracefully; catastrophic drop (>30 pp at m=2) falsifies the robustness claim |
| T11 | Context-Length Generalization | T1/T3 layouts at total lengths 0.5k/1k/2k/4k/8k/16k with filler density fixed; model trained ≤1k (Palimpsa protocol) unless trainable mode states otherwise. | 500 layouts per length | Accuracy-vs-length curve (not a single number) | 0.5k/1k cell ≥ 50% | Recurrent/SSM candidates often claim extrapolation; report the full curve, mark lengths > training length as extrapolation |

Sizes above are test-set sizes for probe mode; trainable-mode training counts are fixed
per experiment in the §09 plan, not here. All counts are design choices of this report,
not measured requirements.

## 3. Transfer to natural text (mandatory, pre-registered)

A synthetic win is necessary but never sufficient. For any candidate reaching the 10M
screen (§09):

- **Natural-text endpoint**: Palimpsa validation protocol unchanged — 1,953 windows ×
  1024 per domain (web/code/math), macro ΔNLL vs Base and vs the recurrent baseline,
  at equal tokens (iso-token) and reported again at equal measured FLOPs (iso-FLOP).
  Tokenizer/data/order identical to S2 (micro-batch 16) for any arm compared with
  historical runs.
- **Generation endpoint**: free-generation checks (repetition rate at fixed sampling
  settings, greedy code-execution subset) — added because SFT v1.2 showed NLL gains
  with zero functional transfer (`docs/decisions.md` 2026-11-29).
- **Decision rule**: synthetic advantage + macro ΔNLL ≥ 0 (iso-token, CI includes or
  exceeds 0) → NO-GO as an LM architecture (hypothesis may still be scientifically
  interesting; it is not a Palimpsa candidate). Synthetic advantage only in
  trainable mode with probe-mode floor → task INCONCLUSIVE, retune task, do not claim.

## 4. Hypothesis → task mapping (falsification summary)

| Hypothesis | Decisive tasks | Pre-registered falsifier (unchanged from task §5) |
|---|---|---|
| H1 Event-driven predictive memory | T3, T10, T1 | At equal memory and FLOPs, no advantage over plain recurrent baseline on T3/T10 (paired CI includes 0 or negative) |
| H2 Multi-timescale nonlinear dynamics | T3 (long distances), T11, T4 (long op sequences) | No improvement in long-range recall **and** macro NLL vs single-state control at equal budget |
| H3 Predictive error-correcting memory | T6, T10, T2 | No improvement on held-out conflict/noise tests, or improvement that does not transfer to natural-text macro NLL |

Thresholds, splits, and seeds in this file are frozen by being written here before any
run. Changing them after seeing results requires a new dated entry in
`docs/decisions.md` stating the change and invalidating the affected comparison.
