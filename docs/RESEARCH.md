# Research findings

Snapshot through 2026-12-04. The first sections preserve the 2026-11-27 findings; the [2026-12-04 update](#2026-12-04-update) follows them. Palimpsa compares SymA attention with a Llama-style Base at about 21.7M total parameters. The experiments below use one training seed per condition. Paired confidence intervals describe variation across the tested examples or layouts. Seed-to-seed variation remains unmeasured. The repository includes the [aggregate measurements](../results/research_2026-11-27.json) and the [training and dialogue summary](../results/2026-11-27_aggregate.json).

## Language modeling and downstream tasks

We ran a learning-rate sweep, attention ablations, and paired Base and SymA training at the same token budget. At 0.435B tokens, adding the exact-match-length bias improved validation NLL in two settings. A3 improved on Base with RoPE, and SymA improved on the forget-gate model A1. A2, which combines RoPE with both SymA biases, had the lowest validation macro NLL among the tested variants at that budget.

At 1.30B tokens, macro validation NLL was 2.6122 for Base and 2.5907 for SymA. SymA had lower NLL in web, code, and math. The comparison matches tokens. SymA processed fewer tokens per second in the measured training runs, so the ranking at equal compute remains open.

The matched 1.30B checkpoints had mixed zero-shot results. For example, raw SciQ accuracy was 70.20% for Base and 72.60% for SymA, while WinoGrande was 51.85% and 50.43%. On the first 512 LAMBADA examples, Base scored 17.38% and SymA scored 13.67%. The suite used candidate likelihood, and LAMBADA used exact target prediction. The measured NLL gain has yet to translate into a consistent downstream advantage.

## Binding and exact token matches

The binding test swaps two values in a table while keeping the query and the eight candidate values fixed. A pair counts as correct when the model selects the right value in both halves.

| Variant at 0.435B | Both halves correct |
|---|---:|
| Base | 10.9% |
| A1, forget gate | 18.7% |
| SymA, match bias and forget gate | 15.3% |
| A2, match bias, forget gate and RoPE | 24.8% |
| A3, match bias and RoPE | 35.1% |

Exact binding was sensitive to the architecture and training stage. SymA scored 29.5% at an intermediate 824M-token checkpoint and 9.4% at 1.30B. Base also fell from 10.9% at 0.435B to 5.8% at 1.30B. The short and long endpoints follow different LR decay schedules. In the remapping control, the late SymA checkpoint more often retained its preferred word when it moved to a different record.

We varied the strength of the match bias and swapped its learned tables between SymA checkpoints. The early tables recovered a small part of the late checkpoint's exact binding score. Swapping only layers 2 and 5 raised exact accuracy from 9.4% to 13.0% on new layouts. Both versions scored 0.7% on the tested paraphrase. This intervention establishes a contribution from the two tables to the measured readout. The remaining weights and their interaction with the tables also matter.

## Transfer beyond the exact query

- **Change the format.** A3's exact advantage survived new keys and a switch to colons when the record and the query used the same separator. It disappeared when the separators differed. In that condition the final match row was zero, and A3 trailed Base by 1.40 percentage points on the new vocabulary. On matching formats, disabling the match bias at the final query position removed most of A3's advantage.
- **Vary the training data.** In a balanced short pilot, independent separators improved A3's mean accuracy on two held-out query forms by 4.30 points and reduced Base's by 3.20 points. The best absolute score was 18.05% for Base trained with matching separators, driven mainly by the statement form. All four fine-tuned branches had worse language NLL than their parents. With a fixed table and a changed queried key, the strongest Base scored 21.1% on the near statement ending in `is` and 0.1% on the far statement ending in `is`. The test moves words as well as changing distance.
- **Mix binding examples into language modeling.** Two short continuations from late SymA used 5% contextual examples. The first used ordinary cross-entropy. The second increased the answer-token weight eightfold and retained the ordinary language objective elsewhere. Both missed their predefined binding and language NLL criteria. These results apply to the tested training budget and data mixture.
- **Probe the readout.** In late SymA, a weak correct-value logit preference appeared just after the key and faded through the two long queries. Post-block activation swaps at the key or across the whole query had little effect on the final preference on those forms. The exact `key =` control showed a much stronger response at the final query position. These interventions measure the effect of replacing selected activations. The location and form of any internal representation remain open.
- **Repeat a known key.** Appending the correct `key =` to the long query increased paired accuracy on fresh tables. Supplying a different key drove original-query pair accuracy to zero in all three tested models. The experimenter supplied the key, so the result measures the effect of a retrieval cue under known-key conditions.

## Dialogue fine-tuning

We gave the 1.30B Base and SymA checkpoints the same training examples, order, and assistant-token objective. After SFT, SymA answered 18 of 64 local English instruction items exactly and Base answered 2. Base answered 2 of 80 GSM8K items exactly, and SymA answered none. On the restricted Python tasks Base passed 48 of 64 and SymA passed 45. Both scored zero on the 16 tasks from unseen expression families. Both also had higher language-modeling NLL after SFT.

The dialogue pilot provides preliminary evidence for improved instruction following in this specific prompt format. The ordinary language checkpoints give the lower NLL. The results leave broader dialogue quality, mathematical reasoning, code generalization, and training-data overlap unresolved.

## 2026-12-04 update

This update adds five kinds of evidence: a matched-parameter GQA-7 comparison, four long-context retrieval gates, a
frozen H1 routing screen, a second dialogue SFT pilot, and the 30M Base preparation. It also records an unverified
Ordered Windows result. The detailed tables, status labels and source hashes are in
[RESULTS_2026-12-04.md](RESULTS_2026-12-04.md); the number-to-file mapping is in [PROVENANCE.md](PROVENANCE.md).
The 2026-11-27 findings above are unchanged.

### GQA-7: a matched-parameter depth/width alternative

GQA-7 is a seven-layer model with d_ff 832 and two KV heads, matched to Base within +25,472 parameters. Both arms
received 435,027,968 targets at a 32,768-token global batch on seed 1. Full-validation macro NLL was 2.77517 for
GQA-7 and 2.78254 for Base, a difference of **−0.00738**. The 200-window validation gave −0.00676.

The held-out comparison was mixed. Length-normalized ARC-Easy rose by 1.42 pp (exact McNemar p = 0.0741), HellaSwag
by 0.22 pp (p = 0.4498), MathQA by 0.38 pp (p = 0.4881) and SciQ without support by 0.67 pp (p = 0.6683); SciQ fell by
0.94 pp (p = 0.5154). Raw accuracy changed sign on three rows relative to normalized accuracy, so the two scoring
rules must be reported separately.

GQA-7 trained at 32,280 tok/s against 36,904 for Base, a **12.5% slowdown**. The comparison is equal-token, not
equal-compute, and it changes depth and FFN width together with the KV-head count. It is one seed. The result is a
practical tradeoff worth a second seed, not a claim that GQA-7 is the better architecture. The 30M plan keeps plain
576 × 9 Base as the control and treats GQA-7 as a reference.

### Long-context retrieval: four negative gates

The gates used the frozen **B_d435** Base checkpoint (step 6,638, SHA-256
`1995d626a7027e296d6bc85409507c34c5e516690a0560566f044731abc333f5`), trained at 1,024 tokens and evaluated locally
at 2K. They added deleted-fact, distant-fact, wrong-value, query-key, name-swap, order-swap and format controls.

- **Gate 0.** On cal2, Binding solved 21/64 exact pairs at 2K near (56.2% individual) and Code 5/64 (16.4%). Both
  families scored 0/64 with a distant or deleted fact. The endpoint stayed sealed.
- **Gate 0.1.** On 128 fresh pairs per family, Binding solved 6/128 exact pairs by choice and 0/128 by free
  generation; Code solved 50/128 by choice and 7/128 free. Code L1 (variable retrieval) passed choice qualification
  (43/43 short, 39/43 at 2K) but only 4/43 free pairs at 2K. A prior-adjusted score recovered 99/128 Binding and
  122/128 Code pairs, but it needs a matched no-fact input.
- **Gate 0.2.** On an independent 256-pair endpoint, candidate choice solved 32/256 pairs at 2K (12.5%) and free
  generation 17/256 (6.6%). The name-by-binding interaction was +0.207 nat short and +0.050 nat at 2K, but only
  2/256 documents produced four correct choices across both names and both worlds.
- **Gate 0.3.** On independent 256-pair endpoints per format, 2K choice solved 29/256 Python, 33/256 Russian phrase
  and 17/256 arrow pairs; strict free generation solved 8, 0 and 5. No format produced a document with all eight
  crossed name/order/world choices correct. On the short arrow input the first-record heuristic scored 89.7% and the
  last-record heuristic 10.4%.

The gates are **negative** for raw retrieval and free generation. The model does show a reproducible sensitivity to
the requested name, but the absolute accuracy stays near positional and frequency baselines. The result is about one
frozen checkpoint trained at 1,024 tokens; it does not measure SymA, a long-context-trained model, or the effect of
more training. Code L1 is the only slice that passed choice qualification, and it still needs a key-versus-recency
control before it can support a D1/D2 decision.

### H1: a negative frozen routing screen

H1 routing was inserted into block 4 of the frozen 10M Base; the model was not trained with routing. At 16K, H1
reached NLL 3.51927, against 3.50875 for the local-window control and 3.98742 for dense attention. Its remote cohort
recall was **1.98%**, against 2.54% for flat page scoring and 24.03% for the teacher-mass oracle. Prefill throughput
was 4,556 tok/s against 49,929 for dense, and decode was 13.55 against 63.31 tok/s.

The screen is **NO-GO for H1 30M training**. It measures a frozen model plus an inserted operator, not a trained H1,
and it uses 12 validation documents on one local GPU.

### Ordered Windows v17: unverified

The owner reported macro NLL of about 2.782 for Base, 2.848 for OW-Signed and 2.861 for OW-Symmetric, plus about a
17.5% faster Signed generation. No endpoint readback or trained OW weights were available locally. The two-step smoke
is not a trained result. These figures are **unverified** and are not used in the 30M control.

### Dialogue SFT v1.2: a preliminary negative

Both 1.30B parents received 4,000 examples for 250 updates (121,341 assistant-plus-EOS targets per arm, 512-token
cap). The v1 pilot used 1,536 examples and 96 updates, so the two runs differ in data, exposure and hardware.

The v1.2 checkpoints scored **0/64** on the original restricted Python suite for both arms, against 48/64 for Base v1
and 45/64 for SymA v1. They also scored zero on fresh GSM8K, BoolQ and restricted MBPP. Language macro NLL rose by
0.1554 for Base and 0.1777 for SymA, while assistant-token NLL on the archive validation split fell sharply. A
repeated-exposure diagnostic reproduced 109/128 complete targets for Base and 115/128 for SymA, which is evidence of
memorization rather than one-epoch generalization. A controlled SymA A/B/E comparison reproduced the v1 code result
in arm A (45/64) but not in arms B and E (0/64 each), showing that the code result is sensitive to the training
mixture.

The v1.2 result is **preliminary and negative for transfer**. It is confounded with v1 by data, exposure and hardware;
it does not isolate an architecture effect and provides no evidence of a general winner.

### 30M Base preparation

The selected geometry is 576 × 9 with 31,862,592 non-embedding and 50,294,592 total parameters. The plan uses a
paired LR pilot and three main chunks ending at 1,599,995,904 targets. A CPU replay of the seed-1 loader counted
1,171,559,244 distinct target positions and 428,436,660 repeated exposures at that endpoint; stream coverage was
45.39% web, 53.15% code and 51.29% math. A 12-step local RTX 2050 smoke trained both the selected geometry and a
512 × 12 reference. No 30M training run has started and no S3 gate exists. The 23.5–29.7 session-hour estimate for the
pilot plus main run is an estimate, not a measurement.

### What changed in the overall picture

The 2026-11-27 language-modeling gap remains the strongest positive signal for SymA, and it is still one seed. The
2026-12-04 results do not strengthen the architecture claim: GQA-7 is a side alternative with a small NLL gain and a
speed cost, the long-context and H1 screens are negative, SFT v1.2 is negative and confounded, Ordered Windows is
unverified, and the 30M stage has no result. The two decisive next steps are a second paired seed at 1.30B and the
30M program gate.
