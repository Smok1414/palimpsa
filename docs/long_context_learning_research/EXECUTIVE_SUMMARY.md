# Teach Dense Base to use a distant fact

Research decision, 2026-12-02. Start with a calibrated frozen readout, then compare two continuations of the **same historical Base 10M checkpoint**, at 1,024 and 2,048 targets per sequence. Give them the same new text and the same next-token objective. Change where attention can cross a chunk boundary. A fact more than 1,024 tokens away must change the generated answer on a held-out pair. Establish that at 2K before paying for 4K. Treat 8K and 16K as extrapolation diagnostics until each length passes its own behavioral gate. [Experiment plan](EXPERIMENT_PLAN.md) · [Decision rules](BENCHMARK_PROTOCOL.md)

## What the frozen experiment establishes

The archived intervention changes **block four of six**. The other five blocks retain unrestricted causal GQA, including in the arm called Local. The 12 document windows per length are nested within documents chosen to reach 16K. The checkpoint is B_d435, step 6,638, SHA-256 beginning `1995d626`. These are matched interventions on a single checkpoint, trained at 1K. [Raw validation rows](../../runs/h1_20261202/quality.jsonl) · [Runner](../../scripts/h1_frozen.py)

| Input targets | Dense NLL | Local in block 4 NLL | Local minus Dense, nat/target |
|---:|---:|---:|---:|
| 1,024 | 3.04041 | 3.04135 | +0.00094 |
| 4,096 | 3.22940 | 3.12924 | −0.10015 |
| 8,192 | 3.50680 | 3.25473 | −0.25206 |
| 16,384 | 3.98742 | 3.50875 | −0.47867 |

At 16K the fractions of remote mass retained were H1 1.98%, Flat 2.54%, and mass-oracle 24.03%, averaged over query heads with at least 0.10 distant mass. All three selected up to four remote pages. The oracle maximizes group teacher mass and still has NLL 3.64344. H1 hit zero evidence pages on both fact families. Its RTX 2050 prefill/decode throughputs were 4,556/13.6 tok/s against Dense 49,929/63.3. These are serving measurements. They support the existing H1 NO-GO and supply no long-training speed estimate. [Comparison](../../runs/h1_20261202/comparison.csv) · [Per-prompt facts](../../runs/h1_20261202/facts.jsonl) · [Timing rows](../../runs/h1_20261202/profile.jsonl)

Short Dense answered 7/8 access-code needles with evidence and 2/8 without, and 8/8 versus 4/8 on SciQ. I re-paired the long rows by (task, case, length) and compared argmax over the stored choice logits. On each of 4K, 8K and 16K, **zero of eight** predictions changed in each family. Scores still moved. For example, at 4K the average change in gold-minus-best-distractor margin was +0.0516 on SciQ. The original comparison inserts evidence into filler while retaining the same gold. The proposed test swaps the gold itself. Eight reused cases cannot establish a capacity ceiling or an absence of all context effects. [Raw logits and margins](../../runs/h1_20261202/facts.jsonl)

## What changes the priority

- **The model can learn a binding, and lose it on a different phrasing.** On the archived short binding pilot, Base matched-format training moved exact `==` pair success from 7.1% to 97.2%. Question-format success moved from 1.7% to 1.8%, and macro validation NLL rose from 2.77748 to 2.83137. Far-fact supervision needs an unseen practical task and ordinary-LM guardrails. [Factorial pilot](../../runs/local_10m/binding_bench/format_training_factorial/summary.json)
- **Long sequences are available locally.** Counting EOS-delimited training documents gives 46,975 web, 26,596 code and 13,076 math documents with at least 4,097 content tokens. Yet only 13.27%, 19.12%, and 20.09% of uniform starts respectively give an intact 4K training window. The existing sampler often puts unrelated documents in one row. A long-document stratum within each domain changes how often a distance is *available*. Its usefulness is a separate empirical question. [Counts, denominators and primary files](TRAINING_METHODS.md)
- **The first decision is affordable enough to isolate one variable.** The proposed screen is 16,777,216 new targets per arm. A sensitivity estimate gives 0.13–0.32 and 0.14–0.35 T4 worker-hours for 1K and 2K training respectively, before evaluation and startup. The microbatch differs from the historical timing reference. There is no measured long training rate. [Derivation and gate budgets](COMPUTATIONAL_COSTS.md)

Three directions merit experimental time, in order: document-aware Dense continuation, a small dose of counterfactual retrieval supervision, and fixed positional interpolation as a controlled alternative to native RoPE. Recurrent memory tokens are the first **memory challenger** once a capable dense teacher and a resource bottleneck exist. A positive result requires both members of a pair to follow the changed fact, practical transfer and acceptable short-context NLL. [Final recommendation](FINAL_RECOMMENDATION.md)

## Reading order

| Decision | Document |
|---|---|
| Which findings transfer from other models? | [Literature and method inventory](LITERATURE_REVIEW.md) |
| Which data and loss? | [Training methods](TRAINING_METHODS.md) |
| Which position mapping? | [Positional methods](POSITIONAL_METHODS.md) |
| Which state could carry an episode? | [Memory architectures](MEMORY_ARCHITECTURES.md) |
| What changes between 10M and 30M? | [Small-model analysis](SMALL_MODEL_ANALYSIS.md) |
| Which original ideas deserve a falsification test? | [Novel hypotheses](NOVEL_HYPOTHESES.md) |
| What fits and how much might it cost? | [Computational costs](COMPUTATIONAL_COSTS.md) |
| What would count as learning? | [Benchmark protocol](BENCHMARK_PROTOCOL.md) |
| Which arms, gates and budgets? | [Experiment plan](EXPERIMENT_PLAN.md) |
| What should happen next? | [Final recommendation](FINAL_RECOMMENDATION.md) |
