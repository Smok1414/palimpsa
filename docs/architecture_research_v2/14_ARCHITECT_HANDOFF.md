# Architect handoff — evidence and search space, not a final design

Prepared 2026-11-29. Intended reader: a model or researcher developing new architecture hypotheses. This document condenses the audited evidence and mechanism notes in `01` and `03`–`12`; consult their linked papers, source artifacts and caveats for details. It is not a claim that every listed approach has been verified at Palimpsa scale, that this literature review is exhaustive, or that a proposed combination is novel. Reported numerical results below are from the specified project files; published-paper results are author claims unless independently identified.

## Problem and constraints

The objective is broader capability per parameter, token, training compute and inference budget: language understanding, novel-task generalization, programming, mathematics, instruction following, contextual learning and knowledge use. Language-model NLL is useful but is not a complete proxy. Separate causal architecture effects from data, tokenizer, objective, optimizer, and post-training changes; assess both knowledge use and manipulation.

Project context: PyTorch, nominal 10M/30M/100M ladder, local RTX 2050 (4 GB VRAM) and 16 GB host memory, Kaggle T4, and potentially Modal subject to prior approval; approximately $55 overall cloud budget as stated in the research brief. These are resource constraints, not evidence that a proposed model fits or that a provider price is current. The separately approved S2 plan and its access/gate restrictions remain binding. Any paid/quota launch needs its own user approval with a measured hours/cost estimate; do not modify the approved S2-4 plan or use credentials. No architecture proposal in this file authorizes a run.

`palimpsa/model.py` defines widths and layer counts of the ladder. Its nominal 10M Base has 21,730,944 unique total parameters including a 32,000×384 = 12,288,000 tied embedding matrix, hence 9,442,944 non-embedding parameters; SymA has 21,745,056 total (`HANDOFF.md`, `01_PALIMPSA_EXPERIMENT_AUDIT.md`). These are architectural scale labels, not equivalent total parameter counts. Count input/output tied embeddings once as unique storage but include full vocabulary projection in execution. Report unique total, non-embedding, active unique parameters and repeated operations separately; sparse experts require resident optimizer and inactive weights as well.

## Existing mechanism and factorial contrasts

Common backbone: decoder-only causal GQA, pre-RMSNorm, QK normalization, SwiGLU, tied vocabulary embedding. For causal key `j ≤ t` and head h the SymA score is

```
s[h,t,j] = q[h,t] · k[h,j] / sqrt(d_head)
           + b[h, bucket(ell(t,j))] + F[h,t] - F[h,j]
F[h,t]   = sum_{i<=t} log sigmoid(w_h · a_i + c_h)
```

`ell(t,j)` is the capped longest exact token-ID suffix shared by the prefix ending at t and the earlier prefix ending just **before** j; j addresses the continuation after that earlier suffix. It cannot cross document boundaries. The no-match bucket is fixed at zero; other bucket biases are learned by head. See `palimpsa/symbolic.py` and `palimpsa/model.py`. The implementation builds a dense match index and per-head attention bias; few learned parameters do not mean cheap execution. Local precision, causal masks and kernel backward are part of the mechanism.

| Configuration | RoPE | input-dependent forget bias | exact suffix ℓ |
|---|---|---|---|
| Base | yes | no | no |
| A1/FoX | no | yes | no |
| SymA | no | yes | yes |
| A3 | yes | no | yes |
| A2 | yes | yes | yes |

A3−Base tests ℓ in the RoPE/no-forget setting; SymA−A1 tests it in the no-RoPE/forget setting. Base−SymA changes all three and cannot isolate any one. Disabling ℓ at inference in a model trained with it is a causal intervention on that model, not a retrained no-ℓ control. A4 gated residual and A5 attention output gate exist as code candidates, not as confirmed trained advances (`palimpsa/model.py`, `docs/decisions.md`). The output gate scales an attention result after SDPA; FoX changes relative scores before normalization.

S2 uses shared data ordering when seed, step and micro-batch geometry match: web/code/math mix 60/25/15, sequence 1024 and micro-batch 16, with the exact settings in `docs/s2_plan.md`. `palimpsa/loader.py` makes data order depend on micro-batch size. Preserve it for historical comparisons; new independent paired studies can choose another geometry only if all arms match. Decay branches share earlier checkpoints and are not independent seeds. Look at equal-token, equal-compute and equal-wall-time frontiers separately.

## What Palimpsa actually demonstrated

- In one-seed early S2, macro NLL for Base/A1/A3/SymA/A2 was 2.73089/2.72554/2.71245/2.70807/2.69667 at about 435M tokens (`runs/kaggle/s2_2/summary_s2-2.json`, `runs/kaggle/s2_3a/summary_s2-3a.json`, `runs/kaggle/s2_3b/summary_s2-3b.json`). Both targeted ℓ contrasts favor ℓ in this NLL setting, but A2's observed rank is not established across independent seeds. At approximately 1.30B tokens Base/SymA macro was 2.61219/2.59070 (`runs/kaggle/s2_4/summary_s2-4.json`). Gate G2c returned `continue` under the approved decision rule; this is not G3 confirmation or authorization for another run.
- In the measured early long-run T4 segment Base/SymA median throughput was 37,743/32,680 tokens/s, i.e. SymA about 0.866× Base (32,680 ÷ 37,743); peak allocations were 6.12/6.34 GiB (`runs/kaggle/s2_2/summary_s2-2.json`). These are implementation- and setting-specific and cannot be transplanted to other GPUs or architectures. Equal data is not equal compute.
- Matched-endpoint broad zero-shot candidate-choice results have mixed signs and can change with scoring normalization; there is no robust general capability winner (`runs/local_10m/1300_bench/summary.json`). One training seed, possible contamination, prompt sensitivity and finite test sets remain. Earlier different-step checkpoint comparisons cannot isolate architecture.
- On an eight-candidate paired exact-binding task at the early checkpoint Base/A1/A3/SymA scored 10.9/18.7/35.1/15.3%; A2 scored 24.8% in a later evaluation of the same configuration (`runs/local_10m/binding_bench/rope_ell_summary.json`, `rope_ell_a2_summary.json`). Format and RoPE/forget interactions are substantive; ℓ is not uniformly helpful. At the final endpoint Base/SymA exact pair score was 5.8/9.4%, and paraphrase 1.1/0.4% (`runs/local_10m/binding_bench/final1300_summary.json`). Those are narrow candidate-selection results, not evidence of global reasoning competence. Intervals over paired items do not estimate training-seed variability.
- Crossed delimiter/lexicon tests and a query-row ablation show A3's reliance on exact matches in the tested templates (`runs/local_10m/binding_bench/format_transfer/summary.json`). The balanced format-training factorial shows a positive interaction but not generally good absolute A3 performance (`runs/local_10m/binding_bench/format_training_factorial/summary.json`). Suffix-logit decay and residual patch results are localized diagnostics, not proof that hidden information is absent (`runs/local_10m/query_suffix_probe/`, `runs/local_10m/query_residual_group_patch/full/`). A repeat-key cue supplied by the experimenter is an oracle, not an autonomous solution (`runs/local_10m/query_bridge/`).
- SFT v1.2 improved held-out-family teacher-forced assistant NLL while ordinary-language NLL worsened and strict greedy transfer was weak (`runs/local_10m/paired_dialog_sft_v12/diagnostics/report.md`, `v14_console_results.md`). Controlled A/B/E functional execution confirms a drop on the original code suite for those conditions, yet A/B differ in data and padded computation; B/E share IDs and differ in category weighting (`runs/local_10m/paired_dialog_sft_v12/controlled_ab/report.md`). Do not infer a single cause or universal code regression. These findings make free generation, execution and format-contract checks necessary alongside NLL.

## Cost model for selecting mechanisms

Let T be context length, d model width, f feed-forward width, H query heads, G KV heads, h head width, r feature/state width, v value width, R loop count and V vocabulary size. Orders below describe one layer and omit batch, precision and projection constants; actual peak depends on the PyTorch path and fused kernels.

- Dense attention arithmetic: O(T d² + T d f + T² Hh). Materialized scores require O(H T²) elements, whereas fused tiled kernels may avoid storing scores without eliminating quadratic arithmetic. GQA reduces K/V projections and ideally cache to O(T G h) per layer; it does not reduce the number of query-head attention interactions. `palimpsa/model.py` expands grouped KV via `repeat_interleave` before SDPA, so measure the realized path.
- A tied V×d embedding costs Vd unique parameters. Factorization V×r and r×d costs Vr+rd; an output factorization changes the vocabulary projection too. It can limit representational rank, and changing d to reinvest savings changes compute. For a rank-128 *illustration*, `07_PARAMETER_EFFICIENCY.md` calculates 4,145,152 weights vs 12,288,000, excluding extra layers/bias and without a quality or runtime claim.
- A fixed recurrent associative state S of shape r×v has O(rv) state and update/read work per token, excluding projections; finite capacity, collisions and training activation storage are separate concerns. It is not guaranteed cheaper for short T or without optimized scan kernels.
- Repeating a shared block R times retains one weight set but generally multiplies that part's computation by R. Backprop can require O(RTd) activation storage without recomputation, and causal generation can require distinct per-depth KV caches. Test-time loops are paid compute even if unique parameters stay fixed.
- Sparse MoE has total expert weights roughly E×M but active per token roughly k×M plus routing. Both weights and optimizer state reside somewhere; dispatch, imbalance, padding and small matrix kernels can dominate a single GPU. Indexing, latency, memory bandwidth and index construction also count for external retrieval or hashed tables.
- Full training accounting includes all forward/backward passes, recomputation, hyperparameter search, evaluation, failed/OOM jobs, staging, peak allocated/reserved VRAM, host RAM and actual kernel selection. Quota-hour and dollar estimates require current prices and measured throughput; do not infer affordability from parameter count.

## Evidence map and design dimensions

These are **hypothesis inputs**, not component prescriptions. Sources and detailed equations are in `03`–`08`.

| Family | Mechanism and potential | Principal limitation / relevance |
|---|---|---|
| GQA, RoPE, QK norm, SwiGLU | Strong existing baseline; GQA shares KV across query heads | Already implemented; improvements cannot be credited for reintroducing them |
| ℓ / FoX | Exact token continuation cue / data-dependent forgetting inside logits | Strong format interaction, dense bias cost and one-seed evidence; ℓ is addressing bias, not standalone knowledge store |
| Output gating, differential attention | Scales attention output / subtracts two attention distributions | Different from FoX; author reports on larger models; added gate/maps and kernels must be measured |
| Sparse/local attention | Fewer interactions with local windows and possibly global positions | Need actual sparse kernels; remote binding may be lost; masked dense computation can remain dense |
| Linear, delta-rule or SSM/RNN | Sequence state with bounded recurrent decode memory | Compression/interference, precision, resets, scan implementation; [matched-data 8B study](https://arxiv.org/abs/2406.07887) finds pure SSM weakness on copying and ICL, hybrid helps there; not tiny-scale proof |
| Hybrid attention plus local or recurrent mixer | Direct contextual retrieval plus cheaper local aggregation | Existing literature includes [Zoology](https://arxiv.org/abs/2312.04927), Griffin and LFM2; complementarity and T4 speed remain empirical |
| Shared block / adaptive depth | Greater possible effective depth at fixed unique block weights | Sequential compute, activation/KV costs, causality; ACT's own paper reports limited LM gains and MoD's top-k training routing needs a causal generation proxy |
| Structured iterative solvers / latent thoughts | HRM/TRM refine task-specific solution states; Coconut uses continuous feedback | Puzzle performance is not general text LM evidence; independent HRM analyses challenge necessity of hierarchy; curriculum and inference compute matter |
| Exact/semantic retrieval / associative memory | Distinguish current-context access, persistent store and updating facts | Wrong entity, collisions, capacity, stale knowledge, query mismatch, privacy and test contamination; access to external bytes is additional capacity |
| Neural memory, TTT | Update temporary model-like state from the current stream | Per-request state, gradient/update cost, stability, limited small-scale evidence and careful reset are essential |
| Factorized embedding / low-rank / quantization | Reallocate or compress storage | May hurt rare/code tokens; theoretical FLOP or bit reductions need matching kernels; optimizer and activations may dominate |
| MoE / hashed static memory | Sparse per-token activation of larger stored capacity | More total storage and imbalance/bandwidth; Engram's 27B MoE results cannot be extrapolated to a tiny dense model |
| Data, tokenizer, objective, SFT | May alter useful task abilities without architecture change | Equal tokens do not mean equal bytes/data information; NLL versus generated behavior and pretraining retention must be measured |

## Combinations and critical counterfactuals

1. **Exact lexical cue plus learned context routing.** ℓ may help locate a repeated local pattern, while a learned representation may preserve a query through intervening text. It can also reinforce a punctuation shortcut or duplicate ordinary attention. Four arms: baseline, ℓ alone, route alone, both. Cross delimiter, lexical remapping, key similarity, query distance, paraphrase and answer position; include no-table controls, full-vocabulary generation, and intervention *and* retrained ablations. Earlier work on induction heads and content addressing means novelty is unverified.
2. **Output gate plus ℓ or FoX.** The former affects attention output, the latter score probabilities; they might be complementary or jointly suppress useful context. Use matched total params, matched wall-time frontier, and inspect gate distributions. The existing A5 implementation is an untrained candidate, not a result.
3. **Shared computational depth with a stable retrieval path.** An extra pass may refine a query but may repeat the same shortcut and increase KV/activation cost. Compare tied depth against untied equal-compute and equal-parameter controls, and vary ℓ placement or removal. Check streaming/cached versus full causal logits at all positions. Loop count is an inference-budget variable; do not compare free extra passes with a single-pass baseline.
4. **Compact state plus occasional full attention.** State may summarize local regularities; attention preserves explicit content access. Previously published hybrid families establish the broad idea; a contribution would need a specific new test or mechanism. Check selective overwrite, rebinding, delayed facts, document reset and actual kernels. No assumption that this is faster at project context length.
5. **Factorized embedding with reinvested decoder capacity.** Run both fixed-total and fixed-decoder comparisons and assess rare/code tokens, bytes per token and representational rank; compare actual FLOPs and parameter storage. Existing ALBERT is prior art, so this is not itself novel.

No evidence currently establishes novelty of these combinations. Search literature and released code for the exact mechanism, update rule and experimental setting before making such a claim. The compatibility matrix in `09_MECHANISM_COMPATIBILITY.md` has more candidate interactions.

## Evaluation and selection protocol

Before training, freeze the estimand, data and model manifests, code revision, capability outcomes, primary and secondary endpoints, acceptable ordinary-language regression, compute cap, stopping rules and final holdouts. Start with CPU tests of causality, document/EOS boundaries, gradient accuracy, padding, chunking, stream/full-forward agreement, fp16 stability and checkpoint resume. Profile peak allocated/reserved memory, steady-state training throughput, prompt prefill and per-token decode including caches on actual permitted hardware. Use matched tokenizer, data, batch order, optimizer and tuning budget where appropriate; compare same processed tokens, same measured compute or time, and roughly matched unique parameter count as separate questions. Existing S2 micro-batch must remain unchanged when preserving its historical pairing.

A discovery screen on one seed cannot establish an architectural population effect. Confirm on independently trained paired seeds and new task families; item-bootstrap intervals measure examples conditional on those checkpoints. Bootstrap at the independent family/document level when variants share a source, and label exploratory multiplicity. Retain predictions, full prompts, frozen hashes and evaluator code. Check benchmark contamination, deduplicate memory indexes, and report task-by-task failures.

Use ordinary NLL by domain plus common-raw-text bits per byte if tokenizers differ; language understanding across prompt/scoring variants; executable code on unseen function families with an isolated harness; math answers with formatting and correctness separated; instruction behavior under diverse contracts; counterfactual in-context association with new identifiers, exact matches, paraphrases, suffix distances and distractors. Compare candidate likelihood and unconstrained generated output. No one synthetic benchmark, loss value or handpicked favorable generation is decisive. The concrete proposal, approval boundaries and staged protocol are in `12_EXPERIMENTAL_PROTOCOL.md`.

## Open issues before an architecture decision

- Replicate the main Base/SymA/A3 causal comparisons across training seeds; the existing paired data points do not supply seed uncertainty.
- Establish whether query-state persistence, attention routing, answer-head bias, training distribution, or interactions explain format dependence; current probes and interventions do not isolate all possible mechanisms.
- Independently recompute critical historical statistics and inspect complete configurations, code and dataset contamination; `01` is a source-based audit, not a full rerun.
- Check full-paper methods, code availability, independent replication and hardware conditions for each shortlisted mechanism, rather than extrapolating authors' billion-scale results. Some cells in `03`–`08` explicitly state that direct evidence is missing.
- Measure low-cost implementation feasibility and construct proper equal-compute controls before scaling; specialized scans, custom CUDA kernels and full neural-memory reproductions may exceed the budget.
- Preserve a final untouched task set, and decide which tradeoff is worth buying with measured runtime rather than declaring a winner from a loss-only ranking.

The next model should synthesize candidate designs and falsifiable predictions only after reading these constraints and source links. No final architecture is selected here.

## Fresh literature follow-up

The initial evidence map above omits subsequent targeted findings from the same review date. Before designing, also read `15_FRESH_HYBRIDS.md`, `16_FRESH_RECURRENT_DEPTH.md`, `17_FRESH_UNUSUAL_PROJECTS.md` and `18_EXACT_MATCH_AND_RECALL.md`. Strong prior art now includes query formation by a recurrent state before attention, layer-persistent latent states, KV replay, hard learned-code matching, and the **specific combination** of shared recurrent depth with factorized vocabulary maps in RecursiveGPT. Some are speculative preprints or substantially more expensive than Palimpsa. The LEMA comparison includes a near-scale negative result for replacement of softmax; its learned binary matching is different from project ℓ. The recall-training work warns that extra full/short context passes add computation, and improved teacher-forced recall may not transfer to free generation. Exact setups and source-level caveats are in the follow-up chapters.

The updated bibliography records another 18 distinct primary sources with selected sections or tables checked; the original numerical snapshot in `00` and `13` describes the earlier inventory. None of these studies is an independent Palimpsa replication or grants permission to train.
