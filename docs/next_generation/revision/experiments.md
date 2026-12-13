# Economical experimental protocol

## What the existing checkpoints can measure

The benchmark calibration combines a blind-to-Cascade archive rescore and a new local inference probe. The archived examples were already scored by historical systems. Use them for development, profiling, and estimating uncertainty. Preserve an independent source/family split for eventual comparison. [Validation and source paths](validation.json) · [Reproduction](reproduction.md)

### Archived predictions

The rescore aligns gold labels and paired examples from Base and SymA at the final S2 endpoint. It reproduces the disagreement counts under each benchmark's archived primary scoring rule. For paired binary outcomes, use the observed discordant fraction `q=(n10+n01)/N` and the approximate iid detectable difference `(1.96+0.84) sqrt(q/N)` for two-sided 5% and 80% nominal power near the null. This is conditional on the two weights and those tasks. It excludes training-seed variance, clustering and correction for multiple comparisons, so the full task-family design needs a fresh power calculation.

| Archived slice | Items | Discordant | SymA minus Base, pp | Conditional detectable difference, pp |
|---|---:|---:|---:|---:|
| HellaSwag, normalized | 10,042 | 755 | +0.11 | 0.77 |
| ARC-Easy, normalized | 2,376 | 323 | −0.04 | 2.12 |
| MathQA, normalized | 4,475 | 522 | −0.18 | 1.43 |
| ArithMark-3, normalized | 1,000 | 194 | −0.80 | 3.90 |
| SciQ, normalized | 1,000 | 109 | +3.10 | 2.92 |

The raw archive results quantify conditional resolution. HellaSwag can distinguish modest changes for these two checkpoints even though the observed difference is slight. ArithMark-3 cannot resolve a 2 pp effect reliably at its existing size given the observed discordance. Neither establishes generalizable capability or adequate room for a specific composition test. [Source predictions](../../../runs/local_10m/1300_bench/main.jsonl) · [Stored scoring rules](../../../runs/local_10m/1300_bench/paired_task_metrics.json)

On exact binding at the same S2 endpoint, the correct directional swap margin was positive on 883/1,000 Base and 962/1,000 SymA layouts, while both full candidate choices were right on 58/1,000 and 94/1,000. On paraphrases, directional counts were 538/1,000 and 559/1,000 and full pair recovery was 11/1,000 and 4/1,000. This is why the controlled margin and answer correctness are worth reporting together. Strict SFT generation has usable positive controls on practiced families, including executable code. Held-out families can be at floor despite lower reference-prefix NLL. Keep native choice, generated correctness, and SFT effects separate. [Binding logits](../../../runs/local_10m/binding_bench/final1300.jsonl) · [Native/SFT checkpoints](../../../runs/local_10m/paired_dialog_sft/full/report.md) · [SFT execution contrasts](../../../runs/local_10m/paired_dialog_sft_v12/controlled_ab/report.md)

### Local sensitivity probe

The local RTX 2050 scored four existing native checkpoints `B_d435`, `S_d435`, `B_1300`, and `S_1300` in FP32 inference. Two templates used a person-to-room assignment and a room-to-colour mapping, with 64 balanced four-choice layouts each. Both halves of a pair ask about the same person and swap their assigned room with the other person's. The room-to-colour table and question position stay fixed. Conditions include a neutral hint, a correct and incorrect room hint, removal of the named relation, a direct one-hop question, and a cloze control. The initial four conditions were scored first. The explicit one-hop and cloze controls were added afterward as exploratory diagnosis on the same layouts. Compose, correct-cue, and wrong-cue lengths match within each template. The explicit question, cloze, and relation removal change token lengths. The controlled experiment has small templates and no independent generalization corpus.

| Checkpoint | Compose, both correct | Direct room question | Correct hint | Cloze control |
|---|---:|---:|---:|---:|
| Base ~435M | 0/128 | 0/128 | 0/128 | 0/128 |
| SymA ~435M | 0/128 | 0/128 | 0/128 | 4/128 |
| Base ~1.30B | 0/128 | 0/128 | 2/128 | 2/128 |
| SymA ~1.30B | 0/128 | 0/128 | 0/128 | 0/128 |

Every checkpoint gave the same forced-choice token to both composed halves in at least 123/128 layouts. Candidate vocabulary and answer boundaries passed tokenizer checks. The neutral compose test is insensitive at this scale and the direct question offers no positive control. The S_d435 literal cloze produced a positive swap margin on 64/64 layouts in the office template, with 4/64 strict paired successes, and the effect did not carry to the tour template. The cloze is therefore an exact-format diagnostic. A failed direct cue can indicate a missed clue, weak first-hop retrieval or answer formatting. The failed calibration gives no localization to query direction. [All counts, hashes, and prompt lengths](validation.json)

## Gates

### Gate 0 · Calibrate locally on existing checkpoints

The present result closes the tested prompt families as primary evidence. Before any training request, build independently sourced task families with a useful skill range. Include natural text composition, small arithmetic or rule application with provided premises, pure function tasks scored with hidden tests, and simple verifiable instruction constraints. Use native evaluations appropriate to pretrained models and run only already-existing SFT checkpoints for prompt-contract calibration at this step. Use gold solvers and test harness fixtures to verify correctness.

For each proposed composition family, hold the tokenization and response contract fixed where possible. Include a single-hop foil, a genuine two-hop item, a direct question or valid intermediate oracle, an equally formatted wrong intermediate, and a no-evidence baseline. Verify the ordinary model can solve one-hop and oracle conditions above label and recency heuristics on development data. Require a positive paired improvement over the relevant null with a family- or source-clustered interval and room below ceiling. Confirm a reproducible gap when the intermediate must be recovered from evidence. Freeze families, prompts, candidate generation, and scoring before seeing the new arms. A literal-only positive control qualifies as a diagnostic. A strict syntax-only selector or chance-level native task does not qualify for the broad gate.

Keep broad validation NLL by domain, frequent/rare strata, and long-context-needed targets. Report generation parse/execute/functional-pass details with fixed output budgets. For code, use benign functions in the project's restricted scorer, capped time or steps and fixed test cases. Count parse and timeout failures in the denominator. Synthetic binding cannot be the promotion metric. If the suite only measures early language modeling, a proposal confined to loss and efficiency can be evaluated as such, with no composition claim. [Existing code scorer](../../../scripts/score_dialog_python.py)

### Gate 1 · Profile the cheapest matched comparison

After approval, profile Base and seven-layer GQA on local RTX 2050 with the shared train/eval implementation, then on Kaggle T4 only if needed and separately authorized. Time actual step and decode paths, measure effective slots/s and scored tokens/s, p95 prefill and cached decode, and memory peak. The contexts and batch sizes are in the [configuration](configurations.json). Run the same precision, backend selection policy and batches for every arm on a given device. A comparison with backend fallback or OOM needs a common working geometry. No timing projection from FLOPs is accepted for a launch decision.

Evaluate 10M first. The depth control uses additional KV memory and sequential normalization/FFN work. A cheap profile can falsify its latency target early, independent of quality. Compare throughput and p95 serving limits against Base on the same prompts. Use the project's preceding screening bounds of at least 0.80× Base throughput and at most 1.25× Base p95 TTFT/decode as outer limits until a deployment budget is specified. Passing them leaves the actual same-time quality comparison open. [Previous thresholds](../09_EXPERIMENTAL_ROADMAP.md)

### Gate 2 · One substantial single-seed screen, conditional

- Compare Base with the seven-layer plain GQA, one matched seed and a planned 435,027,968 slots per worker. Use 13,276 updates × 32,768 slots/update, the fixed tokenizer, the existing web/code/math mixture, legacy packed-stream support and a fixed 200-step warmup. Choose a micro-batch and accumulation that produce equal data order. Use the same AdamW, gradient clipping and CE + z-loss. Use the documented 3e-3 peak for the first paired trial. A dev-only 1.5e-3 trial is an equal opportunity if the initial choice fails stability. A change in LR or boundary requires equivalent controls before a comparison can be promoted. The new paired run is independently initialized. Historical checkpoints are calibration references. [Historical LR sweep](../../../runs/kaggle/s2_1/summary_s2-1.json) · [Schedule proposal](configurations.json)
- Keep records at 512 and 2,048 updates (16,777,216 and 67,108,864 slots). Read stability, utilization and learning-curve slope there. Keep them on the same training trajectory when feasible. Apply terminal linear decay over the final 15% of the planned endpoint. Check for both learning and enough scored targets at the screen. The 435M point is a project anchor, not an assurance of general capability. Escalating duration requires evidence on loss curves, task sensitivity and an updated cap.
- Equal slots with a terminal decay give the initial paired diagnostic. If outcomes merit replication, compare actual same-time endpoints on calibrated profiles and the same platform. With a common fixed warmup/stable schedule, branch the slower arm at the planned shorter endpoint's decay start and charge the terminal steps plus extra validation. Freeze the whole optimizer step count from measured runtime before reading that endpoint. If realized times differ by more than 5%, report the gap and leave the same-time quality comparison unresolved. Stable-phase checkpoints are informative for trends and carry a different schedule interpretation. Compare measured capped generation latency alongside training performance.
- Prioritize the simpler candidate if it wins at the funded budget or if a quality difference is too small for a useful distinction. Demonstration of a general advantage needs improvement across independent groups, not just NLL or the archive's exact binding. If scores are still insensitive at 435M and validation is informative, label the functional question unresolved and diagnose exposure, data or output contract before adding architectural arms.

### Gate 3 · One optional bridge comparison, then confirmation

If sensitive held-out cues indicate a remaining multi-step addressing opportunity after ordinary depth, compare **one-phase readout versus single-block direction-only Cascade**, same seed/manifest and an exposure comparable to Gate 2. Reuse Base and GQA-7 checkpoints as matched comparators only if geometry, training data, seed, objective and environment align. The two bridges share rank, placement and FFN budget, giving a direct test of the extra addressed read versus putting the same derived evidence into head outputs. Use donor swaps, wrong cues, zero-bridge interventions and the direction/scale factorial first. Treat them as mediation tests on existing weights. A fresh same-width no-bridge or local `Smooth(V_t)` training control becomes necessary only if the claim requires separating FFN allocation or past-content dependence and the interventions fail to isolate it. Budget and approve that branch separately.

The mechanism estimand is `(candidate−control)_two_hop − (candidate−control)_matched_one_hop`. Pair examples within source families. Measure conditioned address changes with host K/V fixed and the raw probe path still intact, and verify direction-only changes propagate to answer correctness. On capability claims also require generalization to independent natural test families across more than one task group. Use two new paired seeds for the selected candidate against the strongest frozen dense comparator where affordable. This yields a practical replication screen including the original pair, with selection for the first seed reported separately. Report per-seed deltas, intervals over task/source clusters conditional on weights, and how many endpoints were censored by serving caps. Two new seeds have limited power over training variability. Large family counts or small item-level p-values cannot remove that limitation.

Before opening holdout, fix the strongest control, practical difference and language noninferiority margins. A proposed target is ~2 pp macro gain only if the registered test can resolve it, with NLL degradation no greater than 0.010 nat/token macro and 0.020 in any domain (prior proposal). The study can establish a loss/latency improvement without making a claim about broad capabilities, provided the narrower claim and metrics are specified in advance. Require a gain at a comparable training **time** and under the same serving budget for adoption. Extra cloud and 30M/100M expansion are separate decisions. [Earlier comparison gates](../09_EXPERIMENTAL_ROADMAP.md)

## Cost envelope

Estimate from `sum_i D_i / (3,600 u_i)` GPU-hours at measured slots/s. Include staging, compilation, eval, retries and the terminal time-matched branch explicitly. For planning only, the rate below is Modal public list pricing verified 2026-11-30. T4 costs $0.000164/s. Add two physical CPU cores at $0.0000131/core/s and 8 GiB at $0.00000222/GiB/s for $0.748656/hour. The dollar columns add 30% scenario headroom. Fixed storage/egress and any extra experiment cost are not included in those columns. [Modal pricing](https://modal.com/pricing)

| Fresh 435M worker-equivalents | Total slots | GPU-hours before overhead at 20k slots/s | Scenario cost at 12k / 20k / 28k |
|---|---:|---:|---:|
| 2 · Base vs. GQA-7 initial | 870,055,936 | 12.08 | $19.60 / $11.76 / $8.40 |
| 4 · Add the conditional bridge pair | 1,740,111,872 | 24.17 | $39.20 / $23.52 / $16.80 |
| 6 · Two fresh dense pairs, or one fresh pair after the bridge screen | 2,610,167,808 | 36.25 | $58.80 / $35.28 / $25.20 |
| 8 · Both optional bridges and two fresh pairs | 3,480,223,744 | 48.34 | $78.41 / $47.04 / $33.60 |

The $8 first-stage Modal cap does not cover even the two-worker scenario in this range. Keep that cap for a later authorized profile, use Kaggle quota for matched runs if available, or defer. At 20k a pair can run on two T4s in one estimated 7.85-hour concurrent session with 30% headroom. Under the owner's updated quota policy this estimate requires roughly 7.85 available quota-hours if the archived one-clock accounting still applies. Actual throughput and session rules need to be confirmed at launch time. The $55 overall envelope cannot be treated as preapproved credit or as a guarantee of funding all arms. At 12k the eight-worker program exceeds it before additional scope. Use the measured rate/cap table to decide on the next complete pair and its controls. Project rules require a per-gate approval, per-launch time and cost, visible spend/remaining and an emergency stop. [Rules](../../../AGENTS.md) · [Historical quota assumptions](../../../HANDOFF.md) · [Cloud procedures](../../cloud_runbook.md)

This revision trained no model and used no cloud resources. The current composition calibration failed Gate 0 for the tested families. A new training request depends on replacing it with a qualified instrument or explicitly limiting the work to measurable loss and efficiency. [Validation](validation.json)
