# 01 — Existing architectures and project evidence

Date of this audit: 2026-12-10. Sources are local files only. `HANDOFF.md` is dated
2026-11-23 and is stale where it conflicts with later entries in `docs/decisions.md`
(HANDOFF itself states: if a file and this text disagree, the file wins).

## 1. What Palimpsa is today

Decoder-only causal LM, pre-norm RMSNorm, QK-norm, grouped-query attention
(head_dim 64), SwiGLU MLP, tied embeddings, 32k byte-level BPE, sequence 1024,
documents separated by EOS (`HANDOFF.md` §2). The research question of the existing
program is whether **symbolic addressing inside softmax attention (SymA)** beats a
Llama-style Base at equal tokens.

SymA attention logit for query `t`, key `j ≤ t`, head `h`:

```
s[h,t,j] = q·k / 8 + b[h, bucket(ℓ(t,j))] + (F[h,t] − F[h,j])
```

- `ℓ(t,j)`: length of the longest common suffix of `x[..t]` and `x[..j−1]`, cap 16,
  never across a document boundary (`palimpsa/symbolic.py`). 8 buckets per head,
  bucket 0 fixed at 0.
- `F`: cumulative sum of log-sigmoid forget gates, one per head/token (FoX);
  half-lives initialised log-spaced over 4..4096 tokens.

| Variant (`--variant`) | Runs | RoPE | Forget (FoX) | ℓ bias |
|---|---|:-:|:-:|:-:|
| `base` | B_* | yes | – | – |
| `symA` | S_* | – | yes | yes |
| `fox` | A1 | – | yes | – |
| `symA_rope` | A2 | yes | yes | yes |
| `ell_rope` | A3 | yes | – | yes |

Clean contrasts: ℓ without RoPE = SymA − A1; ℓ with RoPE = A3 − Base;
cost of dropping RoPE = SymA − A2. A4 (gated residual) and A5 (gated attention
output) exist in code, were not run in the program (`HANDOFF.md` §2).

Ladder (`palimpsa/model.py: LADDER`, d_model, layers; heads = d/64):

| Nominal | d, layers | Parameters |
|---|---|---|
| 1M | 192, 3 | not recorded in HANDOFF |
| 10M | 384, 6 | Base total 21,730,944 (tied embedding 32,000×384 = 12,288,000; non-embedding ≈9.44M); SymA 21,745,056 (+14,112) |
| 30M | 576, 9 | total 50,294,592; non-embedding 31,862,592 (`docs/decisions.md` 2026-12-01) |
| 100M | 768, 12 | geometry recorded; parameter count not stated in HANDOFF — recompute from code before any 100M plan |

Training protocol for all S2 runs (fixed, `docs/s2_plan.md`, HANDOFF §3): AdamW
(0.9, 0.95), wd 0.1, clip 1.0, z-loss 1e-4, fp16 autocast + GradScaler, global batch
65,536 tokens (64×1024, micro-batch 16, accumulation 4), mix web/code/math 60/25/15,
WSD schedule, constant LR 3e-3 both arms. Data order is a function of
(seed, step, micro index, micro size) — **changing micro-batch changes data order**;
16 must be kept for any run compared with Kaggle runs. Validation: 1,953 windows ×
1024 per domain, macro = mean of the three domains.

## 2. Measured endpoints (all one training seed unless stated)

Every number below is from the cited file.

| Endpoint | Result | Source |
|---|---|---|
| D/N 20 (0.435B tok), macro NLL | Base 2.7309 · A1 2.7255 · A3 2.7124 · SymA 2.7081 · A2 2.6967 | `runs/kaggle/s2_2/summary_s2-2.json`, `s2_3a`, `s2_3b` via HANDOFF §5; G2a Δ = −0.0228, G2b passed |
| D/N 60 (1.30B tok, step 19836), macro NLL | Base (B_1300) 2.612190 · SymA (S_1300) 2.590697; Δ_macro = −0.021493 (web −0.015159, code −0.026866, math −0.022455); r10 = 0.9418; G2c verdict `continue` | `runs/kaggle/s2_4/summary_s2-4.json` lines 123–129, 155–162, 258–293 |
| Training speed, T4 median tok/s | 10M: Base 37,743 / SymA 32,680 (S2-2); S2-4 long runs: B_long_b 36,887 / S_long_b 33,202; 30M probe: Base 23,199 / SymA 18,679 | HANDOFF §5; `summary_s2-4.json` lines 119, 151 |
| Peak allocated | 10M T4: Base 6.12 GiB, SymA 6.34 GiB | `summary_s2-4.json` lines 120, 152 |
| GQA-7 (7-layer GQA, 435M tok/arm) | Full-eval macro Δ (GQA-7 − Base) = −0.00738 nat; median speed 32,280 vs 36,904 tok/s (−12.53%); both 6.12 GiB peak; one seed, equal tokens not equal time | `docs/decisions.md` 2026-11-30 (§ Kaggle evaluation of v16); arithmetic in `docs/architecture_discovery/02_RESEARCH_FINDINGS.md` |
| Zero-shot suites at 1.30B | Mixed signs across 10 tasks, several within noise (e.g. ARC-Easy 42.59/44.02, HellaSwag 26.87/26.71, SciQ 70.20/72.60 Base/SymA) | `runs/local_10m/1300_bench/summary.json`; `docs/decisions.md` 2026-11-24 |
| Exact binding (8-candidate paired swap, 1000 pairs) | At 435M: Base 10.9%, A1 18.7%, A3 35.1%, SymA 15.3%, A2 24.8% pair accuracy. Paraphrase mode: all at chance (12–14% individual vs 12.5% chance). At 1.30B: Base 5.8%, SymA 9.4% | `docs/decisions.md` 2026-11-23 entries; `runs/local_10m/binding_bench/final1300_summary.json` |

Reading of the S2 program: G0 passed, G1 passed with a caveat (Base did not learn
the 3-token MQAR, so the no-harm checks were uninformative and moved to 10M), G2a/G2b
passed, G2c returned `continue`. G3 (30M, 3 seeds) was **not** run; it needs a separate
«ок». None of this is multi-seed evidence.

## 3. Local findings that constrain any new architecture search

1. **ℓ is a literal-match cue, not semantic memory.** A3 depends on exact final-query
   token matches in tested templates; mixed-delimiter prompts collapse it
   (`runs/local_10m/binding_bench/format_transfer/summary.json`). Balanced
   format-training factorial: interaction +7.50 pp [5.95, 9.05] but absolute held-out
   A3 accuracy 5.10% vs Base 14.85% (`docs/decisions.md` 2026-11-25). SymA's binding
   advantage over Base at 435M is attributable to the A1/FoX configuration, not to ℓ
   (SymA − A1 = −3.40 pp, CI [−6.10, −0.60]).
2. **Teacher-forced NLL ≠ generated behaviour.** Paired dialogue SFT v1.2: held-out
   assistant NLL improved while strict greedy code/instruction transfer stayed at or
   near zero and language macro NLL worsened by +0.155/+0.178 (`runs/local_10m/paired_dialog_sft_v12/diagnostics/report.md`).
   Any candidate must pass free-generation and functional checks, not only NLL.
3. **Floors make benchmarks uninformative.** Long-context Gates 0/0.1/0.2/0.3 on frozen
   B_d435: near-evidence controls themselves failed qualification in several formats,
   so distant-evidence zeros could not decide D1/D2 (`docs/decisions.md` 2026-12-04).
   A synthetic test whose near control fails is INCONCLUSIVE, not a candidate FAIL.
4. **Equal tokens ≠ equal compute.** SymA ≈ 0.87× Base speed, GQA-7 ≈ 0.87× Base speed
   at equal tokens (§2). Every comparison needs an iso-token and an iso-FLOP/time arm.

## 4. Closed directions (scope-limited NO-GOs — do not re-run as-is)

| Direction | Verdict and scope | Source |
|---|---|---|
| Training-free depth recurrence (`blocks[2:4]`, T=2/3, frozen B_1300/S_1300) | NO-GO: macro ΔNLL +0.15…+0.69, all capabilities degraded, +33/+67% FLOPs. Scope: training-free only; trained recurrence untested | `docs/architecture_discovery/depth_recurrence/09_FINAL_VERDICT.md`; Kaggle v18 rerun identical to 6 decimals (`runs/kaggle/depth_recurrence_v18_20261210/readback.json`) |
| Single-Source Constraint Repair (learned readers on frozen Base features) | NO-GO for the tested implementation: all four readers scored 0 on the two-answer dev endpoint; writer weights followed AdamW decay alone. Scope: this encoding/reader; alternative encodings inconclusive | `docs/decisions.md` 2026-12-05; `runs/constraint_repair_cpu_20261205/REPORT.md` |
| Ordered Windows (OW-Signed/OW-Symmetric blocks in v17) | Kept out of the 30M control; endpoint metrics/weights unavailable locally, only owner-reported macro ≈2.782/2.848/2.861 and a collision counterexample for the mixers | `docs/decisions.md` 2026-12-01; `docs/scale30m/ordered_windows.md` |
| Causal sparse-attention routing H1 (dyadic index, frozen block 4) | NO-GO for 30M training: at 16K retains 1.98% distant mass vs 24.03% oracle; 0/8 evidence pages | `docs/decisions.md` 2026-12-02; `runs/h1_20261202/comparison.csv` |
| Oracle repeat-key cue | Diagnostic only: experimenter supplies the key; not an autonomous mechanism | `docs/decisions.md` 2026-11-27; `runs/local_10m/query_bridge/` |

## 5. Existing synthetic infrastructure (reuse, do not rebuild)

- `palimpsa/synth.py` (S1, gate G1): `mqar` (1- and 3-token keys), `fuzzy3`
  (synonym-substituted query key), `trap` (COPY vs PREV flag), `copy`
  (48-token repeat after SEP). Alphabet/vocab constants in the file header.
- `scripts/bench_binding.py` + `bench_binding_formats.py`: paired-swap binding with
  exact/paraphrase modes, value remapping, delimiter/lexicon transfer cells,
  query-distance controls; paired bootstrap over whole pairs.
- Long-context Gate 0.x families (binding + scoped code), constraint-repair CPU
  families (register arithmetic, scoped assignments; oracle solver 384/384 on held-out
  consensus questions in `runs/constraint_repair_cpu_20261205/metrics.json`).
- Validation protocol: fixed windows per domain (`palimpsa/eval.py`), repetition
  check, local MC suite (`runs/local_10m/1300_bench/`).

Lessons already paid for and binding on §05 designs: (a) qualify near controls before
interpreting far zeros; (b) freeze generators and balance gold words per format cell
(the first format-training pilot had a slot-rotation confound); (c) intervals over
test items do not cover training-seed variance; (d) one seed cannot separate
architecture from seed luck.
