# 01_METHOD — Pure Training-Free Depth Recurrence

Status: method frozen before evaluation. Protocol sources: `runs/depth_recurrence/protocol.md`,
`runs/depth_recurrence/protocol.json`, `runs/depth_recurrence/criteria.json`,
`runs/depth_recurrence/hypothesis_and_falsification.md`.

## Question

Does re-applying the same central two-layer block of a trained transformer, with exactly the same
weights and no training, improve next-token prediction or downstream capability? This is
**pure weight-tied training-free recurrence**: no LoRA, no adapters, no learned bridges, no
checkpoint modification, no tokenizer change. It must not be conflated with looped *pretraining*
(e.g. Looped-Qwen, Huginn, Ouro) or with recurrence through trainable bridges.

Parameter efficiency is not compute efficiency: each extra pass executes two more blocks.

## Models (frozen experimental platform)

| Model | Variant | Path | Params | Step | Targets seen | Seed |
|---|---|---|---:|---:|---:|---:|
| `B_1300` | base | `runs/local_10m/B_1300/ckpt.pt` | 21,730,944 | 19,836 | 1,299,972,096 | 1 |
| `S_1300` | symA | `runs/local_10m/S_1300/ckpt.pt` | 21,745,056 | 19,836 | 1,299,972,096 | 1 |

Both are 6-layer, d_model 384, 6 heads, 2 KV heads, head_dim 64, d_ff 1024, context 1024,
32k byte-level BPE. Checkpoint SHA-256:
- `B_1300`: `3ae3cddb5d5f15c61ff02c8cabef783d05dc39349188f32ab2f1d7d69348094c`
- `S_1300`: `8fdeef879a65a99d7d380d1214b02c2adbd403a53608de29864396a6feeadc11`

The architecture audit found the decoder blocks are stored in `model.blocks` (nn.ModuleList of 6),
not `model.layers`; the central two-layer block is therefore `model.blocks[2:4]` (0-indexed).
No alternative block was substituted.

## Recurrence schedule

- `T=1`: `L0 L1 L2 L3 L4 L5` (6 executed blocks)
- `T=2`: `L0 L1 (L2 L3) (L2 L3) L4 L5` (8 executed blocks)
- `T=3`: `L0 L1 (L2 L3) (L2 L3) (L2 L3) L4 L5` (10 executed blocks)

Each pass calls the same physical `Block` instances; unique parameter tensors do not change.

## Evaluation

- **Primary metric:** next-token NLL on the verified validation splits
  `data/tokens/{web,code,math}/val.bin` + `val_offsets.npy`: first 1,953 non-overlapping windows of
  1024 per domain = 1,999,872 target tokens per domain (5,999,616 total). Document counts inside
  those windows: web 1,830, code 1,210, math 1,320 (4,360 total). Same windows, targets, context,
  masks, precision and batch for every `T`.
- **Statistics:** per-domain and macro NLL, delta vs `T=1`, stratified document-level paired
  bootstrap (token-weighted within domain), 10,000 replicates, seed 20261206 fixed in advance.
  1,953 windows are NOT independent training seeds: both models have a single training seed, so the
  bootstrap measures document-sampling uncertainty conditional on fixed weights.
- **Downstream:** cached multiple-choice sets (ARC-Easy, ARC-Challenge, HellaSwag, PIQA, MathQA,
  ArithMark-3) as teacher-forced candidate likelihood, labelled EXPLORATORY (previously used);
  LAMBADA free greedy generation (independent subset excludes indices 0..499 and 128 previously
  scored items) and 128 fresh Python execution tasks (`PY_EXEC_SEED=20261207`) as the independent
  confirmatory tasks. Teacher-forced accuracy is never presented as free-generation capability.
- **Performance:** FLOPs (analytic + dispatch counter), unique parameters, executed blocks,
  tokens/s, prefill and decode latency, peak VRAM; batch=1 latency and a batched throughput
  benchmark; warmup and ≥30 measurements, repeated in 3 independent processes; median and p95;
  precisions never mixed.

## Pre-registered success criteria (frozen; not changed after results)

For a `(model, T)` arm with `T in {2,3}` all three must hold simultaneously:
1. macro NLL improvement `-Δ_macro ≥ 0.005` nat/token;
2. lower bound of the paired 95% CI for improvement strictly above zero;
3. no domain worsens by more than `0.01` nat/token.

A capability claim additionally requires a significant positive result on independent
confirmatory downstream tasks after Holm-Bonferroni correction (family-wise α = 0.05).

Verdict: `GO` only if LM criteria and independent downstream criteria pass; `NO-GO` if neither
T=2 nor T=3 passes (including clear degradation or noise-level "NO CLEAR DIFFERENCE");
`INCONCLUSIVE` if correctness or integrity fails or required evaluations cannot be completed.

## Limitations frozen up front

1. Single training seed per model (seed 1); no training-seed variance is measured.
2. Stage-1 full-sequence inference without KV-cache; latency results describe that setting only.
3. The 10M-scale checkpoints are an experimental platform, not the future Palimpsa architecture.
