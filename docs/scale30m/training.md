# Palimpsa-30M Base training plan

## Select the existing ladder geometry

Use `--stage 30M --variant base --residual prenorm --attn-gate none`. Context 1,024 and vocabulary 32,000. Keep one tied input/output matrix, RoPE with base 10,000, QK RMSNorm, pre-RMSNorm, SwiGLU and plain causal SDPA. The shapes and depth-scaled residual output initialization match the repository. Vocabulary stays fixed for valid historical tokenizer comparisons and efficient reuse of the existing data. No attention change is needed for this control. [Model configuration](../../palimpsa/model.py)

| | Selected Base | Matched deeper Base, reference only |
|---|---:|---:|
| Width × layers | 576 × 9 | 512 × 12 |
| Q / KV heads, head dimension | 9 / 3, 64 | 8 / 2, 64 |
| SwiGLU inner width | 1,536 | 1,216 |
| Attention matrices | 7,962,624 | 7,864,320 |
| FFN matrices | 23,887,872 | 22,413,312 |
| Norm gains | 12,096 | 14,336 |
| Non-embedding parameters | **31,862,592** | 30,291,968 |
| Shared embedding/output matrix | 18,432,000 | 16,384,000 |
| Total | **50,294,592** | 46,675,968 |
| Useful training contractions at context 1,024 | 333.58 MFLOPs/target | 317.76 MFLOPs/target |

Per block, attention costs `2d(Q+K)h` weights, SwiGLU `3df`, block norm gains `2d+2h`, then final RMSNorm adds `d`. The selected trunk places about 75% of parameters in SwiGLU and 25% in attention. The vocabulary matrix accounts for 36.6% of the total and its output projection consumes 110.59 MFLOPs/target in the training proxy. The proxy is `6*(P_matrix + L*Q*h*(T+1))` with matrix forward and both adjoints, counting useful causal dot products. It excludes softmax, activation, normalization, cross-entropy, optimizer, tensor copies and backend tile overhead. At 1.6B targets this gives about `5.34e17` useful FLOPs. [Meta-device count and streams](../../runs/scale30m/local_20261201/summary.json) · [Existing compute audit](../next_computational_architecture/07_SCALING_AND_COMPUTATIONAL_COST.md)

The selected width is only 6.2% above 30M non-embedding. Cutting its FFN to hit exactly 30M would reduce the capacity of the largest component for a numerical label. The tested deeper reference lowers the matrix proxy by 4.7% but has 12 serial blocks and four queries per KV group. It needs its own quality and runtime comparison to displace the ladder. The prior 10M GQA-7 test observed a ~0.0074 nat full-validation improvement at equal tokens and materially slower training. That result establishes a practical depth/time tradeoff at 10M and supplies no measured 30M quality advantage. [GQA-7 training readback](../../runs/gqa7/t4_train_v16_readback.json) · [Full validation](../../runs/gqa7/t4_eval_v16_readback.json)

The latest S2-4 readback supersedes the pre-S2-4 handoff. It records `continue` for G2c and a SymA-minus-Base macro difference of −0.02149 at 1.3B targets on that schedule and validation protocol. Keep that result with the SymA series. This control plan uses the v17 batch contract and its own token budget and must reach its own approval gates. [S2-4 output](../../runs/kaggle/s2_4/summary_s2-4.json) · [Approved S2 plan](../s2_plan.md)

## Memory, profile and stability

- At microbatch 16 and 1,024, the FP16 vocabulary logits alone use 1,000 MiB. The current chunked CE keeps the full low-precision logits and computes normalization/backward in row chunks. About 0.75 GiB accounts for FP32 weights, gradients and two Adam moments at a gradient-bearing point, before mixed precision casts, activations, logits, optimizer temporaries and allocator variation. The compact FP16 serving KV payload is 6.75 MiB per 1,024-token request. Serving memory and training memory need separate reporting. [Loss and attention implementation](../../palimpsa/model.py) · [Cache accounting](../next_computational_architecture/07_SCALING_AND_COMPUTATIONAL_COST.md)
- Historical Kaggle T4 Base completed a 20-step probe at context 1,024, micro 16 and global batch 65,536. Post-warmup logged median was 23,199 targets/s, peak allocated 8.50 GiB, zero skips. That is evidence for the shape fitting on a 16 GB T4 under the tested stack. It leaves reserved and actual free memory, current kernel choice, and long-run stability to the live preflight. The implementation explicitly repeats KV heads for training SDPA. Use the actual repo path in preflight rather than extrapolating from theoretical compact GQA. [T4 30M log](../../runs/kaggle/s2_1/s2/speed30_base.log) · [NVIDIA T4 specification](https://www.nvidia.com/en-us/data-center/tesla-t4/) · [PyTorch SDPA documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- The bounded RTX 2050 profiles used real data, global 32,768 and micro 4. Logged median throughput on steps 4–12 was 9,858 vs 7,135 targets/s for ladder vs deeper, and 8,783 vs 7,459 in the reverse order. Training allocated peaks were about 3.09 vs 3.20–3.21 GiB, with zero skipped updates. The reverse run shared the machine with the test suite for part of the profile. The allocator reserved counters in the first run exceeded nominal device VRAM. Order and shared GPU pressure therefore prevent a controlled throughput claim. The local runs verify short training for both shapes. Their short warmup and endpoint are an accelerated smoke check. [First profile and resume](../../runs/scale30m/local_20261201/summary.json) · [Reverse-order logs](../../runs/scale30m/local_reverse_20261201/summary.json)
- The local split paths resumed from step 6, matched every subsequent logged LR and reached step 12. Max post-split logged loss gaps were 0.137 and 0.157 nat, with divergence before the checkpoints. The two uninterrupted runs differed by at most 0.147 nat over the same step range. The comparison confirms schedule and checkpoint wiring on RTX and leaves mixed-precision trajectory reproducibility open. For the current T4 image, compare two uninterrupted paths and one split path using a shared early prefix, verify optimizer/scaler and batch identities and compare resumed deviations with the uninterrupted repeat envelope. If the split consistently exceeds that envelope or the sample/order changes, stop before a main chunk. [First RTX metrics](../../runs/scale30m/local_20261201/ladder/metrics.jsonl) · [Reverse RTX metrics](../../runs/scale30m/local_reverse_20261201/ladder/metrics.jsonl) · [Repository CPU resume test](../../tests/test_t9_train.py)

## Data and token budget

Keep the v17-paired granularity for the historical comparison, including context 1,024, microbatch **16** and global batch **32,768** (accumulation **2**). Use matching seed 1 for the primary historical comparison and the same packed corpus, EOS convention and 60/25/15 web/code/math batch mix. Freeze token-file and tokenizer hashes. If the current T4 stack cannot fit the plan, decide the common fallback before committing the run. A different microbatch changes the historical data order. An independent matched 30M experiment can use a new common order under explicit approval. [Loader and sampling](../../palimpsa/loader.py) · [Pinned data verification](../../scripts/gqa7_pair.py)

The streams contain **2,447,499,553** train token positions. The loader draws independently started, overlapping windows with replacement. A CPU replay of the selected slices for the planned seed, rank and batch settings counted **1,171,559,244 distinct target positions** and **428,436,660 repeated target exposures** at the 1.6B endpoint. Domain coverage is 45.39% web, 53.15% code and 51.29% math. The first, second and third main chunks add about 479M, 384M and 309M distinct positions respectively. These are exact counts for the replayed draw order with the recorded NumPy version and local streams. The three train stream digests match the pinned data. Recompute at the actual stop steps with the run's NumPy version if the realized configuration changes. Track presented targets, previously unseen positions and repeated exposures separately. Distinct positions can still contain duplicate or near-duplicate text. [Replay output](../../runs/scale30m/coverage_seed1_20261202.json) · [Replay tool](../../scripts/scale30m_coverage.py) · [Dataset duplicate audit](../../data/tokens/pre_upload_report.json)

| Phase | End step | Total targets | Purpose |
|---|---:|---:|---|
| Paired LR pilot, each card | 2,048 | 67,108,864 | Compare peak 0.002 vs 0.003 at equal tokens and settings |
| Main chunk 1 | 16,276 | 533,331,968 | Single Base seed, stable stop and run audit |
| Main chunk 2 | 32,552 | 1,066,663,936 | Resume; retain pre-decay milestones, including the 0.8B state |
| Main chunk 3 | 48,828 | **1,599,995,904** | Final decayed Base endpoint |
| Optional extension, new branch | 73,242 | 2,399,993,856 | Only if data, evaluation slope, gate and quota justify another session |

At the planned endpoint, presented targets per non-embedding and per total parameter are about 50.2 and 31.8. This is a feasible initial control budget, with enough runway to improve on the 435M comparisons. It is not a claim about compute-optimal training or the endpoint reaching a functional benchmark. Record step 13,276 under the continuing schedule as a learning-curve reference at v17 exposure. A matched historical terminal comparison requires its own decay branch from at or before the v17 decay start and explicit approval. Earlier model quality at 0.8B can be measured on the continuing schedule, or on a separately decayed branch from step 20,751 if a comparable terminal endpoint is needed. [Budgets and current loader](../../runs/scale30m/local_20261201/summary.json) · [V17 decay contract](../../scripts/ow_kaggle.py)

## Optimizer and LR decision

AdamW β=(0.9, 0.95), eps 1e-8, weight decay 0.1 on the existing parameter groups. Use clip 1.0, z-loss 1e-4, FP16 autocast, FP32 parameters and GradScaler. Keep the Base init. Use the existing WSD step indexing. In the pilot freeze 200 warmup attempts and decay start 1,740 for both arms, with an endpoint at 2,048. This is 6.55M targets in warmup, half the warmup exposure of the earlier S2 LR sweep and the same as v17. Treat peak 0.002 as the conservative candidate suggested by inverse width scaling of the historical 10M 0.003 peak, `0.003*384/576=0.002`. This heuristic gives a pilot starting point. The previous sweep selected 0.003 at 10M with a different global batch, and the historical 30M probe touched that LR for only a few steps. The pilot measures the selection at the actual batch and warmup. [Historical sweep](../../runs/kaggle/s2_1/summary_s2-1.json) · [30M probe](../../runs/kaggle/s2_1/s2/speed30_base.log) · [V17 training arguments](../../scripts/gqa7_pair.py) · [Trainer](../../palimpsa/train.py)

Select the better decayed pilot NLL on the fixed dev validation slice if both runs are healthy. Use 0.002 for a gap smaller than 0.005 nat. Require finite losses and gradients, at most 1% skipped updates after warmup and recovery from any same-domain or moving-average NLL regressions. A repeated failure or unexplained divergence delays the main run. Allow 0.0015 as a newly approved fallback pilot if both candidates fail. Start the selected main arm fresh. Main LR rises linearly for 200 attempts, stays at the chosen peak through the stable phase, then decreases linearly from completed step 41,503 to the endpoint 48,828. The optimizer schedule uses zero-based step indexing, so the last scheduled update has a small positive LR. The endpoint implies 7,325 decay attempts. Keep states at steps 11,284, 13,276, 20,751, 24,414 and 41,503 for evaluation and optional branches. [Schedule code](../../palimpsa/train.py)

The pilot estimates a workable peak for the observed interval. Review pre-decay and post-decay curves for every domain, the trend of the last evaluation points, gradient norms and AMP skips before picking an arm. If the aggregate winner has a persistent late domain regression, record the pilot as inconclusive. Use the conservative healthy arm or specify a longer, separately approved comparison if the disagreement would change the decision. Keep the selected schedule fixed for the main run. If the longer trajectory later motivates a different schedule, retain the existing state and record the change as a separate branch from a verified checkpoint. [Evaluation gates](evaluation.md)

## Kaggle T4 ×2, quota and time

The current trainer uses one process per GPU. In the pilot, GPU 0 and GPU 1 each carry a full independent model. Use the second card during a main chunk for a bounded frozen evaluation or a separately approved independent seed. Two cards do not halve a single run's duration. Keep both jobs' clocks and evaluate under matched runtime conditions if timing matters.

Estimates use 18k–23k training targets/s per card. The upper speed is rounded from the historical 23,199. The lower is a planning allowance of about 22% for a different runtime and batch accumulation. Raw hours are `targets / targets_per_second / 3600`. Reserve another 10% raw time plus 0.35 h per pilot or main chunk for checkpointing, validation and IO. Queue time is external. There are 9 dev evals per pilot arm (5,529,600 validation targets) and 98 across the main chunks (60,211,200 validation targets) under the fixed cadence. Time one actual 200-window/domain dev pass in preflight and replace the allowance with measured train, eval and checkpoint terms before approving the next session. Full final evaluation has a separate measured budget. [Historical T4 Base probe](../../runs/kaggle/s2_1/s2/speed30_base.log) · [Budget verification](../../runs/scale30m/plan_checks_20261202.json)

| Work | Raw session/worker h | Planned session h | Paid credits |
|---|---:|---:|---:|
| Separately approved T4 preflight | short bounded profile | 0.25–0.50 allowance | $0 |
| Parallel LR pilot | 0.81–1.04 | about 1.2–1.5 | $0 |
| One 533M main chunk | 6.44–8.23 | about 7.4–9.4 | $0 |
| Main 1.6B, three chunks | 19.32–24.69 | about 22.3–28.2 | $0 |
| Pilot plus primary 1.6B | sum of rows | about 23.5–29.7 | $0 |
| Preflight, pilot and primary training | sum of rows | about 23.8–30.2 | $0 |
| Optional added 0.8B from stable 1.36B state | replays about 0.24B as well, 12.6–16.0 raw | at least two chunks, re-estimate | $0 |

Use a 10 h maximum wall budget per main chunk with the worker time limit set to 570 minutes. For the pilot propose a 1.75 h wall cap and a 90-minute worker limit, subject to the measured preflight and separate approval. Recheck the current session and quota limits before approval. V16's archived quota delta tracked wall clock with two T4s, while v17 reserved twice the planned wall hours conservatively. Until current accounting is verified, reserve **2 × approved cap** against displayed quota, or 20 h for a 10 h cap. Under verified wall-only counting, the requirement is 10 h for that cap. This conservative guard can force multiple quota weeks even though measured usage may follow wall time. Stop at the next clean checkpoint if the allotted time shrinks. [V16 quota readback](../../runs/gqa7/t4_train_v16_readback.json) · [V17 cap](../../runs/kaggle/ow_study_20261130/preflight.json)

## Execution and resume

The launcher commands below are Linux commands within the existing private committed notebook after separate approval. Package the project code privately in the cell with the existing verified bundle pattern, keep network off, use the existing pinned dataset and mount only the intended previous private notebook output. Use a separate output directory per worker and phase. Verify the six dataset hashes with `scripts.gqa7_pair.kaggle_data` and the tokenizer against the v17 digest. The preflight should confirm both devices, the SDPA backend, allocated/reserved peak below the live budget (start with a guard at 14.5 GiB reserved with sufficient actual free memory), finite gradients, no recurring OOM/AMP failures, and steady speed at the real microbatch. Bind the physical device through `CUDA_VISIBLE_DEVICES` and use `--device cuda` in the subprocess so AMP is enabled. [Existing launcher pattern](../../scripts/ow_kaggle.py) · [Existing bundle pattern](../../scripts/make_kaggle_bundle.py)

```bash
COMMON=(--stage 30M --variant base --seed 1 --seq-len 1024 --micro-batch 16
  --global-batch-tokens 32768 --warmup 200 --weight-decay 0.1 --clip 1.0
  --z-loss 1e-4 --device cuda --data "$DATA" --profile-telemetry --ckpt-minutes 30)

# LR pilots, run concurrently with distinct outputs under one approved session.
CUDA_VISIBLE_DEVICES=0 python -u -m palimpsa.train "${COMMON[@]}" --steps 2048 \
  --decay-start 1740 --lr 0.002 --eval-every 250 --eval-windows 200 \
  --max-minutes 90 --stop-file "$WORK/STOP" --out "$WORK/lr002" &
p0=$!
CUDA_VISIBLE_DEVICES=1 python -u -m palimpsa.train "${COMMON[@]}" --steps 2048 \
  --decay-start 1740 --lr 0.003 --eval-every 250 --eval-windows 200 \
  --max-minutes 90 --stop-file "$WORK/STOP" --out "$WORK/lr003" &
p1=$!
failed=0
wait "$p0" || failed=1
wait "$p1" || failed=1
test "$failed" -eq 0
```

The main run uses the chosen `LR` and `CHUNK_END` set to 16,276, 32,552 or 48,828 as appropriate. Supply `RESUME` as an empty Bash array for an explicitly fresh run, or as `(--resume "$PARENT/ckpt.pt")` after verifying the mounted parent. `WORK` and `OUT` are fresh private output folders. After a time limit, use the actual saved step in the manifest and continue to the same target step after approval. Omit `--stop-at` for the final chunk so the trainer reports `reason:"finished"` at the scheduled endpoint.

```bash
STOP_AT=()
if [ "$CHUNK_END" -lt 48828 ]; then STOP_AT=(--stop-at "$CHUNK_END"); fi
CUDA_VISIBLE_DEVICES=0 python -u -m palimpsa.train "${COMMON[@]}" \
  --steps 48828 --decay-start 41503 --lr "$LR" "${STOP_AT[@]}" \
  --keep-steps 11284,13276,20751,24414,41503 --eval-every 500 --eval-windows 200 \
  --max-minutes 570 --stop-file "$WORK/STOP" --out "$OUT" "${RESUME[@]}"
```

Before resuming, explicitly require the checkpoint to exist. The generic trainer otherwise can start fresh from an absent explicit path, and Base resume takes the geometry from the stored config. Verify SHA-256 and actual step, Base config, seed, sequence length, micro/global batch, LR/warmup/decay endpoint, data and tokenizer digests, optimizer and scaler presence, and strict SHA/code provenance. Refuse a step greater than or equal to the desired next chunk end. Check that the `start` event names the expected parent and step and that the first update log has the correct scheduled LR. Record per-chunk skip counts and sum them externally. The generic trainer resets its skip counter across processes. Its attempted-step counter advances for skipped AMP updates, so report presented targets and successful updates separately. A successful pilot requires `finished` at step 2,048 in both end events and the matching endpoint evals. Main chunks require the intended `stop_at` or `finished` reason and step. Failure reason and checkpoint/error state override shell exit status. Stop via `touch "$WORK/STOP"` or Kaggle **Stop Session**, preferring the cooperative flag for a final checkpoint. Fast aborts should only use the last verified periodic output. [Checkpoint and stop behavior](../../palimpsa/train.py) · [Verified carry implementation](../../scripts/kaggle_s2.py)

Store the checkpoint, hashes, log and metrics in the committed version. Carry the prior checkpoint and retained milestones by mounting the exact version outputs privately, with the parent hash recorded before continuing. The local full trainer checkpoint was ~604 MB. Budget roughly 4–5 GB if keeping one working state, all five snapshots and one concurrent atomic temporary write together, plus the metrics and notebook files. Keep all weights private. Each chunk ends in an approval gate and a small resource summary with elapsed session quota, remaining verified quota, bytes and hashes. Use the last scheduled dev row for run health or explicitly evaluate the saved stop-step checkpoint. Main endpoint full validation and the frozen evaluation should be budgeted separately if the final chunk has insufficient time. [Checkpoint inventory](../../runs/scale30m/local_20261201/summary.json)
