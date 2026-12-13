# Base vs. GQA-7 runbook

## Fixed comparison

Use plain Base attention in both arms. `10M` is 6 layers with FFN 1,024 and 21,730,944 parameters. `gqa-7` is 7 layers with FFN 832 and 21,756,416 parameters. Both use width 384, six query heads, two KV heads, RoPE, QK RMSNorm and tied embeddings. Checkpoints use the existing config and model-state format.

The fresh pair uses seed 1, 1,024-token sequences, micro 16, global 32,768 tokens and accumulation 2. The legacy packed-stream masks and the 60/25/15 web/code/math mix are common. AdamW, FP16 autocast, GradScaler, CE + z-loss, clip, LR 0.003 and the 200-step warmup are common. Decay starts at zero-based step 11,284. Each arm runs 13,276 steps, or **435,027,968 next-token targets presented**, and reports AMP skips independently. Evaluate every 250 steps and at the endpoint on the same 200 windows/domain. Retain steps 512 and 2,048 for diagnostics, plus the stable states needed for a post-run equal-time branch. Throughout, this is a fresh paired experiment. The archived Base checkpoints provide development calibration only. [Runner](../scripts/gqa7_pair.py)

After both 435M endpoints finish, the same session reloads each endpoint and computes NLL over **all** cached validation windows in web, code and math. This full pass is saved to `full_validation.json` and the pair summary. The regular 250-step checks remain the smaller fixed 200-window sample and are not substituted for the full pass.

## Equal-wall-time terminal-decay follow-up

The v15 T4 pair profile in `runs/gqa7/t4_profile_v15_readback.json` measured 40,301.98 tok/s Base and 37,490.92 tok/s GQA-7. Using that profile ratio (0.93025), Base step 11,284 and GQA-7 step 10,496 are approximately equal elapsed-training-time checkpoints; the main run saves both with model and AdamW state. This is a profile-derived match, not a post-training measurement.

For a distinct equal-time terminal-decay endpoint, resume GQA-7 from `stable_step10496.pt` with `--steps 12350 --decay-start 10496` and the same seed, data, batch, optimizer and LR peak. The resumed optimizer state is restored; LR at the branch point is still 0.003 and decays linearly to zero at 12,350. Its projected exposure is 404,684,800 targets, while Base's corresponding endpoint is its main-run step 13,276 (435,027,968 targets). Do not compare this branch to GQA-7's 435M endpoint as if exposures were equal. Use actual per-step timestamps from the run logs to report any wall-time mismatch. This branch is prepared but is **not** part of the approved main launch; it requires a separate GPU-session approval and accessible checkpoint output.

The exact branch argv can be printed locally with:

```powershell
C:/Python314/python.exe -c "from scripts.gqa7_pair import equal_time_branch_args; print('python -u -m palimpsa.train ' + ' '.join(equal_time_branch_args('/kaggle/input/palimpsa-tokens-v1', '/kaggle/working/gqa7_train/gqa7/stable_step10496.pt', '/kaggle/working/gqa7_equal_time')))"
```

## Local commands

```powershell
C:/Python314/python.exe -B scripts/gqa7_pair.py commands
C:/Python314/python.exe -B scripts/gqa7_pair.py smoke --work runs/gqa7/smoke_next
C:/Python314/python.exe -B scripts/gqa7_pair.py profile --work runs/gqa7/rtx2050_profile_next --micro-batch 2 --max-hours 0.25
C:/Python314/python.exe -B scripts/gqa7_pair.py estimate --base-tok-s 20000 --gqa7-tok-s 20000
C:/Python314/python.exe -B scripts/gqa7_bench.py --a runs/local_10m/B_d435/ckpt.pt --b runs/local_10m/B_1300/ckpt.pt --out runs/gqa7/bench_dev_next
```

All outputs require a new directory. Profile measures training throughput and peak allocated memory through the real loop. It uses 24 updates per arm and the median of the four logging intervals after step 8. Local micro 2 fits the development GPU and estimates local behavior. Use the matched T4 micro 16 profile for the Kaggle time forecast.

Measured on the RTX 2050 at micro 2, Base/GQA-7 reached 16,663/14,797.5 tok/s and 1.31/1.34 GiB peak allocated, with zero AMP skips in both windows. This is a single sequential profile. [Profile results](../runs/gqa7/rtx2050_profile/summary.json) · [Exact train argv](../runs/gqa7/train_commands.txt) · [Fast tests](../runs/gqa7/fast_tests.log) · [Reload and causality checks](../runs/gqa7/checks.json)

## Benchmarks

The offline evaluator uses frozen cached ARC-Easy, HellaSwag, MathQA and SciQ, including a matched SciQ support-removal control. It writes per-example predictions, source hashes and split indices. On the development set both Base archives respond to evidence in SciQ. Removing support loses 21.48 and 21.88 percentage points at the two exposures. Macro NLL on 32 windows/domain drops from 2.78823 to 2.66193 with later exposure. The 256-example choice slices are too small to resolve an architecture effect of a few percentage points. After training run the same evaluator with `--split heldout` and the two new checkpoint paths. The remaining items were excluded from this calibration and some were evaluated in historical work. Use domain NLL as the main screen, use full-size HellaSwag/ARC as supporting likelihood metrics and report SciQ evidence sensitivity separately. MathQA is exploratory. Code coverage is language-model NLL. The suite gives no general reasoning or executable-code claim. The training session does not upload these benchmark files or launch a second dataset. Benchmark scoring will need the two endpoint checkpoints in the local project; the existing project rule requires the user to name the exact checkpoint files before browser download. [Calibration](../runs/gqa7/bench_dev/summary.json)

## Kaggle preflight and cost

Use the existing private `palimpsa-s2` notebook, Internet off, with only the pinned private `palimpsa-tokens-v1` input. For a future approved run, rebuild the cell from current source with a fresh quota reading. The archived one-cell bundle is `runs/kaggle/gqa7_t4_train_cell.py`. It checks T4 x2, verifies the six token-file digests, trains one worker per card, writes complete metrics/logs and retained checkpoints, then runs full-window validation NLL for both endpoints. Its approval, live-quota and hard-cap guards remain unset until preflight.

The v15 T4 profile measured 40,301.98 tok/s Base and 37,490.92 tok/s GQA-7 at micro 16. At those rates, each 435,027,968-target run takes 3.00 and 3.22 raw GPU-hours; concurrent wall time is estimated at 4.19 h with 30% training headroom. The proposed hard cap is **5.25 session-hours**, leaving additional room for full validation and checkpoint I/O. With the conservative quota multiplier of 2, the required live quota is **10.50 quota-hours** (2 × 5.25). The archived estimate under the earlier policy is in `runs/gqa7/trainprep_launch_estimate.json`. This is a free Kaggle run: paid-credit estimate is $0. No paid service is used.

Before submission, read the current Kaggle quota and set the cell's `QUOTA_LEFT_HOURS`, `QUOTA_MULTIPLIER=2`, `MAX_HOURS=5.25`, and `RUN_APPROVED=True` only after the launch gate is satisfied. If the live quota is below 10.50 hours, do not submit. Emergency stop is **Stop Session** in Kaggle; the workers also honor a `STOP` file when operator access to the active filesystem is available. A failed worker signals the other worker to stop. After completion, read the committed `metrics.jsonl`, worker logs, `summary.json` and `full_validation.json`; do not download checkpoints until their exact paths are authorized.

Rebuild cells from source after changes:

```powershell
C:/Python314/python.exe -B scripts/make_kaggle_bundle.py --script scripts/gqa7_pair.py --script-args "profile --kaggle --work /kaggle/working/gqa7_profile" --name gqa7_t4_profile
C:/Python314/python.exe -B scripts/make_kaggle_bundle.py --script scripts/gqa7_pair.py --script-args "train --kaggle --work /kaggle/working/gqa7_train" --name gqa7_t4_train
```
