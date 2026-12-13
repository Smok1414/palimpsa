# 08_FAILURE_ANALYSIS

The hypothesis failed in the direction of clear degradation, not noise. This section records
observed mechanisms and what they do and do not establish.

## Observations (MEASURED)

1. **Monotone degradation with T.** Every model × domain × T>1 worsens NLL; LAMBADA free accuracy
   falls 16.9% → 6.8% → 1.1% (B) and 16.4% → 9.7% → 4.3% (S); Python pass@1 falls to 0 everywhere at
   T>1.
2. **Residual stream grows with each repeated pass** (CPU FP32 trace,
   `runs/depth_recurrence/cpu_correctness_results.json`, B_1300 validation sample): RMS at
   L2/L3 pass 1 = 5.14 / 8.29, pass 2 = 9.28 / 11.48, pass 3 = 12.40 / 14.48; L4 and L5 then see
   15.49 / 16.92 instead of 10.09 / 14.57 at T=1. On the edge sample the trace reaches 44.25 at
   L3 pass 3.
3. **The repeated block converges toward a fixed point**: relative change per pass falls
   0.754 → 0.223 → 0.156 and cosine in/out rises 0.899 → 0.987 (L2). The block is stable, but its
   fixed point is not the input distribution the downstream layers L4/L5 were trained on.
4. **No numerical failure**: finite logits, no NaN/Inf, causal masking and batch independence
   exact (see `03_CORRECTNESS_TESTS.md`). The degradation is a model-behaviour effect, not a bug.
5. **More compute, worse loss**: T=2 executes 8 blocks (+33% FLOPs) and T=3 10 blocks (+67%);
   NLL improvement per additional FLOP is negative (see `06_PERFORMANCE.md`).
6. **Teacher-forced MC likelihood also does not improve** (exploratory,
   `runs/depth_recurrence/local_mc_results/summary.json`): no cached task gains significantly
   at T=2/T=3; ARC-Easy falls significantly in both models. Near-chance tasks (HellaSwag, MathQA,
   ARC-Challenge) move within a few percentage points, so this block is consistent with, but
   weaker than, the confirmatory free-generation collapse in observation 1.

## Interpretation (HYPOTHESIS)

The checkpoints were trained with exactly six sequential layers. `blocks[2:4]` were learned to map
a particular input distribution to a particular output distribution, not to be iterated. Re-feeding
their output changes the scale and statistics of the residual stream, and the later layers cannot
compensate. This is the expected failure mode of *training-free* recurrence; it says nothing about
recurrence that is trained with the loop (looped pretraining) or that uses learned bridges or
adapters, which are separate methods and are not tested here.

## What this experiment does NOT show

- It does not falsify depth recurrence as a trained architecture.
- It does not compare against Looped-Qwen/Huginn/Ouro-style methods; no such claim is made or
  reproduced here.
- It does not measure training-seed variance (one seed per checkpoint).
- It does not test KV-cache serving; Stage 1 is full-sequence without KV-cache by design.
