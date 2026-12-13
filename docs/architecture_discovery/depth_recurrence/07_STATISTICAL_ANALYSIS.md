# 07_STATISTICAL_ANALYSIS

## Design

- Paired design: every arm sees exactly the same validation windows, target tokens, masks and
  evaluation batches; only the number of passes through `blocks[2:4]` differs.
- Bootstrap unit: whole documents (from `val_offsets.npy`), stratified by domain, token-weighted
  within domain, 10,000 replicates, seed `20261206` fixed before any results.
- Binary tasks (LAMBADA free hits, Python pass@1): paired bootstrap CI in percentage points plus
  the exact two-sided McNemar p-value; Holm-Bonferroni across the two independent confirmatory
  tasks (LAMBADA unseen, Python confirmatory) within each arm.

## NLL deltas

All four arms have CIs strictly above zero (worse), e.g. B T=2 macro +0.202210
[+0.200378, +0.204097]; S T=2 +0.150356 [+0.148803, +0.151969]. The CIs are narrow because the
4,360 documents are paired and the per-document deltas are consistently positive; width is a few
thousandths of a nat. The unweighted document-mean sensitivity diagnostic is stored alongside the
token-weighted estimate in the summary and agrees with it.

## What the CIs do and do not cover

- They cover document-sampling uncertainty **conditional on the fixed weights**.
- They do NOT cover training-seed variance: both checkpoints have a single training seed (seed 1).
  The conclusion "recurrence degrades these models" is therefore about these two checkpoints; the
  magnitude is not a population estimate over training runs.
- The 1,953 windows are not independent training seeds and are not treated as such.
- Multiple arms (2 models × 2 T) are pre-registered; no arm passes, so no correction can rescue a
  positive claim.

## Downstream

- LAMBADA unseen: all four arms significant losses after Holm (p ≤ 1.25e−114).
- Python confirmatory: B no difference (p = 1.0); S significant loss (Holm 0.0156).
- No positive independent confirmatory result exists, so the downstream capability criterion is
  not met even before considering significance.
- Exploratory MC (uncorrected paired bootstrap/McNemar per task and scoring): no significant
  improvement anywhere at T=2/T=3; the ARC-Easy declines and the smaller HellaSwag/PIQA/MathQA
  declines are significant without any multiplicity correction, while ARC-Challenge and
  ArithMark-3 changes include zero. These p-values are exploratory and were not part of the
  Holm family.

## Noise interpretation

The pre-registered noise rule (from the sibling gate discipline: |Δ| < max(2·SE, 0.008) means no
clear difference) is far exceeded: NLL deltas are 0.15–0.69 nat, ~75–340× the 0.008 floor, with CIs
excluding zero. This is not a noise-level result.
