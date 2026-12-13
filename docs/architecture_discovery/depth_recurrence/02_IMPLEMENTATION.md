# 02_IMPLEMENTATION

All experimental code lives in `runs/depth_recurrence/`; `palimpsa/` production code is not
modified by this experiment.

## Files

| File | Role |
|---|---|
| `recurrent_model.py` | `RecurrentDepthLM` wrapper: block schedule, verified checkpoint loading, analytic FLOPs |
| `correctness_checks.py` | CPU FP32 technical gate (10 checks), writes `cpu_correctness_results.json` |
| `eval_common.py` | Full-sequence NLL with per-document sums, document bootstrap, binary paired stats, Holm, LAMBADA, Python tasks, SHA-256 manifest |
| `run_kaggle.py` | Full evaluation driver (hash verification → NLL → LAMBADA → Python → performance → manifest) |
| `perf_worker.py` | One isolated performance process (warmup 5, ≥30 synchronized measurements, prefill/decode/throughput) |
| `run_local_benchmarks.py` | Local cached multiple-choice benchmarks (exploratory) |
| `tasks_python.py` | Exploratory 32 prompts and 128 fresh confirmatory Python tasks |
| `tests/test_depth_recurrence_exp.py` | Unit tests of schedule, parameter sharing, stdout of the runner |

## Core mechanism

`schedule_for_T(T)` returns `(0, 1) + (2, 3) * T + (4, 5)`. `RecurrentDepthLM.forward_with_trace`
runs `self.model.blocks[layer_idx](x, ctx)` in that order on the full sequence. There is no
KV-cache: each block call recomputes attention over the whole prefix, so no cache state can
accumulate between passes. The wrapper is stateless: nothing is stored between calls, and a
`T=3` call followed by a `T=1` call reproduces the original `T=1` logits bit-exactly (verified).

`verify_architecture` rejects any model that has a `layers` attribute, does not have exactly
6 blocks in `blocks`, is not pre-norm, or is not `base`/`symA`.

Checkpoint loading is strict: `torch.load(..., weights_only=True)`, SHA-256 checked against the
frozen protocol, `eval()` + `requires_grad_(False)`.

`analytic_flops` counts 2×MACs: per-block linear projections × executed layers, causal attention
QK^T and AV over L(L+1)/2 pairs across heads, and the tied vocabulary head.

## Run identifiers and artifacts

- CPU gate: `runs/depth_recurrence/cpu_correctness_results.json` (elapsed 14.68 s).
- Dry run: `runs/depth_recurrence/dry_run_out/dry_cpu/` (tiny limits; pipeline smoke only).
- Full local run (RTX 2050): `runs/depth_recurrence/local_full_1gpu/dr_local_full_20261206/`
  with per-model `*_summary.json`, per-document `*_T*_docs.npz`, LAMBADA/Python item files,
  `perf_run_*.json`, `recovery_status.json`, `summary.json`, `SHA256SUMS.txt`.
- Log: `runs/depth_recurrence/logs/local_full_20261206.log`.
- Exploratory MC (completed at finalization, 2026-12-10):
  `runs/depth_recurrence/local_mc_results/` (`summary.json`, per-item hits, `SHA256SUMS.txt`),
  log `runs/depth_recurrence/logs/local_mc_final_20261210.log`. The runner gained one
  `empty_cache()` call between exact-length buckets (allocator fragmentation on the 4 GB card;
  scoring unchanged, batch still 8).

Every run directory is self-describing and gets a SHA-256 manifest; input digests are re-checked
after the run.

## Platform note

The frozen protocol planned the NLL/LAMBADA/Python/performance stage on Kaggle T4. The full run
was first executed locally on the RTX 2050 (fp16 autocast) under the owner's standing rule that
local GPU evals run on the RTX 2050 and Kaggle quota is not touched. On 2026-12-10 the owner
explicitly approved launching the same test on Kaggle through the user's own browser; committed
version 18 ran successfully on GPU T4 x2 (1193.1 s, `runs/kaggle/depth_recurrence_v18_20261210/`).
The cell body executed twice sequentially in that session with identical eval numbers (likely a
duplicated code cell in the notebook); output files are from the second execution. T4 NLL
reproduces the local run to 6 decimal places. Local and T4 timing numbers are reported separately
and never mixed.

Audit of the double execution (2026-12-10 finalization, from
`runs/kaggle/depth_recurrence_v18_20261210/palimpsa-s2.log`): the local cell file
`runs/kaggle/depth_recurrence_cell.py` contains exactly one `subprocess.Popen` invocation of
`run_kaggle.py` and one `DEPTH_RECURRENCE_DONE` print, so the duplication is at notebook level
(two identical code cells in committed version 18), not in the cell body itself. The log holds two
`DEPTH_RECURRENCE_SUMMARY_START`/`END` blocks with the same hardcoded `run_id`
`dr_kaggle_20261210_133821`: block 1 (`elapsed_seconds` 591.32, `DEPTH_RECURRENCE_DONE 0` at log
elapsed 608.8 s) and block 2 (572.6 s, DONE at 1185.5 s; session wall 1193.1 s). Both blocks give
bit-identical macro NLL for every arm (difference 0.0) and identical LAMBADA/Python pass counts;
only performance timings differ slightly. `run_kaggle.py` writes to the same
`depth_recurrence/<run_id>/` paths on both executions, so the second overwrote the first, and
`parse_kaggle_log.py` deliberately uses the last block (`starts[-1]`), which is what
`compact_summary.json` contains. Nothing is double-counted in the reported results: each reported
number comes from a single execution. Quota was charged for the single 1193.1 s session wall
(0.33 session-hours; at most 0.66 quota-hours if counted per GPU), not twice per execution.
