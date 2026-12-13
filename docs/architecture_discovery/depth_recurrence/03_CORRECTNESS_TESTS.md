# 03_CORRECTNESS_TESTS

Source: `runs/depth_recurrence/cpu_correctness_results.json` (CPU, FP32, elapsed 14.68 s,
`all_checks_passed: true`), produced by `runs/depth_recurrence/correctness_checks.py`.
Both `B_1300` and `S_1300`, all `T in {1,2,3}`.

| # | Protocol check | Measured | Result |
|---|---|---|---|
| 1 | T=1 reproduces original logits | `max abs diff = 0.0` (full and `last_only`) both models | PASS |
| 2 | T=1 NLL matches original | `abs diff = 0.0`; B 3.539116746892811, S 3.482324861770356 (CPU sample) | PASS |
| 3 | Unique parameter count unchanged | B 21,730,944 / S 21,745,056 at T=1,2,3; identical `data_ptr` set; exactly 2 unique block ids, identical pair every pass | PASS |
| 4 | SHA-256 of sources and checkpoints unchanged | `source_sha256_unchanged: true`, 23 files re-hashed | PASS |
| 5 | No NaN / Inf | assertions on logits and RMS trace passed for all T | PASS |
| 6 | RMS hidden states after each pass | recorded (`rms_trace_val`, `rms_trace_edge`); finite | PASS |
| 7 | Causal masking | future bias all `-inf`; ℓ at document boundary 0; manual vs SDPA fp64 `max diff ≤ 9.1e-14` | PASS |
| 8 | Future tokens do not change earlier logits | `0.0` at cuts 1, 6, 11 for all T and both models | PASS |
| 9 | Batch independence | `0.0` (B=4 vs B=1) | PASS |
| 10 | No KV-cache accumulation | attention K/V length equals L in every pass; passes observed 6/8/10 = executed blocks; T=3 then T=1 reproduces T=1 bit-exactly (`0.0`) | PASS |

## Note on check 7 (transparency)

The attention comparison `manual` (explicit masked softmax) vs `sdpa` on logits in FP32 differs by
at most `4.005e-05` (B_1300, T=1; the other arms ≤ 2.4e-05). A first version of the check asserted
`< 1e-5` and failed on that value. It was replaced by `torch.testing.assert_close(atol=2e-4,
rtol=1e-4)` plus an FP64 repeat: in FP64 the same comparison differs by ≤ `9.06e-14`, i.e. the FP32
gap is kernel-reduction rounding, not a masking error. The causal-mask and document-boundary
assertions are separate and pass exactly.

## Early NLL signal from the same CPU sample (not the primary evaluation)

Single CPU sample, FP32, `val_sample_nll`:

| Model | T=1 | T=2 | T=3 |
|---|---:|---:|---:|
| B_1300 | 3.5391 | 3.7563 | 4.2181 |
| S_1300 | 3.4823 | 3.6343 | 3.9277 |

This is a small sample and is reported only as a sanity signal; the primary result is the full
1,953-window evaluation in `04_NLL_RESULTS.md`.
