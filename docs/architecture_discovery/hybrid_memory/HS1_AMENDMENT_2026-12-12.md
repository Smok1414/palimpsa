# HS-1 Amendment 2026-12-12 (dated determinism + HB wall guard; gates unchanged)

Recorded before any confirmatory result exists. The frozen `runs/hs1/protocol.json`
(SHA-256 `8cd639c5745c6d4a9b86b35d57a62af3ca10427220c9640c1136e774fdaf1110`) is NOT edited.

1. **Environment acceptance**: the Kaggle session actually runs torch
   **2.11.0+cu130 / cuda 13.0** (recorded in every pilot run record), not the
   P1-E-era `2.11.0+cu128` named in the frozen protocol. For confirmatory HS-1 this
   actual environment is accepted as-is, identical for all arms (pairing unaffected).
   The confirmatory driver logs torch/cuda/**cudnn** versions in every run record
   (`pin_determinism` in `scripts/hs1_run.py`), and `scripts/hs1_run.py` /
   `scripts/hs1_confirmatory_run.py` carry pre-launch reliability fixes with
   **zero training-math, hyperparameter, stream, evaluation, or gate changes**:
   - `hs1_run.py:aggregate()` fixed to merge per-task eval files instead of
     overwriting `evals[arm][seed]`, restrict `pair_means()` to `cell=="state_gated"`
     (`pair_id is not None`), handle missing evals on `INVALID_NONFINITE`, and
     include `TR4F` copy + `TR4`/`HB` vb + diagnostics nonfinite checks in Gate 5.
   - `hs1_run.py:train_one()` preserves prior `loss_history`/`monitor_history`/`dev_history`
     and `train_wall_s` on `--resume`.
   - `hs1_confirmatory_run.py` skips `evaluate_one` on `INVALID_NONFINITE`, resumes
     latest intermediate `*_step*.pt`, stages prior `runs/hs1/` files from
     `/kaggle/input` if attached, and supports `--allow-hb-over-guard` (default off).
   All 10 other frozen code hashes in `runs/hs1/protocol.json` stand unchanged;
   amended `scripts/hs1_run.py` SHA-256 =
   `003a7d779bab5879b378e10bb55f0ce75c17535c8f7392d7e9c3e8c364818a0c`,
   `scripts/hs1_confirmatory_run.py` SHA-256 =
   `4c94c80274edf6d27853565c5da6143209ea1dd35cfedf38facbff099e6fa80b`,
   `scripts/hs1_audit.py` SHA-256 =
   `948b6c25a8081a6931c1ad6f561ba50a675cd8f9d5cf7c37825fe2cfcb1f2cb9`
   (bundle prints `CODE_SHA256` and self-verifies embedded digests at write time
   on Kaggle).
2. **HB wall guard**: the confirmatory driver runs HB State seed 1 first among HB
   seeds and measures its wall. If wall > 1600 s, the driver stops after seed 1
   (status HB_WALL_GUARD_STOP in its summary), does not start remaining HB seeds,
   and requires a new owner decision (resumable sessions per rule 20; completed
   arm-seeds are never repeated).
3. **Quota accounting**: pilot session charged to the pre-reset week (post readback
   showed 00:00/30 after the Saturday reset; pre-pilot readback 01:08/30, runtime
   line 1h28m30s). Confirmatory is planned inside the fresh 30h week under the
   protocol cap of 10 quota-h for HS-1 total including pilot (~1.5h estimated
   pilot consumption carried into the cap accounting).
4. Gates, arms, seeds (confirmatory 1–5, pilot 901–903 excluded), steps, streams,
   eval sets, metrics and statistics are unchanged from the frozen protocol.
