# HS-2 stage 1 (§12 step 1: Q-A/Q-B/Q-F/Q-G/Q-H/Q-J) — local code+tests only

Source: docs/architecture_discovery/hybrid_memory/13_HS2_REAL_LM_PROTOCOL.md §11-§12.
No training, no Kaggle, no release/, no protocol freeze. D1/D4/D7 remain draft defaults.

- [x] RED: tests/test_t21_hs2_stage1.py written, fails on missing palimpsa/hs2_train.py
- [x] Q-A: palimpsa/hs2_train.py — BaseW/HB builders, unified adapter (doc never as impl), chunked CE via lm_loss, AdamW/wd param_groups, WSD via train.lr_at, logs (tok/s, wall, peak GiB, nonfinite, AMP-skips)
- [x] Q-B: HS2EvalAdapter for val_loss (doc ignored), parity test with fixed tolerance
- [x] Q-F: SubchunkJournal + JournaledDeltaMixer subclass (frozen DeltaMixer untouched, no extra syncs), loud collect
- [x] Q-G: alpha-zero @384x1024, decode parity @GQA, exact resume (model+opt+scaler+RNG+step), loud monitor, liveness switches alpha=0 / state-reset (eval-only) + sign tests
- [x] Q-H: determinism pins in hs2 trainer only, --data-seed/--init-seed split (legacy default), batch identity 101/102 vs 101/101 @steps 0,1,250,1250, A/A + split/resume
- [x] Q-J: schedule-extension exactness (real LR identity to 1297 + scaled trajectory), parent<=1250 lineage validation INVALID on violation, CheckpointRotator {last-2, milestone-1250, final}, ledger
- [x] §4 formula: steps_base_t acceptance points 6638/9483/13276/16595, direction + inverted-formula regression; BaseF rejected (no arm, no steps)
- [x] Fast suite green: pytest -q -m "not slow" -p no:cacheprovider (361 passed, 4 deselected, 202.5 s)
- [x] Report: numeric table Q-G/Q-H/Q-J from executed tests; unresolved/owner-decision list; decisions.md entry

Constraints honored: palimpsa/train.py, model.py, hybrid.py, nontransformer.py, eval.py, loader.py
and HS-1 protocol.json/bundle hashes untouched (new module only; common helpers imported).
Micro-batch default 16; TrainStream(seed, step, micro, rank) unchanged.
