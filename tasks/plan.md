# Implementation Plan: P1-E fresh-stream learning (2026-12-11)

Source spec: user instruction "PALIMPSA — P1-E FRESH STREAM LEARNING" (this session).
Historical verdicts P1 (NO-GO floor) and P1-D (Stage2 FAIL) unchanged; see docs/decisions.md 2026-12-11.

## Overview
Fresh-stream (never-repeated examples), per-task separate training of Transformer positive
control first (2 seeds), then A (fixed coupled gated delta-rule) and B (multi-timescale gated
linear recurrence) on TR-qualified tasks. Primary metric = unseen-example accuracy/exact.
Artifacts in runs/p1e/. Local runs are checkpointed smoke-scale (probe-sized, <5 min/run
target) under the new power-outage policy recorded in AGENTS.md rule 20; total GPU cap 5 h.

## Architecture decisions
- Pure-stdlib generator module scripts/p1e_data.py (testable in Hypothesis venv without torch).
- Training script scripts/p1e_run.py reuses palimpsa.nontransformer (A/B, fixed) and
  palimpsa.model base Transformer with the P1-D Adapter pattern; pure fp32, AdamW 3e-3,
  warmup50+cosine to 0.1x (P1 schedule), clip 1.0, answer-only loss.
- Protocol frozen in runs/p1e/protocol.json (+ protocol.sha256.txt) BEFORE training;
  steps sized by a throughput-only probe (no quality information used).
- Trackio 0.47.0 lives in isolated .venv-trackio (py3.12, no torch); main py3.14 has torch,
  no trackio. Primary metrics = JSONL/CSV; Trackio import post-hoc via .venv-trackio if API allows.

## Task list
### Phase 1: Foundation
- [ ] Task 1: AGENTS.md rule 20 (power-outage/Kaggle policy) recorded
- [ ] Task 2: Environment audit -> runs/p1e/environment.json (incl. Hypothesis venv creation, Trackio cause)
### Checkpoint: env
- [ ] torch/cuda recorded; hypothesis importable in its venv; trackio cause documented
### Phase 2: Data (Stage 0)
- [ ] Task 3: TDD tests for generators/oracle/packing (RED then GREEN)
- [ ] Task 4: Hypothesis property tests (oracle==gold, uniqueness, vocab disjointness, packing)
- [ ] Task 5: Data qualification (oracle 100%, contamination 0, baselines, distributions) -> data_qualification.json
### Checkpoint: Stage 0 gate
- [ ] All qualification checks pass; shortcuts absent; else fix generators before freeze
### Phase 3: Protocol + training harness
- [ ] Task 6: Speed probe (throughput only) -> steps per task
- [ ] Task 7: Freeze protocol.json + SHA-256
- [ ] Task 8: Training/eval script (monitoring, checkpoints every 250 steps, resume, nonfinite dump+stop)
### Checkpoint: harness smoke
- [ ] CPU/GPU smoke run + resume smoke pass; fast test suite green
### Phase 4: Stage 1 Transformer control
- [ ] Task 9: TR 2 seeds x {Copy, VB, StateUpdate}, fresh stream, full schedule
### Checkpoint: Stage 1 gate
- [ ] Per-task TR gate (>=0.80 both seeds on gated short cell) evaluated; only qualified tasks open Stage 2 main comparison
### Phase 5: Stage 2 A/B
- [ ] Task 10: A/B 2 seeds on qualified tasks (diagnostic-only on unqualified if budget remains)
- [ ] Task 11: Optional 3rd confirmatory seed per pre-registered prospective rule
### Checkpoint: Stage 2
- [ ] Per-seed results + cluster-bootstrap CIs; seed variance separate
### Phase 6: Audit + report
- [ ] Task 12: Independent scoring recompute from predictions; subagent audits verified against artifacts
- [ ] Task 13: summary.json, per_seed_results.json, loss_curves.csv, tool_usage.json, REPORT.md, SHA256SUMS.txt, decisions.md entry
- [ ] Task 14: Full fast test suite; verification-before-completion checklist

## Risks and mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| TR fails gated VB/State (S1 MQAR32 base ~0.06) | No qualified task | Short gated cells (k=4); per-task gating; A/B diagnostic labelled, no comparative GO |
| A chunk backward nonfinite in fresh training | Arm invalid | Fixed adaptive subchunking (P1-D qualified); per-step finite checks; dump + stop arm |
| Power outage loses local run | Lost GPU time | Checkpoint+optimizer+RNG every 250 steps; per-run result files; resume support |
| Kaggle browser lane unavailable/queue | Cannot offload long runs | Runs probe-sized to smoke scale locally; Kaggle bundle/command documented |
| Hypothesis venv missing (searched, not found) | PBT blocked | Create .venv-p1e-hypothesis with hypothesis==6.172.0 (pure-python generators) |
