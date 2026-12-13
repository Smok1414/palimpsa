# P1-E task list (see tasks/plan.md)

- [x] Task 1: AGENTS.md rule 20 (power-outage/Kaggle policy)
- [x] Task 2: Environment audit -> runs/p1e/environment.json (Trackio cause; Hypothesis venv created .venv-p1e-hypothesis 6.172.0)
- [x] Task 3: TDD generator/oracle/packing tests (RED->GREEN, 20 passed)
- [x] Task 4: Hypothesis property tests (6 passed in .venv-p1e-hypothesis)
- [x] Task 5: Stage 0 data qualification -> data_qualification.json (PASS, exact draws, contamination 0)
- [x] Task 6: Speed probe (throughput only; BATCH=64 vectorized CE; steps copy1000/vb1600/state1600)
- [x] Task 7: Freeze protocol.json + SHA-256 07183d7549150693f87509bab679aaa75661b191cead0be24495bdbb88e4d1fd (before training)
- [x] Task 8: Training/eval harness (monitoring, checkpoints, resume exact diff 0.0 CPU smoke; fast suite 264 passed)
- [ ] Task 9: Stage 1 TR (2 seeds x 3 tasks) + gate
- [ ] Task 10: Stage 2 A/B (qualified tasks; diagnostic on unqualified if budget)
- [ ] Task 11: Optional confirmatory seed 3 (pre-registered rule)
- [ ] Task 12: Independent scoring recompute + subagent audits verified (Data Auditor done: no blockers, fixes applied)
- [ ] Task 13: summary/per_seed/loss_curves/tool_usage/REPORT/SHA256SUMS/decisions entry
- [ ] Task 14: Fast test suite + final verification (suite already green pre-freeze; rerun targeted at end)
