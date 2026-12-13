# Supersession note (2026-12-11) — read before citing files 00–10

Owner update (AGENTS.md rule 21, 2026-12-11): the restriction on using Transformer is
cancelled. Transformer, hybrid attention/recurrent architectures, weight sharing,
trained-from-start looped computation and additional memory mechanisms are permitted.
The goal is maximum model quality under limited parameters and compute.

Consequences for this folder:

- The "non-transformer only" scope of files 00–10 was a task constraint for that research
  line. It is superseded as a project rule. Nothing in 00–10 is rewritten: its verdicts
  (H1/H2/H3 NO-GO as novelty claims; candidates A/B as known mechanisms) and its measured
  numbers stand as historical record.
- P1, P1-D and P1-E registered verdicts are unchanged (see `docs/decisions.md`
  2026-12-11 P1-E entry and `runs/p1e/summary.json`).
- Successor research: `docs/architecture_discovery/hybrid_memory/` (Transformer + Delta
  Memory hybrids H1-A/H1-B/H1-C, new protocol, no training authorised by the report).
