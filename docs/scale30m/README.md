# Palimpsa-30M decision

**Retain ordinary Base GQA for the 30M control. Park Ordered Windows as a research arm pending v17 readback.** Trained historical Base controls find that long-range access matters most in blocks 2 and 6. Block 4 barely needs distant keys under the frozen test, while its local weighting matters substantially. A single replacement remains a conditional hypothesis.

| Deliverable | File |
|---|---|
| V17 evidence audit, mechanisms, confirmed and open causes, and one-block decision | [Ordered Windows diagnosis](ordered_windows.md) |
| Exact Base configuration, resource accounting, token budget, LR and resume runbook | [30M training plan](training.md) · [Configuration JSON](configuration.json) |
| Evaluation design, functional sensitivity and comparison gates | [Experimental protocol](evaluation.md) |
| Простое объяснение по-русски | [Для владельца](owner_ru.md) |

The archive contains the local v17 submission and smoke artifacts. User-reported endpoint figures are marked as such. Attribution of the v17 gap requires the existing v17 JSON/JSONL readbacks or a separately approved frozen evaluation with the checkpoints mounted privately. This audit used the local RTX 2050 and existing artifacts.
