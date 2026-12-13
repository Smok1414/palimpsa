# 09 — Инструменты и источники (фактически использованные)

## Инструменты этого этапа

| Инструмент | Что сделано | Результат |
|---|---|---|
| Skill `palimpsa-experiment-auditor` | сверка P1-E вердиктов с файлами, пересчёт контроля чисел | расхождений с `runs/p1e/summary.json` не найдено; вердикты §01 без изменений |
| Skill `brainstorming`, `source-driven-development`, `sense-explore` | загружены; спецификация владельца полна — уточняющих вопросов не потребовалось, работа по прямой инструкции | — |
| Sense MCP (`sense_status`, `sense_search`, `sense_graph`) | индекс здоров (438 файлов, 6414 символов); граф DeltaMixer: 7 callers, тесты t14/t16 | подтверждение точек входа A |
| Hugging Face MCP (`hf_fs` search/cat) | search по Jamba/Griffin/Zamba/GDN/Kimi/Titans/DeltaNet/Qwen/Nanbeige/Ark; metadata arXiv ID | идентификаторы §02; Ark не идентифицирован |
| arXiv webfetch (abs) | 2403.19887, 2402.19427, 2405.16712, 2412.06464, 2510.26692, 2501.00663, 2512.06266 | аннотации/формулы §02 |
| `websearch` | 5 запросов | **HTTP 402 — не использовался как источник** |
| Субагент prior-art | независимый fetched-аудит Jamba…Nanbeige, Hymba/Samba/Qwen3.8-Next | §02 (Hymba/Samba/Qwen числа помечены fetched субагентом; ключевые ID сверены главным агентом) |
| Субагент математики | вывод уравнений A, кандидаты H1-A/B/C, placebo | §03; числа параметров главным агентом перепроверены независимо (`calc_params.py`: 994736 совпало) |
| Субагент протокола | выполнимость порогов, мощность, Q-слои, таблица N1–N13 | §04–05; арифметика мощности перепроверена выборочно главным агентом по `summary.json` |
| Локальный Python (анализ, не обучение) | `calc_params.py`, парсинг `runs/p1e/summary.json`/run-JSON | валидация подсчётов против протокола (точно); стены для §06 |
| Hypothesis | **не запускался** на этом этапе | только проект тестов §04-N12 для этапа реализации |
| Trackio | **не использовался** на этом этапе | будущий мониторинг по §9 задания; в P1-E импорт существовал (`scripts/p1e_trackio_import.py`) |
| Kaggle/Modal/SWM/AMD | не использовались | живая квота не проверялась (нужна перед запуском HS-1) |

## Основные источники чисел

- Вердикты P1-E: `runs/p1e/summary.json`, `runs/p1e/protocol.json`,
  `runs/p1e/forensic_audit/REPORT.md`, `runs/p1e/REPORT.md`, `docs/decisions.md` (2026-12-11).
- Уравнения: `palimpsa/nontransformer.py:37-188,315-329,363-389`;
  `palimpsa/model.py:208-336`; геометрия tiny: `scripts/p1e_run.py:50-52,126-134`.
- Задачи: `scripts/p1e_data.py` (генераторы, oracle, страты).
- Параметры/FLOPs: `calc_params.py` + `calc_params_output.txt` в этой папке (derived).
- Prior art: arXiv ID в §02; локальные аудиты `non_transformer_research/02` §3
  (лицензии/коды, проверено 2026-12-10) и `architecture_research_v2/04`.

Непроверено и помечено в тексте: Ark как архитектура; лицензия моделей Qwen/Hymba
(`other` на HF); T4-совместимость Triton-ядер FLA; точные % кривых Kimi Fig.4.
