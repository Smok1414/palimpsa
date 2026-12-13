# Восстановление контекста после блокировки аккаунта — 2026-12-12

Метод: read-only инвентаризация всей папки `Palimpsa-100m` (дерево, размеры, даты),
перечтение `docs/decisions.md` (заголовки + ключевые записи), `HANDOFF.md`, `bio.md`,
`runs/kaggle/s2_4/summary_s2-4.json`, hybrid_memory/00, выборочная проверка чекпоинтов
(`torch.load`, CPU) и живой прогон fast suite. Обучение не запускалось, файлы не удалялись,
Kaggle/GitHub не трогались.

## 1. Что уцелело локально (почти всё)

| Папка | Файлов | Размер | Что внутри |
|---|---|---|---|
| `runs/` | 2559 | 25,1 ГБ | все summary/readback/метрики/логи сессий, локальные чекпоинты, аудиты |
| `data/` | 268 | 14,6 ГБ | `kaggle_upload/` (4,58 ГБ, тот самый плоский датасет + `SHA256SUMS.txt`), `tokens/`, `raw/`, `tokenizer/` |
| `release/palimpsa/` | 236 | 429 МБ | публичный снапшот кода+результатов, отдельный git-репозиторий (см. §5) |
| `docs/` | 151 | 1,5 МБ | `decisions.md` (журнал по 2026-12-11), `s2_plan.md`, все исследовательские пакеты |
| `scripts/` | 143 | 1,9 МБ | раннеры Kaggle/HS-1/P1-E/GQA-7/OW/SFT, генераторы бандлов |
| `tests/` | 55 (25 `test_*.py`) | 0,7 МБ | T1–T19 + предметные тесты веток |
| `palimpsa/` | 17 модулей | 0,4 МБ | `model.py`, `symbolic.py`, `hybrid.py`, `nontransformer.py`, `ordered_windows.py`, `depth_recurrence.py`, `h1_research.py`, `train.py`, `eval.py`, `loader.py`, … |
| `.venv-p1e-hypothesis`, `.venv-trackio` | — | 163 МБ | Hypothesis 6.172.0 и Trackio-окружения |

Fast suite перепроверена сегодня: **311 passed, 4 deselected, 82 с** (2026-12-12).
Код целый и рабочий.

Главные текстовые источники контекста (по приоритету):
1. `docs/decisions.md` — журнал, самая свежая запись 2026-12-11 (строки 1–875).
2. `bio.md` — подробное досье по 2026-12-05 (предшественник этого файла; §16 — дополнения).
3. `docs/architecture_discovery/hybrid_memory/00_EXECUTIVE_SUMMARY.md` + 01–06, 09, 10.
4. `runs/p1e/REPORT.md`, `runs/hs1/protocol.json`, `docs/scale30m/training.md`.
5. Прикреплённый экспорт ChatGPT (22614 строк, по 05.12.2026, местами mojibake) — почти
   целиком поглощён `bio.md` + `decisions.md`; самостоятельная ценность — только постановка
   правок PR #1 (см. §6).
6. `HANDOFF.md` устарел (2026-11-23, S2-4 ещё «не запущен») — не верить без сверки с №1.

## 2. Восстановленная хроника и вердикты (2026-11-21 → 12-11)

Полная цепочка заголовков — `docs/decisions.md`; здесь только суть веток.

- **S2 (10M, seed 1), SymA vs Base.** G0 PASS, G1 PASS с оговоркой. LR 3e-3 обеим.
  D/N20 (0,435B, val macro после decay): Base 2.7309, A1(FoX) 2.7255, A3(ℓ+RoPE) 2.7124,
  SymA 2.7081, A2(SymA+RoPE) 2.6967 → Δ20 = −0.0228, **G2a PASS**.
  ℓ-эффект: SymA−A1 = −0.0175, A3−Base = −0.0184 → **G2b PASS**.
  S2-4 (v10): D/N40 Δ = −0.0226, D/N60 Base 2.612190 vs SymA 2.590697, Δ60 = −0.0215,
  r10 = 0.94 → **G2c PASS («continue»)** (`runs/kaggle/s2_4/summary_s2-4.json`, блок `g2c`).
  Скорость T4: Base ~37,7k tok/s, SymA ~32,7k. S3 (30M) не запускался: план есть
  (`docs/scale30m/training.md`, ~1,6B targets, оценка 23,5–29,7 session-часов), «ок» не было.
- **Binding/диагностика ℓ (локально, 11-23…11-27):** ℓ-канал реально работает на
  binding-swap задачах; серия проб (patching, probe) — `runs/local_10m/binding_bench/`,
  `query_suffix_probe/` и др. Диалоговый SFT v1 (48/64 vs 45/64 code) и v1.2 (0/64 обе —
  objective/memorization диагноз) — `runs/local_10m/paired_dialog_sft_v12/`.
- **GQA-7 (v15 профиль, v16 обучение 435M×2):** Δ full-val macro = −0.00738 (GQA-7 лучше),
  скорости 36 904 / 32 280 tok/s, бенчмарки смешанные (ARC-Easy +1,42 п.п. p=0.074; SciQ −0,94).
  Параметры: Base 21 730 944, GQA-7 21 756 416 (+25 472, ~0,12% — near-matched, не identical).
  Один seed, equal-time не разрешён. Источник: `runs/gqa7/t4_train_v16_readback.json`,
  `t4_eval_v16_readback.json`.
- **Ordered Windows (v17):** пользовательский readback macro ≈2.782/2.848/2.861
  (Base/Signed/Symmetric) — хуже Base; OW выведен из 30M-контроля, тест отложен.
  Эндпоинты локально отсутствуют (см. §4).
- **Long-context Gates 0–0.3 (12-04, замороженный B_d435):** серия NO-GO (retrieval/free-gen
  не проходят квалификацию), D1/D2 не запускались. `runs/long_context_gate0[123]/`.
- **Single-Source Constraint Repair (12-05, CPU):** NO-GO по реализации (все читатели 0 joint
  free на repairable cases; oracle 384/384). `runs/constraint_repair_cpu_20261205/`.
- **Depth Recurrence, training-free (12-06 локально, 12-10 Kaggle v18):** NO-GO, ветка закрыта.
  T=2/T=3 ухудшают всё (B macro Δ +0.2022/+0.6869; S +0.1504/+0.4786, CI>0), воспроизведено
  на двух платформах бит-в-бит по NLL.
- **Non-transformer линия (12-10…12-11):** P0 PASS для A/B (T4 ~0,65–0,67× Base speed),
  C0 взорвался → bounded-decay fix. **P1: A NO-GO, B NO-GO (floor)** + аудит нашёл NaN-градиенты
  A (chunkwise backward при w≲0,3–0,5) и дефекты бенчмарков. **P1-D: Stage2 FAIL у всех**
  (Transformer не обобщается по протоколу) → NO-GO. **P1-E закрыт:** TR Copy GO 1.000×3;
  A Copy screening GO, confirmatory NO-GO (seed3=0); B Copy NO-GO; VB/State INCONCLUSIVE
  (TR не квалифицирован). `runs/p1e/summary.json`, `REPORT.md`.
- **Финал (12-11):** ограничение «только не-Transformer» отменено владельцем (AGENTS.md п.21).
  Выбран **H1-B** (parallel Delta branch): реализован в `palimpsa/hybrid.py`, квалификация
  N1–N13 PASS (conditional GO), **HS-1 заморожен, обучение не запускалось**.
  Протокол: `runs/hs1/protocol.json` SHA-256 `8cd639c5745c…`, pilot-спецификация Q4/Q5 внутри;
  пилотный Kaggle-cell уже собран: `runs/hs1/kaggle/hs1_pilot_cell.py` (291 КБ,
  генерируется `scripts/hs1_kaggle_bundle.py`). Последняя известная квота (12-11, после v20):
  01:08 из 30 ч — теперь недоступна вместе с аккаунтом.

## 3. Чекпоинты: что есть локально (проверено сегодня)

`runs/local_10m/*/ckpt.pt` (каждый ~249 МБ, внутри model+opt+scaler+step+config):

| Чекпоинт | step внутри |
|---|---|
| B_d435, S_d435, A1_fox, A2_symA_rope, A3_ell_rope | 6638 (D/N20 финалы) |
| B_1300, S_1300 | 19836 (D/N60 финалы S2-4) |
| S_long_b | 12575 (stable, без decay) |

Плюс: P1-E transfer `runs/p1e/kaggle/A_s1_copy_latest.pt` (8,46 МБ, step 250) и весь
`runs/p1e/kaggle_v20/` (выгрузка v20 скачана и распакована до блокировки, summary слит).
30M-геометрия в `runs/scale30m/local_*` — только короткие локальные профили, не обучение.

## 4. Что потеряно с аккаунтом Kaggle (ноутбук palimpsa-s2, версии v1–v20)

Сами данные и код не потеряны (локальные копии §1). Потеряны выходы версий, которые
никогда не скачивали:
- **GQA-7 v16 endpoints** (обученные Base/GQA-7 на 435M) — локально только readback-ы
  и smoke-чекпоинты; веса остались на Kaggle.
- **OW v17 endpoints** (Signed/Symmetric) — локально только 2-step smoke.
- Выходы SFT v12–v14 (метрики слиты локально частично; веса SFT не нужны — родители B_1300/S_1300 на месте).
- Приватные датасеты Kaggle: `palimpsa-tokens-v1` (копия локально есть), `palimpsa-p1e-ckpt-a1copy`
  (копия локально есть), `palimpsa-gqa7-eval-bench-v16` (zip локально есть).
- Depth-recurrence v18 чекпоинтов не имел (eval-only, воспроизводимо из B_1300/S_1300).

При восстановлении аккаунта первым делом: скачать GQA-7 v16 и OW v17 endpoints (или хотя бы
их summary/метрики — они в output-дереве версий 16/17).

## 5. Release-репозиторий (публичный GitHub Smok1414/palimpsa)

Локальный клон цел: ветка `docs/research-update-2026-12-04`, HEAD `953b131`
«Document 2026-12-04 research results and negative gates», рабочее дерево чистое,
синхронизировано с origin. Состояние PR #1 локально проверить нельзя (нужен GitHub).
По AGENTS.md: ничего в release не push-ить и не менять без явного «ок» владельца —
восстановление аккаунта это не отменяет.

## 6. Открытые хвосты, видимые локально

1. **PR #1 правки из экспорта ChatGPT (не применены).** В `release/palimpsa/README.md:27`
   до сих пор «Matched-parameter alternatives» — постановка требовала: GQA-7 параметры
   21 756 416 vs Base 21 730 944, формулировка near-matched (~0,12%), provenance без
   «каждый источник — readback», дисклеймер про отсутствие отдельной книжной выборки.
   Делать только по «ок» (см. §5).
2. **HS-1 pilot Q4/Q5** — cell готов, запуск требует: живой квоты Kaggle (аккаунт заблокирован),
   T4 resume smoke и отдельного «ок». До восстановления аккаунта — стоп по политике п.20/21.
3. **HANDOFF.md устарел** (11-23): S2-4 в нём «не запущен», G2c «not run yet» — наоборот,
   выполнен и PASS (§2). Обновлять при случае, не переписывая историю.
4. `tasks/todo.md` устарел (задачи P1-E 9–11 не отмечены, хотя выполнены в v20).
5. Мусор в корне (`python`, `sfdsfdsf`, `Как`, `Привет`, `runs/carrytest`, dryrun ~1 ГБ) —
   по правилам не удалять без решения владельца.

## 7. Точка продолжения

Восстановленное состояние = состояние на 2026-12-11 вечером: H1-B квалифицирован,
HS-1 frozen + pilot cell собран, обучение HS-1 не запускалось. Следующий научный шаг
по протоколу — pilot Q4 (A4 ≥0.80) / Q5 (TR4 ≤0.90), затем confirmatory HS-1 при PASS,
живой квоте и отдельном «ок» на каждый запуск. Без Kaggle-аккаунта локально разрешено
только: разработка, тесты, анализ артефактов, smoke ≤5 мин (AGENTS.md п.20).
