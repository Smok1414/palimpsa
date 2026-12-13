# 10 — H1-B implementation & numerical qualification report (2026-12-11)

Этап: реализация + квалификация. **HS-1 обучение не запускалось** (ни confirmatory,
ни pilot); локально — только CPU-тесты/gradcheck и короткие smoke (≤5 мин/запуск,
включая один GPU-resume smoke 7.6 c). Kaggle в этом этапе не использовался, квота не
проверялась и не тратилась, $0.

## 1. Реализованные архитектуры

- **HB (H1-B основной)**: `palimpsa/hybrid.py` — 4 параллельных блока; общий `a=RMSNorm1(x)`
  питает Attention (существующий, RoPE/QK-norm) и DeltaMixer (существующий исправленный,
  без изменений) параллельно; `o = Wo_A·Attn(a) + Wo_Δ(α_h⊙Δy_h)`, α — обучаемый скаляр
  на голову до Wo_Δ, init α₀=0.1 (`alpha_raw=−ln9`); затем SwiGLU MLP. Stepwise decode:
  KV-cache + Δ-состояние + conv-tail cache по блокам.
- **HB_P (placebo)**: тот же конструктор с `placebo=True` — `M_{t-1}≡0` каждый токен,
  чтение = closed-form self-term `β(k̂·q/√dk)v`; в decode состояние не обновляется.
- **TR4W**: существующий PalimpsaLM base с d_ff=432 (нового кода не требуется).
- **TR4F**: TR4 с шагами из замороженного аналитического FLOP-счётчика (State 4775, Copy 1492).
- **A4**: существующий чистый Delta (диагностика).
- H1-A не реализован (резерв), H1-C не реализован (NO-GO).
- Раннер HS-1: `scripts/hs1_run.py` (train/eval/probe/aggregate, remote-only guard,
  CPU-smoke ≤10 шагов только с явным флагом, monitor без silent-except, placebo-at-eval).

## 2. Фактические параметры (подсчитано по построенным моделям)

| Рука | Total | Non-embedding | Embedding (tied) |
|---|---|---|---|
| HB | **994736** | 929200 | 65536 |
| HB_P | **994736** (идентичен HB) | 929200 | 65536 |
| TR4W (d_ff=432) | 992640 (−0.21% к HB) | 927104 | 65536 |
| TR4 (d_ff=256) | 722304 | 656768 | 65536 |
| A4 | 732320 | 666784 | 65536 |

HB↔HB_P при одном seed: все тензоры побитово равны (тест). Росток init-паритета дальше
этой пары не заявляется (H8 аудитора дизайна).

## 3. Результаты N1–N13

| # | Результат | Артефакт |
|---|---|---|
| N1 | PASS fp64 seq↔chunk: fwd ≤1e-9, grad ≤1e-7 (замороженные пороги соблюдены тестом) | `tests/test_t19_hybrid_h1b.py` |
| N2 | PASS расширенная матрица: w∈{0,2e-6,1e-3,0.3,0.5,0.8,0.95,1−1e-6}, β∈{0,0.5,1}, chunk∈{16,64}, T∈{65,256}; rel2 ≤1e-4, finite везде | t19 + пробы numerical-аудитора |
| N3 | PASS gradcheck fp64: Δ-ядро и HB-блок (atol 1e-4/rtol 1e-3) | t19 |
| N4 | PASS каузальность HB chunk+seq, граница чанка 64/65, fp32 diff ≤1e-5 | t19 |
| N5 | PASS batch-permutation, single-vs-batch, trailing-PAD инвариантность префикса | t19 |
| N6 | PASS decode≡prefill: argmax 1.0, all-position logit diff ≤1e-4; GQA n_kv∈{1,2,4} (тесты + пробы аудитора ≤9.5e-7). Ограничение: длинный decode T=1024 не гонялся | t19; отчёт аудитора |
| N7 | PASS sustained w=0.3/0.5 при T=1024: forward/backward конечны | t19 |
| N8 | PASS single-batch overfit: все 5 рук × {State,Copy} free/token acc 1.0 к шагу ≤50 (early-stop), без nonfinite | `runs/hs1_qual/n8_results.json` |
| N9 | PASS end-to-end: guard до `optimizer.step()` (включая .grad), runner при инжекте пишет дамп и метит arm-seed INVALID | t19 (`test_n9_runner_injection...`) |
| N10 | PASS CPU exact (включая RNG-потребляющие шаги) + GPU same-device smoke EXACT diff 0.0 (7.6 c, локальная RTX 2050). Checkpoint v2: atomic, optimizer+CPU/CUDA/Python RNG+stream RNG (runner), fingerprint (placebo/геометрия), loud mismatch. Кросс-устройственный resume запрещён кодом | t19; `runs/hs1_qual/gpu_resume_smoke.py` |
| N11 | PASS: α=0 ⇒ HB≡TR4 при тех же TR-весах (diff ≤1e-6); α=0.1 init записан; placebo == независимая self-term формула; мёртвая комбинация α=0∧Wo=0 задокументирована тестом | t19 |
| N12 | PASS: Hypothesis (200+200+200+200 примеров, oracle по домену) + детерминированно oracle **5800 миров** (conf+pilot+dev), updated-frac 0.42, first-occurrence на updated = **0.0**, contamination scoped **0 / 210000 draws** (seeds 1–5 + pilot 901–903; полная перечисляемость 204800/seed не заявляется), попарные пересечения conf/pilot/dev = 0 | `scripts/hs1_hypothesis_tests.py`; `runs/hs1_qual/data_qualification.json` |
| N13 | PASS: `collect_monitor` громко падает без instrumentation; runner вызывает его без try/except (smoke с monitor-every=2 записан в run-record) | t19; runner smoke |

Остаточные непроверенные гипотезы аудиторов (не блокеры допуска, зафиксированы):
trained-regime batch-coupling разбиения чанков может превысить N5-допуск 1e-5 при
обученных весах; long-decode T=1024 и CUDA-decode parity не гонялись; граница
`(I+L)⁻¹` при adversarial Gram не доказана (пробы: cond=82 при идентичных ключах).

## 4. Найденные и исправленные ошибки

1. Свойство Hypothesis «пара различается ровно в 2 позициях» — ошибка теста: реально 3
   (2 assignment-значения + gold); генератор верен, свойство исправлено с обоснованием.
2. N8 choice-метрика насыщалась за 1 шаг (tied embedding) — критерий заменён на free acc.
3. `save_checkpoint(rng_state=...)` — рассинхрон тест/API; checkpoint переписан в v2.
4. `AdamW(wd=...)`, unpack-баг в copy-acc, probe device/guard, pair-индексация в eval — исправлено.
5. Утверждение «placebo те же FLOPs» ложно (0.904×HB) — исправлено в 00/03/05 и протоколе;
   оговорка про комбинаторный рост `(I+L)⁻¹` снята пробами аудитора (cond=82).
6. Checkpoint: неатомарная запись, отсутствие CUDA RNG/fingerprint, silent optimizer=None —
   исправлено (atomic+fingerprint+loud mismatch); decode: добавлены assert pos/cache.
7. Guard не смотрел .grad — добавлен; freeze: guard от перезаписи без --force.

## 5. Независимые аудиты и их диспозиция

- **Mathematical/numerical auditor**: ядро GO; блокеры B1 (checkpoint GPU/RNG) и B2 (N9/N13
  end-to-end) закрыты пунктом 4.6–4.7 + тестами; majors (пороги/матрица N2, HB-gradcheck,
  N6 all-position+GQA) закрыты расширением t19 (36 тестов). Пробы аудитора подтвердили
  decode parity и экстремальные ячейки с запасом 2–5 порядков.
- **Experimental-design auditor**: NO-GO для заморозки как есть; блокеры B1–B6 закрыты:
  аналитический FLOP-счётчик — единственное определение (probe только wall/quota), TR4F в
  протоколе и бюджете; написан и хэшируется полный runner (включая p1e_run.py);
  pilot/dev builders + спецификация Q4 (A4, seeds 901–903, mean ≥0.80) / Q5 (TR4 mean ≤0.90)
  без адаптивной ветки; знаменатели 210 пар/420 миров и chance 1/6 исправлены, мощность
  (≈0.71 парная при discordance 0.34) раскрыта; estimand механизма переименован честно +
  inference-абляция placebo-at-eval; free-гейт один (gate 6), pooled CI — требуемое условие
  gate 1; гейтам 3/4 добавлен min-seed ≥0; «plateau» удалён; Copy-мощность пересчитана
  (p=0.99 → 0.94 worst-of-5). Остаток: Q4/Q5 — исполняемые pilot-гейты перед confirmatory;
  scoped contamination вместо полной перечисляемости — раскрыто в протоколе.

## 6. Инструменты

Sense MCP (status/search/graph; новый модуль в индекс на момент проверки ещё не попал —
индекс отстаёт, зафиксировано честно); Hugging Face MCP + arXiv API (Ark: найден только
ARK-V1 KG-agent; гибридной архитектуры Ark в доступных источниках нет — пробел помечен
unverified, новизна H1-B не заявляется); Hypothesis из существующего `.venv-p1e-hypothesis`
(повторно не устанавливался); Trackio из существующего `.venv-trackio` — подготовлен
`scripts/hs1_trackio_import.py` (dry-run + импорт N8 в локальную `runs/hs1/trackio/palimpsa-hs1.db`
выполнены); palimpsa-experiment-auditor (сверка вердиктов); субагенты-аудиторы (2, выше);
TDD + verification-before-completion. Полный fast suite: **311 passed, 4 deselected**.

## 7. Замороженный протокол HS-1

`runs/hs1/protocol.json`, SHA-256 (LF-байты файла):
**8cd639c5745c6d4a9b86b35d57a62af3ca10427220c9640c1136e774fdaf1110**
(`runs/hs1/protocol.sha256.txt`; перезаморозка без --force запрещена кодом; предварительная
заморозка до аудитов заменена этой — обучения между ними не было).
Eval-хэш (метаданные v2): `2d15963b4852fca5652354d29c657afdb656c97c4f411422b0c3a71a7de2cdfe`.
FLOPs/token (аналитика, T=64): TR4 1572864, TR4W 2113536, HB 2347008, HB_P 2121728;
TR4F шаги State 4775 / Copy 1492. Квоты cap 10 ч. Гейты 1–6 — в протоколе дословно
(включая min-seed условия гейтов 3–4 и требуемый bootstrap CI гейта 1).

## 8. Бюджет (реальный расчёт по якорям)

Якоря T4 из P1-E (`runs/p1e/summary.json`): TR Copy 35.1 c/1000 шагов, A Copy 132–160 c,
A State 219–254 c/1600. HB стена оценивается 1.0–1.5× A. Итого HS-1 (с TR4F и pilot):
~60 рун ≈ **6–8 GPU-ч последовательно на 1×T4** (≈3.5–4.5 ч wall на 2×T4), cap 10 quota-ч,
$0. Governing-замер — throughput-probe на Kaggle перед запуском; wall не конвертируется в FLOPs.

## 9. SHA-256 кода (из замороженного протокола, префиксы)

`palimpsa/hybrid.py d7f6b51c…`, `palimpsa/nontransformer.py 0badf2a4…`,
`palimpsa/model.py 437f4380…`, `scripts/hs1_data.py 4394acfb…`,
`scripts/p1e_data.py 723c496d…`, `scripts/p1e_run.py 46ce695b…`,
`scripts/hs1_run.py da3a5bfb…`, `scripts/hs1_qualify.py 4c36b386…`,
`scripts/hs1_trackio_import.py 840d4ad7…`, `scripts/hs1_freeze.py e5faec87…`,
`tests/test_t19_hybrid_h1b.py 95626004…` (полные значения — в `protocol.json:code_sha256`).

## 10. GO / NO-GO допуска H1-B к HS-1

**GO (условный)**. Численная квалификация N1–N13 пройдена на замороженном коде;
математика placebo/декода/чекпоинта аудирована независимо. Условия перехода к
confirmatory (каждое — отдельный «ок» владельца, по правилу 20):

1. Pilot-этап HS-1 по замороженным Q4/Q5 (A4 и TR4 на pilot-потоках) — PASS обоих.
2. Живая проверка квоты Kaggle ≥ оценки сессии; чистый одноячеечный bundle из
   замороженного кода (SHA сверяется на Kaggle), remote-only guard, checkpoint-recovery
   smoke на T4 (same-device resume).
3. Любой провал Q4/Q5 или расхождение версий окружения с пинами протокола — стоп,
   confirmatory не запускается.

HS-1 confirmatory не запускался и настоящим отчётом не авторизуется.
