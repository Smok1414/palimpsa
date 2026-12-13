# 12 — HS-1 Confirmatory report (Version 22, Kaggle T4 x2)

Запуск: версия 22 notebook `palimpsa-s2`, Save & Run All, GPU T4 x2.
Драйвер wall 12920.9 c, exit 0. Сырой output: `results (2).zip` (6.64 ГБ,
SHA-256 в манифесте пилота ниже не входит — zip целиком в Downloads пользователя;
локально извлечены только метрики/predictions/summary/лог в `runs/hs1/kaggle_v22/`,
чекпоинты не копировались). Протокол внутри zip побайтово равен заморозке.

## Первичный результат (gated state_gated, updated-страта, choice)

| Рука | s1 | s2 | s3 | s4 | s5 | Mean |
|---|---|---|---|---|---|---|
| HB | 0.9929 | 1.0000 | 1.0000 | 1.0000 | 0.9905 | **0.9967** |
| TR4W (iso-param) | 0.2619 | 0.3214 | 0.2381 | 0.2929 | 0.2643 | 0.2757 |
| HB_P (placebo) | 0.2405 | 0.2286 | 0.2548 | 0.2476 | 0.2214 | 0.2386 |
| TR4F (iso-FLOP) | 0.2810 | 0.2286 | 0.2905 | 0.2381 | 0.2643 | 0.2605 |
| TR4 | 0.2476 | 0.2333 | 0.2476 | 0.2690 | 0.2333 | 0.2462 |

Copy L8 free-exact: HB **1.0 на всех 5 seeds**, TR4 1.0 на всех 5 (пересчёт из preds совпал).
Free updated HB: [0.9905, 1.0, 1.0, 1.0, 0.9905].

## Гейты 1–6 (независимый пересчёт из predictions главным агентом)

1. Эффект HB−TR4W: per-seed diffs [0.731, 0.679, 0.762, 0.707, 0.726], **mean +0.721, min +0.679**;
   pooled cluster-bootstrap CI (210 пар/seed, B=10000, seed 2026125111): **[0.703, 0.739]** — PASS.
2. Copy guard: HB worst-seed 1.000 ≥0.98, mean = TR4 mean — PASS.
3. Механизм HB−HB_P: mean **+0.758**, min +0.745 — PASS. Placebo-at-eval на обученном HB
   (описательно, gated): choice_updated [0.100, 0.067, 0.081, 0.038, 0.048], mean 0.067 —
   перенос состояния при чтении почти полностью снимает эффект, что поддерживает
   механизмную интерпретацию.
4. Iso-FLOP(proxy) HB−TR4F: mean **+0.736**, min +0.710 — PASS.
5. Стабильность: все confirmatory руны completed по расписанию без nonfinite
   (driver aggregate gate5=true; финальные loss HB 0.001–0.181).
6. Free-со-гейт: mean diff HB−TR4W free_updated **+0.723** ≥ −0.02 — PASS
   (gated-only; pooled по всем ячейкам было бы +0.783 — не estimand протокола).

Драйверный `summary.json` verdict=GO; независимый пересчёт совпал по всем diffs и CI
точно (gated-only). Scoring-audit драйвера: 59 eval-файлов, mismatches=[].

## Стены и среда

State 3200 шагов, суммарно по 5 seeds: HB 3882.9 c (437–979 c/run; seed1 wall 976.9 c <
guard 1600 c), HB_P 740.3 c, TR4W 532.3 c, TR4F (4775 шагов) 733.4 c, TR4 490.3 c,
A4-диагностика (3 seeds) 3496.3 c. Пины каждой записи: torch 2.11.0+cu130, cuda 13.0,
cudnn 92700, allow_tf32=false, matmul precision highest (поправка 2026-12-12).
HB alpha финальные: блок 0 по головам до 0.43, блок 3 ≈0.08–0.12 (около init 0.1);
decay-mean финальные по блокам преимущественно 0.91–1.00, блок 0 у s1/s5 — 0.47–0.57.

Квота: readback накануне confirmatory — 00:00/30 ч (новая неделя). Списание сессии
из лога не читается напрямую; драйверная стена 3.59 ч — оценка ≈3.6 quota-ч при
посессионном учёте; cap 10 ч с учётом pilot (~1.5 ч прошлой недели) не превышен по оценке.

## Независимый аудит confirmatory (2026-12-12)

**GO confirmed, расхождений с driver summary, влияющих на гейты, нет.** Аудитор
пересчитал гейты 1–6 только из `*_preds.jsonl`: effect mean +0.7210/min +0.6786,
bootstrap CI [0.702857, 0.738571] бит-в-бит как в summary; mechanism mean +0.7581;
iso-FLOP mean +0.7362; copy L8 [1,1,1,1,1]; free diff mean +0.7229. Все 59 eval-файлов
(289 ячеек, 1740 полей) пересчитаны из preds с 0 diffs; 51/51 требуемых записей +
3 A4 completed, ноль nonfinite по рекурсивному обходу. Отмечено (не гейты):
dev_history пуст по дизайну драйвера (dev_eval=False, права остановки не было);
manifest-проверка scoring-аудита вакуумна (SHA256SUMS.json в zip нет);
стена драйвера 12920.9 c против суммы train_wall 12729.8 c — разница 191 c probes/evals.
Discordant pairs HB vs TR4W: 993 HB-only / 1 TR4W-only из 1050 updated-пар.

## Вердикт

**GO по всем зарегистрированным гейтам 1–6**, подтверждён независимым пересчётом
из predictions. Главный estimand: HB choice_updated mean 0.9967 против TR4W 0.2757
(iso-param), HB_P 0.2386, TR4F 0.2605; Copy L8 без потерь (1.0×5).
