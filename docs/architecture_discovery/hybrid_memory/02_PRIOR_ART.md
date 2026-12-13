# 02 — Prior art: гибриды attention / recurrent / delta

Метод: Hugging Face MCP (`hf_fs` search/cat metadata) + прямые webfetch arXiv abs/HTML.
`websearch` в этой сессии вернул HTTP 402 — не использовался как источник.
Метки: **[pub]** — число/уравнение присутствует в fetched-тексте; **[inf]** — вывод аудита.
Субагент prior-art независимо fetched те же источники; ключевые идентификаторы сверены
главным агентом по HF/arXiv (см. `09_TOOL_USAGE_AND_SOURCES.md`).
**Ark**: релевантной архитектуры в HF papers/models search и arXiv title-search не найдено;
как evidence не используется, лицензия unverified.

## 0. Новизна постановок H1-A/H1-B/H1-C

| Кандидат | Prior art (fetched) | Статус |
|---|---|---|
| H1-A interleaving по глубине | Jamba, Griffin, Samba, GDN-гибриды, Kimi Linear 3:1, Qwen3.8-Next 3:1 | **не новизна** |
| H1-B parallel ветки/head'ы в слое | Hymba hybrid-head, Titans MAG | **не новизна** |
| H1-C sharing по глубине | Zamba shared attention, Nanbeige looped stack, Hymba cross-layer KV sharing | **не новизна** (sharing recurrent Delta-state по глубине прямого аналога не найдено — но это отсутствие прецедента, а не доказанная работоспособность) |

Palimpsa не заявляет новизны этих механизмов. Возможный предмет исследования —
измеримый эффект конкретного Delta-блока A внутри гибрида при равных бюджетах.

## 1. Jamba (arXiv:2403.19887)

- **[pub]** Чередование Transformer/Mamba слоёв + MoE на части слоёв; конфигурация статьи
  ~1 attention : 7 Mamba; pre-norm residual stream; RMSNorm внутри Mamba-слоёв для
  стабилизации больших активаций (loss spikes на 7B-шкале).
- **[pub]** Ablation 1.3B/250B токенов: hybrid 1:3 и 1:7 неразличимы по качеству,
  выбран 1:7 по эффективности; pure Mamba резко проигрывает по ICL/format задачам.
- **[pub]** KV cache при 256K: 4 GB против 32 GB у Mixtral (их измерение, A100).
- **[inf/T4]** Selective scan без CUDA-ядра в pure PyTorch — последовательный цикл,
  kernel-launch bound. Лицензия HF-модели: apache-2.0 (fetched).

## 2. Griffin / Hawk (arXiv:2402.19427)

- **[pub]** 2 recurrent residual-блока : 1 local-attention (window 1024), повтор по глубине.
  RG-LRU: `a_t=a^{c·r_t}`, `h_t=a_t⊙h_{t-1}+sqrt(1−a_t²)⊙(i_t⊙x_t)`, гейты от x, не от h.
- **[pub]** Selective Copying: Hawk учится значительно медленнее Transformer, Griffin
  почти без замедления; exact retrieval без fine-tuning у pretrained Hawk/Griffin хуже
  Transformer (честная оговорка авторов). Recurrent block расширен под параметры MHA —
  у Griffin слегка больше параметров, чем у MQA-baseline (авторы признают).
- **[pub]** Официальный путь — custom Pallas на TPU; naive scan ~3× медленнее на TPU.
- **[inf/T4]** Диагональная рекуррентность memory-bound; pure-torch на T4 не измерен
  нигде в fetched-источниках. Код RecurrentGemma: Apache-2.0; Griffin-специфичный код unverified.

## 3. Zamba / Zamba2 (arXiv:2405.16712, 2411.15242)

- **[pub]** Mamba-backbone + **один shared attention+MLP модуль**, применяемый многократно
  по глубине (13 применений в 7B); вход shared-блока конкатенирует текущий `x_l` и
  начальный `x_0`, обратно проектирует unshared `Lin_l`. Активации и KV-записи при каждом
  вызове независимы — sharing экономит параметры, не KV/compute вызова.
- **[pub]** Ablation в статье — проза («consistent improvement over pure Mamba») без
  пригодных для цитирования чисел в fetched-тексте.
- **[inf]** Это ближайший prior art именно для *weight sharing по глубине*, но не для
  *общего recurrent state*: разделяется модуль attention, а не матрица памяти M.
  Лицензия HF: apache-2.0.

## 4. Samba (arXiv:2406.07522) [fetched субагентом]

- **[pub]** Mamba/SWA interleaving (SWA на нечётных индексах), отдельные MLP после разных
  типов микшеров; 421M/20B: Samba ppl 10.06@4K против Mamba 10.70, Llama-2 11.14;
  RoPE критичен (NoPE-вариант взрывается за train-length: ppl 314.78@16K).
- **[pub]** Passkey/phonebook после короткого fine-tune закрывает разрыв с full attention;
  zero-shot retrieval у pretrained моделей слабый (оговорка авторов). Код MIT.

## 5. Hymba (arXiv:2411.13676) — ключевой prior art для H1-B

- **[pub]** Внутри слоя параллельно: attention-heads + SSM-heads на один вход;
  `Y = W_out(β1·norm(M_attn·X̃) + β2·norm(M_ssm·X̃))`. Norm+β введены именно потому, что
  SSM-выходы наблюдаемо больше attention-выходов и fusion без нормировки нестабильна —
  прямое подтверждение риска H1-B (см. `03_MATHEMATICAL_AUDIT.md`).
- **[pub]** Контролируемая ablation 300M/100B (recall): Transformer 39.98; sequential
  +attention-heads 45.16; **parallel multi-head 49.90** при throughput 876.7 tok/s против
  721.1 у Transformer. Параллельный вариант сильнее sequential при равной постановке.
- **[inf]** Дополнительно: global attention только в 3 слоях, cross-layer KV sharing,
  meta tokens — всё это отдельные факторы, в абляции Hymba разнесены по шагам A→E.
  Лицензия модели HF: `other`, детали unverified.

## 6. DeltaNet → Gated DeltaNet → Kimi Linear / Qwen3.8-Next

- **[pub] DeltaNet** (arXiv:2406.06484): `S_t=S_{t-1}(I−β_t k k^T)+β_t v k^T`, `o_t=S_t q_t`;
  erase-then-write по ключу — механизм избирательной перезаписи.
- **[pub] GDN** (arXiv:2412.06464): `S_t=α_t(I−β_t k k^T)S_{t-1}+β_t v k^T` — decay **до**
  коррекции ошибки (та же форма, что реализована в Palimpsa A, см. `03` §1).
  Ablation 400M/15B: L2-norm ключей essential (L1-варианты ~30.2–30.8 против ~27.6 ppl);
  без short-conv 28.95, без output gate 29.12 против base 27.35.
- **[pub] Retrieval-counterevidence**: pure GDN проигрывает Transformer++ на real-world
  retrieval (30.6 против 37.0), гибрид GDN+SWA выигрывает (39.0) — 1.3B/100B, авторы GDN.
  Это главное опубликованное предупреждение против pure-recurrent постановки.
- **[pub] Kimi Linear** (arXiv:2510.26692): KDA = покомпонентный diagonal decay;
  layerwise 3 KDA : 1 MLA выбран авторами против headwise из-за «infrastructure
  simplicity and training stability»; ablation ratio по val PPL: 3:1 → 5.65,
  full MLA → 5.77, 7:1 → 5.70, 15:1 → 5.82. Авторы специально связывают гейты с k,
  чтобы избежать division precision issues chunkwise-формы — тот же класс проблем,
  что убил P1 (см. `01` §3). Модель HF: MIT; рукопись CC BY-NC-ND (не путать).
- **[pub] Qwen3.8-Next** (arXiv:2608.30320, fetched субагентом; существование сверено
  главным агентом по HF): 3 GDN : 1 full-attention, RoPE сохранён, sigmoid output gate,
  gated residual; architecture ablation 25B-A3B: full-attn 49.87 < SWA-hybrid 51.15 <
  GDN-hybrid 53.81 (avg 9 бенчмарков, авторы сами оговаривают конфаунд компонентов).
  Лицензия модели: `other`, unverified.
- **Лицензия кода GDN**: NVIDIA NC — копировать код нельзя, только уравнения
  (fetched GitHub). Palimpsa A уже реализован clean-room по уравнениям
  (`docs/architecture_discovery/non_transformer_research/P0_EQUATIONS.md`).

## 7. Titans (arXiv:2501.00663)

- **[pub]** Neural memory M (MLP) обучается на тесте внутренним градиентным шагом по
  `‖M(k_t)−v_t‖²` с momentum и data-dependent forgetting. Три встраивания: MAL
  (последовательно = H1-A-стиль), **MAG** `o=SW-Attn(x̃)⊗M(x̃)` (параллельный гейт =
  H1-B prior art), MAC (память как контекст attention).
- **[pub]** Ablation 400M: MAC/MAG > MAL по LM; все > linear memory. State = веса MLP +
  momentum-буфер той же формы (≥2× параметров памяти на последовательность).
- **[inf/T4]** Inner-loop дифференцирование через обновления весов — самый дорогой и
  наименее переносимый вариант в pure PyTorch; официального кода в статье нет
  (лицензия unverified). Для Palimpsa релевантен только как prior art параллельной ветки.

## 8. Nanbeige4.2-3B looped (arXiv:2607.22083) [fetched субагентом]

- **[pub]** Один стек применяется повторно (2 прохода — лучший tradeoff; from-scratch
  looped ≫ upcycled из обычного Transformer; ~75% token efficiency против не-looped).
  KV-sharing между проходами тестировался и **отвёргнут авторами** (прибыль ниже).
- **[inf]** Looped-вычисление с обучением с начала разрешено политикой проекта (правило 21),
  но локальный прецедент отрицательный: training-free recurrence на frozen B_1300/S_1300
  дала NO-GO (`docs/architecture_discovery/depth_recurrence/09_FINAL_VERDICT.md`) —
  другой метод (trained looped ≠ training-free re-application), не опровергается им,
  но и не поддерживается. Лицензия HF: apache-2.0.

## 9. Сводные уроки для Palimpsa [inf из pub выше]

1. Все успешные постановки — **layerwise interleaving**; параллельные ветки доказаны
   Hymba/Titans-MAG, но с обязательной нормировкой fusion (Hymba β/norm).
2. Соотношение recurrent:attention у production-гибридов 3:1–7:1 **в пользу recurrent** —
   при длинном контексте (128K–1M) и кастомных ядрах. При Palimpsa T≤1024 KV мал,
   а attention дёшев; переносить production-ratio без проверки нельзя.
3. Pure recurrent проигрывает exact retrieval везде, где измерено независимо
   (Zoology/Based — `non_transformer_research/02` §3); гибрид закрывает разрыв.
4. Главный T4-риск одинаков у всех семей: fast paths — Triton/CUDA/Pallas; pure-PyTorch
   chunkwise backward для delta-state уже реализован в Palimpsa и квалифицирован
   (P1-D Stage0), но его цена измерена: A ~0.67× Base speed на 10M T4-профиле
   (`docs/decisions.md` 2026-12-10, P0 T4 profile).
5. Стоимость в fetched-источниках почти нигде не нормируется на T4; все tok/s ниже —
   только Palimpsa-измерения.
