# LABELS — атрибуты лица, ансамбль, ручная разметка

Таксономия — данные, а не код: `code/collector/parser/analysis/taxonomy.py`. Новый
атрибут или значение добавляется туда (и подсказками CLIP в `zoo/clip_prompts.json`)
без изменения схемы БД. Значения хранятся по-английски. У каждого категориального
атрибута есть `unable_to_identify` — «не определить»: уверенность ансамбля ниже порога,
сильный конфликт моделей или нужная область не видна. Числа могут быть пустыми с
`null_reason`.

## Атрибуты и кто голосует (профиль max — по умолчанию)

| атрибут | значения | порог | модели | паспорт/релев. |
|---|---|---:|---|:---:|
| gender | male, female | 0.75 | genderage, fairface, clip_b32, clip_b16 | |
| age_group | 0-12 … 65+ | 0.45 | genderage, fairface, clip_b32, clip_b16 | |
| age_estimate | лет (допуск 10), вручную 0–110 | — | genderage, fairface, clip_b32, clip_b16 | |
| glasses | none, eyeglasses, sunglasses | 0.6 | parsing_r18, clip_b32, clip_b16 | ✓ |
| headwear | none, hat, cap, hood, headscarf, helmet, other | 0.55 | parsing_r18 (есть/нет), clip_b32, clip_b16 | ✓ |
| face_mask | none, medical_mask, other_covering | 0.6 | parsing_r18 (есть/нет), clip_b32, clip_b16 | ✓ |
| facial_hair | none, stubble, mustache, beard | 0.5 | clip_b32, clip_b16 | |
| tattoo_visible | yes, no | 0.65 | clip_b32, clip_b16 | |
| piercing_visible | yes, no | 0.65 | parsing_r18 (серьги), clip_b32, clip_b16 | |
| heavy_makeup_or_filter | yes, no | 0.65 | clip_b32, clip_b16 | |
| eyes | open, closed | 0.65 | mp_landmarker, landmark2d106, clip_b32, clip_b16 | ✓ |
| mouth | closed, open | 0.6 | mp_landmarker, landmark2d106, clip_b32, clip_b16 | ✓ |
| expression | neutral, smile, other | 0.55 | mp_landmarker, clip_b32, clip_b16 | ✓ |
| gaze_at_camera | yes, no | 0.6 | mp_landmarker (радужка + поза), clip_b32, clip_b16 | ✓ |
| head_pose | frontal, slight_turn, strong_turn, profile | 0.5 | geometric5, landmark3d68, mp_landmarker | ✓ |
| yaw / pitch / roll | градусы (допуск 15) | — | geometric5 (yaw, roll), landmark3d68, mp_landmarker | |
| hair_over_eyes | yes, no | 0.6 | parsing_r18, clip_b32, clip_b16 | ✓ |
| face_visibility | full, mostly, partial, low | 0.5 | parsing_r18 — **одна модель** (в max: + parsing_r34) | ✓ |
| visible_pct | % (допуск 20) | — | parsing_r18 — **одна модель** (в max: + parsing_r34) | |
| lighting | even, uneven, too_dark, overexposed | 0.5 | cv, clip_b32, clip_b16 | ✓ |
| background | plain, busy | 0.6 | cv, clip_b32, clip_b16 | |
| image_type | photo, drawing, screenshot, render | 0.6 | cv (фото/рисунок), clip_b32, clip_b16 | ✓ |
| color_mode | color, black_and_white, toned | 0.6 | cv (хрома Lab), clip_b32, clip_b16 | |
| face_quality | 0–100, шкала OFIQ (допуск 20), вручную 0–100 | — | magface, crfiqa_s, crfiqa_l | |
| face_quality_native | сырой выход: норма MagFace, `qs` CR-FIQA | — | только ответы моделей | |
| multiple_faces | yes, no | — | cv (по числу лиц детекции) — детерминировано | |
| relevance | relevant, irrelevant | 0.6 | clip_b32, clip_b16 | ✓ |
| eye_openness, mouth_openness | у каждой модели своя шкала | — | только ответы моделей, без ансамбля | |

«Паспорт/релев.» — атрибут влияет на «паспортность» или релевантность: если по нему
голосует одна модель и она ниже порога, поднимается флаг ручной проверки.
`facial_hair`, `tattoo_visible`, `heavy_makeup_or_filter`, `relevance` — два мнения
одного семейства (две разные модели CLIP, разные датасеты обучения); третьего
независимого источника для них нет.

## Ансамбль и флаги

Правила — `analysis/ensemble.py`, параметры — `EnsembleRules` (версия правил хранится
с каждой строкой ансамбля).

* **Категории:** взвешенное голосование по вероятностям моделей (веса 1, после
  `calibrate` — по точности на ручных метках). Уверенность = итоговая вероятность
  победителя; согласие = доля веса моделей, чей собственный ответ — победитель.
* **«Грубые» модели:** разбор лица различает «есть головной убор/маска», но не тип —
  его голос сравнивается на уровне «none / не none», а масса делится по «тонким».
* **Числа:** два мнения — взвешенное среднее; три и больше — взвешенная медиана, разброс
  считается без одного самого далёкого от итога (один несогласный против согласного
  большинства — без флага, D-024). Разброс больше допуска (поза 15°, возраст 10 лет,
  видимость и качество 20 п.) — флаг. yaw/pitch сравниваются по модулю (знаки моделей не выверены
  на повёрнутых лицах — D-016), roll — со знаком.
* **Флаг ставится**, когда: две модели уверены (≥ 0.7) в разном — `models_disagree`;
  обе ≥ 0.8 — сильный конфликт, значение `unable_to_identify`; согласие < 0.6 —
  `low_agreement`; одна модель ниже порога по «паспортному» атрибуту —
  `single_model_low_conf`; разброс чисел — `numeric_spread`; детекторы расходятся
  (лицо нашёл не каждый, рамки разошлись, разное число лиц) — `detectors_disagree`,
  `box_disagreement`, `face_count_mismatch`; эмбеддеры по-разному отвечают «тот же ли
  человек» — `identity_disagree`.
* **Серьёзность** растёт с уверенностью спорящих и падает, если возражает одна модель
  против согласного большинства (спор 1:1 — выше в очереди).
* **Калибровка** — сама, по мере ручной разметки (каждые 50 новых меток; D-026): вес
  модели — по её точности против ваших меток (у чисел — по средней ошибке).
* Флаги не удаляются никогда: ручная метка закрывает их (`resolved_by = manual:<имя>`),
  пересчёт без расхождения — `pipeline:recompute`, «закрыть без метки» — `dismissed`.

## CLIP zero-shot

Подсказки — `code/collector/parser/analysis/zoo/clip_prompts.json`: на класс 2–3 фразы,
текстовый эмбеддинг класса — их среднее; вероятности — softmax по классам атрибута.
`scope: face` — кроп лица с полем 50 %, `scope: image` — кадр целиком (фон, тип кадра,
релевантность). Атрибуты с классом `none` (очки, головной убор, маска, борода) — в два
шага: «none / что-то есть», потом «что именно» (иначе `none` проигрывал сумме шести
видов головных уборов — D-017).

## Хранение

| таблица | что | кто пишет |
|---|---|---|
| `face_attribute_predictions` | ответ каждой модели (версия модели в ключе) | анализ; пересчёт — новой строкой/upsert |
| `face_attribute_ensemble` | итог по атрибуту + версия правил | анализ, `calibrate` |
| `manual_labels` | ручные метки, только дописываются; отмена — новая строка | только человек |
| `effective_attributes` (view) | ручная метка, если есть, иначе ансамбль; `manually_verified` | — |
| `review_flags` | «нужна проверка», не удаляются | анализ; закрывает человек |
| `manual_person_assignments`, `manual_face_constraints`, `manual_best_face`, `manual_relevance` | решения по людям — жёсткие ограничения | только человек |
| `face_pairs`, `face_dup_groups`, `face_dup_decisions`, `face_dup_face_decisions` | дубли лиц и решения по ним | пары/группы — анализ; решения — человек (или авто-скрытие, если включено) |

«Подтвердить» (Space/Y) = ручная метка с тем же значением: лицо становится
`manually_verified`, даже если модель была права.

## Горячие клавиши раздела «Разметка»

| где | клавиши |
|---|---|
| Проверка атрибутов: числа (возраст, качество) | цифры, затем `Enter` — своё значение · `Backspace` — стереть цифру · `Esc` — бросить ввод · `Space`/`Y` — согласиться с моделями · `U` — не определить · `Shift`+`Enter` — карточка |
| Проверка атрибутов | `←→↑↓` / `J` `K` — перемещение · `Space`/`Y` — подтвердить · `1`…`9` — значение · `U` — не определить · `X` — нерелевантно · `Z` — отменить · `Enter` — карточка лица · `Shift`+клик — отметить (не войдёт в «подтвердить всё на странице») |
| Нужна проверка | `J`/`K` — по карточкам · `1`…`9` — значение · `U` — не определить · `Space` — согласиться с ансамблем · `D` — закрыть без метки · `Z` — отменить |
| Дубли лиц (группы) | клик — оставить/убрать · `Shift`+клик — отметить «другой человек» · `J`/`K` — по группам · `Enter`/`Space` — применить · `A` — оставить все · `D` — убрать все · `Z` — отменить решение группы |
