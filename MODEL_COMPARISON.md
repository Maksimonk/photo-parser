# MODEL_COMPARISON — сравнение моделей анализа лиц

_Пример: живой прогон по 5 биографиям Википедии (49 лиц, профиль balanced), ручных меток ещё нет. Свежий отчёт по вашим данным — та же команда._

_Сгенерировано: 2026-10-12 03:57; ручных меток: 0. Команда: `python -m scraper compare-models`._

## age_estimate

Лиц: 49; модели: clip_b16, clip_b32, genderage.

| модель A | модель B | лиц | средняя разница | корреляция |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 4.5 | 0.83 |
| clip_b16 | genderage | 48 | 22.5 | 0.23 |
| clip_b32 | genderage | 48 | 22.6 | 0.29 |

## age_group

Лиц: 49; модели: clip_b16, clip_b32, genderage.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.25 | 0.18 |
| clip_b16 | genderage | 48 | 0.17 | 0.04 |
| clip_b32 | genderage | 48 | 0.15 | 0.03 |

## background

Лиц: 49; модели: clip_b16, clip_b32, cv.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.81 | 0.56 |
| clip_b16 | cv | 43 | 0.44 | 0.08 |
| clip_b32 | cv | 43 | 0.63 | 0.32 |

## expression

Лиц: 49; модели: clip_b16, clip_b32, mp_landmarker.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.56 | 0.17 |
| clip_b16 | mp_landmarker | 42 | 0.79 | 0.34 |
| clip_b32 | mp_landmarker | 42 | 0.48 | 0.10 |

## eye_openness

Лиц: 49; модели: landmark2d106, mp_landmarker.

| модель A | модель B | лиц | средняя разница | корреляция |
|---|---|---:|---:|---:|
| landmark2d106 | mp_landmarker | 42 | 0.5 | 0.73 |

## eyes

Лиц: 49; модели: clip_b16, clip_b32, landmark2d106, mp_landmarker.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.77 | 0.38 |
| clip_b16 | landmark2d106 | 48 | 0.71 | 0.00 |
| clip_b16 | mp_landmarker | 42 | 0.76 | 0.00 |
| clip_b32 | landmark2d106 | 48 | 0.81 | 0.00 |
| clip_b32 | mp_landmarker | 42 | 0.83 | 0.00 |
| landmark2d106 | mp_landmarker | 42 | 1.00 | 1.00 |

## face_mask

Лиц: 49; модели: clip_b16, clip_b32, parsing_r18.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.96 | 0.00 |
| clip_b16 | parsing_r18 | 47 | 0.79 | -0.04 |
| clip_b32 | parsing_r18 | 47 | 0.83 | 0.00 |

## face_visibility **(одна модель)**

Лиц: 49; модели: parsing_r18.

## facial_hair

Лиц: 49; модели: clip_b16, clip_b32.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.79 | 0.60 |

## gaze_at_camera

Лиц: 49; модели: clip_b16, clip_b32, mp_landmarker.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.75 | 0.35 |
| clip_b16 | mp_landmarker | 42 | 0.48 | 0.04 |
| clip_b32 | mp_landmarker | 42 | 0.38 | -0.10 |

## gender

Лиц: 49; модели: clip_b16, clip_b32, genderage.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.96 | 0.92 |
| clip_b16 | genderage | 48 | 0.69 | 0.38 |
| clip_b32 | genderage | 48 | 0.69 | 0.40 |

## glasses

Лиц: 49; модели: clip_b16, clip_b32, parsing_r18.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.94 | 0.38 |
| clip_b16 | parsing_r18 | 47 | 0.91 | 0.31 |
| clip_b32 | parsing_r18 | 47 | 0.96 | 0.32 |

## hair_over_eyes

Лиц: 49; модели: clip_b16, clip_b32, parsing_r18.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.96 | 0.00 |
| clip_b16 | parsing_r18 | 47 | 0.98 | 0.00 |
| clip_b32 | parsing_r18 | 47 | 0.94 | -0.03 |

## head_pose

Лиц: 49; модели: geometric5, landmark3d68, mp_landmarker.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| geometric5 | landmark3d68 | 49 | 0.63 | 0.40 |
| geometric5 | mp_landmarker | 42 | 0.69 | 0.48 |
| landmark3d68 | mp_landmarker | 42 | 0.90 | 0.82 |

## headwear

Лиц: 49; модели: clip_b16, clip_b32, parsing_r18.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.50 | 0.27 |
| clip_b16 | parsing_r18 | 47 | 0.57 | 0.03 |
| clip_b32 | parsing_r18 | 47 | 0.32 | -0.01 |

## heavy_makeup_or_filter

Лиц: 49; модели: clip_b16, clip_b32.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.79 | 0.50 |

## image_type

Лиц: 49; модели: clip_b16, clip_b32, cv.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.58 | 0.17 |
| clip_b16 | cv | 48 | 0.90 | 0.14 |
| clip_b32 | cv | 48 | 0.54 | 0.05 |

## lighting

Лиц: 49; модели: clip_b16, clip_b32, cv.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.33 | 0.12 |
| clip_b16 | cv | 48 | 0.44 | 0.10 |
| clip_b32 | cv | 48 | 0.17 | -0.05 |

## mouth

Лиц: 49; модели: clip_b16, clip_b32, landmark2d106, mp_landmarker.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.52 | 0.06 |
| clip_b16 | landmark2d106 | 48 | 0.50 | -0.04 |
| clip_b16 | mp_landmarker | 42 | 0.45 | 0.00 |
| clip_b32 | landmark2d106 | 48 | 0.23 | 0.01 |
| clip_b32 | mp_landmarker | 42 | 0.21 | 0.00 |
| landmark2d106 | mp_landmarker | 42 | 0.98 | 0.00 |

## mouth_openness

Лиц: 49; модели: landmark2d106, mp_landmarker.

| модель A | модель B | лиц | средняя разница | корреляция |
|---|---|---:|---:|---:|
| landmark2d106 | mp_landmarker | 42 | 0.4 | -0.21 |

## multiple_faces **(одна модель)**

Лиц: 49; модели: cv.

## piercing_visible

Лиц: 49; модели: clip_b16, clip_b32, parsing_r18.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.25 | 0.00 |
| clip_b16 | parsing_r18 | 47 | 0.98 | 0.00 |
| clip_b32 | parsing_r18 | 47 | 0.28 | 0.01 |

## pitch

Лиц: 49; модели: landmark3d68, mp_landmarker.

| модель A | модель B | лиц | средняя разница | корреляция |
|---|---|---:|---:|---:|
| landmark3d68 | mp_landmarker | 42 | 2.6 | 0.43 |

## relevance

Лиц: 49; модели: clip_b16, clip_b32.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.79 | 0.30 |

## roll

Лиц: 49; модели: geometric5, landmark3d68, mp_landmarker.

| модель A | модель B | лиц | средняя разница | корреляция |
|---|---|---:|---:|---:|
| geometric5 | landmark3d68 | 49 | 3.0 | 0.62 |
| geometric5 | mp_landmarker | 42 | 1.9 | 0.76 |
| landmark3d68 | mp_landmarker | 42 | 1.7 | 0.74 |

## tattoo_visible

Лиц: 49; модели: clip_b16, clip_b32.

| модель A | модель B | лиц | совпадение | каппа Коэна |
|---|---|---:|---:|---:|
| clip_b16 | clip_b32 | 48 | 0.71 | 0.43 |

## visible_pct **(одна модель)**

Лиц: 49; модели: parsing_r18.

## yaw

Лиц: 49; модели: geometric5, landmark3d68, mp_landmarker.

| модель A | модель B | лиц | средняя разница | корреляция |
|---|---|---:|---:|---:|
| geometric5 | landmark3d68 | 49 | 7.3 | 0.84 |
| geometric5 | mp_landmarker | 42 | 7.1 | 0.95 |
| landmark3d68 | mp_landmarker | 42 | 3.4 | 0.94 |

## Флаги ручной проверки

| проверка | причина | статус | сколько |
|---|---|---|---:|
| age_estimate | numeric_spread | open | 40 |
| headwear | models_disagree | open | 30 |
| age_group | models_disagree | open | 21 |
| mouth | models_disagree | open | 20 |
| background | models_disagree | open | 18 |
| piercing_visible | models_disagree | open | 16 |
| lighting | low_agreement | open | 15 |
| age_group | low_agreement | open | 14 |
| head_pose | models_disagree | open | 14 |
| headwear | models_disagree | resolved | 13 |
| gaze_at_camera | low_agreement | open | 12 |
| expression | models_disagree | open | 11 |
| gender | models_disagree | open | 11 |
| image_type | models_disagree | open | 11 |
| facial_hair | low_agreement | open | 10 |
| tattoo_visible | low_agreement | open | 10 |
| face_mask | models_disagree | open | 9 |
| facial_hair | low_agreement | resolved | 9 |
| heavy_makeup_or_filter | low_agreement | open | 9 |
| lighting | models_disagree | open | 8 |
| yaw | numeric_spread | open | 7 |
| relevance | low_agreement | open | 6 |
| face_detection | face_count_mismatch | open | 5 |
| mouth | low_agreement | open | 5 |
| eyes | models_disagree | open | 4 |
| relevance | models_disagree | open | 4 |
| tattoo_visible | models_disagree | open | 4 |
| expression | low_agreement | open | 3 |
| eyes | low_agreement | open | 3 |
| gaze_at_camera | models_disagree | open | 3 |
| glasses | models_disagree | resolved | 3 |
| face_mask | models_disagree | resolved | 2 |
| head_pose | low_agreement | open | 2 |
| roll | numeric_spread | open | 2 |
| eyes | single_model_low_conf | open | 1 |
| face_mask | low_agreement | resolved | 1 |
| gender | low_agreement | open | 1 |
| glasses | low_agreement | open | 1 |
| hair_over_eyes | models_disagree | open | 1 |
| headwear | low_agreement | open | 1 |
| headwear | low_agreement | resolved | 1 |
| heavy_makeup_or_filter | models_disagree | open | 1 |
| identity | identity_disagree | open | 1 |
| piercing_visible | low_agreement | open | 1 |
| pitch | numeric_spread | open | 1 |
