# MODELS — модели анализа лиц

Все модели работают на CPU (Apple Silicon — через CoreML/Metal, где библиотека умеет
сама), без LLM. Веса не коммитятся: файлы — в `./models/`, веса библиотек (CLIP,
FaceNet) — в `./.cache/` проекта, не в домашней папке. Скачиваются только явно:

```bash
python -m scraper models download      # всё, что есть в реестре
python -m scraper models list          # что скачано
```

Каждый файл сверяется по sha256 (член архива — тоже), оборванная загрузка не оставляет
«почти модель». Вне `models download` библиотеки в сеть не ходят (HuggingFace и torch —
в офлайн-режиме; обёртку `insightface.app.FaceAnalysis`, которая качает модели молча,
код не использует).

> **Лицензии.** Веса InsightFace (`buffalo_l`: SCRFD, ArcFace, genderage, 3D-68, 2D-106) —
> **только некоммерческие исследования**. Разбор лица BiSeNet обучен на CelebAMask-HQ —
> тоже **некоммерческий** датасет. FaceNet (VGGFace2) — исследовательские веса. Для
> коммерческого использования эти модели нужно выключить (`disable_models` в
> `analysis_settings.json`) или заменить; YuNet, SFace, MediaPipe, CLIP — свободные.

## Реестр

| имя | задача | источник / версия | sha256 (начало) | размер | лицензия | CPU, мс* |
|---|---|---|---|---:|---|---:|
| `yunet` | детекция | OpenCV Zoo, `face_detection_yunet_2023mar.onnx` | `8f2383e4` | 0,2 МБ | MIT | 6 |
| `scrfd` | детекция | InsightFace `buffalo_l` v0.7, `det_10g.onnx` | `5838f7fe` | 17 МБ | **некоммерч.** | 65 |
| `mp_detector` | детекция | MediaPipe BlazeFace short range, float16 v1 | `b4578f35` | 0,2 МБ | Apache-2.0 | 4 |
| `sface` | эмбеддинг (128) | OpenCV Zoo, `face_recognition_sface_2021dec.onnx` | `0ba9fbfa` | 39 МБ | Apache-2.0 | 13 |
| `arcface` | эмбеддинг (512) | InsightFace `buffalo_l`, `w600k_r50.onnx` | `4c06341c` | 174 МБ | **некоммерч.** | 21 |
| `facenet` | эмбеддинг (512) | facenet-pytorch, InceptionResnetV1 VGGFace2 | (кэш torch) | 107 МБ | исследоват. | 25 |
| `genderage` | пол, возраст | InsightFace `buffalo_l`, `genderage.onnx` | `4fde69b1` | 1,3 МБ | **некоммерч.** | 2 |
| `landmark3d68` | поза (3D-68) | InsightFace `buffalo_l`, `1k3d68.onnx` | `df5c06b8` | 144 МБ | **некоммерч.** | 37 |
| `landmark2d106` | глаза, рот (2D-106) | InsightFace `buffalo_l`, `2d106det.onnx` | `f001b856` | 5 МБ | **некоммерч.** | 3 |
| `mp_landmarker` | 478 точек, радужка, blendshapes, поза | MediaPipe Face Landmarker float16 v1 | `64184e22` | 3,8 МБ | Apache-2.0 | 17 |
| `parsing_r18` | разбор лица (19 классов) | yakhyo/face-parsing v0.0.1, BiSeNet ResNet18 | `0d9bd318` | 53 МБ | MIT код, CelebAMask-HQ **некоммерч.** | 74 |
| `parsing_r34` | разбор лица | то же, ResNet34 | `5b805bba` | 94 МБ | то же | 103 |
| `clip_b32` | zero-shot атрибуты, эмбеддинг кадра | OpenAI CLIP ViT-B/32 (open_clip `openai`) | (кэш HF) | 0,6 ГБ | MIT | 114** |
| `clip_b16` | zero-shot атрибуты | OpenCLIP ViT-B/16 LAION-2B `s34b_b88k` | (кэш HF) | 0,6 ГБ | MIT | 77** |
| `geometric5`, `cv` | поза по 5 точкам; свет, фон, тип кадра | код проекта | — | — | — | <1 / 5 |

\* Одно лицо на портрете 512×512 (MacBook, Apple Silicon), вместе с подготовкой кропа.
\*\* Кроп лица + 18 атрибутов; эмбеддинг всего кадра считается один раз на картинку.

Полные sha256 и URL — в `code/collector/parser/analysis/models.py` (`REGISTRY`).

## Профили

`analysis_settings.json`: `"profile": "fast" | "balanced" | "max"` (или `analyze --profile`),
поверх — `"enable_models"` / `"disable_models"`.

| задача | fast | balanced (по умолчанию) | max |
|---|---|---|---|
| детекция | YuNet | YuNet + SCRFD | + MediaPipe |
| эмбеддинг | ArcFace | SFace (кластеры) + ArcFace | + FaceNet |
| поза | геометрия + MediaPipe | + 3D-68 | то же |
| глаза/рот/выражение/взгляд | MediaPipe | + 2D-106 + 2×CLIP | то же |
| пол/возраст | genderage | + 2×CLIP | то же |
| очки/головной убор/маска/видимость | разбор R18 | + 2×CLIP | + разбор R34 |
| свет/фон/тип кадра/релевантность | эвристики cv | + 2×CLIP | то же |

Замеры скорости и памяти по профилям — `SPEED.md`, раздел «Анализ лиц».

## Что не взято и почему

* **FairFace** (пол/возраст): веса лежат на Google Drive без стабильной ссылки и sha —
  третье мнение по полу/возрасту дают два CLIP.
* **CR-FIQA / MagFace** (обученная оценка качества лица): веса тоже только на Google Drive;
  качество — «паспортность» из компонентов (поза, резкость, свет, видимость…).
* **OFIQ** (эталон ISO/IEC 29794-5) — на будущее: C++-библиотека, отдельная сборка.
* **InsightFace `FaceAnalysis`** не используется: при отсутствии модели качает архив сам.

## Известные смещения (живая проверка, Википедия)

* CLIP «видит» головной убор и шлем там, где его нет (скафандр, старые фото) — спорные
  случаи уходят человеку; см. DECISIONS D-017.
* genderage на старых чёрно-белых фото «старит» людей: в среднем на 22 года против
  CLIP (MODEL_COMPARISON.md) — кандидат на калибровку по ручным меткам.
* Знаки yaw/pitch между моделями не выверены на повёрнутых лицах — ансамбль сравнивает
  модули (D-016); roll выверен.
