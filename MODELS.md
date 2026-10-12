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

> **Лицензии.** Проект — для исследований, поэтому включены все модели, в том числе
> с некоммерческими весами (решение владельца, DECISIONS D-023): InsightFace `buffalo_l`
> (SCRFD, ArcFace, genderage, 3D-68, 2D-106), разбор лица на CelebAMask-HQ, FaceNet
> (VGGFace2), FairFace, CR-FIQA (CC BY-NC 4.0). Если проект станет коммерческим — их
> нужно выключить (`disable_models` в `analysis_settings.json`) или заменить; свободные:
> YuNet, SFace, MediaPipe, CLIP, MagFace из OFIQ (MIT + Apache-2.0).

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
| `fairface` | пол, возраст | FairFace ResNet34 `res34_fair_align_multi_7_20190809.pt` | `37f2e74c` | 85 МБ | CC BY 4.0 (датасет), веса — исследоват. | 28 |
| `magface` | качество лица 0–100 | OFIQ 1.0 (ISO/IEC 29794-5), `magface_iresnet50_norm.onnx` | `bc03f082` | 174 МБ | MIT + Apache-2.0 | 27 |
| `crfiqa_s` | качество лица | CR-FIQA(S) iResNet50, CASIA-WebFace (`32572backbone.pth`) | `b9f457a6` | 175 МБ | CC BY-NC 4.0 | 25 |
| `crfiqa_l` | качество лица | CR-FIQA(L) iResNet100, MS1MV2 (`181952backbone.pth`) | `5fca2473` | 261 МБ | CC BY-NC 4.0 | 60 |
| `clip_b32` | zero-shot атрибуты, эмбеддинг кадра | OpenAI CLIP ViT-B/32 (open_clip `openai`) | (кэш HF) | 0,6 ГБ | MIT | 114** |
| `clip_b16` | zero-shot атрибуты | OpenCLIP ViT-B/16 LAION-2B `s34b_b88k` | (кэш HF) | 0,6 ГБ | MIT | 77** |
| `geometric5`, `cv` | поза по 5 точкам; свет, фон, тип кадра | код проекта | — | — | — | <1 / 5 |

\* Одно лицо на портрете 512×512 (MacBook, Apple Silicon), вместе с подготовкой кропа.
\*\* Кроп лица + 18 атрибутов; эмбеддинг всего кадра считается один раз на картинку.

Полные sha256 и URL — в `code/collector/parser/analysis/models.py` (`REGISTRY`).

## Профили

`analysis_settings.json`: `"profile": "fast" | "balanced" | "max"` (или `analyze --profile`),
поверх — `"enable_models"` / `"disable_models"`. По умолчанию — `max`: все модели.
Модель, добавленная в профиль, досчитывается на уже разобранных фото обычным
`analyze` (пропускаются только ответы той же версии).

| задача | fast | balanced | max (по умолчанию) |
|---|---|---|---|
| детекция | YuNet | YuNet + SCRFD | + MediaPipe |
| эмбеддинг | ArcFace | SFace (кластеры) + ArcFace | + FaceNet |
| поза | геометрия + MediaPipe | + 3D-68 | то же |
| глаза/рот/выражение/взгляд | MediaPipe | + 2D-106 + 2×CLIP | то же |
| пол/возраст | genderage | + FairFace + 2×CLIP | то же |
| качество лица (обученное) | — | MagFace (OFIQ) | + CR-FIQA S и L |
| цвет снимка (цвет/ч/б/сепия) | эвристика cv | + 2×CLIP | то же |
| очки/головной убор/маска/видимость | разбор R18 | + 2×CLIP | + разбор R34 |
| свет/фон/тип кадра/релевантность | эвристики cv | + 2×CLIP | то же |

Замеры скорости и памяти по профилям — `SPEED.md`, раздел «Анализ лиц».

## Откуда веса и как проверены

* **FairFace.** Папка моделей из README `dchen236/FairFace` больше не открывается (404);
  файл взят по ссылке из README авторов датасета (`joojs/fairface`, Google Drive).
  Авторы sha256 не публикуют: хэш закреплён по первой загрузке и **побайтно совпал** с
  независимой копией на Hugging Face (`anning01/fairface`) — она же записана зеркалом.
* **CR-FIQA S и L** — Google Drive авторов (`fdbtrs/CR-FIQA`); sha256 закреплён по
  первой загрузке (публичного хэша нет). Архитектура iResNet — своя копия кода авторов;
  загрузка проверена `strict=True` (все 477/927 тензоров совпали по именам и формам).
* **MagFace** — из архива моделей OFIQ на портале ISO (`standards.iso.org`); закреплены
  sha256 архива (`8ceb6cec…`) и самой модели. Копия архива у eu-LISA собрана позже и
  побайтно другая, поэтому зеркалом не записана.
* Веса PyTorch (pickle) открываются только `torch.load(weights_only=True)` — без
  исполнения кода; при скачивании файл проверяется так же и удаляется, если внутри не
  одни тензоры. Обрыв загрузки докачивается с места (Google Drive рвёт соединение).
* Шкала CR-FIQA (у авторов только сырое `qs`) подобрана по MagFace: квантили 10–90 % на
  57 лицах Википедии, корреляция с MagFace S — 0.54, L — 0.73.
* **Раса.** FairFace выдаёт и её, но анализ эти выходы не использует и не хранит.

## Что не взято и почему

* **OFIQ целиком** (C++-библиотека: ещё ~20 мер ISO 29794-5) — отдельная сборка; из
  архива взят только MagFace. Остальные модели архива (эмоции HSEmotion, окклюзия,
  разбор лица, поза 3DDFA) — кандидаты в третье мнение для своих атрибутов.
* **InsightFace `FaceAnalysis`** не используется: при отсутствии модели качает архив сам.

## Известные смещения (живая проверка, Википедия)

* CLIP «видит» головной убор и шлем там, где его нет (скафандр, старые фото) — спорные
  случаи уходят человеку; см. DECISIONS D-017.
* genderage на старых чёрно-белых фото «старит» людей: средний возраст 54 против 33 у
  FairFace и 28 у CLIP (32 лица Википедии). Итог по возрасту — взвешенная медиана,
  поэтому одна модель-выброс его не сдвигает (D-024); автокалибровка по ручным меткам
  снизит её вес.
* FairFace на снимке, смещённом относительно его обучающего кропа, ошибается грубо
  (женщина 40 лет → «мужчина 70+»): кроп повторяет dlib `get_face_chip` (D-025).
* MagFace и CR-FIQA чувствительны к выравниванию: кроп строится по наименьшим квадратам,
  а не LMEDS (иначе одно лицо получало 46 и 29, D-025).
* Знаки yaw/pitch между моделями не выверены на повёрнутых лицах — ансамбль сравнивает
  модули (D-016); roll выверен.
