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
> YuNet, SFace, MediaPipe, CLIP, модели OFIQ (MIT + Apache-2.0).

## Реестр

| имя | задача | источник / версия | sha256 (начало) | размер | лицензия | CPU, мс* |
|---|---|---|---|---:|---|---:|
| `yunet` | детекция | OpenCV Zoo, `face_detection_yunet_2023mar.onnx` | `8f2383e4` | 0,2 МБ | MIT | 6 |
| `scrfd` | детекция | InsightFace `buffalo_l` v0.7, `det_10g.onnx` | `5838f7fe` | 17 МБ | **некоммерч.** | 65 |
| `mp_detector` | детекция (только через `enable_models`) | MediaPipe BlazeFace short range, float16 v1 | `b4578f35` | 0,2 МБ | Apache-2.0 | 4 |
| `mp_detector_full` | детекция (max) | MediaPipe BlazeFace full range, float16 v1 | `3698b18f` | 1,1 МБ | Apache-2.0 | 2 |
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
| `mivolo` | пол, возраст | MiVOLO v2 (VOLO-D1, 384×384), Hugging Face `iitolstykh/mivolo_v2`, `model.safetensors` | `96efb470` | 115 МБ | Apache-2.0 | 110 |
| `magface` | качество лица 0–100 | OFIQ 1.0 (ISO/IEC 29794-5), `magface_iresnet50_norm.onnx` | `bc03f082` | 174 МБ | MIT + Apache-2.0 | 27 |
| `ofiq_pose` | поворот головы | OFIQ, 3DDFA_V2 `mb1_120x120.onnx` | `efeb7751` | 13 МБ | MIT | 1 |
| `ofiq_occlusion` | перекрытие лица, видимая доля | OFIQ, FaceExtraction `face_occlusion_segmentation_ort.onnx` | `e847464b` | 57 МБ | MIT | 18 |
| `ofiq_expression` | нейтральность выражения | OFIQ: HSEmotion `enet_b0/b2_8_embed_zeroed.onnx` + AdaBoost `hse_1_2_C_adaboost.yml.gz` | `467e6c31`, `9a62be27`, `6555645c` | 16 + 31 + 19 МБ | MIT + Apache-2.0 | 21 (+1 с загрузка) |
| `crfiqa_s` | качество лица | CR-FIQA(S) iResNet50, CASIA-WebFace (`32572backbone.pth`) | `b9f457a6` | 175 МБ | CC BY-NC 4.0 | 25 |
| `crfiqa_l` | качество лица | CR-FIQA(L) iResNet100, MS1MV2 (`181952backbone.pth`) | `5fca2473` | 261 МБ | CC BY-NC 4.0 | 60 |
| `clip_b32` | zero-shot атрибуты, эмбеддинг кадра | OpenAI CLIP ViT-B/32, конфигурация `ViT-B-32-quickgelu` (как при обучении) | (кэш HF) | 0,6 ГБ | MIT | 114** |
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
| детекция | YuNet | YuNet + SCRFD | + MediaPipe (полный диапазон) |
| эмбеддинг | ArcFace | SFace (кластеры) + ArcFace | + FaceNet |
| поза | геометрия + MediaPipe | + 3D-68 | + 3DDFA (OFIQ) |
| глаза/рот/выражение/взгляд | MediaPipe | + 2D-106 + 2×CLIP | + нейтральность OFIQ |
| пол/возраст | genderage + MiVOLO | + FairFace + 2×CLIP | то же |
| качество лица (обученное) | — | MagFace (OFIQ) | + CR-FIQA S и L |
| цвет снимка (цвет/ч/б/сепия) | эвристика cv | + 2×CLIP | то же |
| очки/головной убор/маска/видимость/перекрытие | разбор R18 | + 2×CLIP | + разбор R34 + перекрытие OFIQ |
| свет/фон/тип кадра/релевантность | эвристики cv | + 2×CLIP | то же |

Замеры скорости и памяти по профилям — `SPEED.md`, раздел «Анализ лиц».

## Откуда веса и как проверены

* **FairFace.** Папка моделей из README `dchen236/FairFace` больше не открывается (404);
  файл взят по ссылке из README авторов датасета (`joojs/fairface`, Google Drive).
  Авторы sha256 не публикуют: хэш закреплён по первой загрузке и **побайтно совпал** с
  независимой копией на Hugging Face (`anning01/fairface`) — она же записана зеркалом.
* **MiVOLO v2** — Hugging Face `iitolstykh/mivolo_v2` (ревизия `53393526`), `safetensors` — без
  исполнения кода. Код сети свой (`zoo/mivolo.py`) по исходникам авторов (GitHub
  `WildChlamydia/MiVOLO`, коммит `37475e3`, Apache-2.0): их пакет требует timm 0.8 и torch 2.5.
  Загрузка проверена `strict=True`. Сеть умеет смотреть ещё и фигуру; в анализе — только лицо
  (вход фигуры нулевой, как у авторов для лиц без тела): так она проверена на открытых наборах.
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
* **Этническая принадлежность (по внешности).** FairFace выдаёт её тем же проходом сети
  (7 групп своего датасета); с 2026-10-20 по решению владельца хранится как
  чувствительный атрибут `ethnicity` — оценка модели, не факт; флагов не даёт, в выгрузку
  — только по `--include-sensitive`. Лицензия весов FairFace не указана (датасет CC BY 4.0):
  только некоммерческие исследования. Тон кожи (шкала Монка, ITA°) и цвет глаз — эвристики
  проекта по разбору лица и радужке MediaPipe (`zoo/appearance.py`), тоже оценки.
* **Головы этнической группы (D-058)** — линейные (мультиномиальная логистическая регрессия) по
  эмбеддингам ArcFace и CLIP B16, обучены замером `demographics select` на обучающей части
  FairFace (CC BY 4.0); файлы `configs/ethnicity_heads/*.npz` (только числа, без pickle, ≈15 КБ).
  Голова CLIP — тем же проходом CLIP (версия модели получает метку файла головы), голова ArcFace —
  модель `eth_arcface` (свой проход ArcFace R50, ≈20 мс на лицо). Голосуют только выбранные замером.
* **Модели OFIQ** (поза, перекрытие, выражение) — члены того же архива ISO, sha256 членов
  закреплены по архиву `8ceb6cec…` (2026-10-19). Предобработка — по исходникам OFIQ
  (`HeadPose3DDFAV2.cpp`, `FaceOcclusionSegmentation.cpp`, `ExpressionNeutrality.cpp`).
  Отличия: 5 точек — от наших детекторов (у OFIQ — ADNet 98 точек), выравнивание — по
  наименьшим квадратам; «область лица» перекрытия — эллипс в выровненном кадре (у OFIQ —
  оболочка 98 точек); на повороте > 25° перекрытие не отвечает. У 3DDFA формулы OFIQ кладут
  поворот головы в «pitch», а наклон — в «yaw» (замер против MediaPipe: корреляция −0.99 на
  18 лицах) — переведено к соглашению анализа; крен при повороте > 30° не выдаётся.
* **BlazeFace full range** — файл Google (`…/blaze_face_full_range/float16/1/`), sha256
  закреплён по загрузке; на портрете в 8 % высоты кадра находит лицо, ближний план — нет.

## Оценщики позы головы (`analysis/pose`)

Веса — в `models/pose/…`, sha256 закреплены по загрузке 2026-10-27, все качаются обычным
`python -m scraper models download` (только нужные выбору — `--upgrade`). Все обучены на
**300W-LP** (синтетика из 300W) — веса только для исследований, даже где код MIT/Apache.

| оценщик | веса (источник) | код | вход | выход |
|---|---|---|---|---|
| `sixdrepnet` | 6DRepNet RepVGG-B1g2, `cloud.ovgu.de` (адрес из пакета `sixdrepnet`) | MIT | рамка +20 %, 224, ImageNet | 6D → матрица → Эйлер |
| `sixdrepnet360` | 6DRepNet360 ResNet-50, 300W-LP + CMU Panoptic, `cloud.ovgu.de` | MIT | так же | так же |
| `sixdrepnet360_lp` | 6DRepNet360, только 300W-LP, `cloud.ovgu.de` | MIT | так же | так же |
| `whenet` | WHENet, ONNX из архива PINTO model zoo №106 (член `saved_model_224x224/model_float32.onnx`) | BSD-3 (Huawei) | рамка головы (+25 % по бокам, +40 % сверху), 224 | бины: yaw 3° на ±180°, pitch/roll ±99° |
| `hopenet` | HopeNet robust_alpha1, копия на Hugging Face `public-data/Hopenet` | Apache-2.0 | +40/40/20 %, 224 | бины 3° (66) |
| `fsanet` | FSA-Net 1×1 и var (переобучение на PyTorch, `omasaht/headpose-fsanet-pytorch`) | MIT | +60 %, 64×64, BGR | регрессия, среднее двух |
| `ddfa` | 3DDFA_V2 из архива OFIQ (см. выше) | MIT | кроп OFIQ, 120 | параметры 3DMM |
| `insight3d68`, `insight68_pnp` | InsightFace 1k3d68 (buffalo_l) | MIT; веса некоммерческие | рамка ×1.5, 192 | 68 точек 3D → аффинная подгонка / solvePnP |
| `mediapipe` | Face Landmarker (Google) | Apache-2.0 | кроп +50 % | матрица поворота |

Оси и знаки у моделей разные (у PINTO-WHENet выходы идут как yaw, roll, pitch; у HopeNet,
FSA-Net, WHENet pitch > 0 — голова вверх): приведены к соглашению анализа в коде и
проверены на AFLW2000-3D — подбор по 48 вариантам осей на валидации совпал с родными.
**Найдено попутно:** у `mp_landmarker` и `ofiq_pose` в ансамбле признаков знак pitch был
обратным документированному (отражение кадра, которым проверяли соглашение, pitch не
меняет) — исправлено (версии моделей подняты, ответы пересчитаются).

**Набор для замера:** AFLW2000-3D — `http://www.cbsr.ia.ac.cn/users/xiangyuzhu/projects/3DDFA/Database/AFLW2000-3D.zip`
не отвечает; копия `https://web.archive.org/web/20230320064003id_/…/AFLW2000-3D.zip`
(87 413 900 байт, sha256 `252bc352…e2d8`). Лицензия не указана, производная от AFLW —
только академическое использование; в git не кладётся (`.cache/pose_gt/`). Качает
`python -m scraper datasets download aflw2000` (и `--upgrade`). BIWI — второй тест, см. ниже
«Открытые наборы». Важно: имя файла 6DRepNet
`…_300W_LP_AFLW2000.pth` — протокол «обучение 300W-LP, тест AFLW2000» (AFLW2000 в обучении
не было), но авторы, вероятно, выбирали контрольную точку по AFLW2000 — его цифры на нашем
тесте могут быть чуть оптимистичны.

Не взяты: официальный FSA-Net (Keras/TensorFlow), img2pose (CC BY-NC, Google Drive),
TokenHPE (Google Drive), DirectMHP (GPL-3.0, детектор целого кадра), 6DRepNet от PINTO
(архив 5 ГБ, равен официальному `.pth`).

## Открытые наборы (`analysis/datasets.py`)

Для выбора и подстройки моделей вместо ручной разметки; в git не кладутся (`.cache/`), sha256
каждого файла закреплён в реестре, качает `--upgrade` (шаг 7б) или `python -m scraper datasets download`.

| набор | откуда | размер | sha256 | лицензия |
|---|---|---|---|---|
| AFLW2000-3D | web.archive.org (копия cbsr.ia.ac.cn) | 87 МБ | `252bc352…e2d8` | только академическое использование |
| BIWI Kinect Head Pose | Hugging Face `ZihanWang1029/BIWI` — копия оригинального архива ETH (data.vision.ee.ethz.ch отвечает 403): записи 01…24, 15 678 кадров, файлы и списки совпадают с оригиналом | 2 × ≈3 ГБ | `f5c8ec5d…dc6f`, `60628453…2ae4` | некоммерческие исследования, ссылка на Fanelli et al. (IJCV 2013) |
| LFW (+ pairs.txt, View 2) | figshare (те же файлы, что берёт scikit-learn) | 181 МБ | `055f7d9c…36c0`, `ea42330c…1592` | исследования |
| FairFace, валидация, поле 0.25 | Hugging Face `HuggingFaceM4/FairFace` | 63 МБ | `d0cfac28…a137` | CC BY 4.0 |
| FairFace, обучающая часть (1-й файл из 2, 43 тыс. лиц), поле 0.25 | Hugging Face `HuggingFaceM4/FairFace` | 250 МБ | `acebfc4a…6d06` | CC BY 4.0 |
| CelebA, valid и test (по одному файлу из трёх) | Hugging Face `flwrlabs/celeba` | 2 × 390 МБ | `d4bbce4b…05db`, `c22a47cd…d44a` | некоммерческие исследования (CUHK) |
| UTKFace, выровненные лица 200×200 | Hugging Face `py97/UTKFace-Cropped` — копия архива авторов (ссылка susanqq.github.io/UTKFace больше не работает); 23 708 лиц, возраст и пол в имени файла | 107 МБ | `2c065539…024a7` | некоммерческие исследования |
| CACD, выборка | Hugging Face `34data/CACD` — 8000 фото знаменитостей, возраст в имени файла (в выборке только 14–20 лет) | 189 МБ | `459cd7b6…4545` | некоммерческие исследования |

Из BIWI берётся каждый 5-й кадр (RGB, поза, калибровка), глубина не распаковывается. Метки
этничности FairFace читает только замер `demographics select` (D-058: для баланса датасета, по
разрешению владельца): обучающая часть — обучение голов, валидация — выбор и проверка.

## Что не взято и почему

* **OFIQ целиком** (C++-библиотека: ещё ~20 мер ISO 29794-5) — отдельная сборка; из
  архива взяты MagFace, 3DDFA, FaceExtraction и пара HSEmotion + AdaBoost.
* **8 эмоций HSEmotion** — в архиве OFIQ последний слой обоих HSEmotion **обнулён**
  (LICENSE.md архива), сети выдают только признаки 1280/1408: классы эмоций из них не
  получить. Используется то, ради чего они там лежат, — нейтральность по OFIQ.
* **ADNet, SSD, BiSeNet-400 из OFIQ** — третий детектор/разбор не нужен (свои есть).
* **Поправка смещения классов CLIP** (вычесть средний логит класса по базе) — не сделана:
  в базе хранятся округлённые вероятности, а не логиты, и поправка предполагает
  равновероятные классы — на редких признаках (тату, пирсинг) она «пересправила» бы в
  обратную сторону. Вместо неё — нулевые веса смещённой модели и новые подсказки.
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
