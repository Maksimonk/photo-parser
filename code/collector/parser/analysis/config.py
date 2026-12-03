"""Настройки этапа анализа лиц: пороги, веса, пути.

Значения по умолчанию подобраны и объяснены в ``ANALYSIS.md``. Переопределить
можно JSON-файлом ``<database_dir>/analysis_settings.json`` (путь меняет
``PHOTO_PARSER_ANALYSIS_SETTINGS``): отсутствующие ключи берутся по умолчанию,
неизвестные — игнорируются с предупреждением. Веса качества ``weights``
сливаются со значениями по умолчанию по ключам.

Пути, как и в ``parser.config``, — функции, а не константы: тесты и CLI
меняют окружение на ходу.

    PHOTO_PARSER_MODELS_DIR            веса моделей (по умолчанию <корень проекта>/models)
    PHOTO_PARSER_EXPORT_DIR            выгрузка лучших кадров (по умолчанию <корень>/export)
    PHOTO_PARSER_PHOTOS_DIR            папки raw / faces / annotated (по умолчанию <data>/photos)
    PHOTO_PARSER_ANALYSIS_SETTINGS     JSON с порогами (по умолчанию <database>/analysis_settings.json)
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .. import config as base_config

SETTINGS_FILENAME = "analysis_settings.json"
LOCK_FILENAME = "analysis.lock"
MODELS_DIRNAME = "models"
EXPORT_DIRNAME = "export"

# строгий отбор (D-084): кадр лица — тот, что уходит в папку лиц и рисуется рамкой на фото (общая
# рамка детекторов + запас, 3:4, ``frame.py``), — не ниже 400 px по высоте на исходном фото. Владелец
# (2026-11-19): «вся рамка с лицом в высоту не менее 400 пикселей». Поменять или выключить (0) —
# «Настройки анализа». Функции по умолчанию читают константы при создании настроек — тесты задают
# их сами (conftest: 0, тестовые картинки мелкие)
MIN_FACE_FRAME_PX = 400
# высота самого лица (линия роста волос — подбородок, D-078) с D-084 — только фильтр в «Лицах»:
# по умолчанию не отбор (0); задать порог можно в настройках, как раньше
MIN_FACE_HEIGHT_PX = 0
# резкая высота лица (D-095): до какой высоты лицо можно уменьшить, чтобы оно стало резким; ниже — «размыто»
MIN_SHARP_HEIGHT_PX = 300
# фото без лиц — в карантин после прохода анализа (D-078): владелец — включено по умолчанию;
# тесты выключают заранее (conftest), свои — с явной настройкой
AUTO_DELETE_NO_FACE = True

# Компоненты качества «похожести на фото на документ» и их веса в total.
# Сумма не обязана быть 1: total нормируется на сумму весов.
DEFAULT_WEIGHTS: dict[str, float] = {
    "pose": 0.25,
    "sharpness": 0.20,
    "resolution": 0.20,
    "exposure": 0.10,
    "eyes_open": 0.05,
    "occlusion": 0.10,
    "centering": 0.10,
    # обученная оценка качества (MagFace/CR-FIQA, ансамбль face_quality 0–100):
    # учитывается, только когда модели качества посчитали лицо
    "fiqa": 0.30,
}


@dataclass
class AnalysisConfig:
    """Все пороги и веса этапа анализа. Единицы — в комментариях к полям."""

    # --- prefilter -------------------------------------------------------
    min_side: int = 64  # px: меньшая сторона картинки ниже — too_small
    # Хэмминг по 64-битному dHash; < 0 — поиск почти-дубликатов выключен
    phash_threshold: int = 6

    # --- detect ----------------------------------------------------------
    detect_max_side: int = 1280  # px: большие кадры уменьшаются перед детектором
    detect_score_floor: float = 0.5  # ниже — детектор вообще не возвращает лицо
    detect_nms_threshold: float = 0.3
    detect_top_k: int = 5000
    min_det_score: float = 0.7  # ниже — faces.reject_reason = low_confidence
    # лицо меньше этой доли меньшей стороны кадра — фон/толпа (too_small); 0 — не проверять
    # (D-074: владелец убрал отбор «5 % кадра»; размер лица — min_face_px / min_inter_eye_px)
    min_face_fraction: float = 0.0
    min_face_px: int = 40  # абсолютный минимум меньшей стороны рамки лица
    # строгий отбор (D-084): высота кадра лица на исходном фото, px — кадр кропа «как на документы»
    # (frame.py: общая рамка детекторов + запас face_crop_expand, 3:4; часть за краем фото тоже
    # считается — она в кропе чёрная); меньше — too_small. 0 — не проверять
    min_face_frame_px: int = field(default_factory=lambda: MIN_FACE_FRAME_PX)
    # высота самого лица от линии роста волос до низа подбородка, px (D-078, face_height: точки
    # MediaPipe, наклон головы учтён; без точек — рамка × 1,05); меньше — too_small. С D-084 по
    # умолчанию 0 — не отбор, только фильтр «Высота лица» в «Лицах»
    min_face_height_px: int = field(default_factory=lambda: MIN_FACE_HEIGHT_PX)
    # «паспортное соответствие» (analysis/passport.py, ICAO 9303 / ISO/IEC 29794-5): грубые
    # нарушения (глаза закрыты или не видны, рот широко открыт, лицо закрыто, лицо в темноте
    # или в пересвете) — отказ passport; остальное — только предупреждения. False — не отказывать
    passport_filter: bool = True
    # «живое лицо на фото» против рисунка, статуи, маски, рендера, логотипа (CLIP, face_realness):
    # средняя по моделям вероятность «не живое» не ниже порога — отказ not_live; больше 1 — не проверять
    not_live_min: float = 0.6
    cartoon_filter: bool = True  # эвристика «рисунок/мультфильм» → not_photo
    # доля «плоских» пикселей внутри лица, начиная с которой лицо — не фото
    cartoon_flat_fraction: float = 0.55
    # ложное лицо (not_face): по разбору видно меньше этой доли лица, %. Живая база: у
    # годных лиц ≈ 93 %, у ложных на технике (iPad) — 1–2 %
    not_face_visible_pct: float = 25.0
    # лицо нашёл только один детектор из нескольких и с уверенностью ниже — не лицо
    not_face_single_score: float = 0.85

    # --- quality ---------------------------------------------------------
    # px между глазами: меньше — too_small; 0 — не проверять (D-083: владелец убрал этот отбор, размер
    # лица задаёт высота кадра min_face_frame_px, D-084)
    min_inter_eye_px: float = 0.0
    resolution_target_px: float = 90.0  # px между глазами, дающие resolution_score = 1
    # резкость = дисперсия лапласиана нормированного кропа 112×112;
    # score = 1 - exp(-sharpness / sharpness_scale)
    # шкала LoG-резкости (замер на портрете NASA, лицо 90 px: резкий ≈63,
    # размытие σ=1 ≈24, σ=2 ≈8, σ=3 ≈3.5; лицо 36 px резкий ≈31)
    sharpness_scale: float = 20.0
    blur_min_sharpness: float = 12.0  # ниже — blurry (отсекает размытие от σ≈2)
    # резкая высота лица, px (D-095: высота × min(1, 2 / размытие в px снимка)); ниже — blurry; 0 — не проверять
    min_sharp_height_px: int = field(default_factory=lambda: MIN_SHARP_HEIGHT_PX)
    # обученная оценка качества лица (face_quality, 0–100) ниже — low_quality; None — порог из
    # `python -m scraper quality select` (configs/quality_thresholds.yaml), 0 — не проверять
    min_face_quality: Optional[float] = None
    # geometric — отношения по осям (по умолчанию); pnp — cv2.solvePnP (SQPnP)
    pose_method: str = "geometric"
    pose_sigma_yaw: float = 20.0  # градусы: ширина гауссова спада pose_score
    pose_sigma_pitch: float = 20.0
    pose_sigma_roll: float = 30.0
    max_yaw: float = 45.0  # градусы: больше — extreme_pose
    max_pitch: float = 35.0
    margin_fraction: float = 0.25  # желаемое поле вокруг лица, доля размера лица

    # --- фильтр позы «анфас» (analysis/pose) -----------------------------------------
    # лицо годно, если направление лица в конусе вокруг оси камеры:
    # cos θ = cos(yaw)·cos(pitch) ≤ pose_max_cone (не отдельные пороги по осям)
    pose_filter: bool = True
    pose_max_cone: float = 15.0  # градусы
    pose_max_roll: Optional[float] = 15.0  # наклон в плоскости кадра; None — не проверять
    # auto — выбранное `python -m scraper pose select` (configs/pose_selected.yaml);
    # имя оценщика (mediapipe, ddfa, sixdrepnet…) или ensemble — переопределить выбор
    pose_backend: str = "auto"
    # полоса у границы конуса и порог расхождения ансамбля (uncertain); None — как в выборе
    pose_margin: Optional[float] = None
    pose_max_spread: Optional[float] = None
    pose_shift: Optional[float] = None  # сдвиг порога решения, градусы; None — как в выборе
    # «не уверен» (оценщики спорят, у границы, позу не оценить): reject — отказ без человека
    # (фильтр пропускает только подтверждённый анфас), ask — вопрос в «Разметке»
    pose_uncertain: str = "reject"
    # единогласие оценщиков позы (D-062): лицо годно, только если КАЖДЫЙ ответивший оценщик
    # ансамбля видит анфас (конус ≤ порога решения + pose_unanimous_slack); иначе — «поворот
    # неясен» (отказ при pose_uncertain = reject). Ансамбль на лице не собрался (ответил один из
    # трёх) и решает запасной оценщик — тоже неясен.
    # Выбор на AFLW2000-3D (валидация): ложных «анфас» за допуском 2.0 → 1.0 %, на отложенных
    # AFLW-тест 1.9 → 1.8 %, BIWI 4.2 → 1.7 %, ценой ~10 % настоящих анфасов (полнота 0.83 → 0.73).
    # False — как до D-062 (решает большинство: медиана по конусу)
    pose_unanimous: bool = True
    # градусы: насколько каждый оценщик может выйти за порог решения при единогласии
    # (0 — строго; 1–2 — мягче: AFLW-валидация 1 → полнота 0.77, ложных 1.8 %)
    pose_unanimous_slack: float = 0.0
    # допуск для выбора (`pose select`): лицо за порогом не дальше стольких градусов —
    # не ошибка (15° — граница примерная)
    pose_tolerance: float = 3.0
    pose_fallback: bool = True  # выбранный не ответил — следующий по рейтингу
    pose_min_confidence: float = 0.0  # ниже — считать, что не ответил (и взять запасной)
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    # --- cluster ---------------------------------------------------------
    # средний косинус лица ко всем лицам персоны (средняя связь, как в
    # --recluster); 0.363 — порог OpenCV для пары лиц SFace, берём строже (ANALYSIS.md)
    cluster_threshold: float = 0.40
    # у других моделей своя шкала косинуса: тот же порог дробил людей (профиль fast
    # с ArcFace: 29 персон вместо 24 на Википедии). Значения — как у проверки «тот же»
    cluster_thresholds: dict[str, float] = field(
        default_factory=lambda: {"arcface": 0.30, "facenet": 0.50})
    # больше — жадная перекластеризация вместо O(n²) памяти (5000 лиц ≈ 100 МБ)
    recluster_max_faces: int = 5000

    # --- зоопарк моделей ----------------------------------------------------
    # fast — по одной лёгкой модели на задачу; balanced — по две-три на ключевые;
    # max (по умолчанию) — все доступные (zoo/registry.py). enable/disable — поправки поверх.
    profile: str = "max"
    enable_models: list[str] = field(default_factory=list)
    disable_models: list[str] = field(default_factory=list)
    # личность (персоны, дубли людей) — этой моделью (D-064): ArcFace различает людей намного
    # лучше SFace — на LFW при пороге 0.30 повторов человека 2 против 6–8, «потерянных» (слитых
    # с чужим) 17–19 против 142–173; остальные эмбеддеры — второе мнение (флаги identity)
    cluster_embedder: str = "arcface"

    # --- дубли лиц (один человек на нескольких фото) --------------------------------
    face_dup_k: int = 8  # соседей на лицо: пары не «все со всеми»
    face_dup_min_similarity: float = 0.30  # косинус основного эмбеддера, ниже — не пара
    face_dup_phash: int = 8  # dHash ≤ — тот же снимок
    face_dup_clip: float = 0.96  # CLIP картинок ≥ — тот же снимок
    # один человек — одно лицо в наборе (D-064): остальные снимки человека (другие сайты, ракурсы)
    # скрываются сами, остаётся лучший кадр (качество + поворот); откат — «Скрыто автоматически»
    person_one_face: bool = True
    # True (по умолчанию) — у уверенных дублей (тот же снимок, все модели «тот же человек»)
    # худший скрывается сам: решение source=auto, откат одной кнопкой, файлы не трогаются;
    # False — каждый дубль решает человек на странице «Дубли лиц»
    face_dup_auto_remove: bool = True
    # полные дубли фото (D-076): тот же снимок в другом размере/формате/сжатии склеивается сам —
    # лучшая копия остаётся, остальные файлы — в карантин collector/deleted/ (analysis/photo_dups.py);
    # False — только поиск (python -m scraper dedup photos --dry-run)
    photo_dups_auto: bool = True
    # фото без лиц (D-078): после прохода анализа снимки, где анализ закончен и лиц не нашёл (как
    # «База фото» → «лиц нет»), уходят в карантин collector/deleted/<время>/ (analysis/photo_base.py:
    # auto_delete_no_face). Во время сбора — откладывается. False — только кнопкой в «Базе фото»
    auto_delete_no_face: bool = field(default_factory=lambda: AUTO_DELETE_NO_FACE)

    # --- папки для человека: data/photos/{raw,faces,annotated} (analysis/folders.py) ---
    photos_folders: bool = True  # досчитывать в конце каждого анализа
    face_crop_mode: str = "id"  # id — как фото на документы; tight — только лицо с полем
    # id: общая рамка всех детекторов лица увеличивается на эту долю (0.4 — голова целиком,
    # как на паспорт; 0.15 — только лицо, лоб и волосы срезаются) и дополняется до 3:4
    face_crop_expand: float = 0.4
    # id: край кадра (до 3:4) — не дальше этой доли размера лица от самого лица: один детектор,
    # обведший лицо намного шире остальных, не раздувает кадр (0 — без предела)
    face_crop_max_margin: float = 0.3
    face_crop_aspect: float = 0.75  # id: ширина / высота кадра (3:4)
    face_crop_tight_margin: float = 0.15  # tight: поле вокруг головы целиком (доля её размера)
    # выпрямить кроп к 0° (наклон — голосование линии глаз и оценщиков позы); часть кадра
    # за краем фото — чёрная, лицо остаётся на месте
    face_crop_level: bool = True
    # другие лица, попавшие в кадр (D-063, analysis/isolate.py): своё лицо не трогается никогда.
    # blur (по умолчанию, D-070) — голова соседа размывается по Гауссу так, что детектор лиц её
    # больше не находит, и ещё сильнее с запасом; trim — кадр подрезается со стороны соседа
    # (чёрным), остаток головы закрывается серым; cover — голова закрывается серым; off — не трогать
    face_crop_others: str = "blur"
    # прежний ключ (D-055): false — как face_crop_others = off
    face_crop_blur_others: bool = True
    # фон «как на паспорт» (D-091, D-093, analysis/background.py): вторая версия каждого кропа — человек
    # пиксель в пиксель как на кропе, фон целиком face_bg_color (белый); граница чёткая, без размытия.
    # Исходный кроп остаётся рядом; маска выреза (чёрно-белый PNG) — третьей версией (face_bg_mask).
    face_bg_enabled: bool = True
    # чем отделять фон: auto — сервис bgremove (если задан face_bg_service), иначе BiRefNet-portrait на этой
    # машине (если скачан), иначе MediaPipe + BiSeNet; birefnet / mediapipe — только это
    face_bg_engine: str = "auto"
    # адрес сервиса bgremove (Docker, code/bgremove), например http://127.0.0.1:8080; пусто — без сервиса.
    # Ключ — face_bg_service_key или переменная окружения PHOTO_PARSER_BGREMOVE_KEY
    face_bg_service: str = ""
    face_bg_service_key: str = ""
    face_bg_mask: bool = True  # хранить маску выреза: photos/faces_mask/, faces_mask/ в выгрузке
    # второе мнение BiSeNet к маске MediaPipe (только движок mediapipe: тёмные волосы на тёмном фоне)
    face_bg_parsing: bool = True
    # проверка выреза на адекватность (голова над лбом, симметрия, прямой разрез, согласие моделей) и что
    # делать с сомнительным: keep — сохранить и отметить, skip — версию с фоном не делать
    face_bg_check: bool = True
    face_bg_suspicious: str = "keep"
    # чёрные поля кадра за краем фото — всегда фон; лишнее вне силуэта «голова + плечи» по точкам лица — фон
    face_bg_fill: bool = True
    face_bg_trim: bool = True
    face_bg_color: str = "#FFFFFF"
    # перед моделями (поворот головы, атрибуты, возраст/пол…) соседние лица закрываются серым:
    # модель с запасом вокруг лица анализирует только своё лицо (D-063); ответы таких лиц
    # пишутся с версией «+iso» и пересчитываются сами
    face_isolate_models: bool = True
    # не используются (прежние кропы: доля лица в кадре, дорисовка краёв); оставлены, чтобы
    # старые analysis_settings.json не давали предупреждений
    face_crop_face_height: float = 0.6
    face_crop_padding: str = "replicate"

    # --- вопросы человеку (D-062) -----------------------------------------------------
    # True (по умолчанию) — пол, возраст, этническая группа, тон кожи, «лицо ли это» (детекторы,
    # релевантность, живое лицо) и признаки поворота решают модели сами (лучшая оценка консенсуса);
    # их вопросы — необязательные: хранятся с низкой важностью, видны в «Разметить» только с
    # «мелкими вопросами» и не входят в «ждут разметки». На годность лица они не влияют и не
    # влияли. False — спорные случаи по этим темам снова в очереди по умолчанию
    review_optional_auto: bool = True

    # --- автокалибровка ансамбля по ручным меткам (analysis/autocal.py) --------------
    auto_calibrate: bool = True  # False — только командой calibrate
    auto_calibrate_every: int = 50  # новых ручных меток с прошлой калибровки

    # --- зонды по эмбеддингам CLIP (analysis/probes.py): дообучение по ручным меткам ----------
    probe_auto: bool = True  # False — зонды обучаются только командой
    probe_auto_min_new_labels: int = 30  # новых ручных меток с прошлого обучения
    probe_auto_min_interval_minutes: float = 60.0  # не чаще, чем раз в столько минут
    probe_auto_time_budget_seconds: float = 600.0  # время на одно автообучение

    # --- видео (кадры с лицами → картинки анализа) -------------------------------
    # секунд между проверяемыми кадрами; 0 — каждый кадр (D-066: лица прослеживаются по кадрам)
    video_frame_interval: float = 0.0
    video_max_frames: int = 300  # сохранённых кадров с лицами на видео, не больше
    video_frames_per_track: int = 5  # лучших кадров на человека (след) — уходят в анализ
    video_min_face_score: float = 0.7  # уверенность детектора, ниже — кадр без лица
    video_jpeg_quality: int = 92

    # --- проверка полноты расчёта (analysis/completeness.py, D-069) ---------------
    # раз в столько минут (и при запуске дашборда) проверить, что у каждого фото посчитаны все
    # параметры текущей версией; недосчитанное — фоновый проход анализа. 0 — не проверять
    completeness_check_minutes: int = 30
    # пункт, который проход не досчитал (модель недоступна, фото битое), — снова не раньше чем
    # через столько часов
    completeness_retry_hours: float = 6.0

    # --- очередь ---------------------------------------------------------
    batch_size: int = 32
    max_attempts: int = 5
    retry_base_seconds: float = 30.0
    retry_max_seconds: float = 6 * 3600.0
    lease_seconds: float = 600.0

    # --- export ----------------------------------------------------------
    export_jpeg_quality: int = 95
    # «фон удалён»: доля прозрачных пикселей не меньше этой (столбец cutout, --cutouts)
    cutout_min_share: float = 0.05
    face_crop_margin: float = 0.4  # поле вокруг рамки лица в _face.jpg, доля размера

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def threshold_for(self, embedder: Optional[str]) -> float:
        """Порог кластеризации для модели-эмбеддера (SFace — ``cluster_threshold``)."""
        if embedder and embedder != "sface" and embedder in self.cluster_thresholds:
            return float(self.cluster_thresholds[embedder])
        return float(self.cluster_threshold)

    def normalized_weights(self) -> dict[str, float]:
        """Веса с отброшенными неизвестными ключами и отрицательными значениями."""
        weights = {}
        for name in DEFAULT_WEIGHTS:
            value = float(self.weights.get(name, DEFAULT_WEIGHTS[name]))
            weights[name] = max(0.0, value)
        return weights


def settings_path() -> str:
    return os.environ.get("PHOTO_PARSER_ANALYSIS_SETTINGS") or os.path.join(
        base_config.database_dir(), SETTINGS_FILENAME
    )


def lock_path(analysis_db: Optional[str] = None) -> str:
    """Замок единственного экземпляра лежит рядом с analysis.sqlite."""
    target = analysis_db or base_config.analysis_db_path()
    return os.path.join(os.path.dirname(os.path.abspath(target)), LOCK_FILENAME)


def project_root() -> str:
    """Каталог с корневым ``main.py`` (рядом лежит ``code/collector``)."""
    here = os.path.dirname(os.path.abspath(__file__))
    current = here
    while True:
        if os.path.isfile(os.path.join(current, "main.py")) and os.path.isdir(
            os.path.join(current, "code", "collector")
        ):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return os.getcwd()
        current = parent


def models_dir() -> str:
    return os.environ.get("PHOTO_PARSER_MODELS_DIR") or os.path.join(
        project_root(), MODELS_DIRNAME
    )


CACHE_DIRNAME = ".cache"


def cache_dir() -> str:
    """Кэши библиотек моделей (HuggingFace, torch): ``./.cache`` проекта, не домашний."""
    return os.environ.get("PHOTO_PARSER_CACHE_DIR") or os.path.join(project_root(), CACHE_DIRNAME)


def apply_cache_env(*, offline: bool = True) -> None:
    """Направить кэши библиотек в ``./.cache`` и запретить им сеть.

    ``offline=True`` (анализ): HuggingFace/torch не качают ничего молча — веса
    появляются только командой ``models download`` (там ``offline=False``).
    Уже заданные пользователем переменные не трогаем.
    """
    from ..browsers import pin as pin_browsers

    # до подмены XDG_CACHE_HOME: иначе Playwright на Linux искал бы Chromium в ./.cache (D-068)
    pin_browsers()
    root = cache_dir()
    os.environ.setdefault("HF_HOME", os.path.join(root, "huggingface"))
    os.environ.setdefault("TORCH_HOME", os.path.join(root, "torch"))
    os.environ.setdefault("XDG_CACHE_HOME", root)
    os.environ.setdefault("INSIGHTFACE_HOME", os.path.join(models_dir(), "insightface"))
    flag = "1" if offline else "0"
    os.environ["HF_HUB_OFFLINE"] = flag
    os.environ["TRANSFORMERS_OFFLINE"] = flag


def photos_dir() -> str:
    """Папки для человека (все фото, лица, фото с рамками): ``<data>/photos``."""
    from .. import config as base_config

    return os.environ.get("PHOTO_PARSER_PHOTOS_DIR") or os.path.join(base_config.data_root(), "photos")


def export_dir() -> str:
    return os.environ.get("PHOTO_PARSER_EXPORT_DIR") or os.path.join(
        project_root(), EXPORT_DIRNAME
    )


_OPTIONAL_FLOATS = frozenset({"pose_max_roll", "pose_margin", "pose_max_spread", "pose_shift", "min_face_quality"})


def _coerce(name: str, default: Any, value: Any) -> Any:
    """Привести значение из JSON к типу значения по умолчанию."""
    if name in _OPTIONAL_FLOATS:  # число или null («не проверять» / «как в выборе»)
        return None if value is None or value == "" else float(value)
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, list):
        # список имён моделей: ["clip_b16"] или "clip_b16, facenet"
        items = value.split(",") if isinstance(value, str) else value
        if not isinstance(items, list):
            raise ValueError(f"{name}: ожидался список")
        return [str(item).strip() for item in items if str(item).strip()]
    choices = {"face_crop_mode": ("id", "tight"), "face_crop_others": ("blur", "trim", "cover", "off"),
               "face_bg_engine": ("auto", "birefnet", "mediapipe"),
               "face_bg_suspicious": ("keep", "skip"),
               "face_bg_color": ("#FFFFFF", "#F5F5F5", "#EBEBEB", "#E6EEF7"),
               "face_crop_padding": ("replicate", "white"),
               "pose_uncertain": ("reject", "ask")}
    if name in choices:
        if str(value) not in choices[name]:
            raise ValueError(f"{name}: {', '.join(choices[name])}")
        return str(value)
    if name == "pose_backend":
        return str(value).strip() or "auto"
    if name == "face_bg_service":  # адрес сервиса bgremove: http(s)://хост[:порт]
        import re

        text = str(value or "").strip().rstrip("/")
        if text and not re.fullmatch(r"https?://[^\s/?#]+(/[^\s?#]*)?", text):
            raise ValueError(f"{name}: нужен адрес вида http://127.0.0.1:8080")
        return text
    if name == "face_bg_service_key":
        return str(value or "").strip()
    if name == "profile":
        from .zoo.registry import PROFILES

        if str(value) not in PROFILES:
            raise ValueError(f"профиль: {', '.join(PROFILES)}")
        return str(value)
    if isinstance(default, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{name}: ожидался объект")
        merged = dict(default)
        for key, item in value.items():
            if key in default:
                merged[key] = float(item)
        return merged
    return value


# прежние настройки, которых больше нет (в сохранённых файлах остаются — молча пропускаются):
# размытие и осветление фона, пересчёт цвета края, режим фона (D-093: только однотонный, граница чёткая)
RETIRED_KEYS = frozenset({"face_bg_mode", "face_bg_blur", "face_bg_lighten", "face_bg_decontaminate"})


def config_from_dict(
    data: dict[str, Any],
    *,
    warn: Optional[Callable[[str], None]] = None,
) -> AnalysisConfig:
    """Собрать конфиг из словаря: пропуски — по умолчанию, мусор — предупреждение."""
    cfg = AnalysisConfig()
    known = {f.name for f in dataclasses.fields(AnalysisConfig)}
    for key, value in data.items():
        if key in RETIRED_KEYS:
            continue
        if key not in known:
            if warn:
                warn(f"analysis_settings: неизвестный ключ {key!r} пропущен")
            continue
        default = getattr(cfg, key)
        try:
            setattr(cfg, key, _coerce(key, default, value))
        except (TypeError, ValueError) as exc:
            if warn:
                warn(f"analysis_settings: {key!r} = {value!r} не подходит ({exc}), "
                     f"оставлено {default!r}")
    if isinstance(data.get("weights"), dict) and warn:
        for key in data["weights"]:
            if key not in DEFAULT_WEIGHTS:
                warn(f"analysis_settings: неизвестный вес {key!r} пропущен")
    return cfg


def save_settings(changes: dict[str, Any]) -> str:
    """Дописать ключи в analysis_settings.json (остальные ключи файла не трогаются)."""
    path = settings_path()
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    data.update(changes)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def load_config(
    path: Optional[str] = None,
    *,
    warn: Optional[Callable[[str], None]] = None,
) -> AnalysisConfig:
    """Прочитать analysis_settings.json; файла нет — значения по умолчанию."""
    target = path or settings_path()
    if not os.path.isfile(target):
        return AnalysisConfig()
    try:
        with open(target, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        if warn:
            warn(f"analysis_settings: не удалось прочитать {target}: {exc}")
        return AnalysisConfig()
    if not isinstance(data, dict):
        if warn:
            warn(f"analysis_settings: {target} должен содержать JSON-объект")
        return AnalysisConfig()
    return config_from_dict(data, warn=warn)
