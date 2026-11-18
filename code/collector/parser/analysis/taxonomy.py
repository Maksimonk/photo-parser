"""Таксономия атрибутов лица — данные, а не код.

Новый атрибут или значение добавляется сюда (и подсказками CLIP в
``zoo/clip_prompts.json``) без изменения схемы БД: предсказания хранятся
строками (face_id, attribute, value). Значения — по-английски, как в задании.

Поля атрибута:

* ``kind`` — ``categorical`` | ``numeric`` | ``per_model`` (числа разных шкал,
  ансамбль не сводит: EAR у 2D-106 и «моргание» у MediaPipe несравнимы);
* ``values`` — допустимые значения без ``unable_to_identify`` (он есть всегда);
* ``threshold`` — ниже этой уверенности ансамбля значение = ``unable_to_identify``;
* ``critical`` — влияет на «паспортность»/релевантность: одиночная модель ниже
  порога поднимает флаг ручной проверки;
* ``tolerance`` — для чисел: разброс моделей больше — флаг;
* ``value_range`` — для чисел: какие значения можно ввести вручную;
* ``magnitude`` — сравнивать модули (yaw/pitch: знаки между моделями не
  выверены на повёрнутых лицах — см. DECISIONS D-016);
* ``min_inter_eye`` — минимальное расстояние между глазами (px), с которого модели
  голосуют: на мелком лице серьгу, татуировку или закрытые глаза не разглядеть, и
  ответ модели — шум (ансамбль заменяет его на ``null_reason = too_small``);
* ``max_abs_yaw`` — при повороте головы больше этого (градусы) модели не голосуют
  (глаза/взгляд/рот на профиле не видны: ``null_reason = pose``).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Optional

UNABLE = "unable_to_identify"


@dataclass(frozen=True)
class AttributeSpec:
    name: str
    kind: str = "categorical"
    values: tuple[str, ...] = ()
    threshold: float = 0.6
    critical: bool = False
    tolerance: Optional[float] = None
    magnitude: bool = False
    description: str = ""
    has_unable: bool = True
    value_range: Optional[tuple[float, float]] = None  # допустимый диапазон ручного числа
    min_inter_eye: Optional[float] = None  # px между глазами: меньше — модели не голосуют
    max_abs_yaw: Optional[float] = None  # градусы: поворот больше — модели не голосуют
    # чувствительный признак (тон кожи, цвет глаз, этническая принадлежность по внешности):
    # оценка модели, а не факт; никогда не критичен, флагов не поднимает, в выгрузку — только
    # по явному --include-sensitive (SENSITIVE_ATTRIBUTES)
    sensitive: bool = False

    def allowed(self) -> tuple[str, ...]:
        return (*self.values, UNABLE) if self.has_unable else self.values


def _cat(name: str, values: tuple[str, ...], *, threshold: float = 0.6, critical: bool = False,
         description: str = "", has_unable: bool = True, min_inter_eye: Optional[float] = None,
         max_abs_yaw: Optional[float] = None, sensitive: bool = False) -> AttributeSpec:
    if sensitive and critical:
        raise ValueError(f"{name}: чувствительный атрибут не бывает критичным")
    return AttributeSpec(name, "categorical", values, threshold, critical,
                         description=description, has_unable=has_unable,
                         min_inter_eye=min_inter_eye, max_abs_yaw=max_abs_yaw, sensitive=sensitive)


# минимальные размеры лица (px между глазами) по атрибутам — план улучшений, этап 1:
# мелкие детали (серьги, тату, макияж, глаза) — от 40, рот/выражение/борода — от 25,
# пол/возраст — от 20
SMALL_DETAIL_PX = 40.0
FACE_PART_PX = 25.0
WHOLE_FACE_PX = 20.0
PROFILE_YAW = 45.0  # глаза/взгляд/рот при повороте сильнее не оцениваются
EYE_COLOR_PX = 60.0  # цвет радужки различим только на крупном лице

ATTRIBUTES: dict[str, AttributeSpec] = {a.name: a for a in (
    _cat("gender", ("male", "female"), threshold=0.75,
         description="видимый пол по изображению", min_inter_eye=WHOLE_FACE_PX),
    _cat("age_group", ("0-12", "13-17", "18-25", "26-35", "36-50", "51-65", "65+"),
         threshold=0.45, description="возрастная группа", min_inter_eye=WHOLE_FACE_PX),
    AttributeSpec("age_estimate", "numeric", tolerance=10.0, description="возраст, лет",
                  value_range=(0.0, 110.0), min_inter_eye=WHOLE_FACE_PX),
    _cat("glasses", ("none", "eyeglasses", "sunglasses"), threshold=0.6, critical=True),
    _cat("headwear", ("none", "hat", "cap", "hood", "headscarf", "helmet", "other"),
         threshold=0.55, critical=True),
    _cat("face_mask", ("none", "medical_mask", "other_covering"), threshold=0.6, critical=True),
    _cat("facial_hair", ("none", "stubble", "mustache", "beard"), threshold=0.5,
         min_inter_eye=FACE_PART_PX),
    _cat("tattoo_visible", ("yes", "no"), threshold=0.65, description="лицо/шея",
         min_inter_eye=SMALL_DETAIL_PX),
    _cat("piercing_visible", ("yes", "no"), threshold=0.65, description="лицо/уши",
         min_inter_eye=SMALL_DETAIL_PX),
    _cat("heavy_makeup_or_filter", ("yes", "no"), threshold=0.65, min_inter_eye=SMALL_DETAIL_PX),
    _cat("eyes", ("open", "closed"), threshold=0.65, critical=True,
         min_inter_eye=SMALL_DETAIL_PX, max_abs_yaw=PROFILE_YAW),
    # рот, выражение и свет — не «паспортные» отказы: одиночная модель ниже порога не зовёт
    # человека (раньше critical=True давал сотни флагов на неопределённых улыбках)
    _cat("mouth", ("closed", "open"), threshold=0.6, min_inter_eye=FACE_PART_PX,
         max_abs_yaw=PROFILE_YAW),
    _cat("expression", ("neutral", "smile", "other"), threshold=0.55, min_inter_eye=FACE_PART_PX),
    # видны ли зубы (D-083, zoo/teeth.py): MediaPipe — внутренний контур губ, BiSeNet — класс «рот»;
    # с улыбкой — «широкая улыбка» в метке лица; для фото на документ — замечание (рот закрыт)
    _cat("teeth", ("visible", "hidden"), threshold=0.6, min_inter_eye=FACE_PART_PX, max_abs_yaw=PROFILE_YAW,
         description="видны ли зубы (светлое внутри контура губ)"),
    _cat("gaze_at_camera", ("yes", "no"), threshold=0.6, critical=True,
         min_inter_eye=SMALL_DETAIL_PX, max_abs_yaw=PROFILE_YAW),
    _cat("head_pose", ("frontal", "slight_turn", "strong_turn", "profile"), threshold=0.5,
         critical=True),
    AttributeSpec("yaw", "numeric", tolerance=15.0, magnitude=True, description="градусы"),
    AttributeSpec("pitch", "numeric", tolerance=15.0, magnitude=True, description="градусы"),
    AttributeSpec("roll", "numeric", tolerance=15.0, description="градусы"),
    _cat("hair_over_eyes", ("yes", "no"), threshold=0.6, critical=True),
    _cat("face_visibility", ("full", "mostly", "partial", "low"), threshold=0.5, critical=True),
    AttributeSpec("visible_pct", "numeric", tolerance=20.0, description="% видимой площади лица"),
    # чем закрыто лицо (главное перекрытие): разбор лица различает волосы/очки/маску, CLIP —
    # ещё и руку, перекрытие OFIQ — только «есть / нет»
    _cat("occlusion", ("none", "hand", "mask", "hair", "glasses_sunglasses", "other"), threshold=0.5,
         description="чем закрыта часть лица (паспортные очки/маска — отдельные атрибуты)"),
    AttributeSpec("occlusion_pct", "numeric", tolerance=20.0, value_range=(0.0, 100.0),
                  description="% закрытой площади лица"),
    # видимость по зонам (D-075, analysis/visibility.py): точки MediaPipe — где зона должна быть,
    # разбор BiSeNet — что там видно; 0–100 %, «не видна по ракурсу» — пусто (null_reason pose_hidden)
    *(AttributeSpec(f"vis_{zone}", "numeric", tolerance=20.0, value_range=(0.0, 100.0),
                    description=f"видно: {label}, %") for zone, label in (
        ("face_oval", "овал лица"), ("left_eye", "левый глаз"), ("right_eye", "правый глаз"), ("mouth", "рот"),
        ("left_nostril", "левая ноздря"), ("right_nostril", "правая ноздря"), ("left_ear", "левое ухо"),
        ("right_ear", "правое ухо"))),
    AttributeSpec("vis_total", "numeric", tolerance=20.0, value_range=(0.0, 100.0),
                  description="видимость лица по зонам, % (взвешенное среднее зон)"),
    AttributeSpec("vis_key_min", "numeric", tolerance=20.0, value_range=(0.0, 100.0),
                  description="видимость самой закрытой главной зоны (овал, глаза, рот, ноздри), %"),
    _cat("lighting", ("even", "uneven", "too_dark", "overexposed"), threshold=0.5),
    _cat("background", ("plain", "busy"), threshold=0.6),
    _cat("image_type", ("photo", "drawing", "screenshot", "render"), threshold=0.6, critical=True),
    _cat("color_mode", ("color", "black_and_white", "toned"), threshold=0.6,
         description="цветное, чёрно-белое или тонированное (сепия) фото"),
    AttributeSpec("face_quality", "numeric", tolerance=20.0, value_range=(0.0, 100.0),
                  description="качество лица для распознавания, 0–100 (шкала OFIQ)"),
    _cat("multiple_faces", ("yes", "no"), threshold=0.5, has_unable=False),
    _cat("relevance", ("relevant", "irrelevant"), threshold=0.6, critical=True,
         description="пригодность снимка для датасета"),
    # живое лицо на фото или изображение лица (CLIP по кропу лица, D-057): отказ not_live решает
    # analysis/strict.py по вероятности «не живое» у моделей; флагов в очередь не даёт
    _cat("face_realness", ("real", "painting", "print", "drawing", "sculpture", "mask", "render", "logo"),
         threshold=0.5, description="живое лицо или картина, печать на стене, рисунок, статуя, маска, рендер, логотип"),
    # --- чувствительные: оценки по внешности для обучения своих моделей (решение владельца,
    # 2026-10-20); не истина, а мнение модели/эвристики ---
    _cat("skin_tone", tuple(str(i) for i in range(1, 11)), threshold=0.3, sensitive=True,
         min_inter_eye=WHOLE_FACE_PX, description="тон кожи по шкале Монка (1 — светлый, 10 — тёмный)"),
    AttributeSpec("skin_ita", "numeric", value_range=(-90.0, 90.0), min_inter_eye=WHOLE_FACE_PX,
                  sensitive=True, description="индивидуальный типологический угол кожи (ITA°)"),
    _cat("eye_color", ("brown", "dark_brown", "hazel", "green", "blue", "gray", "unclear"),
         threshold=0.4, sensitive=True, min_inter_eye=EYE_COLOR_PX, max_abs_yaw=PROFILE_YAW,
         description="цвет радужки (эвристика по точкам радужки MediaPipe)"),
    _cat("ethnicity", ("white", "black", "latino_hispanic", "east_asian", "southeast_asian",
                       "indian", "middle_eastern"), threshold=0.5, sensitive=True,
         min_inter_eye=WHOLE_FACE_PX,
         description="этническая принадлежность по внешности — оценка модели FairFace"),
    # крупные группы для баланса датасета (D-058): сводятся из 7 классов (сумма вероятностей —
    # восточную и юго-восточную Азию путают и модели, и люди) и из ITA° (светлая / средняя / тёмная)
    _cat("ethnic_group", ("white", "black", "asian", "indian", "middle_eastern", "latino_hispanic"),
         threshold=0.5, sensitive=True, min_inter_eye=WHOLE_FACE_PX,
         description="крупная этническая группа по внешности — оценка моделей, для баланса датасета"),
    _cat("skin_group", ("light", "medium", "dark"), threshold=0.5, sensitive=True, min_inter_eye=WHOLE_FACE_PX,
         description="тон кожи грубо (светлая / средняя / тёмная) по ITA° — для баланса датасета"),
    AttributeSpec("eye_openness", "per_model", description="открытость глаз, своя шкала у модели"),
    AttributeSpec("mouth_openness", "per_model", description="открытость рта, своя шкала у модели"),
    AttributeSpec("face_quality_native", "per_model",
                  description="сырой выход модели качества (норма MagFace, qs CR-FIQA)"),
    AttributeSpec("expression_neutrality", "per_model",
                  description="нейтральность выражения по OFIQ, 0–100 (больше — нейтральнее)"),
    # меры «фото как на паспорт» по OFIQ (zoo/icao.py); решает analysis/passport.py
    AttributeSpec("icao_luminance", "per_model", description="средняя яркость лица, % (OFIQ)"),
    AttributeSpec("icao_dark", "per_model", description="доля тёмных пикселей лица, % (OFIQ: недодержка)"),
    AttributeSpec("icao_bright", "per_model", description="доля пересвеченных пикселей лица, % (OFIQ)"),
    AttributeSpec("icao_dynamic_range", "per_model", description="динамический диапазон лица, бит (OFIQ)"),
    AttributeSpec("icao_illumination", "per_model",
                  description="равномерность освещения левой и правой половин лица, 0–100 (OFIQ)"),
    AttributeSpec("icao_colour", "per_model", description="естественность цвета кожи, 0–100 (OFIQ)"),
    AttributeSpec("icao_background", "per_model", description="однородность фона, 0–100 (OFIQ)"),
    AttributeSpec("icao_center_shadow", "per_model",
                  description="яркость глазниц, носа и рта против лба и щёк, % (100 — ровно; D-083)"),
    AttributeSpec("icao_colour_split", "per_model",
                  description="разница цвета света на левой и правой щеке, единиц CIELAB (D-083)"),
)}

# чувствительные атрибуты: выгрузка исключает их без явного --include-sensitive
SENSITIVE_ATTRIBUTES: frozenset[str] = frozenset(a for a, spec in ATTRIBUTES.items() if spec.sensitive)

# подписи для человека (сайт «Разметка»): в базе значения остаются английскими
ATTRIBUTE_LABELS: dict[str, str] = {
    "gender": "пол", "age_group": "возрастная группа", "age_estimate": "возраст", "glasses": "очки",
    "headwear": "головной убор", "face_mask": "маска", "facial_hair": "борода и усы",
    "tattoo_visible": "татуировка", "piercing_visible": "пирсинг", "heavy_makeup_or_filter": "макияж/фильтр",
    "eyes": "глаза", "mouth": "рот", "teeth": "зубы", "expression": "выражение", "gaze_at_camera": "взгляд в камеру",
    "head_pose": "поворот головы", "yaw": "поворот (yaw)", "pitch": "наклон (pitch)", "roll": "крен (roll)",
    "hair_over_eyes": "волосы на глазах", "face_visibility": "видимость лица", "visible_pct": "видно лица, %",
    "lighting": "свет", "background": "фон", "image_type": "тип кадра", "color_mode": "цвет снимка",
    "face_quality": "качество лица", "multiple_faces": "несколько лиц", "relevance": "пригодность",
    "face_realness": "живое лицо",
    "occlusion": "перекрытие лица", "occlusion_pct": "закрыто лица, %",
    "vis_face_oval": "видно овала лица, %", "vis_left_eye": "видно левого глаза, %",
    "vis_right_eye": "видно правого глаза, %", "vis_mouth": "видно рта, %",
    "vis_left_nostril": "видно левой ноздри, %", "vis_right_nostril": "видно правой ноздри, %",
    "vis_left_ear": "видно левого уха, %", "vis_right_ear": "видно правого уха, %",
    "vis_total": "видимость лица по зонам, %", "vis_key_min": "самая закрытая главная зона, %",
    "expression_neutrality": "нейтральность выражения (OFIQ)",
    "eye_openness": "открытость глаз (шкала модели)", "mouth_openness": "открытость рта (шкала модели)",
    "face_quality_native": "качество лица (шкала модели)",
    "icao_luminance": "яркость лица, %", "icao_dark": "тёмных пикселей лица, %",
    "icao_bright": "пересвеченных пикселей лица, %", "icao_dynamic_range": "динамический диапазон, бит",
    "icao_illumination": "равномерность света лево/право", "icao_colour": "естественность цвета кожи",
    "icao_background": "однородность фона", "icao_center_shadow": "тени у глаз, носа и рта, % от лба и щёк",
    "icao_colour_split": "разница цвета света слева/справа",
    "skin_tone": "Тон кожи (шкала Монка)", "skin_ita": "Тон кожи, ITA°",
    "eye_color": "Цвет глаз",
    "ethnicity": "Этническая принадлежность (по внешности, оценка модели)",
    "ethnic_group": "Этническая группа (по внешности, оценка модели)",
    "skin_group": "Тон кожи грубо (оценка по фото)",
}
_YES_NO = {"yes": "да", "no": "нет"}
VALUE_LABELS: dict[str, dict[str, str]] = {
    "gender": {"male": "мужской", "female": "женский"},
    "age_group": {g: g.replace("-", "–") + " лет" for g in ("0-12", "13-17", "18-25", "26-35", "36-50", "51-65", "65+")},
    "glasses": {"none": "нет", "eyeglasses": "очки", "sunglasses": "солнцезащитные"},
    "headwear": {"none": "нет", "hat": "шляпа", "cap": "кепка", "hood": "капюшон", "headscarf": "платок",
                 "helmet": "шлем", "other": "другое"},
    "face_mask": {"none": "нет", "medical_mask": "медицинская маска", "other_covering": "другое закрытие"},
    "facial_hair": {"none": "нет", "stubble": "щетина", "mustache": "усы", "beard": "борода"},
    "tattoo_visible": _YES_NO, "piercing_visible": _YES_NO, "heavy_makeup_or_filter": _YES_NO,
    "gaze_at_camera": _YES_NO, "hair_over_eyes": _YES_NO, "multiple_faces": _YES_NO,
    "eyes": {"open": "открыты", "closed": "закрыты"},
    "mouth": {"closed": "закрыт", "open": "открыт"},
    "expression": {"neutral": "нейтральное", "smile": "улыбка", "other": "другое"},
    "teeth": {"visible": "видны", "hidden": "не видны"},
    "head_pose": {"frontal": "анфас", "slight_turn": "лёгкий поворот", "strong_turn": "сильный поворот",
                  "profile": "профиль"},
    "face_visibility": {"full": "полностью", "mostly": "почти полностью", "partial": "частично", "low": "мало"},
    "lighting": {"even": "ровный", "uneven": "неровный", "too_dark": "темно", "overexposed": "пересвет"},
    "background": {"plain": "однотонный", "busy": "пёстрый"},
    "image_type": {"photo": "фото", "drawing": "рисунок", "screenshot": "скриншот", "render": "3D/рендер"},
    "color_mode": {"color": "цветное", "black_and_white": "чёрно-белое", "toned": "тонированное (сепия)"},
    "relevance": {"relevant": "годится", "irrelevant": "не годится"},
    "face_realness": {"real": "живое лицо", "painting": "картина", "print": "печать/плакат на стене",
                      "drawing": "рисунок", "sculpture": "статуя", "mask": "маска/кукла",
                      "render": "рендер/персонаж", "logo": "логотип/значок"},
    "occlusion": {"none": "ничем", "hand": "рукой", "mask": "маской/тканью", "hair": "волосами",
                  "glasses_sunglasses": "очками", "other": "другим"},
    "skin_tone": {str(i): f"{i} по Монку" for i in range(1, 11)},
    "eye_color": {"brown": "карие", "dark_brown": "тёмно-карие", "hazel": "ореховые", "green": "зелёные",
                  "blue": "голубые/синие", "gray": "серые", "unclear": "неясно"},
    "ethnicity": {"white": "европеоидная (White)", "black": "темнокожие (Black)",
                  "latino_hispanic": "латиноамериканская", "east_asian": "восточноазиатская",
                  "southeast_asian": "юго-восточноазиатская", "indian": "южноазиатская (Индия)",
                  "middle_eastern": "ближневосточная"},
    "ethnic_group": {"white": "европеоидная (White)", "black": "темнокожие (Black)",
                     "asian": "восточная и юго-восточная Азия", "indian": "южноазиатская (Индия)",
                     "middle_eastern": "ближневосточная", "latino_hispanic": "латиноамериканская"},
    "skin_group": {"light": "светлая", "medium": "средняя", "dark": "тёмная"},
}
UNABLE_LABEL = "не определить"


def value_labels(attribute: str) -> dict[str, str]:
    labels = dict(VALUE_LABELS.get(attribute, {}))
    labels[UNABLE] = UNABLE_LABEL
    return labels


# горячие клавиши режима проверки: цифра → значение (порядок values)
def hotkeys(attribute: str) -> dict[str, str]:
    spec = ATTRIBUTES[attribute]
    return {str(i + 1): v for i, v in enumerate(spec.values[:9])}


# --- правила ансамбля по умолчанию ---------------------------------------------------------

# версия логики сведения в коде: меняется — все строки ансамбля пересчитываются
# (``finish_recompute``), в том числе посчитанные по откалиброванным правилам
LOGIC_VERSION = "v3-families"

# «семьи» моделей: похожие модели (одна архитектура, одни данные) ошибаются одинаково,
# поэтому голосуют одним голосом — их вероятности усредняются с весами моделей.
# Спор двух CLIP между собой — не повод звать человека. CR-FIQA S и L — не семья: разные
# данные обучения (CASIA / MS1MV2); втроём с MagFace одиночный выброс отсекается медианой
MODEL_FAMILIES: dict[str, str] = {
    "clip_b32": "clip", "clip_b16": "clip",
    "parsing_r18": "parsing", "parsing_r34": "parsing",
}

_POSE = ("head_pose", "yaw", "pitch", "roll")

# вес модели по атрибуту по умолчанию (поверх — калибровка по ручным меткам). Основание —
# аудит живой базы 2026-10-19 (IMPROVEMENT_PLAN, этап 1): CLIP-B32 «видит» закрытые глаза у
# 77 % лиц, пирсинг у 91 %, татуировку у 75 %, пересвет у 71 %; CLIP-B16 отдаёт 73 % лиц в
# 0–17 лет; genderage не знает детей (младше 18 не отвечает никогда)
DEFAULT_ATTRIBUTE_WEIGHTS: dict[str, dict[str, float]] = {
    "piercing_visible": {"clip_b32": 0.0},
    "tattoo_visible": {"clip_b32": 0.0},
    "eyes": {"clip_b32": 0.0},
    # свет решают эвристики cv; CLIP-B16 — только «тай-брейк» (вес ниже голоса спора)
    "lighting": {"clip_b32": 0.0, "clip_b16": 0.3, "cv": 1.0},
    "age_group": {"clip_b16": 0.0, "genderage": 0.0},
    "age_estimate": {"clip_b16": 0.0, "genderage": 0.3},
    "visible_pct": {"parsing_r18": 0.5, "parsing_r34": 0.5},
    "face_visibility": {"parsing_r18": 0.5, "parsing_r34": 0.5},
}

# модель не голосует по атрибуту, если есть ответ одной из «старших»: поза по 5 точкам
# расходится с 3D-моделями на 41–47 % лиц — при 3D-68 (или 3DDFA) её голос лишний
SUPERSEDED_BY: dict[str, dict[str, tuple[str, ...]]] = {
    attr: {"geometric5": ("landmark3d68", "ofiq_pose")} for attr in _POSE
}

# модели-зонды (analysis/probes.py) называются probe_<…>
PROBE_PREFIX = "probe_"

# голос с весом ниже — «совещательный»: участвует в итоге, но спор с ним флага не даёт
ADVISORY_WEIGHT = 0.5

# флаги ниже этой важности хранятся, но в очередь «Нужна проверка» по умолчанию не идут
# (``details_json.priority = "low"``); review.py должен фильтровать ``severity >= …``
REVIEW_MIN_SEVERITY = 0.6


_PUBLIC: dict[str, object] = {}


def public_weights(path: Optional[str] = None) -> tuple[str, dict[str, dict[str, float]]]:
    """Веса моделей по открытым наборам (``configs/attribute_weights.yaml``, пишет ``attributes
    select``): (метка версии, {признак: {модель: вес}}); файла нет — ("", {})."""
    if path is None:
        from .config import project_root

        path = os.environ.get("PHOTO_PARSER_ATTRIBUTE_WEIGHTS") or os.path.join(
            project_root(), "configs", "attribute_weights.yaml")
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return "", {}
    if _PUBLIC.get("key") != (path, mtime):
        weights: dict[str, dict[str, float]] = {}
        try:
            import yaml

            with open(path, encoding="utf-8") as fh:
                doc = yaml.safe_load(fh) or {}
            weights = {str(a): {str(m): float(w) for m, w in (row or {}).items()}
                       for a, row in (doc.get("weights") or {}).items()}
        except Exception:  # noqa: BLE001 — битый файл: веса по умолчанию, анализ не падает
            weights = {}
        tag = ("pw" + hashlib.sha1(json.dumps(weights, sort_keys=True).encode()).hexdigest()[:8]) if weights else ""
        _PUBLIC.update(key=(path, mtime), value=(tag, weights))
    return _PUBLIC["value"]  # type: ignore[return-value]


@dataclass
class EnsembleRules:
    """Правила сведения (версия правил хранится с каждой строкой ансамбля)."""

    # смена логики сведения в коде — новая версия: analyze сам пересчитает старые строки
    version: str = f"default-{LOGIC_VERSION}"
    model_weights: dict[str, float] = field(default_factory=dict)  # model → вес (по умолчанию 1)
    attribute_weights: dict[str, dict[str, float]] = field(default_factory=dict)  # attr → model → вес
    thresholds: dict[str, float] = field(default_factory=dict)  # attr → порог (поверх таксономии)
    confident: float = 0.7  # две модели не ниже — каждая «уверена»: разные ответы → флаг
    strong: float = 0.8  # обе не ниже — сильный конфликт: значение unable_to_identify
    min_agreement: float = 0.6  # доля веса за победителя ниже — флаг
    families: dict[str, str] = field(default_factory=lambda: dict(MODEL_FAMILIES))
    # зонды по эмбеддингам CLIP, обученные на ваших метках (analysis/probes.py): вес голоса
    probe_weight: float = 2.0
    # веса по открытым наборам (public_weights) — в правила не сохраняются, читаются из файла;
    # public_override — подставить свои (замер «как было / стало» в attr_bench)
    use_public_weights: bool = True
    public_override: Optional[dict[str, dict[str, float]]] = None

    def weight(self, attribute: str, model: str) -> float:
        """Калибровка по ручным меткам → вес по умолчанию для атрибута (решения аудита по вашим
        данным: CLIP-B16 на возрасте и т. п.) → открытые наборы → вес модели → зонд → 1."""
        per_attr = self.attribute_weights.get(attribute, {})
        if model in per_attr:
            return float(per_attr[model])
        default = DEFAULT_ATTRIBUTE_WEIGHTS.get(attribute, {})
        if model in default:
            return float(default[model])
        if self.use_public_weights:
            source = self.public_override if self.public_override is not None else public_weights()[1]
            public = source.get(attribute, {})
            if model in public:
                return float(public[model])
        if model in self.model_weights:
            return float(self.model_weights[model])
        if model.startswith(PROBE_PREFIX):
            return float(self.probe_weight)
        return 1.0

    def family(self, model: str) -> str:
        """Семья модели; зонды — своя семья ``probe`` (не clip: обучены на ваших метках)."""
        if model.startswith(PROBE_PREFIX):
            return self.families.get(model, "probe")
        return self.families.get(model, model)

    def superseded(self, attribute: str, model: str, present: set[str]) -> bool:
        """Голос модели снят: по атрибуту ответила модель, которая её заменяет."""
        seniors = SUPERSEDED_BY.get(attribute, {}).get(model, ())
        return any(s in present for s in seniors)

    def threshold(self, attribute: str) -> float:
        return float(self.thresholds.get(attribute, ATTRIBUTES[attribute].threshold))

    def to_dict(self) -> dict:
        return {
            "version": self.version, "model_weights": self.model_weights,
            "attribute_weights": self.attribute_weights, "thresholds": self.thresholds,
            "confident": self.confident, "strong": self.strong, "min_agreement": self.min_agreement,
            "families": self.families, "probe_weight": self.probe_weight,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EnsembleRules":
        known = {k: data[k] for k in cls().to_dict() if k in data}
        rules = cls(**known)
        # семьи из старых сохранённых правил дополняются новыми из кода
        rules.families = {**MODEL_FAMILIES, **rules.families}
        # правила, сохранённые при старой логике сведения: метка логики в версии — иначе
        # строки, посчитанные по ним раньше, не пересчитались бы после обновления кода
        if LOGIC_VERSION not in rules.version:
            rules.version = f"{rules.version}+{LOGIC_VERSION}"
        return rules
