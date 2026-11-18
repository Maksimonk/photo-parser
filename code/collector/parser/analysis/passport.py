"""«Паспортное соответствие» лица: ICAO 9303 (ч. 3) / ISO/IEC 19794-5 и меры ISO/IEC 29794-5 (OFIQ).

Лицо сверяется с требованиями к фото на документ по тому, что уже посчитали модели анализа:

* глаза — открыты (ансамбль ``eyes``: MediaPipe, 2d106, CLIP; MediaPipe ``eye_openness`` —
  1 − моргание) и видны (``glasses`` = тёмные очки, ``hair_over_eyes`` — разбор лица, CLIP);
* рот — закрыт (``mouth_openness`` MediaPipe: открытие челюсти; ансамбль ``mouth``);
* лицо не закрыто (``face_mask``, ``occlusion`` = рука, видимая доля ``visible_pct``);
* выражение нейтральное (``expression``), взгляд в камеру (``gaze_at_camera``);
* свет и цвет — меры OFIQ по выровненному лицу (``zoo/icao.py``): яркость, недо- и
  пересвет, динамический диапазон, равномерность лево/право, естественность цвета кожи,
  однородность фона; межзрачковое расстояние (ICAO: от 90 px).

Наклон и поворот головы проверяет фильтр «анфас» (analysis/pose), резкость — «размыто» и
оценка качества (MagFace/CR-FIQA, low_quality); здесь они не повторяются.

**Отказ** (``passport``) — только грубые нарушения, которые модели видят надёжно и которые
делают снимок непохожим на фото на документ: глаза закрыты или не видны, рот широко
открыт, лицо закрыто, лицо в темноте или в пересвете, свет резко с одной стороны.
**Предупреждения** — то, что ICAO не допускает, но в собранных с сайтов снимках
встречается почти везде и правится при подготовке (улыбка, приоткрытый рот, обычные
очки, головной убор, пёстрый фон, ч/б снимок, взгляд мимо камеры), — видны в карточке лица
и не отсеивают его. Пороги выбраны на открытых наборах (``passport_bench``: CelebA valid
и FairFace — выбор, CelebA test — проверка), цифры — в DECISIONS D-057.

Чистые функции: вход — словарь значений лица (``FaceInputs``), из базы его собирает
``face_inputs``; без моделей и без картинки.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from ..db.connection import Database
from .taxonomy import UNABLE

# --- пороги (выбор на открытых наборах — passport_bench, D-057) --------------------------
EYES_CLOSED_CONF = 0.6  # ансамбль «глаза закрыты» с такой уверенностью — отказ
EYE_OPENNESS_HARD = 0.45  # MediaPipe: 1 − моргание ниже — глаза закрыты (у CelebA 1-й процентиль 0.57)
EYE_OPENNESS_WARN = 0.6  # прищур — предупреждение
SUNGLASSES_CONF = 0.6
HAIR_OVER_EYES_CONF = 0.7
MOUTH_WIDE_OPEN = 0.30  # MediaPipe jawOpen: крик, смех во весь рот, разговор
MOUTH_OPEN_CONF = 0.6  # ансамбль «рот открыт» — предупреждение
MASK_CONF = 0.6
HAND_CONF = 0.6
# видно лица меньше, % — лицо закрыто (отказ) / частично закрыто (замечание). 80 отсеивал 8 % FairFace
# (мелкие кропы, волосы, руки) и 2 % CelebA; 70 — 5 % и 0.3 %; у годных лиц копии базы — от 91 %
VISIBLE_HARD, VISIBLE_WARN = 70.0, 85.0
# % тёмных пикселей лица (OFIQ: недодержка) и средняя яркость лица, %: отказ — только явная темнота.
# 25 % ловил 4.3 % обычных снимков FairFace (тёмная кожа в полутени) — порог 40 % и яркость < 10 %
# дают 1.4 %, у CelebA — 0 (passport_bench, D-057)
DARK_HARD, DARK_WARN = 40.0, 10.0
LUMINANCE_DARK_HARD = 10.0
BRIGHT_HARD, BRIGHT_WARN = 20.0, 5.0  # % пересвеченных пикселей лица
LUMINANCE_WARN = (20.0, 80.0)  # средняя яркость лица, % — вне — предупреждение
ILLUMINATION_HARD, ILLUMINATION_WARN = 25.0, 50.0  # равномерность лево/право, 0–100
DYNAMIC_RANGE_WARN = 5.0  # бит
COLOUR_WARN = 50.0  # естественность цвета кожи, 0–100
# цветной свет (D-083, лицо №12650: оранжевый фонарь): естественность ниже — отказ. На калибровочных
# половинах CelebA / FairFace — 0.8 % / 2.6 % отказов (там тоже есть сценический свет)
COLOUR_HARD = 10.0
# тени в середине лица (D-083, лицо №12649: вечер, глазницы и рот темнее лба и щёк): яркость зоны глаз,
# носа и рта, % от лба и щёк. Сама по себе мера ловит и обычные снимки с верхним светом (ниже 75 —
# 4 % CelebA, 12 % FairFace), поэтому отказ — только вместе с неровным светом (равномерность < 55):
# 0.8 % / 2.4 %; предупреждение — ниже 85
CENTER_SHADOW_HARD, CENTER_SHADOW_WARN, CENTER_SHADOW_ILLUM = 76.0, 85.0, 55.0
# свет двух цветов (красный сбоку, синий с другой стороны): разница a*, b* щёк от 30 при неровном
# свете (< 40) — отказ (0 % CelebA, 2.4 % FairFace)
COLOUR_SPLIT_HARD, COLOUR_SPLIT_ILLUM = 30.0, 40.0
BACKGROUND_WARN = 60.0  # однородность фона, 0–100
INTER_EYE_WARN = 90.0  # px: ICAO 9303 рекомендует от 90 (минимум 60)

# атрибуты ансамбля (действующие: ручная метка сильнее модели) и числа по моделям
EFFECTIVE = ("eyes", "glasses", "hair_over_eyes", "mouth", "face_mask", "occlusion", "headwear",
             "expression", "teeth", "gaze_at_camera", "color_mode")
PER_MODEL = {"eye_openness": "mp_landmarker", "mouth_openness": "mp_landmarker",
             "visible_pct": None, "icao_luminance": "icao", "icao_dark": "icao", "icao_bright": "icao",
             "icao_dynamic_range": "icao", "icao_illumination": "icao", "icao_colour": "icao",
             "icao_background": "icao", "icao_center_shadow": "icao", "icao_colour_split": "icao"}


@dataclass
class FaceInputs:
    """Что известно о лице: действующие значения атрибутов и числа моделей."""

    attributes: dict[str, tuple[Optional[str], float]] = field(default_factory=dict)  # атрибут → (значение, уверенность)
    numbers: dict[str, float] = field(default_factory=dict)  # eye_openness, icao_* …
    inter_eye_px: Optional[float] = None

    def value(self, attr: str, min_conf: float = 0.0) -> Optional[str]:
        got = self.attributes.get(attr)
        if got is None or got[0] in (None, UNABLE) or got[1] < min_conf:
            return None
        return got[0]

    def has_measures(self) -> bool:
        """Модели «паспорта» уже смотрели на лицо (без них судить не по чему)."""
        return any(k.startswith("icao_") for k in self.numbers) or "eye_openness" in self.numbers


@dataclass(frozen=True)
class Violation:
    code: str
    hard: bool  # True — отказ; False — предупреждение
    text: str


@dataclass
class Verdict:
    violations: list[Violation]
    assessed: bool = True  # False — нечего проверять (модели лица не смотрели)

    @property
    def hard(self) -> list[Violation]:
        return [v for v in self.violations if v.hard]

    @property
    def warnings(self) -> list[Violation]:
        return [v for v in self.violations if not v.hard]

    @property
    def compliant(self) -> bool:
        return not self.hard

    def as_dict(self) -> dict[str, Any]:
        return {"assessed": self.assessed, "compliant": self.compliant,
                "hard": [{"code": v.code, "text": v.text} for v in self.hard],
                "warnings": [{"code": v.code, "text": v.text} for v in self.warnings]}

    def summary(self) -> str:
        return "; ".join(v.text for v in self.hard) or "; ".join(v.text for v in self.warnings)


def assess(inp: FaceInputs) -> Verdict:
    """Проверки ICAO / OFIQ по значениям лица → нарушения (отказ и предупреждения)."""
    if not inp.numbers and not inp.attributes:
        return Verdict([], assessed=False)
    out: list[Violation] = []
    n = inp.numbers

    def add(code: str, hard: bool, text: str) -> None:
        out.append(Violation(code, hard, text))

    # --- глаза: открыты и видны ---
    openness = n.get("eye_openness")
    if inp.value("eyes", EYES_CLOSED_CONF) == "closed" or (openness is not None and openness < EYE_OPENNESS_HARD):
        add("eyes_closed", True, "глаза закрыты" + (f" (открытость {openness:.2f})" if openness is not None else ""))
    elif openness is not None and openness < EYE_OPENNESS_WARN:
        add("eyes_narrow", False, f"глаза прищурены (открытость {openness:.2f})")
    glasses = inp.value("glasses", SUNGLASSES_CONF)
    if glasses == "sunglasses":
        add("sunglasses", True, "глаза не видны: тёмные очки")
    elif inp.value("glasses") == "eyeglasses":
        add("eyeglasses", False, "очки (ICAO: допустимы без бликов, если глаза хорошо видны)")
    if inp.value("hair_over_eyes", HAIR_OVER_EYES_CONF) == "yes":
        add("hair_over_eyes", True, "глаза закрыты волосами")
    # --- рот ---
    jaw = n.get("mouth_openness")
    if jaw is not None and jaw >= MOUTH_WIDE_OPEN:
        add("mouth_wide_open", True, f"рот широко открыт (открытие {jaw:.2f})")
    elif inp.value("mouth", MOUTH_OPEN_CONF) == "open":
        add("mouth_open", False, "рот приоткрыт")
    # --- лицо закрыто ---
    mask = inp.value("face_mask", MASK_CONF)
    if mask not in (None, "none"):
        add("face_mask", True, "лицо закрыто маской или тканью")
    if inp.value("occlusion", HAND_CONF) == "hand":
        add("hand", True, "лицо закрыто рукой")
    visible = n.get("visible_pct")
    if visible is not None and visible < VISIBLE_HARD:
        add("occluded", True, f"видно {visible:.0f} % лица, нужно от {VISIBLE_HARD:.0f} %")
    elif visible is not None and visible < VISIBLE_WARN:
        add("partly_occluded", False, f"лицо частично закрыто: видно {visible:.0f} %")
    # --- свет ---
    dark, bright = n.get("icao_dark"), n.get("icao_bright")
    lum = n.get("icao_luminance")
    if (dark is not None and dark >= DARK_HARD) or (lum is not None and lum < LUMINANCE_DARK_HARD):
        add("too_dark", True, f"лицо в тени или темноте: тёмных пикселей {dark or 0:.0f} %, яркость {lum or 0:.0f} %")
    elif dark is not None and dark >= DARK_WARN:
        add("dark", False, f"лицо темновато: тёмных пикселей {dark:.0f} %")
    if bright is not None and bright >= BRIGHT_HARD:
        add("overexposed", True, f"лицо пересвечено: {bright:.0f} % пикселей белые")
    elif bright is not None and bright >= BRIGHT_WARN:
        add("bright", False, f"пересвет на лице: {bright:.0f} % пикселей")
    if lum is not None and not LUMINANCE_WARN[0] <= lum <= LUMINANCE_WARN[1] \
            and not any(v.code in ("too_dark", "overexposed", "dark", "bright") for v in out):
        add("luminance", False, f"яркость лица {lum:.0f} % (норма {LUMINANCE_WARN[0]:.0f}–{LUMINANCE_WARN[1]:.0f})")
    illum = n.get("icao_illumination")
    if illum is not None and illum < ILLUMINATION_HARD:
        add("side_light", True, f"свет резко с одной стороны: равномерность {illum:.0f} из 100")
    elif illum is not None and illum < ILLUMINATION_WARN:
        add("uneven_light", False, f"свет неравномерный: {illum:.0f} из 100")
    shadow = n.get("icao_center_shadow")
    if shadow is not None and shadow < CENTER_SHADOW_HARD and illum is not None and illum < CENTER_SHADOW_ILLUM:
        add("center_shadow", True, f"глазницы, нос и рот в тени: {shadow:.0f} % яркости лба и щёк "
                                   f"(свет неровный: {illum:.0f} из 100)")
    elif shadow is not None and shadow < CENTER_SHADOW_WARN:
        add("center_shadow_warn", False, f"у глаз, носа и рта темнее, чем на лбу и щеках: {shadow:.0f} %")
    split = n.get("icao_colour_split")
    if split is not None and split >= COLOUR_SPLIT_HARD and illum is not None and illum < COLOUR_SPLIT_ILLUM:
        add("two_colour_light", True, f"свет разного цвета слева и справа: разница {split:.0f} (CIELAB)")
    dr = n.get("icao_dynamic_range")
    if dr is not None and dr < DYNAMIC_RANGE_WARN:
        add("low_contrast", False, f"мало оттенков на лице: {dr:.1f} бит")
    # --- цвет, фон, взгляд, выражение, головной убор, разрешение ---
    colour = n.get("icao_colour")
    if inp.value("color_mode", 0.6) == "black_and_white":
        add("black_and_white", False, "чёрно-белый снимок (ICAO: нужен цветной)")
    elif colour is not None and colour < COLOUR_HARD:
        add("coloured_light", True, f"свет неподходящего цвета: естественность цвета кожи {colour:.0f} из 100")
    elif colour is not None and colour < COLOUR_WARN:
        add("unnatural_colour", False, f"неестественный цвет кожи: {colour:.0f} из 100")
    background = n.get("icao_background")
    if background is not None and background < BACKGROUND_WARN:
        add("busy_background", False, f"фон неоднородный: {background:.0f} из 100")
    expression = inp.value("expression", 0.55)
    teeth = inp.value("teeth", 0.6) == "visible"
    if expression == "smile" and teeth:
        add("smile", False, "широкая улыбка, видны зубы (ICAO: выражение нейтральное, рот закрыт)")
    elif expression == "smile":
        add("smile", False, "улыбка (ICAO: выражение нейтральное)")
    elif teeth:
        add("teeth", False, "видны зубы (ICAO: рот закрыт)")
    elif expression == "other":
        add("expression", False, "выражение не нейтральное")
    if inp.value("gaze_at_camera", 0.6) == "no":
        add("gaze", False, "взгляд мимо камеры")
    headwear = inp.value("headwear", 0.6)
    if headwear not in (None, "none"):
        add("headwear", False, "головной убор (ICAO: только религиозный, лицо открыто)")
    if inp.inter_eye_px is not None and inp.inter_eye_px < INTER_EYE_WARN:
        add("small_ied", False, f"между глазами {inp.inter_eye_px:.0f} px (ICAO: от {INTER_EYE_WARN:.0f})")
    return Verdict(out, assessed=True)


# --- из базы ---------------------------------------------------------------------------------------


def face_inputs(db: Database, face_id: int) -> FaceInputs:
    """Значения лица из базы: действующие атрибуты (ручная метка сильнее модели), последние числа моделей."""
    inp = FaceInputs()
    marks = ", ".join("?" * len(EFFECTIVE))
    for r in db.query_all(f"SELECT attribute, value, confidence FROM effective_attributes WHERE face_id = ? "
                          f"AND attribute IN ({marks})", (int(face_id), *EFFECTIVE)):
        inp.attributes[r["attribute"]] = (r["value"], float(r["confidence"] or 0.0))
    attrs = list(PER_MODEL)
    rows = db.query_all(
        f"SELECT attribute, model_name, value_num, computed_at FROM face_attribute_predictions "
        f"WHERE face_id = ? AND attribute IN ({', '.join('?' * len(attrs))}) AND value_num IS NOT NULL "
        f"ORDER BY computed_at", (int(face_id), *attrs))
    latest: dict[tuple[str, str], float] = {}
    for r in rows:  # по времени: последняя версия модели перекрывает прежние
        latest[(r["attribute"], r["model_name"])] = float(r["value_num"])
    for attr, model in PER_MODEL.items():
        values = [v for (a, m), v in latest.items() if a == attr and (model is None or m == model)]
        if values:
            inp.numbers[attr] = sum(values) / len(values)
    q = db.query_one("SELECT inter_eye_px FROM face_quality WHERE face_id = ?", (int(face_id),))
    if q is not None and q["inter_eye_px"] is not None:
        inp.inter_eye_px = float(q["inter_eye_px"])
    return inp


def face_verdict(db: Database, face_id: int) -> Verdict:
    return assess(face_inputs(db, face_id))


def verdict_json(verdict: Verdict) -> str:
    return json.dumps(verdict.as_dict(), ensure_ascii=False)
