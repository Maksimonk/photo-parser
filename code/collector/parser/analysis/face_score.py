"""Балл лучшего кадра человека (D-076): поворот, пиксели, размытость, перекрытие, качество.

Владелец: «выбирая лучшее — самый малый поворот, максимальное качество фото — в пикселях И в
относительных величинах размытия лиц — и минимальное перекрытие лица». Балл 0–1 — взвешенная сумма
частей, каждая часть 0–1 (1 — лучше). Веса и обоснование (распределения — 803 лица 291 человека
с ≥ 2 лицами на копии рабочей базы 2026-11-12):

* ``pose`` 0.30 — поворот головы (конус фильтра «анфас»): 0° → 1, ``POSE_SPAN`` = 35° и больше → 0.
  Поворот назван первым; на копии медиана 19°, 75 % — 36°: шкала до 35° различает почти всех
  (прежняя до 20° давала ноль половине лиц и не различала их).
* ``pixels`` 0.20 — высота лица в пикселях (D-078: от линии волос до подбородка, ``face_height``;
  до D-078 — высота рамки), логарифмически: ``PIXELS_LO`` = 50 px → 0, ``PIXELS_HI`` = 227 px → 1
  (прежние 48 и 216 px рамки × поправка рамки 1,05; на копии 5–95 % рамок — 54–343 px). 216 px рамки ≈
  межзрачковое 90 px (×2.4) — нижняя граница ISO/IEC 19794-5 для фото на документ: крупнее — уже не лучше
  для кропа. Логарифм: 100 → 200 px важнее, чем 600 → 700 px. Высоты нет — по межглазью (×2.52).
  Первый замер с 320 px давал перевес размеру над поворотом (лицо 569 px с поворотом 13° обходило
  127 px с 4°), а владелец назвал поворот первым — потолок снижен до нормы на документ.
* ``blur`` 0.20 — размытость лица 0–100 (``quality.blur_degree`` по резкости кропа 112×112 —
  относительная величина, не зависит от размера снимка): часть = 1 − размытость/100.
  Пиксели и размытость — поровну: владелец назвал их вместе («и … и»).
* ``visibility`` 0.15 — доля видимого лица (``visibility_value``: общая видимость по зонам, если
  такой признак есть; иначе ``visible_pct`` ансамбля; иначе 1 − ``occlusion_pct``; иначе оценка
  перекрытия по точкам ``face_quality.occlusion_score``).
* ``quality`` 0.10 — обученная оценка качества лица (OFIQ/CR-FIQA/MagFace, ансамбль ``face_quality``
  0–100; полный балл с ``QUALITY_FULL`` = 60 — 95-й процентиль копии). Меньший вес: она уже видит
  размытие, свет и перекрытие — иначе они считались бы дважды. Нет оценки — общее качество ``total``.
* ``roll`` 0.05 — наклон набок (0° → 1, 20° → 0): кроп выпрямляется (face_level), поэтому мало.

Нет замера части — середина шкалы (0.5), кроме видимости (нет ничего — 1: не наказывать за
отсутствие модели). Годные лица выбираются раньше отклонённых (``cluster.select_best``), ручной
выбор человека сильнее балла (``manual_best_face``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

WEIGHTS = {"pose": 0.30, "pixels": 0.20, "blur": 0.20, "visibility": 0.15, "quality": 0.10, "roll": 0.05}
POSE_SPAN = 35.0
PIXELS_LO = 50.0  # 48 px рамки × 1,05 (face_height.BOX_FACTOR)
PIXELS_HI = 227.0  # 216 px рамки × 1,05
IOD_TO_HEIGHT = 2.52  # высота лица ≈ межглазье × 2,4 (рамка) × 1,05
QUALITY_FULL = 60.0
ROLL_SPAN = 20.0
PART_LABELS = {"pose": "поворот", "pixels": "высота лица", "blur": "резкость", "visibility": "видимость",
               "quality": "качество (модель)", "roll": "наклон"}

# признаки ансамбля, из которых берётся видимость (запрос в cluster.plan_best_shots)
# vis_total — итог видимости по зонам (D-075, analysis/visibility.py)
VISIBILITY_ATTRS_SQL = ("attribute LIKE '%visib%' OR attribute LIKE '%occlu%' OR attribute LIKE '%zone%' "
                        "OR attribute = 'vis_total'")

# шкала размытости — та же, что в «Найдено» (quality.blur_degree, D-074); пока ветка D-074 не
# влита — та же формула здесь (резкость 150 и выше — 0, 5 и ниже — 100, логарифм)
_BLUR_LO, _BLUR_HI = 5.0, 150.0


def blur_degree(sharpness: Optional[float]) -> Optional[int]:
    """Резкость лица → размытость 0 (резкое) … 100 (сильно размыто)."""
    try:
        from .quality import blur_degree as shared  # type: ignore[attr-defined]
    except ImportError:
        shared = None
    if shared is not None:
        return shared(sharpness)
    if sharpness is None:
        return None
    s = min(max(float(sharpness), _BLUR_LO), _BLUR_HI)
    return int(round(100.0 * math.log(_BLUR_HI / s) / math.log(_BLUR_HI / _BLUR_LO)))


def _share(value: Any) -> Optional[float]:
    """Число 0–1 из 0–1 или 0–100 (проценты)."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v > 1.0:
        v /= 100.0
    return min(max(v, 0.0), 1.0)


def visibility_value(attrs: Mapping[str, Any], occlusion_score: Optional[float] = None
                     ) -> tuple[Optional[float], Optional[str]]:
    """Доля видимого лица 0–1 и откуда она взята — лучшее из доступного.

    1. Общая видимость по зонам (D-075): ``vis_total`` — взвешенное среднее зон (овал, глаза, рот,
       ноздри, уши; не видные по ракурсу не в счёт); иначе числовой признак ансамбля, в имени которого
       есть «zone» и «visib»/«visible» (при нескольких — с «overall»/«total»/«all» в имени).
    2. ``visible_pct`` ансамбля (0–100). 3. 1 − ``occlusion_pct``. 4. ``occlusion_score`` по точкам.
    """
    if _share(attrs.get("vis_total")) is not None:
        return _share(attrs["vis_total"]), "vis_total"
    zone = sorted(k for k, v in attrs.items()
                  if "zone" in k and ("visib" in k or "visible" in k) and _share(v) is not None)
    if zone:
        main = [k for k in zone if any(w in k for w in ("overall", "total", "all"))]
        key = (main or zone)[0]
        return _share(attrs[key]), key
    if _share(attrs.get("visible_pct")) is not None:
        return _share(attrs["visible_pct"]), "visible_pct"
    occ = _share(attrs.get("occlusion_pct"))
    if occ is not None:
        return 1.0 - occ, "occlusion_pct"
    if occlusion_score is not None:
        return _share(occlusion_score), "occlusion_score"
    return None, None


@dataclass(frozen=True)
class Shot:
    """Что известно о лице для выбора лучшего кадра."""

    cone: Optional[float] = None
    roll: Optional[float] = None
    face_h: Optional[float] = None
    inter_eye_px: Optional[float] = None
    sharpness: Optional[float] = None
    visibility: Optional[float] = None
    face_quality: Optional[float] = None  # 0–100, ансамбль
    total: Optional[float] = None  # 0–1, прежнее общее качество (без обученной оценки)


def parts(s: Shot) -> dict[str, float]:
    """Части балла 0–1 (1 — лучше)."""
    pose = 0.5 if s.cone is None else max(0.0, 1.0 - float(s.cone) / POSE_SPAN)
    height = s.face_h if s.face_h else (float(s.inter_eye_px) * IOD_TO_HEIGHT if s.inter_eye_px else None)
    if height:
        pixels = math.log(max(float(height), 1.0) / PIXELS_LO) / math.log(PIXELS_HI / PIXELS_LO)
        pixels = min(max(pixels, 0.0), 1.0)
    else:
        pixels = 0.0
    degree = blur_degree(s.sharpness)
    blur = 0.5 if degree is None else 1.0 - degree / 100.0
    visibility = 1.0 if s.visibility is None else min(max(float(s.visibility), 0.0), 1.0)
    if s.face_quality is not None:
        quality = min(max(float(s.face_quality) / QUALITY_FULL, 0.0), 1.0)
    else:
        quality = min(max(float(s.total or 0.0), 0.0), 1.0)
    roll = 1.0 if s.roll is None else max(0.0, 1.0 - abs(float(s.roll)) / ROLL_SPAN)
    return {"pose": pose, "pixels": pixels, "blur": blur, "visibility": visibility, "quality": quality,
            "roll": roll}


def score(s: Shot) -> tuple[float, dict[str, float]]:
    """(балл 0–1, части)."""
    p = parts(s)
    return sum(WEIGHTS[k] * v for k, v in p.items()), p


def explain(s: Shot) -> list[dict[str, Any]]:
    """Разбивка балла для человека: часть, исходная величина, вклад в балл."""
    p = parts(s)
    degree = blur_degree(s.sharpness)
    height = s.face_h if s.face_h else (float(s.inter_eye_px) * IOD_TO_HEIGHT if s.inter_eye_px else None)
    raw = {"pose": None if s.cone is None else f"{float(s.cone):.0f}°",
           "pixels": None if not height else f"{float(height):.0f} px",
           "blur": None if degree is None else f"размытость {degree}",
           "visibility": None if s.visibility is None else f"{100 * float(s.visibility):.0f} %",
           "quality": None if s.face_quality is None else f"{float(s.face_quality):.0f}",
           "roll": None if s.roll is None else f"{float(s.roll):.0f}°"}
    return [{"part": k, "label": PART_LABELS[k], "raw": raw[k], "value": round(p[k], 3),
             "weight": WEIGHTS[k], "points": round(WEIGHTS[k] * p[k], 3)} for k in WEIGHTS]
