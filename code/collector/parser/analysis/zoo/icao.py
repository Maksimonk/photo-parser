"""Меры «фото как на паспорт» по определениям OFIQ (ISO/IEC 29794-5) — классика, без весов.

OFIQ (BSI-OFIQ/OFIQ-Project, ``OFIQlib/modules/measures``) считает меры качества на
выровненном кадре лица 616×616; здесь — тот же кадр (``ofiq.ofiq_aligned``: подобие по
5 точкам к опорным точкам OFIQ) и та же «область лица» — эллипс от бровей до подбородка
(как у перекрытия ``ofiq_occlusion``: 98 точек ADNet, по которым OFIQ строит область,
у нас нет). Свои реализации на numpy/OpenCV, константы — свои (проверены на открытых
наборах, ``passport_bench``):

* ``icao_luminance`` — средняя яркость лица, % (OFIQ *LuminanceMean*); яркость —
  Y = 0.299R + 0.587G + 0.114B;
* ``icao_dark`` / ``icao_bright`` — доля пикселей лица темнее 25/255 / светлее 247/255, %
  (OFIQ *UnderExposurePrevention* / *OverExposurePrevention*);
* ``icao_dynamic_range`` — энтропия гистограммы яркости лица, бит (0–8; OFIQ *DynamicRange*);
* ``icao_illumination`` — равномерность освещения: пересечение нормированных гистограмм
  яркости левой и правой половин лица, 0–100 (OFIQ *IlluminationUniformity*);
* ``icao_colour`` — естественность цвета кожи: средние a*, b* CIELAB щёк и носа против
  диапазона живой кожи, 0–100 (OFIQ *NaturalColour*); ч/б снимок — около 0;
* ``icao_center_shadow`` — тени в середине лица (D-083): медиана яркости L* под глазами, на
  переносице, над губой и под нижней губой против медианы лба и щёк, % (100 — ровно, меньше —
  глазницы, нос и рот темнее лба и щёк: верхний или боковой свет, вечер, тень от козырька);
* ``icao_colour_split`` — разница цвета (a*, b*) левой и правой щеки, единиц CIELAB (свет двух
  цветов: красный с одной стороны, синий с другой);
* ``icao_background`` — однородность фона: 100 − средний модуль градиента яркости вне головы
  (OFIQ *BackgroundUniformity*); у нашего кропа фон — фон исходного снимка, поэтому это
  только предупреждение.

Ответы — по модели (``per_model``): у каждой меры своя шкала; решает ``analysis/passport.py``.
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from .base import FaceContext, Prediction
from .ofiq import FACE_ELLIPSE, ofiq_aligned

SIZE = 616
DARK, BRIGHT = 25, 247  # пороги яркости OFIQ (0–255)
# живая кожа в CIELAB (OpenCV, 8 бит: a*, b* = значение − 128): a* 4…32, b* 4…36 — диапазон с
# запасом по тонам кожи от очень светлой до очень тёмной (замер на CelebA/FairFace — passport_bench)
SKIN_A, SKIN_B = (4.0, 32.0), (4.0, 36.0)
COLOUR_SPAN = 8.0  # на столько единиц a*/b* за диапазоном — естественность 0 (ч/б: a*, b* ≈ 0 → ~30)
BACKGROUND_SCALE = 2.5  # средний градиент 40 (0–255) → однородность 0
# голова с волосами в выровненном кадре (шире области лица): вне её — фон
HEAD_ELLIPSE = ((308, 300), (175, 235))
MIN_INTER_EYE = 24.0  # px между глазами на исходном снимке: мельче мерить нечего


def _rect(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    m = np.zeros((SIZE, SIZE), bool)
    m[y0:y1, x0:x1] = True
    return m


# зоны кожи в выровненном кадре (опорные точки OFIQ: глаза 251/364 × 272, нос 308 × 336, углы рта
# 262/355 × 402): опора — лоб и щёки; середина — под глазами, переносица, над губой, под губой (D-083)
SHADOW_REF = {"forehead": _rect(270, 200, 346, 232), "cheek_l": _rect(222, 322, 268, 372),
              "cheek_r": _rect(348, 322, 394, 372)}
SHADOW_CENTER = {"undereye_l": _rect(232, 290, 272, 310), "undereye_r": _rect(344, 290, 384, 310),
                 "bridge": _rect(294, 262, 322, 298), "philtrum": _rect(292, 360, 324, 384),
                 "chin": _rect(284, 426, 332, 446)}


def _masks() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    face = np.zeros((SIZE, SIZE), np.uint8)
    cv2.ellipse(face, FACE_ELLIPSE[0], FACE_ELLIPSE[1], 0, 0, 360, 1, -1)
    head = np.zeros((SIZE, SIZE), np.uint8)
    cv2.ellipse(head, HEAD_ELLIPSE[0], HEAD_ELLIPSE[1], 0, 0, 360, 1, -1)
    # щёки и нос (без глаз, бровей и губ): цвет кожи
    skin = np.zeros((SIZE, SIZE), np.uint8)
    cv2.rectangle(skin, (238, 300), (378, 380), 1, -1)
    left = np.zeros((SIZE, SIZE), bool)
    left[:, : FACE_ELLIPSE[0][0]] = True
    return face.astype(bool), head.astype(bool), skin.astype(bool), left


_FACE, _HEAD, _SKIN, _LEFT = _masks()


def _inter_eye(ctx: FaceContext) -> Optional[float]:
    lm = ctx.detection.landmarks
    if lm is None:
        return None
    pts = np.asarray(lm, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2 or not np.all(np.isfinite(pts[:2])):
        return None
    return float(np.hypot(*(pts[1] - pts[0])))


def _valid_mask(ctx: FaceContext) -> Optional[np.ndarray]:
    """Пиксели выровненного кадра, взятые с исходного снимка (не чёрные поля за его краем)."""
    from .faces import similarity_lstsq
    from .fiqa import _OFIQ_REF, _points

    points = _points(ctx)
    matrix = None if points is None else similarity_lstsq(points, _OFIQ_REF)
    if matrix is None:
        return None
    ones = np.full(ctx.bgr.shape[:2], 255, np.uint8)
    return cv2.warpAffine(ones, matrix, (SIZE, SIZE)) > 127


def luminance(bgr: np.ndarray) -> np.ndarray:
    """Яркость Y (0–255, float32) по весам Rec. 601, как в OFIQ."""
    b, g, r = (bgr[..., i].astype(np.float32) for i in range(3))
    return 0.299 * r + 0.587 * g + 0.114 * b


def entropy_bits(values: np.ndarray) -> float:
    hist = np.bincount(np.clip(values, 0, 255).astype(np.int64), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0
    p = hist[hist > 0] / total
    return float(-(p * np.log2(p)).sum())


def uniformity(left: np.ndarray, right: np.ndarray, bins: int = 32) -> Optional[float]:
    """Пересечение нормированных гистограмм яркости двух половин лица, 0–100."""
    if left.size < 50 or right.size < 50:
        return None
    hl = np.histogram(left, bins=bins, range=(0, 256))[0].astype(np.float64)
    hr = np.histogram(right, bins=bins, range=(0, 256))[0].astype(np.float64)
    return float(100.0 * np.minimum(hl / hl.sum(), hr / hr.sum()).sum())


def colour_naturalness(a: float, b: float) -> float:
    """0–100: 100 — a*, b* в диапазоне живой кожи; за ним — линейно до 0 за ``COLOUR_SPAN``."""
    da = max(SKIN_A[0] - a, 0.0, a - SKIN_A[1])
    db = max(SKIN_B[0] - b, 0.0, b - SKIN_B[1])
    return float(max(0.0, 100.0 * (1.0 - math.hypot(da, db) / COLOUR_SPAN)))


def measure(aligned: np.ndarray, valid: Optional[np.ndarray] = None) -> Optional[dict[str, float]]:
    """Все меры по выровненному кадру 616×616 (BGR). None — лица в кадре почти нет."""
    if aligned is None or aligned.shape[:2] != (SIZE, SIZE):
        return None
    ok = np.ones((SIZE, SIZE), bool) if valid is None else valid
    face = _FACE & ok
    if face.sum() < 0.5 * _FACE.sum():
        return None  # лицо у края снимка: больше половины области — чёрные поля
    y = luminance(aligned)
    fy = y[face]
    out = {
        "icao_luminance": float(100.0 * fy.mean() / 255.0),
        "icao_dark": float(100.0 * (fy < DARK).mean()),
        "icao_bright": float(100.0 * (fy > BRIGHT).mean()),
        "icao_dynamic_range": entropy_bits(fy),
    }
    uni = uniformity(y[face & _LEFT], y[face & ~_LEFT])
    if uni is not None:
        out["icao_illumination"] = uni
    skin = _SKIN & ok
    if skin.sum() > 200:
        lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
        a = float(lab[..., 1][skin].mean() - 128.0)
        b = float(lab[..., 2][skin].mean() - 128.0)
        out["icao_colour"] = colour_naturalness(a, b)
        out["_a"], out["_b"] = a, b
    out.update(zone_light(aligned, ok))
    back = ~_HEAD & ok
    if back.sum() > 0.05 * SIZE * SIZE:
        gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
        # без границы снимка и поля за ним: там градиент — край кадра, а не фон
        inner = cv2.erode(back.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if inner.sum() > 0:
            grad = float(np.hypot(gx, gy)[inner].mean()) / 4.0  # Собель 3×3 — ×4 к перепаду
            out["icao_background"] = float(max(0.0, 100.0 - BACKGROUND_SCALE * grad))
    return out


def zone_light(aligned: np.ndarray, ok: np.ndarray) -> dict[str, float]:
    """Тени в середине лица против лба и щёк и разница цвета света слева и справа (D-083)."""
    lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
    zones: dict[str, tuple[float, float, float]] = {}
    for name, mask in {**SHADOW_REF, **SHADOW_CENTER}.items():
        m = mask & ok
        if m.sum() < 0.6 * mask.sum():
            continue  # зона за краем снимка
        zones[name] = (float(np.median(lab[..., 0][m])) * 100.0 / 255.0,
                       float(np.median(lab[..., 1][m])) - 128.0, float(np.median(lab[..., 2][m])) - 128.0)
    out: dict[str, float] = {}
    refs = [zones[k][0] for k in SHADOW_REF if k in zones]
    centre = [zones[k][0] for k in SHADOW_CENTER if k in zones]
    # медиана опор: одна из трёх (чёлка на лбу, щека в тени) не решает
    if len(refs) >= 2 and len(centre) >= 3:
        out["icao_center_shadow"] = float(100.0 * np.mean(centre) / max(float(np.median(refs)), 1.0))
    if "cheek_l" in zones and "cheek_r" in zones:
        (_, al, bl), (_, ar, br) = zones["cheek_l"], zones["cheek_r"]
        out["icao_colour_split"] = float(math.hypot(al - ar, bl - br))
    return out


class IcaoMeasures:
    """Модель зоопарка ``icao``: меры OFIQ по выровненному лицу (см. модуль)."""

    name = "icao"
    version = "ofiq-measures-v2-zones"
    attributes = ("icao_luminance", "icao_dark", "icao_bright", "icao_dynamic_range",
                  "icao_illumination", "icao_colour", "icao_background", "icao_center_shadow",
                  "icao_colour_split")

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        iod = _inter_eye(ctx)
        if iod is None:
            return [Prediction(a, null_reason="no_landmarks") for a in self.attributes]
        if iod < MIN_INTER_EYE:
            return [Prediction(a, null_reason="face_too_small") for a in self.attributes]
        values = measure(ofiq_aligned(ctx), _valid_mask(ctx))
        if values is None:
            return [Prediction(a, null_reason="face_at_edge") for a in self.attributes]
        out = []
        for attr in self.attributes:
            if attr in values:
                p = Prediction.numeric(attr, round(values[attr], 2), 0.7)
                if attr == "icao_colour":
                    p.scores = {"a": round(values["_a"], 2), "b": round(values["_b"], 2)}
                out.append(p)
            else:
                out.append(Prediction(attr, null_reason="no_region"))
        return out
