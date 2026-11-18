"""Видны ли зубы (D-083): светлые и почти бесцветные пиксели внутри рта.

Где рот — говорят модели: у MediaPipe — внутренний контур губ (точки сетки), у BiSeNet — класс
«рот» (внутренность рта) разбора лица. Внутри — зубы: заметно светлее губ (L* CIELAB) и почти без
цвета (a*, b* близко к нулю), в отличие от языка, нёба и тени во рту. Доля таких пикселей — от
квадрата ширины рта (не зависит от размера лица). Два независимых мнения сводит ансамбль.

Широко открытый рот без зубов (крик, «о») — не «зубы видны»; улыбка с зубами — да. Улыбка
с видимыми зубами в метке — «широкая улыбка» (просьба владельца).
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from .base import Prediction

# MediaPipe Face Mesh: внутренний и внешний контуры губ (по кругу)
INNER_LIPS = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
OUTER_LIPS = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
MIN_MOUTH_PX = 18.0  # ширина рта, px: мельче зубов не различить
TEETH_LIGHTER = 14.0  # зубы светлее медианы губ на столько единиц L* (0–100)
TEETH_CHROMA = 14.0  # и бесцветнее: хрома не больше max(этого, 0.6 × хромы губ)
# доля «зубных» пикселей от квадрата ширины рта: сигмоида вокруг порога (замер — DECISIONS D-083)
# CelebA (калибровочная часть, 223 улыбки с открытым ртом и 228 закрытых нейтральных ртов): у каждой
# модели при 0.015 находит 75 % улыбок, ложно — 1.3 % закрытых ртов; 0.02 — 68 % и 0.4 %
TEETH_REL, TEETH_SPREAD = 0.015, 0.004


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def teeth_share(bgr: np.ndarray, inner: np.ndarray, lips: np.ndarray, mouth_width: float) -> Optional[float]:
    """Доля пикселей «зубы» внутри рта от квадрата ширины рта; None — рот не различить."""
    if mouth_width < MIN_MOUTH_PX or int(lips.sum()) < 20:
        return None
    if not inner.any():
        return 0.0  # рот закрыт: внутренности не видно
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    light = lab[..., 0] * (100.0 / 255.0)
    chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    lip_l = float(np.median(light[lips]))
    lip_c = float(np.median(chroma[lips]))
    teeth = inner & (light > lip_l + TEETH_LIGHTER) & (chroma < max(TEETH_CHROMA, 0.6 * lip_c))
    return float(teeth.sum()) / (mouth_width * mouth_width)


def prediction(share: Optional[float], null_reason: str = "mouth_not_found") -> Prediction:
    if share is None:
        return Prediction("teeth", null_reason=null_reason)
    p = _sigmoid((share - TEETH_REL) / TEETH_SPREAD)
    pred = Prediction.binary("teeth", p, yes="visible", no="hidden")
    pred.value_num = round(share, 4)  # сама доля — для разбора и замера порога (класс — в value)
    return pred


def from_mesh(crop: np.ndarray, points) -> Prediction:
    """По точкам MediaPipe (нормированным к кропу): внутренний контур губ — рот, кольцо до внешнего — губы."""
    h, w = crop.shape[:2]
    if len(points) <= max(max(INNER_LIPS), max(OUTER_LIPS)):
        return Prediction("teeth", null_reason="no_mesh")

    def poly(idx):
        return np.array([[points[i].x * w, points[i].y * h] for i in idx], np.float32)

    inner_p, outer_p = poly(INNER_LIPS), poly(OUTER_LIPS)
    inner = np.zeros((h, w), np.uint8)
    outer = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inner, [np.round(inner_p).astype(np.int32)], 1)
    cv2.fillPoly(outer, [np.round(outer_p).astype(np.int32)], 1)
    inner_b = inner.astype(bool)
    lips = outer.astype(bool) & ~inner_b
    width = float(np.hypot(*(outer_p[10] - outer_p[0])))  # уголки рта: 61 и 291
    return prediction(teeth_share(crop, inner_b, lips, width))


def from_parsing(crop: np.ndarray, seg: np.ndarray, mouth_cls: int, lip_cls: tuple[int, int]) -> Prediction:
    """По разбору BiSeNet (маска 512×512 кропа): класс «рот» — внутренность, губы — опора."""
    size = seg.shape[0]
    img = cv2.resize(crop, (size, size))
    inner = seg == mouth_cls
    lips = np.isin(seg, list(lip_cls))
    region = inner | lips
    if not region.any():
        return Prediction("teeth", null_reason="mouth_not_found")
    xs = np.where(region.any(axis=0))[0]
    width = float(xs.max() - xs.min() + 1)
    # ширина в пикселях исходного кропа: порог «рот мелкий» — тот же, что у MediaPipe
    scale = max(crop.shape[:2]) / float(size)
    share = teeth_share(img, inner, lips, width)
    if width * scale < MIN_MOUTH_PX:
        share = None
    return prediction(share)
