"""Классические оценки внешности: тон кожи (шкала Монка, ITA°) и цвет радужки.

Это **оценки по пикселям снимка**, а не факт о человеке: свет, баланс белого камеры,
макияж и фильтры сдвигают их. Атрибуты помечены в таксономии чувствительными
(``sensitive``): флагов не поднимают, в выгрузку попадают только по явному запросу.
Нужны владельцу как черновая разметка для обучения своих моделей.

* **Тон кожи.** Пиксели класса «кожа» разбора лица; баланс белого «серый мир» по всему
  кадру (коэффициенты каналов ограничены 0.7–1.4, чтобы цветной фон не перекрасил
  лицо); отброшены блики и тени (за 10-м и 90-м перцентилем светлоты и пересвеченные
  пиксели); медиана в CIELAB. ITA° = atan((L* − 50) / b*) (Chardon et al., 1991). Тон по
  шкале Монка (Monk Skin Tone, Google, 2022) — ближайший из 10 эталонов по ΔE76,
  вероятности — гауссовы по ΔE. Плохой свет (тёмный кадр, пересвеченное лицо) или
  ч/б снимок — ``null_reason`` (``poor_lighting`` / ``no_color``), мало кожи — ``too_small``.
* **Цвет глаз.** Кольцо радужки по точкам радужки MediaPipe (центр и 4 точки края):
  без зрачка (внутренние 45 % радиуса), без верхней четверти (веко), без бликов,
  склеры и почти чёрного; медиана в CIELAB → ближайший из шести прототипов (карие,
  тёмно-карие, ореховые, зелёные, голубые, серые). Прототипы — грубые, их нужно
  уточнить по ручной разметке (калибровка ансамбля это сделает сама).
"""

from __future__ import annotations

import math


import cv2
import numpy as np

from .base import Prediction

# эталоны шкалы Монка (sRGB), 1 — самый светлый
MONK_HEX = ("f6ede4", "f3e7db", "f7ead0", "eadaba", "d7bd96", "a07e56", "825c43", "604134", "3a312a", "292420")
MONK_SIGMA = 8.0  # ΔE76: ширина «размытия» вероятностей между соседними тонами
MIN_SKIN_PX = 150


def _lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0–255 (…, 3) → CIELAB (L 0–100, a/b в единицах Lab), как у OpenCV для float."""
    arr = np.asarray(rgb, dtype=np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3)


MONK_LAB = _lab(np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in MONK_HEX]))


def gray_world_gains(frame_bgr: np.ndarray) -> np.ndarray:
    """Коэффициенты B, G, R «серого мира» по всему кадру, ограниченные 0.7–1.4."""
    small = frame_bgr
    if max(frame_bgr.shape[:2]) > 256:
        k = 256.0 / max(frame_bgr.shape[:2])
        small = cv2.resize(frame_bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    means = small.reshape(-1, 3).astype(np.float64).mean(axis=0)
    gray = float(means.mean())
    return np.clip(gray / np.maximum(means, 1.0), 0.7, 1.4)


def ita_degrees(lightness: float, b: float) -> float:
    """ITA° = atan((L* − 50) / b*) в градусах (b* ≤ 0 — по atan2, без деления на ноль)."""
    return math.degrees(math.atan2(lightness - 50.0, b))


def monk_scores(lab: np.ndarray) -> dict[str, float]:
    """Медиана Lab кожи → вероятности тонов 1–10 по расстоянию до эталонов."""
    dist = np.linalg.norm(MONK_LAB - np.asarray(lab, dtype=np.float32), axis=1)
    weights = np.exp(-((dist / MONK_SIGMA) ** 2))
    if weights.sum() <= 1e-12:  # дальше всех эталонов — ближайший
        weights = (dist == dist.min()).astype(np.float64)
    return {str(i + 1): float(w) for i, w in enumerate(weights)}


def skin_tone(crop_bgr: np.ndarray, skin_mask: np.ndarray, frame_bgr: np.ndarray) -> list[Prediction]:
    """Тон кожи по пикселям «кожи» кропа (маска того же размера, что кроп)."""
    attrs = ("skin_tone", "skin_ita")
    pixels = crop_bgr[skin_mask.astype(bool)].astype(np.float64)
    if len(pixels) < MIN_SKIN_PX:
        return [Prediction(a, null_reason="too_small") for a in attrs]
    if (pixels > 250).any(axis=1).mean() > 0.25:
        return [Prediction(a, null_reason="poor_lighting") for a in attrs]
    balanced = np.clip(pixels * gray_world_gains(frame_bgr), 0, 255)
    lab = _lab(balanced[:, ::-1])
    lo, hi = np.percentile(lab[:, 0], [10, 90])
    core = lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]
    if len(core) < MIN_SKIN_PX // 2:
        return [Prediction(a, null_reason="too_small") for a in attrs]
    lightness, a, b = (float(v) for v in np.median(core, axis=0))
    # тёмная кожа (Монк 10: L* ≈ 14) и тёмный кадр различаются по кадру целиком:
    # слишком тёмный снимок — не оценка тона
    if lightness < 8.0 or lightness > 95.0 or float(frame_bgr.mean()) < 35.0:
        return [Prediction(a_, null_reason="poor_lighting") for a_ in attrs]
    if math.hypot(a, b) < 3.0:
        return [Prediction(a_, null_reason="no_color") for a_ in attrs]  # ч/б или тонированный кадр
    return [Prediction.categorical("skin_tone", monk_scores((lightness, a, b))),
            Prediction.numeric("skin_ita", ita_degrees(lightness, b), 0.6)]


# прототипы радужки в CIELAB (L, a, b) — грубые, уточняются калибровкой по ручным меткам
EYE_PROTOTYPES = {
    "dark_brown": (22.0, 6.0, 10.0),
    "brown": (33.0, 12.0, 22.0),
    "hazel": (42.0, 6.0, 25.0),
    "green": (45.0, -8.0, 14.0),
    "blue": (52.0, -4.0, -14.0),
    "gray": (52.0, -1.0, 2.0),
}
EYE_SIGMA = 9.0
MIN_IRIS_PX = 20


def iris_pixels(crop_bgr: np.ndarray, center: tuple[float, float], radius: float) -> np.ndarray:
    """Пиксели кольца радужки: без зрачка, верхней четверти (веко), бликов, склеры, черноты."""
    h, w = crop_bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - center[0], yy - center[1])
    ring = (dist >= 0.45 * radius) & (dist <= 0.9 * radius) & (yy >= center[1] - 0.5 * radius)
    pixels = crop_bgr[ring]
    if not len(pixels):
        return pixels
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sat, val = hsv[:, 1] / 255.0, hsv[:, 2] / 255.0
    keep = (val < 0.92) & (val > 0.06) & ~((sat < 0.12) & (val > 0.6))
    return pixels[keep]


def eye_color(crop_bgr: np.ndarray, irises: list[tuple[tuple[float, float], float]]) -> Prediction:
    """Цвет радужки по одному-двум глазам: ``irises`` — (центр, радиус) в пикселях кропа."""
    chunks = [iris_pixels(crop_bgr, c, r) for c, r in irises if r >= 3.0]
    pixels = np.concatenate([c for c in chunks if len(c)]) if any(len(c) for c in chunks) else np.empty((0, 3))
    if len(pixels) < MIN_IRIS_PX:
        return Prediction("eye_color", null_reason="too_small")
    lab = np.median(_lab(pixels[:, ::-1].astype(np.float64)), axis=0)
    scores = {}
    for name, proto in EYE_PROTOTYPES.items():
        d = float(np.linalg.norm(lab - np.asarray(proto)))
        scores[name] = math.exp(-((d / EYE_SIGMA) ** 2))
    if sum(scores.values()) <= 1e-9:
        return Prediction("eye_color", null_reason="unusual_color")
    return Prediction.categorical("eye_color", scores)


def skin_mask_for_crop(seg: np.ndarray, skin_class: int, shape: tuple[int, int]) -> np.ndarray:
    """Маска «кожи» разбора (512×512) → размер исходного кропа."""
    mask = (seg == skin_class).astype(np.uint8)
    return cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def iris_from_landmarks(points, width: int, height: int) -> list[tuple[tuple[float, float], float]]:
    """Радужки MediaPipe (478 точек): центры 468/473, край — 469–472 / 474–477."""
    if len(points) < 478:
        return []
    out = []
    for center_idx in (468, 473):
        c = (points[center_idx].x * width, points[center_idx].y * height)
        ring = [(points[i].x * width, points[i].y * height) for i in range(center_idx + 1, center_idx + 5)]
        radius = float(np.mean([math.hypot(x - c[0], y - c[1]) for x, y in ring]))
        out.append((c, radius))
    return out
