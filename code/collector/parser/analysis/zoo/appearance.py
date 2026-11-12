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
from dataclasses import dataclass
from typing import Optional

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


# --- тон кожи: варианты измерения (замер — analysis/skintone_bench.py, D-058) -------------------

# баланс белого: none — как есть; gw_frame — «серый мир» по кадру (как было); gw_half — его
# половина (корень из коэффициентов: цветной фон перекрашивает лицо вдвое слабее); gw_bg — «серый
# мир» по фону вокруг лица (класс «фон» разбора); sclera — по белкам глаз (тот же свет, что на коже)
# sclera_exp — белки ещё и задают экспозицию (белок → WHITE_LEVEL); frame_exp — экспозиция по светлым
# участкам кадра (95-й перцентиль яркости → WHITE_LEVEL), цвет — как есть
WB_MODES = ("none", "gw_frame", "gw_half", "gw_bg", "sclera", "sclera_exp", "frame_exp")
WHITE_LEVEL = 215.0
EXPOSURE_RANGE = (0.5, 3.0)
# какие пиксели кожи: skin — класс «кожа» разбора (без губ, бровей, глаз, носа, волос); eroded —
# без полосы у краёв (линия волос, борода, тени у носа); upper — eroded выше линии рта (щёки и
# лоб: щетина и тень под подбородком не затемняют тон мужчин); zones — eroded, разбитая на 6 зон
# лица (лоб, щёки, скулы с висками, подбородок): тон по каждой зоне отдельно, зоны с выбросом
# светлоты (засвет, тень) отброшены, итог — зона со средним ITA° (D-071: лицо №689 засвечено в зоне глаз)
MASK_MODES = ("skin", "eroded", "upper", "zones")
ZONE_NAMES = ("forehead", "l_cheek", "r_cheek", "l_side", "r_side", "chin")
MIN_ZONE_PX = 40  # пикселей кожи в зоне меньше — зона не в счёт
MIN_ZONES = 3  # зон с кожей меньше — тон по всей маске eroded (как раньше)
ZONE_OUTLIER_L = 8.0  # светлота зоны дальше от медианы зон — засвет или тень: зона не в счёт
# какие пиксели по светлоте (перцентили L*): отсев теней и бликов
TRIMS = ((10, 90), (25, 75), (40, 90), (50, 95))
GAIN_RANGE = (0.7, 1.4)


@dataclass(frozen=True)
class SkinMethod:
    wb: str = "gw_frame"
    mask: str = "skin"
    trim: tuple[int, int] = (10, 90)

    @property
    def tag(self) -> str:
        return f"{self.wb}/{self.mask}/{self.trim[0]}-{self.trim[1]}"

    @classmethod
    def parse(cls, tag: str) -> "SkinMethod":
        wb, mask, trim = tag.split("/")
        lo, hi = trim.split("-")
        if wb not in WB_MODES or mask not in MASK_MODES:
            raise ValueError(f"способ тона кожи {tag!r}")
        return cls(wb, mask, (int(lo), int(hi)))


def skin_regions(crop_bgr: np.ndarray, seg: np.ndarray, classes: dict[str, int]) -> dict[str, np.ndarray]:
    """Маски размера кропа: кожа (три варианта), белки/глаза, фон."""
    h, w = crop_bgr.shape[:2]
    big = cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
    skin = big == classes["skin"]
    k = max(3, int(round(0.03 * max(h, w))) | 1)
    eroded = cv2.erode(skin.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    mouth = np.isin(big, [classes["mouth"], classes["u_lip"], classes["l_lip"]])
    upper = eroded.copy()
    if mouth.sum() >= 10:
        upper[int(np.percentile(np.nonzero(mouth)[0], 20)):, :] = False
    eyes = np.isin(big, [classes["l_eye"], classes["r_eye"]])
    return {"skin": skin, "eroded": eroded, "upper": upper, "zones": eroded,
            "zone_list": face_zones(eroded, big, classes, eyes, mouth),
            "eyes": eyes, "background": big == classes["background"]}


def face_zones(eroded: np.ndarray, big: np.ndarray, classes: dict[str, int], eyes: np.ndarray,
               mouth: np.ndarray) -> list[np.ndarray]:
    """Кожа (eroded), разбитая на зоны ``ZONE_NAMES`` по карте лица (разбор BiSeNet).

    Ориентиры: линия глаз (или бровей), линия рта, ось носа. Лоб — выше линии бровей/глаз;
    между глазами и ртом — щёки (ближе к оси носа, чем половина полуширины лица) и скулы с
    висками (дальше); подбородок — ниже рта. Ориентиров нет — пустой список.
    """
    ys, xs = np.nonzero(eroded)
    if len(xs) < MIN_ZONE_PX * MIN_ZONES:
        return []
    brows = np.isin(big, [classes["l_brow"], classes["r_brow"]])
    nose = big == classes["nose"]
    top_ref = brows if brows.sum() >= 10 else eyes
    if top_ref.sum() < 10 or mouth.sum() < 10:
        return []
    eye_y = float(np.median(np.nonzero(eyes)[0])) if eyes.sum() >= 10 else float(np.median(np.nonzero(top_ref)[0]))
    top_y = float(np.percentile(np.nonzero(top_ref)[0], 10))
    mouth_y = float(np.median(np.nonzero(mouth)[0]))
    cx = float(np.median(np.nonzero(nose)[1])) if nose.sum() >= 10 else float(np.median(xs))
    half = max(1.0, (float(np.percentile(xs, 97)) - float(np.percentile(xs, 3))) / 2.0)
    yy, xx = np.mgrid[0:eroded.shape[0], 0:eroded.shape[1]]
    mid = (yy >= eye_y) & (yy < mouth_y)
    inner = np.abs(xx - cx) < 0.5 * half
    left, right = xx < cx, xx >= cx
    zones = {"forehead": yy < top_y, "l_cheek": mid & inner & left, "r_cheek": mid & inner & right,
             "l_side": mid & ~inner & left, "r_side": mid & ~inner & right, "chin": yy >= mouth_y}
    return [eroded & zones[n] for n in ZONE_NAMES]


def zones_lab(crop_bgr: np.ndarray, zone_list: list[np.ndarray], gains: np.ndarray,
              trim: tuple[int, int]) -> Optional[tuple[float, float, float]]:
    """Тон по зонам: медиана Lab каждой зоны (после баланса и отсева по светлоте), зоны с выбросом
    светлоты (засвет, тень — дальше ``ZONE_OUTLIER_L`` от медианы зон) не в счёт; итог — зона со
    средним по порядку ITA°.
    Зон с кожей меньше ``MIN_ZONES`` — None (тогда — по всей маске)."""
    labs = []
    for z in zone_list:
        pixels = crop_bgr[z].astype(np.float64)
        if len(pixels) < MIN_ZONE_PX or (pixels > 250).any(axis=1).mean() > 0.25:
            continue
        lab = _lab(np.clip(pixels * gains, 0, 255)[:, ::-1])
        lo, hi = np.percentile(lab[:, 0], list(trim))
        core = lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]
        if len(core) >= MIN_ZONE_PX // 3:
            labs.append(np.median(core, axis=0))
    if len(labs) < MIN_ZONES:
        return None
    arr = np.asarray(labs)
    keep = np.abs(arr[:, 0] - np.median(arr[:, 0])) <= ZONE_OUTLIER_L
    if keep.sum() >= MIN_ZONES:
        arr = arr[keep]
    # итог — среднее зон без самой светлой и самой тёмной по ITA° (засвет и тень по краям не
    # тянут тон; одна «средняя» зона — шумнее, замер D-071)
    itas = np.array([ita_degrees(float(z[0]), float(z[2])) for z in arr])
    order = np.argsort(itas)
    core = arr[order[1:-1]] if len(arr) >= 4 else arr
    lightness, a, b = (float(v) for v in core.mean(axis=0))
    return lightness, a, b


def _gray_gains(pixels_bgr: np.ndarray) -> np.ndarray:
    means = pixels_bgr.reshape(-1, 3).astype(np.float64).mean(axis=0)
    return np.clip(float(means.mean()) / np.maximum(means, 1.0), *GAIN_RANGE)


def wb_gains(mode: str, crop_bgr: np.ndarray, regions: dict[str, np.ndarray], frame_bgr: np.ndarray) -> np.ndarray:
    """Коэффициенты B, G, R баланса белого; нечем считать (мало фона, нет белков) — «серый мир» по кадру."""
    if mode == "none":
        return np.ones(3)
    if mode == "gw_bg" and regions["background"].sum() >= 400:
        return _gray_gains(crop_bgr[regions["background"]])
    if mode == "frame_exp":
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        level = float(np.percentile(gray, 95))
        return np.full(3, float(np.clip(WHITE_LEVEL / max(level, 1.0), *EXPOSURE_RANGE)))
    if mode in ("sclera", "sclera_exp"):
        px = crop_bgr[regions["eyes"]].astype(np.float64)
        if len(px) >= 30:
            hsv = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
            v = hsv[:, 2].astype(float)
            keep = (hsv[:, 1] < 70) & (v >= np.percentile(v, 70)) & (px.max(axis=1) < 250)
            if keep.sum() >= 8:
                white = px[keep].mean(axis=0)
                gains = np.clip(float(white.mean()) / np.maximum(white, 1.0), *GAIN_RANGE)
                if mode == "sclera_exp":
                    gains = gains * float(np.clip(WHITE_LEVEL / max(float(white.mean()), 1.0), *EXPOSURE_RANGE))
                return gains
        if mode == "sclera_exp":
            return np.ones(3)  # белков не видно — как есть
    gains = gray_world_gains(frame_bgr)
    return np.sqrt(gains) if mode == "gw_half" else gains


def skin_lab(crop_bgr: np.ndarray, mask: np.ndarray, gains: np.ndarray,
             trim: tuple[int, int] = (10, 90)) -> tuple[Optional[tuple[float, float, float]], Optional[str]]:
    """Медиана Lab пикселей кожи после баланса белого и отсева по светлоте: ((L, a, b), None) или
    (None, причина): ``too_small`` — мало кожи, ``poor_lighting`` — пересвет / тьма, ``no_color`` — ч/б."""
    pixels = crop_bgr[mask.astype(bool)].astype(np.float64)
    if len(pixels) < MIN_SKIN_PX:
        return None, "too_small"
    if (pixels > 250).any(axis=1).mean() > 0.25:
        return None, "poor_lighting"
    lab = _lab(np.clip(pixels * gains, 0, 255)[:, ::-1])
    lo, hi = np.percentile(lab[:, 0], list(trim))
    core = lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]
    if len(core) < MIN_SKIN_PX // 3:
        return None, "too_small"
    lightness, a, b = (float(v) for v in np.median(core, axis=0))
    return (lightness, a, b), None


# тон по ITA: границы между соседними эталонами шкалы Монка по их собственному ITA° (середины)
MONK_ITA = tuple(ita_degrees(float(lab[0]), float(lab[2])) for lab in MONK_LAB)
# крупные группы для баланса датасета (по ITA°, D-058): светлая / средняя / тёмная
SKIN_GROUPS = ("light", "medium", "dark")


def monk_from_ita(ita: float, shift: float = 0.0, sigma: float = 6.0) -> dict[str, float]:
    """ITA° → вероятности тонов 1–10: гауссово по расстоянию до ITA эталонов (``shift`` — поправка
    снимка к эталону: на фото кожа темнее напечатанной плашки)."""
    x = ita + shift
    w = np.exp(-(((np.asarray(MONK_ITA) - x) / sigma) ** 2))
    if w.sum() <= 1e-12:
        w = (np.abs(np.asarray(MONK_ITA) - x) == np.abs(np.asarray(MONK_ITA) - x).min()).astype(float)
    return {str(i + 1): float(v) for i, v in enumerate(w)}


def skin_tone_by_method(crop_bgr: np.ndarray, seg: np.ndarray, classes: dict[str, int], frame_bgr: np.ndarray,
                        method: SkinMethod, monk_shift: float = 0.0) -> list[Prediction]:
    """Тон кожи выбранным замером способом (D-058): ITA° и шкала Монка по ITA (со сдвигом снимка к эталонам)."""
    attrs = ("skin_tone", "skin_ita")
    regions = skin_regions(crop_bgr, seg, classes)
    gains = wb_gains(method.wb, crop_bgr, regions, frame_bgr)
    lab = zones_lab(crop_bgr, regions["zone_list"], gains, method.trim) if method.mask == "zones" else None
    why = None
    if lab is None:
        lab, why = skin_lab(crop_bgr, regions[method.mask], gains, method.trim)
    if lab is None:
        return [Prediction(a, null_reason=why) for a in attrs]
    lightness, a, b = lab
    if lightness < 8.0 or lightness > 97.0 or float(frame_bgr.mean()) < 35.0:
        return [Prediction(a_, null_reason="poor_lighting") for a_ in attrs]
    if math.hypot(a, b) < 3.0:
        return [Prediction(a_, null_reason="no_color") for a_ in attrs]  # ч/б или тонированный кадр
    ita = ita_degrees(lightness, b)
    return [Prediction.categorical("skin_tone", monk_from_ita(ita, monk_shift)),
            Prediction.numeric("skin_ita", ita, 0.6)]


def skin_group(ita: float, light_above: float, dark_below: float) -> str:
    return "light" if ita > light_above else "dark" if ita < dark_below else "medium"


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
