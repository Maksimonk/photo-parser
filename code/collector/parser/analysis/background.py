"""Фон кропа «как на паспорт» (D-091): светлый однородный фон за человеком, линия лица не теряется.

Владелец (2026-12-03): «чтобы фон сзади лица размывался по Гауссу и становился осветлённым — привести
фото к паспорту»; «важно, чтобы не была потеряна линия лица; размытие сильное, фон однородный и
светлый, в идеале белый; два режима; кнопка включения и выключения; храни две версии — с обработкой и
без».

Как устроено (на кропе, том же кадре, что в папке лиц и выгрузке):

1. **Маска человека** — MediaPipe Image Segmenter ``selfie_multiclass`` (модель ``mp_selfie``): уверенность
   «не фон» = волосы + кожа + лицо + одежда + аксессуары. Резче: плавный порог 0,35…0,65.
2. **Линия лица** — 478 точек MediaPipe Face Landmarker на этом же кропе (модель ``mp_landmarker``):
   овал лица (36 точек контура ``FACE_OVAL``) закрашивается в маску целиком. Что бы ни решила
   сегментация, внутри линии лица ничего не размывается и не осветляется — контур подбородка, скул и
   лба остаётся как на исходнике.
3. **Только этот человек** — из маски остаются куски, которые касаются овала его лица; головы соседей
   в кадре (``isolate.head_box``) вычитаются (вне своего овала).
4. **Край** — управляемый фильтр (He et al., 2010) по яркости самого снимка: край маски ложится на
   настоящий край волос и плеч, без «вырезанности» и ореола; овал лица после фильтра — снова 1.
5. **Фон**:
   * ``blur_white`` — сильное размытие по Гауссу (σ = ``face_bg_blur`` × 25 % высоты кадра; по
     умолчанию 0,6 → 15 %) с нормировкой по фону (цвет человека не растекается в фон), затем к цвету
     ``face_bg_color`` (по умолчанию белый) с силой ``face_bg_lighten`` (0,9);
   * ``white`` — фон однотонный ``face_bg_color`` (белый).
   Человек — как на исходнике; переход — по мягкой маске.

**Анализ границ** (``metrics``): сохранность линии лица — доля пикселей контура овала, где маска ≥ 0,99
(должна быть 1,0); однородность фона — разброс яркости фона до и после; светлота фона L* после.

Исходный кроп не меняется: обработанный — отдельная версия рядом (``photos/faces_bg/``, ``faces_bg/`` в
выгрузке, «до / после» в карточке лица). Анализ, проверки ICAO и критерии — по исходникам.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import threading
from typing import Any, Iterable, Optional, Sequence

import numpy as np

# контур лица MediaPipe (36 точек по часовой от середины лба)
FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
MODES = ("blur_white", "white")
MODE_LABELS = {"blur_white": "сильное размытие и осветление", "white": "однотонный (белый)"}
BG_CODE_VERSION = 1  # 1: сегментация + овал лица + управляемый фильтр, нормированное размытие


@dataclasses.dataclass(frozen=True)
class BgSettings:
    enabled: bool = True
    mode: str = "blur_white"
    blur: float = 0.6  # σ = blur × 25 % высоты кадра
    lighten: float = 0.9  # 0 — размытый фон как есть, 1 — цвет face_bg_color
    color: str = "#FFFFFF"

    @classmethod
    def from_config(cls, cfg: Any) -> "BgSettings":
        import os

        mode = str(getattr(cfg, "face_bg_mode", "blur_white"))
        enabled = bool(getattr(cfg, "face_bg_enabled", True)) and os.environ.get("PHOTO_PARSER_FACE_BG") != "0"
        return cls(enabled=enabled,
                   mode=mode if mode in MODES else "blur_white",
                   blur=min(max(float(getattr(cfg, "face_bg_blur", 0.6)), 0.0), 1.0),
                   lighten=min(max(float(getattr(cfg, "face_bg_lighten", 0.9)), 0.0), 1.0),
                   color=parse_color(getattr(cfg, "face_bg_color", "#FFFFFF")))

    def key(self) -> str:
        data = {**dataclasses.asdict(self), "code": BG_CODE_VERSION}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]

    def bgr(self) -> tuple[int, int, int]:
        h = parse_color(self.color).lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return b, g, r


def parse_color(value: Any) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"#?[0-9a-fA-F]{6}", text):
        return "#" + text.lstrip("#").upper()
    if re.fullmatch(r"#?[0-9a-fA-F]{3}", text):
        return "#" + "".join(ch * 2 for ch in text.lstrip("#")).upper()
    return "#FFFFFF"


# --- модели ---------------------------------------------------------------------------------------


class Tools:
    """Сегментация человека и точки лица (MediaPipe), по одному экземпляру на процесс."""

    _lock = threading.Lock()
    _shared: Optional["Tools"] = None
    _failed: Optional[str] = None

    def __init__(self, segmenter_path: str, landmarker_path: Optional[str]):
        from mediapipe.tasks.python import BaseOptions, vision

        from ..quiet import quiet_native_stderr

        with quiet_native_stderr():
            self.segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=segmenter_path),
                output_confidence_masks=True, output_category_mask=False))
            self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=landmarker_path), num_faces=4)) if landmarker_path else None
        self.lock = threading.Lock()  # графы MediaPipe не потокобезопасны

    @classmethod
    def get(cls, log=lambda _m: None) -> Optional["Tools"]:
        """Общие модели; нет весов / mediapipe — None (и одна строка в журнал)."""
        with cls._lock:
            if cls._shared is not None:
                return cls._shared
            if cls._failed:
                return None
            from . import models

            try:
                if not models.is_available("mp_selfie"):
                    cls._failed = "нет весов"
                    log("[!] фон «как на паспорт»: нет модели сегментации — python -m scraper models download mp_selfie")
                    return None
                landmarker = models.model_path("mp_landmarker") if models.is_available("mp_landmarker") else None
                cls._shared = cls(models.model_path("mp_selfie"), landmarker)
            except Exception as exc:  # noqa: BLE001 — нет mediapipe / модель не грузится
                cls._failed = f"{type(exc).__name__}: {exc}"
                log(f"[!] фон «как на паспорт»: модели не загрузились ({cls._failed})")
                return None
            return cls._shared

    def person(self, bgr: np.ndarray) -> np.ndarray:
        """Уверенность «это человек» (0…1) для каждого пикселя."""
        import cv2
        import mediapipe as mp

        h, w = bgr.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        with self.lock:
            masks = self.segmenter.segment(image).confidence_masks
        background = np.asarray(masks[0].numpy_view(), dtype=np.float32).reshape(h, w)
        return np.clip(1.0 - background, 0.0, 1.0)

    def face_points(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        """478 точек лица, ближайшего к центру кропа (кроп строится вокруг лица), px; нет — None."""
        if self.landmarker is None:
            return None
        import cv2
        import mediapipe as mp

        h, w = bgr.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        with self.lock:
            res = self.landmarker.detect(image)
        if not res.face_landmarks:
            return None
        best = min(res.face_landmarks, key=lambda pts: (np.mean([p.x for p in pts]) - 0.5) ** 2
                   + (np.mean([p.y for p in pts]) - 0.45) ** 2)
        return np.array([[p.x * w, p.y * h] for p in best], dtype=np.float64)


# --- маска ----------------------------------------------------------------------------------------


def oval_mask(shape: tuple[int, int], points: Optional[np.ndarray]) -> np.ndarray:
    """Овал лица по точкам контура (1 — внутри линии лица)."""
    import cv2

    out = np.zeros(shape, np.uint8)
    if points is not None and len(points) > max(FACE_OVAL):
        cv2.fillPoly(out, [np.round(points[list(FACE_OVAL)]).astype(np.int32)], 1)
    return out


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Управляемый фильтр (He, Sun, Tang 2010): ``src`` сглаживается, но края берёт у ``guide``."""
    import cv2

    def mean(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(x, -1, (2 * radius + 1, 2 * radius + 1))

    mi, mp_ = mean(guide), mean(src)
    cov = mean(guide * src) - mi * mp_
    var = mean(guide * guide) - mi * mi
    a = cov / (var + eps)
    b = mp_ - a * mi
    return mean(a) * guide + mean(b)


def person_alpha(bgr: np.ndarray, person: np.ndarray, points: Optional[np.ndarray],
                 exclude: Sequence[tuple[float, float, float, float]] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Мягкая маска этого человека (0…1) и овал его лица. ``exclude`` — головы соседей (x0, y0, x1, y1)."""
    import cv2

    h, w = bgr.shape[:2]
    oval = oval_mask((h, w), points)
    hard = np.clip((person - 0.35) / 0.3, 0.0, 1.0)
    for x0, y0, x1, y1 in exclude:  # чужая голова — фон (свой овал не трогаем)
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
        if x1 > x0 and y1 > y0:
            hard[y0:y1, x0:x1] *= oval[y0:y1, x0:x1]
    seed = oval if oval.any() else _center_seed(h, w)
    count, labels = cv2.connectedComponents((hard > 0.5).astype(np.uint8))
    keep = set(np.unique(labels[seed > 0]).tolist()) - {0}
    if count > 1 and keep:
        hard = hard * np.isin(labels, sorted(keep))
    alpha = np.maximum(hard, oval.astype(np.float32))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    alpha = np.clip(guided_filter(gray, alpha, max(2, int(round(0.012 * h))), 1e-3), 0.0, 1.0)
    return np.maximum(alpha, oval.astype(np.float32)), oval


def _center_seed(h: int, w: int) -> np.ndarray:
    seed = np.zeros((h, w), np.uint8)
    seed[int(h * 0.35):int(h * 0.55), int(w * 0.4):int(w * 0.6)] = 1
    return seed


# --- фон ------------------------------------------------------------------------------------------


def compose(bgr: np.ndarray, alpha: np.ndarray, s: BgSettings) -> np.ndarray:
    """Человек — как на исходнике, фон — сильно размыт и осветлён / однотонный."""
    import cv2

    h = bgr.shape[0]
    color = np.array(s.bgr(), np.float32)
    src = bgr.astype(np.float32)
    if s.mode == "white":
        background = np.broadcast_to(color, src.shape)
    else:
        weight = (1.0 - alpha) ** 2  # фон: пиксели человека в размытие не идут
        sigma = max(1.0, s.blur * 0.25 * h)
        num = cv2.GaussianBlur(src * weight[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(weight, (0, 0), sigma)[..., None]
        blurred = np.where(den > 1e-3, num / np.maximum(den, 1e-3), color)
        background = blurred * (1.0 - s.lighten) + color * s.lighten
    a = alpha[..., None]
    return np.clip(src * a + background * (1.0 - a), 0, 255).astype(np.uint8)


def metrics(before: np.ndarray, after: np.ndarray, alpha: np.ndarray, oval: np.ndarray) -> dict[str, Any]:
    """Анализ границ: сохранность линии лица, однородность и светлота фона до / после."""
    import cv2

    out: dict[str, Any] = {}
    if oval.any():
        edge = cv2.morphologyEx(oval, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) & oval
        out["face_line"] = round(float((alpha[edge > 0] >= 0.99).mean()), 4) if edge.any() else None
        out["face_untouched"] = bool(np.array_equal(before[oval > 0], after[oval > 0]))
    else:
        out["face_line"] = None
    bg = alpha < 0.05
    out["bg_share"] = round(float(bg.mean()), 3)
    if bg.sum() >= 50:
        lb = cv2.cvtColor(before, cv2.COLOR_BGR2LAB)[..., 0][bg].astype(np.float32) * (100 / 255)
        la = cv2.cvtColor(after, cv2.COLOR_BGR2LAB)[..., 0][bg].astype(np.float32) * (100 / 255)
        out.update(bg_std_before=round(float(lb.std()), 2), bg_std_after=round(float(la.std()), 2),
                   bg_light_before=round(float(lb.mean()), 1), bg_light_after=round(float(la.mean()), 1))
    return out


def passport_version(bgr: np.ndarray, s: BgSettings, tools: Tools,
                     exclude: Iterable[tuple[float, float, float, float]] = ()) -> tuple[np.ndarray, dict[str, Any]]:
    """Кроп → версия с фоном «как на паспорт» и анализ границ. Прозрачный кроп (BGRA) — по цветной части."""
    if bgr.ndim == 3 and bgr.shape[2] == 4:
        bgr = bgr[..., :3].copy()
    points = tools.face_points(bgr)
    alpha, oval = person_alpha(bgr, tools.person(bgr), points, list(exclude))
    out = compose(bgr, alpha, s)
    info = metrics(bgr, out, alpha, oval)
    info["face_points"] = points is not None
    return out, info


def neighbour_boxes(frame: Any, face: dict[str, Any], others: Iterable[dict[str, Any]]
                    ) -> list[tuple[float, float, float, float]]:
    """Головы соседей в осях кропа (для вычитания из маски)."""
    from . import frame as fr
    from . import isolate

    out = []
    for other in fr.neighbours(frame, others, face):
        part = fr.frames_overlap(frame, isolate.head_box(other))
        if part is not None:
            out.append(part)
    return out


__all__ = ["BgSettings", "MODES", "MODE_LABELS", "Tools", "person_alpha", "compose", "metrics", "passport_version",
           "neighbour_boxes", "parse_color", "guided_filter", "oval_mask"]
