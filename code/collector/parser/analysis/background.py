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
BG_CODE_VERSION = 3  # 3: чёрные поля, силуэт, край без старого фона, деление между лицами; 2: BiSeNet, проверка


CHECK_ACTIONS = ("keep", "skip")


@dataclasses.dataclass(frozen=True)
class BgSettings:
    enabled: bool = True
    mode: str = "white"  # владелец: «однотонный под паспорт норм» (D-091)
    blur: float = 0.6  # σ = blur × 25 % высоты кадра
    lighten: float = 0.9  # 0 — размытый фон как есть, 1 — цвет face_bg_color
    color: str = "#FFFFFF"
    parsing: bool = True  # второе мнение BiSeNet (волосы, кожа, шея, одежда) — к маске MediaPipe
    check: bool = True  # проверка выреза на адекватность (голова над лбом, симметрия, прямые разрезы)
    suspicious: str = "keep"  # сомнительный вырез: keep — сохранить и отметить, skip — версию с фоном не делать
    fill: bool = True  # чёрные поля за краем фото (кадр шире снимка / повёрнут) — всегда фон
    trim: bool = True  # лишнее вне силуэта «голова + плечи» по точкам (если BiSeNet не считает это волосами)
    decontaminate: bool = True  # край без цвета старого фона (иначе цветная кайма вокруг головы)

    @classmethod
    def from_config(cls, cfg: Any) -> "BgSettings":
        import os

        mode = str(getattr(cfg, "face_bg_mode", "white"))
        enabled = bool(getattr(cfg, "face_bg_enabled", True)) and os.environ.get("PHOTO_PARSER_FACE_BG") != "0"
        action = str(getattr(cfg, "face_bg_suspicious", "keep"))
        return cls(enabled=enabled,
                   mode=mode if mode in MODES else "white",
                   parsing=bool(getattr(cfg, "face_bg_parsing", True)),
                   check=bool(getattr(cfg, "face_bg_check", True)),
                   suspicious=action if action in CHECK_ACTIONS else "keep",
                   fill=bool(getattr(cfg, "face_bg_fill", True)),
                   trim=bool(getattr(cfg, "face_bg_trim", True)),
                   decontaminate=bool(getattr(cfg, "face_bg_decontaminate", True)),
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

    def __init__(self, segmenter_path: str, landmarker_path: Optional[str], parsing_path: Optional[str] = None):
        from mediapipe.tasks.python import BaseOptions, vision

        self.parser = None
        if parsing_path:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.log_severity_level = 3
            self.parser = ort.InferenceSession(parsing_path, options, providers=["CPUExecutionProvider"])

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
                parsing = next((models.model_path(n) for n in ("parsing_r34", "parsing_r18") if models.is_available(n)),
                               None)
                cls._shared = cls(models.model_path("mp_selfie"), landmarker, parsing)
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

    def parse_person(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        """Второе мнение — BiSeNet (CelebAMask-HQ, обучен на лицах с волосами): уверенность «не фон», 0…1.

        Кроп дополняется до квадрата (как учили модель), 512 px; нет модели — None."""
        if self.parser is None:
            return None
        import cv2

        h, w = bgr.shape[:2]
        side = max(h, w)
        sq = np.zeros((side, side, 3), np.uint8)
        ox, oy = (side - w) // 2, (side - h) // 2
        sq[oy:oy + h, ox:ox + w] = bgr
        rgb = cv2.cvtColor(cv2.resize(sq, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) \
            / np.array([0.229, 0.224, 0.225], np.float32)
        with self.lock:
            logits = self.parser.run(None, {self.parser.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
        e = np.exp(logits - logits.max(axis=0))
        fg = 1.0 - e[0] / e.sum(axis=0)  # класс 0 — фон
        fg = cv2.resize(fg.astype(np.float32), (side, side), interpolation=cv2.INTER_LINEAR)
        return np.clip(fg[oy:oy + h, ox:ox + w], 0.0, 1.0)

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


def _closer_to_others(shape: tuple[int, int], points: Optional[np.ndarray],
                      others: Sequence[tuple[float, float, float, float]]) -> np.ndarray:
    """1 — пиксель ближе к лицу соседа (рамка x0, y0, x1, y1 в осях кропа), чем к своему; в размерах лиц."""
    h, w = shape
    if points is not None and len(points) > 454:
        own_c = (points[234] + points[454]) / 2
        own_s = max(1.0, float(np.hypot(*(points[152] - points[10]))))
    else:
        own_c, own_s = np.array([w / 2, h * 0.45]), h * 0.35
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def dist(cx: float, cy: float, size: float) -> np.ndarray:
        # тело растёт вниз от головы: ниже лица вертикаль «короче» — что прямо под лицом, то его (лицо 737:
        # костюм ниже подбородка уходил соседу сбоку)
        dy = yy - cy
        dy = np.where(dy > 0, dy * 0.35, dy)
        return np.hypot(xx - cx, dy) / size

    mine = dist(float(own_c[0]), float(own_c[1]), own_s)
    theirs = np.full((h, w), np.inf, np.float32)
    for x0, y0, x1, y1 in others:
        theirs = np.minimum(theirs, dist((x0 + x1) / 2, (y0 + y1) / 2, max(1.0, float(y1 - y0))))
    return (theirs < mine).astype(np.float32)


def head_zone(shape: tuple[int, int], points: Optional[np.ndarray]) -> np.ndarray:
    """Своя голова по точкам лица (эллипс: от макушки ≈ 0,45 высоты лица над лбом до подбородка, шириной
    1,5 ширины лица) — её не вычитают ни соседи, ни «куски не того человека». Нет точек — пусто."""
    import cv2

    out = np.zeros(shape, np.uint8)
    if points is None or len(points) <= 454:
        return out
    top, chin, left, right = points[10], points[152], points[234], points[454]
    face_h = float(np.hypot(*(chin - top)))
    face_w = float(abs(right[0] - left[0]))
    cy = (float(top[1]) - 0.45 * face_h + float(chin[1])) / 2
    cx = float((left[0] + right[0]) / 2)
    axes = (int(0.75 * face_w), int((float(chin[1]) - (float(top[1]) - 0.45 * face_h)) / 2))
    cv2.ellipse(out, (int(cx), int(cy)), axes, 0, 0, 360, 1, -1)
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


def frame_outside(frame: Any, image_shape: tuple[int, ...]) -> np.ndarray:
    """Пиксели кропа за краем исходного снимка (1) — по геометрии кадра, не по цвету.

    Кадр кропа никогда не сдвигается (лицо на месте), часть за краем снимка заливается чёрным — сегментация
    принимает её за тёмные волосы (лица 606, 2547, 4452). Угадывать «чёрное у края» по цвету нельзя: тёмный
    костюм на маленьком снимке бывает ровно (0, 0, 0) (лицо 737)."""
    inside = frame.cut(np.full(image_shape[:2], 255, np.uint8))
    return (inside < 128).astype(np.uint8)


def silhouette(shape: tuple[int, int], points: Optional[np.ndarray]) -> np.ndarray:
    """Где может быть этот человек: голова (эллипс шире лица, с запасом на пышные волосы) и плечи ниже
    подбородка (расширяются вниз). Нет точек — весь кадр."""
    import cv2

    h, w = shape
    if points is None or len(points) <= 454:
        return np.ones(shape, np.uint8)
    out = np.zeros(shape, np.uint8)
    top, chin, left, right = points[10], points[152], points[234], points[454]
    face_h = float(np.hypot(*(chin - top)))
    face_w = float(abs(right[0] - left[0]))
    cx = float((left[0] + right[0]) / 2)
    crown = float(top[1]) - 0.6 * face_h
    cy = (crown + float(chin[1])) / 2
    cv2.ellipse(out, (int(cx), int(cy)), (int(1.1 * face_w), int((float(chin[1]) - crown) / 2 + 0.1 * face_h)),
                0, 0, 360, 1, -1)
    y_neck = float(chin[1]) - 0.15 * face_h
    body = np.array([[cx - 0.9 * face_w, y_neck], [cx + 0.9 * face_w, y_neck],
                     [cx + 2.2 * face_w, y_neck + 1.6 * face_h], [cx + 2.2 * face_w, h + face_h],
                     [cx - 2.2 * face_w, h + face_h], [cx - 2.2 * face_w, y_neck + 1.6 * face_h]], np.int32)
    cv2.fillPoly(out, [body], 1)
    return out


def decontaminate(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Цвет человека на краю без примеси старого фона: F = (I − (1 − α)·B) / α, B — фон рядом (нормированное
    размытие по фону). Иначе фиолетовый / синий фон просвечивает каймой вокруг головы на белом."""
    import cv2

    h = bgr.shape[0]
    src = bgr.astype(np.float32)
    weight = np.clip(1.0 - alpha * 2.0, 0.0, 1.0) ** 2  # уверенный фон
    sigma = max(2.0, 0.02 * h)
    num = cv2.GaussianBlur(src * weight[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigma)[..., None]
    back = np.where(den > 1e-3, num / np.maximum(den, 1e-3), src)
    a = np.clip(alpha, 0.05, 1.0)[..., None]
    fore = np.clip((src - (1.0 - a) * back) / a, 0, 255)
    edge = ((alpha > 0.02) & (alpha < 0.98))[..., None]
    return np.where(edge, fore, src)


def person_alpha(bgr: np.ndarray, person: np.ndarray, points: Optional[np.ndarray],
                 exclude: Sequence[tuple[float, float, float, float]] = (),
                 second: Optional[np.ndarray] = None, *, outside: Optional[np.ndarray] = None,
                 trim: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Мягкая маска этого человека (0…1) и овал его лица. ``exclude`` — головы соседей (x0, y0, x1, y1);
    ``second`` — второе мнение (BiSeNet): что хоть одна модель уверенно считает человеком — человек."""
    import cv2

    h, w = bgr.shape[:2]
    oval = oval_mask((h, w), points)
    hard = np.clip((person - 0.35) / 0.3, 0.0, 1.0)
    if second is not None:
        # тёмные волосы на тёмном фоне MediaPipe теряет (лицо 28247) — BiSeNet учили на волосах
        hard = np.maximum(hard, np.clip((second - 0.45) / 0.3, 0.0, 1.0))
    if exclude:
        # соседи: пиксель «человека» — тому, к чьему лицу он ближе (расстояние в размерах лица). Прямоугольник
        # головы соседа с запасом накрывал и свою голову, и шею (коллаж из двух снимков — лица 28247 / 28248)
        own = head_zone((h, w), points)
        hard *= np.maximum(1 - _closer_to_others((h, w), points, exclude), np.maximum(oval, own))
    if outside is None or outside.shape != (h, w):
        outside = np.zeros((h, w), np.uint8)
    if outside.any():
        hard *= 1 - outside
    if trim and points is not None:
        # вне силуэта «голова + плечи» — не этот человек (чужая голова в углу, рука соседа, предмет), если
        # только BiSeNet не уверен, что это волосы / кожа (пышные волосы шире силуэта остаются)
        allowed = silhouette((h, w), points).astype(np.float32)
        if second is not None:
            allowed = np.maximum(allowed, (second >= 0.6).astype(np.float32))
        hard *= allowed
    seed = oval if oval.any() else _center_seed(h, w)
    count, labels = cv2.connectedComponents((hard > 0.5).astype(np.uint8))
    keep = set(np.unique(labels[seed > 0]).tolist()) - {0}
    if count > 1 and keep:
        hard = hard * np.isin(labels, sorted(keep))
    alpha = np.maximum(hard, oval.astype(np.float32))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    alpha = np.clip(guided_filter(gray, alpha, max(2, int(round(0.012 * h))), 1e-3), 0.0, 1.0)
    # короткий переход вместо длинного «хвоста» в фон: хвост давал светлый / цветной ореол вокруг головы
    alpha = np.clip((alpha - 0.2) / 0.6, 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    if outside.any():
        alpha *= 1 - outside  # и после фильтра: чёрное поле — ровно фон
    return np.maximum(alpha, oval.astype(np.float32)), oval


def check_cut(alpha: np.ndarray, points: Optional[np.ndarray], *, first: Optional[np.ndarray] = None,
              second: Optional[np.ndarray] = None) -> dict[str, Any]:
    """Проверка выреза на адекватность (по точкам лица): ok и причины, если сомнительный.

    * **голова над лбом** — полоса от лба вверх на 25 % высоты лица, по ширине лица: маска (волосы или
      лысина) закрывает ≥ 60 %;
    * **симметрия** — от оси лица до края маски влево и вправо на уровне глаз…рта: медианы различаются не
      больше чем в 1,8 раза (и не больше чем на 15 % ширины лица) — иначе срезан бок головы;
    * **прямой разрез** — край маски вдоль головы не идёт прямой длиннее 30 % высоты кадра;
    * **модели согласны** — пересечение / объединение масок MediaPipe и BiSeNet в зоне головы ≥ 0,75.
    """
    import cv2

    out: dict[str, Any] = {"ok": True, "reasons": []}
    if points is None or len(points) <= 454:
        out["reasons"].append("нет точек лица — проверить нельзя")
        return out
    h, w = alpha.shape
    top, chin = points[10], points[152]
    left, right = points[234], points[454]
    face_h = float(np.hypot(*(chin - top)))
    face_w = float(abs(right[0] - left[0]))
    axis_x = float((left[0] + right[0]) / 2)
    mask = alpha >= 0.5
    # голова над лбом
    y0, y1 = int(max(0, top[1] - 0.25 * face_h)), int(max(0, top[1] - 0.03 * face_h))
    x0, x1 = int(max(0, axis_x - 0.4 * face_w)), int(min(w, axis_x + 0.4 * face_w))
    if y1 > y0 + 2 and x1 > x0 + 2 and top[1] - 0.25 * face_h >= -0.05 * h:
        crown = float(mask[y0:y1, x0:x1].mean())
        out["crown"] = round(crown, 3)
        if crown < 0.6:
            out["reasons"].append(f"над лбом мало головы ({crown:.0%})")
    # симметрия
    eye_y, mouth_y = float(top[1]) + 0.38 * face_h, float(top[1]) + 0.78 * face_h  # уровни глаз и рта
    lefts, rights = [], []
    for y in np.linspace(eye_y, mouth_y, 9).astype(int):
        if not 0 <= y < h:
            continue
        row = mask[y]
        ax = int(min(max(axis_x, 0), w - 1))
        lx = ax
        while lx > 0 and row[lx - 1]:
            lx -= 1
        rx = ax
        while rx < w - 1 and row[rx + 1]:
            rx += 1
        if lx > 0 and rx < w - 1:  # край головы в кадре с обеих сторон
            lefts.append(ax - lx)
            rights.append(rx - ax)
    if len(lefts) >= 4:
        lm, rm = float(np.median(lefts)), float(np.median(rights))
        out["half_widths"] = [round(lm), round(rm)]
        if max(lm, rm) > 1.8 * max(1.0, min(lm, rm)) and abs(lm - rm) > 0.15 * face_w:
            out["reasons"].append(f"голова несимметрична: {round(lm)} / {round(rm)} px от оси лица")
    # прямой разрез вдоль головы
    edge = cv2.Canny((mask * 255).astype(np.uint8), 50, 150)
    edge[:, :3] = edge[:, -3:] = 0
    edge[:3, :] = edge[-3:, :] = 0
    edge[int(chin[1] + 0.15 * face_h):, :] = 0  # плечи и одежда бывают прямыми — не в счёт
    lines = cv2.HoughLinesP(edge, 1, np.pi / 180, threshold=40, minLineLength=int(0.3 * h), maxLineGap=4)
    if lines is not None:
        longest = max(float(np.hypot(x2 - x1_, y2 - y1_)) for x1_, y1_, x2, y2 in np.asarray(lines).reshape(-1, 4))
        out["straight"] = round(longest / h, 3)
        out["reasons"].append(f"прямой разрез по силуэту ({longest / h:.0%} высоты кадра)")
    # кто-то ещё в кадре: кусок маски выше подбородка, вне своей головы, у края кадра
    zone = head_zone((h, w), points)
    zone = cv2.dilate(zone, np.ones((max(3, int(0.3 * face_w)),) * 2, np.uint8))
    stray = mask.copy()
    stray[int(max(0, chin[1])):, :] = False
    stray &= zone == 0
    border = np.zeros_like(stray)
    border[:, :2] = border[:, -2:] = border[:2, :] = True
    count, labels, stats, _ = cv2.connectedComponentsWithStats(stray.astype(np.uint8))
    extra = sum(int(stats[i][4]) for i in range(1, count) if (border & (labels == i)).any())
    if extra > 0.1 * h * w:  # длинные волосы до края кадра — 2…8 %, чужой человек — от 15 %
        out["stray"] = round(extra / (h * w), 3)
        out["reasons"].append(f"в кадре остался кто-то ещё или предмет у края ({extra / (h * w):.0%} кадра)")
    # согласие моделей в зоне головы
    if first is not None and second is not None:
        hy0, hy1 = int(max(0, top[1] - 0.4 * face_h)), int(min(h, chin[1]))
        a, b = first[hy0:hy1] >= 0.5, second[hy0:hy1] >= 0.5
        union = int((a | b).sum())
        iou = float((a & b).sum()) / union if union else 1.0
        out["models_agree"] = round(iou, 3)
        if iou < 0.75:
            out["reasons"].append(f"модели расходятся в зоне головы (согласие {iou:.0%})")
    out["ok"] = not [r for r in out["reasons"] if "проверить нельзя" not in r]
    return out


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
    src = decontaminate(bgr, alpha) if s.decontaminate else bgr.astype(np.float32)
    if s.mode == "white":
        background = np.broadcast_to(color, src.shape)
    else:
        weight = (1.0 - alpha) ** 2  # фон: пиксели человека в размытие не идут
        sigma = max(1.0, s.blur * 0.25 * h)
        num = cv2.GaussianBlur(bgr.astype(np.float32) * weight[..., None], (0, 0), sigma)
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
                     exclude: Iterable[tuple[float, float, float, float]] = (),
                     outside: Optional[np.ndarray] = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Кроп → версия с фоном «как на паспорт» и анализ границ. Прозрачный кроп (BGRA) — по цветной части."""
    if bgr.ndim == 3 and bgr.shape[2] == 4:
        bgr = bgr[..., :3].copy()
    points = tools.face_points(bgr)
    first = tools.person(bgr)
    second = tools.parse_person(bgr) if s.parsing and hasattr(tools, "parse_person") else None
    alpha, oval = person_alpha(bgr, first, points, list(exclude), second=second,
                               outside=outside if s.fill else None, trim=s.trim)
    out = compose(bgr, alpha, s)
    info = metrics(bgr, out, alpha, oval)
    info["face_points"] = points is not None
    info["second_opinion"] = second is not None
    if s.check:
        info["check"] = check_cut(alpha, points, first=first, second=second)
    return out, info


def acceptable(info: dict[str, Any], s: BgSettings) -> bool:
    """Делать ли версию с фоном: сомнительный вырез при «не делать» — нет."""
    return not (s.check and s.suspicious == "skip" and not (info.get("check") or {}).get("ok", True))


def neighbour_boxes(frame: Any, face: dict[str, Any], others: Iterable[dict[str, Any]]
                    ) -> list[tuple[float, float, float, float]]:
    """Лица соседей, чья голова попала в кадр, — их рамки лица в осях кропа (для деления маски)."""
    from . import frame as fr

    out = []
    for other in fr.neighbours(frame, others, face):
        x, y, w_, h_ = (float(other[k]) for k in ("x", "y", "w", "h"))
        part = _box_in_crop(frame, (x, y, x + w_, y + h_))
        if part is not None:
            out.append(part)
    return out


def _box_in_crop(frame: Any, box: tuple[float, float, float, float]) -> Optional[tuple[float, float, float, float]]:
    """Рамка в осях кропа без обрезки краем кадра (центр и размер соседа нужны целиком)."""
    import math

    a, b = math.cos(math.radians(frame.angle)), math.sin(math.radians(frame.angle))
    pts = []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])):
        dx, dy = x - frame.cx, y - frame.cy
        pts.append((frame.cx + a * dx + b * dy - frame.x0, frame.cy - b * dx + a * dy - frame.y0))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


__all__ = ["frame_outside", "BgSettings", "MODES", "MODE_LABELS", "Tools", "person_alpha", "compose", "metrics", "passport_version",
           "check_cut", "acceptable", "CHECK_ACTIONS",
           "neighbour_boxes", "parse_color", "guided_filter", "oval_mask"]
