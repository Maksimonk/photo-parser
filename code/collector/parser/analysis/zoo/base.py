"""Общие типы зоопарка: контекст лица и предсказание одной модели."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import cv2
import numpy as np

from ..detectors import Detection


@dataclass
class Prediction:
    """Ответ одной модели по одному атрибуту одного лица.

    Категориальный атрибут: ``value`` — лучший класс, ``scores`` — вероятности
    по всем классам (сумма ≈ 1), ``confidence`` — вероятность ``value``.
    Числовой (yaw, age_estimate, visible_pct …): ``value_num``, ``value`` = None.
    ``value`` = None и ``value_num`` = None — модель не смогла (``null_reason``).
    """

    attribute: str
    value: Optional[str] = None
    confidence: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    value_num: Optional[float] = None
    null_reason: Optional[str] = None

    @classmethod
    def categorical(cls, attribute: str, scores: dict[str, float]) -> "Prediction":
        total = sum(max(0.0, float(v)) for v in scores.values())
        if total <= 0:
            return cls(attribute, null_reason="no_scores")
        probs = {k: max(0.0, float(v)) / total for k, v in scores.items()}
        best = max(probs, key=probs.get)
        return cls(attribute, value=best, confidence=probs[best], scores=probs)

    @classmethod
    def binary(cls, attribute: str, p_yes: float, yes: str = "yes", no: str = "no") -> "Prediction":
        p = min(1.0, max(0.0, float(p_yes)))
        return cls.categorical(attribute, {yes: p, no: 1.0 - p})

    @classmethod
    def numeric(cls, attribute: str, value: Optional[float], confidence: float = 1.0,
                null_reason: Optional[str] = None) -> "Prediction":
        if value is None or not math.isfinite(float(value)):
            return cls(attribute, null_reason=null_reason or "not_computed")
        return cls(attribute, value_num=float(value), confidence=float(confidence))


@dataclass
class FaceContext:
    """Всё, что нужно атрибутным моделям: кадр, консенсусная рамка, кропы (лениво)."""

    bgr: np.ndarray
    detection: Detection
    face_count: int = 1
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def box(self) -> tuple[int, int, int, int]:
        d = self.detection
        h, w = self.bgr.shape[:2]
        x0 = int(max(0, math.floor(d.x)))
        y0 = int(max(0, math.floor(d.y)))
        x1 = int(min(w, math.ceil(d.x + d.w)))
        y1 = int(min(h, math.ceil(d.y + d.h)))
        return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)

    def crop(self, margin: float = 0.0, square: bool = False) -> tuple[np.ndarray, tuple[int, int]]:
        """Кроп лица с полем ``margin`` (доля размера). Вернуть (кроп, смещение x,y)."""
        key = f"crop:{margin}:{square}"
        if key in self._cache:
            return self._cache[key]
        d = self.detection
        h, w = self.bgr.shape[:2]
        cx, cy = d.x + d.w / 2.0, d.y + d.h / 2.0
        hw, hh = d.w * (1 + 2 * margin) / 2.0, d.h * (1 + 2 * margin) / 2.0
        if square:
            hw = hh = max(hw, hh)
        x0, y0 = int(max(0, cx - hw)), int(max(0, cy - hh))
        x1, y1 = int(min(w, cx + hw)), int(min(h, cy + hh))
        crop = self.bgr[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
        self._cache[key] = (crop, (x0, y0))
        return self._cache[key]

    def square_crop(self, margin: float = 0.0) -> tuple[np.ndarray, tuple[int, int]]:
        """Квадратный кроп лица с полем ``margin``; у края кадра недостающее дополняется чёрным, а не
        обрезается (ревью 4.12 п. 8: обрезанный кроп модель растягивала по одной оси). Смещение (x, y)
        левого верхнего угла — в координатах снимка, у края может быть отрицательным."""
        key = f"square:{margin}"
        if key in self._cache:
            return self._cache[key]
        d = self.detection
        h, w = self.bgr.shape[:2]
        side = max(1, int(round(max(d.w, d.h) * (1 + 2 * margin))))
        x0 = int(round(d.x + d.w / 2.0 - side / 2.0))
        y0 = int(round(d.y + d.h / 2.0 - side / 2.0))
        x1, y1 = x0 + side, y0 + side
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if sx1 <= sx0 or sy1 <= sy0:
            crop = np.zeros((side, side) + self.bgr.shape[2:], dtype=self.bgr.dtype)
        else:
            crop = cv2.copyMakeBorder(self.bgr[sy0:sy1, sx0:sx1], sy0 - y0, y1 - sy1, sx0 - x0, x1 - sx1,
                                      cv2.BORDER_CONSTANT, value=0)
        self._cache[key] = (crop, (x0, y0))
        return self._cache[key]

    def rgb(self) -> np.ndarray:
        if "rgb" not in self._cache:
            self._cache["rgb"] = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2RGB)
        return self._cache["rgb"]


class AttributeModel(Protocol):
    name: str
    version: str
    attributes: tuple[str, ...]

    def predict(self, ctx: FaceContext) -> list[Prediction]: ...


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def rotation_to_euler(rot: np.ndarray) -> tuple[float, float, float]:
    """Матрица поворота головы → (yaw, pitch, roll) в градусах.

    Знаки как у остального анализа (``quality.estimate_pose``): yaw > 0 — лицо
    повёрнуто к левому краю кадра, pitch > 0 — голова опущена, roll > 0 — по часовой.
    Согласование знаков между моделями проверяется тестом на отражённом кадре.
    """
    r = np.asarray(rot, dtype=np.float64)[:3, :3]
    sy = math.hypot(r[0, 0], r[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def head_pose_bins(yaw: Optional[float]) -> Optional[dict[str, float]]:
    """Числовой yaw → мягкие вероятности категорий head_pose (без резких границ)."""
    if yaw is None or not math.isfinite(yaw):
        return None
    a = abs(yaw)
    centers = {"frontal": 0.0, "slight_turn": 20.0, "strong_turn": 45.0, "profile": 80.0}
    weights = {k: math.exp(-((a - c) / 10.0) ** 2) for k, c in centers.items()}
    return weights
