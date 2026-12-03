"""Общие типы позы: вход оценщика, его ответ и соглашение об осях."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .cone import cone_angle


@dataclass
class PoseInput:
    """Одно лицо на кадре: всё, что может понадобиться любому оценщику.

    ``box`` — рамка детектора (x, y, w, h) в пикселях кадра; ``landmarks5`` — 5 точек
    детектора (правый глаз, левый глаз, нос, правый и левый угол рта — как на снимке),
    или ``None``. ``cache`` — общий для оценщиков одного лица (кропы, точки 68 и т. п.).
    """

    bgr: np.ndarray
    box: tuple[float, float, float, float]
    landmarks5: Optional[np.ndarray] = None
    det_score: float = 1.0
    cache: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.bgr.shape[:2]
        return w, h

    def note(self, **info: Any) -> None:
        """Для разбора позы во вкладке «Фото»: что видел текущий оценщик (кадр, точки).

        Решения не меняет: пишет в ``cache["explain"][оценщик]`` (оценщика ставит ``estimate``).
        """
        who = self.cache.get("_who")
        if who:
            self.cache.setdefault("explain", {}).setdefault(who, {}).update(info)

@dataclass(frozen=True)
class Convention:
    """Как привести сырые углы оценщика к соглашению анализа (подбирается на валидации).

    ``perm`` — откуда брать (yaw, pitch, roll) среди сырых выходов (перестановка 0/1/2:
    у разных моделей свой порядок и свои оси), затем знаки умножаются. Соглашение
    анализа: yaw > 0 — нос к левому краю кадра, pitch > 0 — голова опущена, roll > 0 —
    линия глаз по часовой.
    """

    perm: tuple[int, int, int] = (0, 1, 2)
    sign_yaw: int = 1
    sign_pitch: int = 1
    sign_roll: int = 1
    # линейная поправка после осей и знаков: угол·scale + offset (только если на валидации
    # она заметно уменьшила ошибку — у эвристики по 5 точкам, например)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def apply(self, yaw: float, pitch: float, roll: float) -> tuple[float, float, float]:
        raw = (yaw, pitch, roll)
        y, p, r = raw[self.perm[0]], raw[self.perm[1]], raw[self.perm[2]]
        y, p, r = y * self.sign_yaw, p * self.sign_pitch, r * self.sign_roll
        return (y * self.scale[0] + self.offset[0], p * self.scale[1] + self.offset[1],
                r * self.scale[2] + self.offset[2])

    def to_dict(self) -> dict:
        d = {"perm": list(self.perm), "sign_yaw": self.sign_yaw, "sign_pitch": self.sign_pitch,
             "sign_roll": self.sign_roll}
        if self.scale != (1.0, 1.0, 1.0) or self.offset != (0.0, 0.0, 0.0):
            d["scale"] = [round(float(v), 4) for v in self.scale]
            d["offset"] = [round(float(v), 3) for v in self.offset]
        return d

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "Convention":
        data = data or {}
        perm = tuple(int(i) for i in data["perm"]) if data.get("perm") else (
            (1, 0, 2) if data.get("swap") else (0, 1, 2))  # старый формат: swap yaw/pitch
        return cls(perm, int(data.get("sign_yaw", 1)), int(data.get("sign_pitch", 1)), int(data.get("sign_roll", 1)),
                   tuple(float(v) for v in data.get("scale", (1.0, 1.0, 1.0))),
                   tuple(float(v) for v in data.get("offset", (0.0, 0.0, 0.0))))

    @classmethod
    def all(cls) -> list["Convention"]:
        """Все 48 вариантов (перестановка трёх осей × знаки) — для подбора на валидации."""
        import itertools

        out = []
        for perm in itertools.permutations((0, 1, 2)):
            for sy in (1, -1):
                for sp in (1, -1):
                    for sr in (1, -1):
                        out.append(cls(perm, sy, sp, sr))
        return out


IDENTITY = Convention()


@dataclass
class PoseEstimate:
    """Ответ одного оценщика (или ансамбля) по одному лицу."""

    backend: str
    yaw: Optional[float] = None
    pitch: Optional[float] = None
    roll: Optional[float] = None
    confidence: float = 0.0
    runtime_ms: float = 0.0
    error: Optional[str] = None  # оценщик не смог: причина
    spread: Optional[float] = None  # у ансамбля — наибольшее расхождение направлений, градусы
    guard_cone: Optional[float] = None  # конус по оценщику-страховке (если она задана)

    @property
    def ok(self) -> bool:
        return (self.error is None and self.yaw is not None and self.pitch is not None
                and math.isfinite(self.yaw) and math.isfinite(self.pitch))

    @property
    def cone(self) -> Optional[float]:
        return cone_angle(self.yaw, self.pitch) if self.ok else None

    def to_dict(self) -> dict:
        return {"backend": self.backend, "yaw": self.yaw, "pitch": self.pitch, "roll": self.roll,
                "cone": self.cone, "confidence": self.confidence, "runtime_ms": self.runtime_ms,
                "error": self.error, "spread": self.spread, "guard_cone": self.guard_cone}

    @classmethod
    def failed(cls, backend: str, error: str, runtime_ms: float = 0.0) -> "PoseEstimate":
        return cls(backend=backend, error=error, runtime_ms=runtime_ms)
