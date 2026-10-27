"""Общий интерфейс функций анализа: картинка/лицо → ``FeatureResult`` (значения, решение, причина)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

KEEP, REJECT, UNCERTAIN = "keep", "reject", "uncertain"


@dataclass
class FeatureResult:
    feature: str
    backend: str = ""
    values: dict[str, Any] = field(default_factory=dict)
    decision: Optional[str] = None  # keep | reject | uncertain | None (функция ничего не решает)
    reason: Optional[str] = None
    runtime_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class FaceItem:
    index: int  # номер лица на снимке, с 1
    box: tuple[float, float, float, float]
    landmarks5: Optional[np.ndarray]
    det_score: float
    members: dict[str, Any] = field(default_factory=dict)  # детектор → его рамка (консенсус)
    results: dict[str, FeatureResult] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)  # всё для отчёта (поза по оценщикам и т. п.)

    def detection(self):
        from ..detectors import Detection

        x, y, w, h = self.box
        lm = None if self.landmarks5 is None else np.asarray(self.landmarks5, np.float32).reshape(5, 2)
        return Detection(x, y, w, h, self.det_score, lm)


@dataclass
class ImageItem:
    path: str
    rel: str  # путь относительно входной папки (подпапки сохраняются в выходе)
    bgr: Optional[np.ndarray] = None
    sha256: str = ""
    faces: list[FaceItem] = field(default_factory=list)
    results: dict[str, FeatureResult] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class RunContext:
    """Общее для прогона: настройки анализа, выбранные функции и оценщики, журнал."""

    cfg: Any
    requested: set[str]
    pose_backend: Optional[str] = None  # имя | ensemble | auto | all
    attribute_models: Optional[list[str]] = None  # None — профиль
    profile: Optional[str] = None
    log: Callable[[str], None] = print
    state: dict[str, Any] = field(default_factory=dict)  # между картинками (индекс dHash и т. п.)


class Feature:
    name = ""
    scope = "face"  # image | face

    def __init__(self, ctx: RunContext):
        self.ctx = ctx

    @property
    def decides(self) -> bool:
        """Решение функции применяется, только если её просили явно (не зависимость)."""
        return self.name in self.ctx.requested

    def run_image(self, item: ImageItem) -> None:
        """Картинка целиком (dedup, detect) — результат в ``item.results[self.name]``."""

    def run_face(self, item: ImageItem, face: FaceItem) -> None:
        """Одно лицо — результат в ``face.results[self.name]``."""

    @staticmethod
    def timed(fn: Callable[[], FeatureResult]) -> FeatureResult:
        started = time.perf_counter()
        try:
            res = fn()
        except Exception as exc:  # noqa: BLE001 — сбой функции не роняет прогон
            res = FeatureResult("", error=f"{type(exc).__name__}: {exc}")
        res.runtime_ms = (time.perf_counter() - started) * 1000.0
        return res


def face_verdict(face: FaceItem, applied: set[str]) -> tuple[str, Optional[str]]:
    """Итог по лицу из решений применяемых функций: reject (первая причина) > uncertain > keep."""
    uncertain = None
    for name, res in face.results.items():
        if name not in applied or res.decision is None:
            continue
        if res.decision == REJECT:
            return REJECT, res.reason or name
        if res.decision == UNCERTAIN and uncertain is None:
            uncertain = res.reason or name
    return (UNCERTAIN, uncertain) if uncertain else (KEEP, None)
