"""Реестр оценщиков позы: имя → класс (модуль импортируется только при создании).

Семейства: ``heuristic`` — по 5 точкам детектора, без сети; ``landmark`` — плотные
точки + подгонка 3D-модели; ``deep`` — регрессоры позы по кропу лица.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Optional

from .base import PoseBackend, PoseFailure

__all__ = ["BACKENDS", "PoseBackend", "PoseFailure", "create", "names"]


@dataclass(frozen=True)
class BackendRef:
    module: str  # относительно этого пакета
    cls: str
    family: str


BACKENDS: dict[str, BackendRef] = {
    "heuristic5": BackendRef("landmarks", "Heuristic5", "heuristic"),
    "pnp5": BackendRef("landmarks", "Pnp5", "landmark"),
    "mediapipe": BackendRef("landmark_models", "MediaPipeMesh", "landmark"),
    "insight3d68": BackendRef("landmark_models", "Insight3D68", "landmark"),
    "insight68_pnp": BackendRef("landmark_models", "Insight68Pnp", "landmark"),
    "ddfa": BackendRef("landmark_models", "Ddfa", "deep"),
    "sixdrepnet": BackendRef("sixdrepnet", "SixDRepNet", "deep"),
    "sixdrepnet360": BackendRef("deep", "SixDRepNet360", "deep"),
    "sixdrepnet360_lp": BackendRef("deep", "SixDRepNet360Lp", "deep"),
    "whenet": BackendRef("deep", "WHENet", "deep"),
    "hopenet": BackendRef("deep", "HopeNet", "deep"),
    "fsanet": BackendRef("deep", "FSANet", "deep"),
}


def register(name: str, module: str, cls: str, family: str) -> None:
    BACKENDS[name] = BackendRef(module, cls, family)


def names(family: Optional[str] = None) -> list[str]:
    return [n for n, ref in BACKENDS.items() if family is None or ref.family == family]


def create(name: str) -> PoseBackend:
    """Экземпляр оценщика (без загрузки весов — она ленивая, при первом лице)."""
    if name not in BACKENDS:
        raise KeyError(f"нет оценщика позы {name!r}; есть: {', '.join(BACKENDS)}")
    ref = BACKENDS[name]
    # модуль этого пакета — короткое имя; сторонний (тесты, плагины) — абсолютное имя модуля
    try:
        module = importlib.import_module(f"{__name__}.{ref.module}")
    except ModuleNotFoundError as exc:
        if exc.name != f"{__name__}.{ref.module}":
            raise
        module = importlib.import_module(ref.module)
    return getattr(module, ref.cls)()
