"""Базовый оценщик позы: ленивая загрузка, замер времени, ошибки — в ответ, а не исключение.

Подкласс задаёт ``name``, ``family`` (deep | landmark | heuristic), ``version``,
``license``, ``weights`` (имена из ``analysis.models.REGISTRY``) и реализует:

* ``_load()`` — создать сеть (вызывается один раз, при первом лице);
* ``_predict(inp) -> (yaw, pitch, roll, confidence)`` — углы в градусах уже в
  соглашении анализа (yaw > 0 — нос к левому краю кадра, pitch > 0 — голова опущена,
  roll > 0 — по часовой). Не смог — ``None`` или исключение ``PoseFailure``.

Сверху накладывается ``convention`` — поправка осей/знаков, подобранная на
валидации (``selector``); по умолчанию — без изменений.
"""

from __future__ import annotations

import time
from typing import Optional

from ..types import IDENTITY, Convention, PoseEstimate, PoseInput


class PoseFailure(Exception):
    """Оценщик не может дать позу для этого лица (мелкое, нет точек…)."""


class PoseBackend:
    name: str = ""
    family: str = ""  # deep | landmark | heuristic
    version: str = ""
    license: str = ""
    weights: tuple[str, ...] = ()
    description: str = ""

    def __init__(self) -> None:
        self.convention: Convention = IDENTITY
        self._loaded = False
        self._load_error: Optional[str] = None

    # --- доступность и загрузка -------------------------------------------------------------

    def unavailable_reason(self) -> Optional[str]:
        """Почему оценщик не может работать (нет весов/библиотеки), иначе ``None``."""
        from ... import models

        lacking = [w for w in self.weights if not models.is_available(w)]
        if lacking:
            return f"нет весов {', '.join(lacking)}: python -m scraper models download"
        return None

    def ensure_loaded(self) -> Optional[str]:
        """Загрузить при первом обращении; вернуть причину отказа или ``None``."""
        if self._loaded:
            return self._load_error
        self._loaded = True
        reason = self.unavailable_reason()
        if reason:
            self._load_error = reason
            return reason
        try:
            self._load()
        except ImportError as exc:
            self._load_error = f"нет библиотеки ({getattr(exc, 'name', None) or exc})"
        except Exception as exc:  # noqa: BLE001 — один оценщик не роняет остальные
            self._load_error = f"{type(exc).__name__}: {exc}"
        return self._load_error

    def _load(self) -> None:  # pragma: no cover — у оценщиков без весов загружать нечего
        return None

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        raise NotImplementedError

    # --- оценка ------------------------------------------------------------------------------

    def estimate(self, inp: PoseInput) -> PoseEstimate:
        problem = self.ensure_loaded()
        if problem:
            return PoseEstimate.failed(self.name, problem)
        started = time.perf_counter()
        inp.cache["_who"] = self.name  # для разбора позы: чьи кадр и точки пишет ``inp.note``
        try:
            out = self._predict(inp)
        except PoseFailure as exc:
            return PoseEstimate.failed(self.name, str(exc) or "no_pose", _ms(started))
        except Exception as exc:  # noqa: BLE001
            return PoseEstimate.failed(self.name, f"{type(exc).__name__}: {exc}", _ms(started))
        elapsed = _ms(started)
        if out is None:
            return PoseEstimate.failed(self.name, "no_pose", elapsed)
        yaw, pitch, roll, confidence = out
        yaw, pitch, roll = self.convention.apply(float(yaw), float(pitch), float(roll))
        return PoseEstimate(self.name, yaw, pitch, roll, float(confidence), elapsed)


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0
