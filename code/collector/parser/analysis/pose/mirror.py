"""Прогон по зеркалу: тот же оценщик смотрит лицо и его отражение по горизонтали.

У отражения поворот (yaw) и наклон (roll) меняют знак, кивок (pitch) — нет. Ответ по
отражению возвращается в оси исходного кадра и сводится с прямым:

* близки (направления расходятся не больше ``MAX_GAP``) — среднее по осям: случайная
  ошибка у границы конуса уменьшается;
* далеки — оценщик на этом лице ненадёжен: берётся ответ с бо́льшим конусом (фильтр
  анфаса пропускает только то, в чём уверен), а расхождение пишется в ``spread``.

Работает с любым оценщиком: и в анализе (``runtime``), и в замере (``benchmark``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np

from .cone import angle_between
from .types import PoseEstimate, PoseInput

MAX_GAP = 10.0  # градусы: дальше — прямой и зеркальный ответы не усредняются
SUFFIX = "~mirror"  # имя записи замера по отражению: <оценщик>~mirror


def mirror_input(inp: PoseInput) -> PoseInput:
    """Лицо, отражённое по горизонтали: кадр, рамка и 5 точек (правый/левый глаз и углы рта
    меняются местами — порядок «как на снимке» сохраняется)."""
    w = inp.bgr.shape[1]
    x, y, bw, bh = inp.box
    lm: Optional[np.ndarray] = None
    if inp.landmarks5 is not None:
        pts = np.asarray(inp.landmarks5, dtype=np.float64).reshape(-1, 2).copy()
        pts[:, 0] = w - pts[:, 0]
        if len(pts) == 5:
            pts = pts[[1, 0, 2, 4, 3]]
        lm = pts
    return PoseInput(np.ascontiguousarray(inp.bgr[:, ::-1]), (w - x - bw, y, bw, bh), lm, inp.det_score)


def unmirror(est: PoseEstimate) -> PoseEstimate:
    """Ответ по отражению → оси исходного кадра."""
    if not est.ok:
        return est
    return replace(est, yaw=-est.yaw, roll=None if est.roll is None else -est.roll)


def merge(direct: PoseEstimate, mirrored: PoseEstimate) -> PoseEstimate:
    """Свести прямой ответ и ответ по отражению (уже в осях исходного кадра)."""
    runtime = direct.runtime_ms + mirrored.runtime_ms
    if not direct.ok and not mirrored.ok:
        return replace(direct, runtime_ms=runtime)
    if not mirrored.ok:
        return replace(direct, runtime_ms=runtime)
    if not direct.ok:
        return replace(mirrored, backend=direct.backend, runtime_ms=runtime)
    gap = angle_between((direct.yaw, direct.pitch), (mirrored.yaw, mirrored.pitch))
    if gap > MAX_GAP:
        worse = direct if direct.cone >= mirrored.cone else mirrored
        return replace(worse, backend=direct.backend, runtime_ms=runtime,
                       confidence=min(direct.confidence, mirrored.confidence), spread=gap)
    rolls = [r for r in (direct.roll, mirrored.roll) if r is not None]
    return replace(direct, yaw=(direct.yaw + mirrored.yaw) / 2.0, pitch=(direct.pitch + mirrored.pitch) / 2.0,
                   roll=float(np.mean(rolls)) if rolls else None,
                   confidence=(direct.confidence + mirrored.confidence) / 2.0, runtime_ms=runtime, spread=gap)
