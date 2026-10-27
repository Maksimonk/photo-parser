"""Ансамбли оценщиков позы: медиана, медиана по конусу, взвешенное среднее, «согласие».

Ансамбль сводит ответы участников по одному лицу в одну оценку (``PoseEstimate``)
с полем ``spread`` — наибольшим углом между направлениями лица у участников. Решение
(keep / reject / uncertain) принимает ``cone.decide``: у режима «согласие» в правилах
заданы ``max_spread`` (спорят сильнее — uncertain) и ``margin`` (полоса у границы конуса).

Медиана по осям (``median``) может собрать позу, которой не видел ни один участник:
yaw 20° у одного и pitch 20° у другого дают итог около 0°. Медиана по конусу
(``median_cone``) берёт целиком ответ участника со средним по величине конусом — для
нечётного числа участников это голосование большинства «анфас / не анфас» при любом
пороге; при чётном берётся верхняя из двух средних (осторожнее).

Веса взвешенного среднего подбираются на валидации (``selector``): обратные
среднеквадратичные ошибки участника по каждой оси.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .cone import angle_between
from .types import PoseEstimate

MEDIAN = "median"
MEDIAN_CONE = "median_cone"
WEIGHTED = "weighted"
AGREEMENT = "agreement"
MODES = (MEDIAN, MEDIAN_CONE, WEIGHTED, AGREEMENT)


@dataclass
class EnsembleSpec:
    """Состав и режим ансамбля (то, что пишет ``selector`` в выбранный конфиг)."""

    mode: str
    members: tuple[str, ...]
    # weights[backend] = (вес yaw, вес pitch, вес roll); нет — равные
    weights: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # «согласие» сводит участников этим способом (median | weighted)
    combine: str = MEDIAN
    min_members: int = 2  # меньше ответивших — ансамбль не ответил

    @property
    def name(self) -> str:
        tag = self.mode if self.mode != AGREEMENT else f"{self.mode}-{self.combine}"
        return f"ensemble:{tag}[{'+'.join(self.members)}]"

    def to_dict(self) -> dict:
        return {"mode": self.mode, "members": list(self.members), "combine": self.combine,
                "min_members": self.min_members,
                "weights": {k: list(v) for k, v in self.weights.items()}}

    @classmethod
    def from_dict(cls, data: dict) -> "EnsembleSpec":
        return cls(mode=data["mode"], members=tuple(data["members"]),
                   weights={k: tuple(float(x) for x in v) for k, v in (data.get("weights") or {}).items()},
                   combine=data.get("combine", MEDIAN), min_members=int(data.get("min_members", 2)))


def spread(estimates: Sequence[PoseEstimate]) -> float:
    """Наибольший угол между направлениями лица у пар участников (градусы)."""
    dirs = [(e.yaw, e.pitch) for e in estimates]
    if len(dirs) < 2:
        return 0.0
    return max(angle_between(a, b) for a, b in itertools.combinations(dirs, 2))


def _weighted(values: list[float], weights: list[float]) -> float:
    total = sum(weights)
    if total <= 0:
        return float(np.mean(values))
    return float(sum(v * w for v, w in zip(values, weights, strict=True)) / total)


def combine(spec: EnsembleSpec, estimates: dict[str, PoseEstimate]) -> PoseEstimate:
    """Свести ответы участников (по имени оценщика) в одну оценку ансамбля."""
    got = [estimates[m] for m in spec.members if m in estimates and estimates[m].ok]
    runtime = sum(estimates[m].runtime_ms for m in spec.members if m in estimates)
    if len(got) < max(1, spec.min_members):
        return PoseEstimate.failed(spec.name, f"ответили {len(got)} из {len(spec.members)}", runtime)
    how = spec.combine if spec.mode == AGREEMENT else spec.mode
    rolls = [e.roll for e in got if e.roll is not None and math.isfinite(e.roll)]
    if how == WEIGHTED:
        w = [spec.weights.get(e.backend, (1.0, 1.0, 1.0)) for e in got]
        yaw = _weighted([e.yaw for e in got], [x[0] for x in w])
        pitch = _weighted([e.pitch for e in got], [x[1] for x in w])
        roll_pairs = [(e.roll, x[2]) for e, x in zip(got, w, strict=True)
                      if e.roll is not None and math.isfinite(e.roll)]
        roll = _weighted([r for r, _ in roll_pairs], [x for _, x in roll_pairs]) if roll_pairs else None
    elif how == MEDIAN_CONE:
        middle = sorted(got, key=lambda e: e.cone)[len(got) // 2]
        yaw, pitch = middle.yaw, middle.pitch
        roll = float(np.median(rolls)) if rolls else None  # наклон конус не меняет — по оси
    else:
        yaw = float(np.median([e.yaw for e in got]))
        pitch = float(np.median([e.pitch for e in got]))
        roll = float(np.median(rolls)) if rolls else None
    confidence = float(np.mean([e.confidence for e in got]))
    return PoseEstimate(spec.name, yaw, pitch, roll, confidence, runtime, spread=spread(got))


def inverse_mse_weights(errors: dict[str, np.ndarray]) -> dict[str, tuple[float, float, float]]:
    """Веса участников: 1 / MSE по каждой оси (``errors[backend]`` — N×3 ошибок на валидации)."""
    out = {}
    for name, err in errors.items():
        e = np.asarray(err, dtype=np.float64)
        mse = np.nanmean(e ** 2, axis=0) if e.size else np.array([np.nan] * 3)
        out[name] = tuple(float(1.0 / m) if np.isfinite(m) and m > 1e-9 else 0.0 for m in mse)
    return out


def ensemble_names(spec: Optional[EnsembleSpec]) -> tuple[str, ...]:
    return spec.members if spec else ()
