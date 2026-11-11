"""Оценщики по 5 точкам детектора: эвристика (дёшево, страховка) и PnP.

Точки: правый глаз, левый глаз, нос, правый и левый угол рта (как на снимке:
«правый глаз» человека — слева на кадре).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..types import PoseInput
from .base import PoseBackend, PoseFailure


def _points(inp: PoseInput) -> np.ndarray:
    if inp.landmarks5 is None:
        raise PoseFailure("no_landmarks")
    pts = np.asarray(inp.landmarks5, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        raise PoseFailure("no_landmarks")
    if float(np.hypot(*(pts[1] - pts[0]))) < 2.0:
        raise PoseFailure("face_too_small")
    inp.note(points=[[round(float(x), 1), round(float(y), 1)] for x, y in pts[:5]], points_kind="5",
             points_text="5 точек детектора: глаза, кончик носа, углы рта")
    return pts


def heuristic_features(pts: np.ndarray) -> dict[str, float]:
    """Признаки позы по 5 точкам в системе координат линии глаз (единица — половина IOD).

    * ``nose_dx`` — смещение носа от середины глаз вдоль линии глаз (+ — к левому краю кадра);
    * ``nose_mid_dx`` — смещение носа от средней линии «середина глаз — середина рта»;
    * ``asym`` — log(|нос−правый глаз| / |нос−левый глаз|): симметрия;
    * ``nose_dy`` — где нос между линией глаз (0) и линией рта (1);
    * ``mouth_dy`` — расстояние глаза–рот в единицах IOD (поднятая/опущенная голова сжимает его);
    * ``roll`` — наклон линии глаз, градусы.
    """
    right_eye, left_eye, nose = pts[0], pts[1], pts[2]
    mouth = (pts[3] + pts[4]) / 2.0
    delta = left_eye - right_eye
    iod = float(np.hypot(*delta))
    roll = math.degrees(math.atan2(delta[1], delta[0]))
    a = -math.radians(roll)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    mid = (right_eye + left_eye) / 2.0
    half = iod / 2.0
    n = (nose - mid) @ rot.T / half
    m = (mouth - mid) @ rot.T / half
    mid_line_x = m[0] * (n[1] / m[1]) if abs(m[1]) > 1e-6 else 0.0
    d_right = float(np.hypot(*(nose - right_eye)))
    d_left = float(np.hypot(*(nose - left_eye)))
    return {
        "nose_dx": float(n[0]),
        "nose_mid_dx": float(n[0] - mid_line_x),
        "asym": math.log(max(d_right, 1e-6) / max(d_left, 1e-6)),
        "nose_dy": float(n[1] / m[1]) if abs(m[1]) > 1e-6 else 0.5,
        "mouth_dy": float(m[1]) / 2.0,
        "roll": roll,
    }


class Heuristic5(PoseBackend):
    """Эвристика по 5 точкам: смещение носа, симметрия, положение носа между глазами и ртом.

    yaw — геометрия слабой перспективы по средней 3D-модели (``quality.geometric_pose``),
    усреднённая с оценкой по симметрии расстояний «нос–глаза»; pitch — где нос между
    линией глаз и линией рта; roll — наклон линии глаз. Линейную поправку осей
    подбирает ``selector`` на валидации (``Convention.scale/offset`` в файле выбора).
    """

    name = "heuristic5"
    family = "heuristic"
    version = "heuristic5-v1"
    license = "код проекта"
    description = "эвристика по 5 точкам детектора (страховка и проверка здравого смысла)"

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        from ...quality import geometric_pose

        pts = _points(inp)
        geo = geometric_pose(pts)
        if geo is None:
            raise PoseFailure("no_landmarks")
        yaw_geo, pitch, roll = geo
        f = heuristic_features(pts)
        # симметрия: при yaw = y нос сдвигается к одному глазу; log-отношение ≈ −k·sin(y)
        yaw_sym = math.degrees(math.asin(max(-1.0, min(1.0, -f["asym"] / 1.25))))
        yaw = (yaw_geo + yaw_sym) / 2.0
        # уверенность: согласие двух оценок yaw и правдоподобие пропорций
        agree = math.exp(-((yaw_geo - yaw_sym) / 15.0) ** 2)
        plausible = 1.0 if 0.6 < f["mouth_dy"] < 1.6 and -0.2 < f["nose_dy"] < 1.1 else 0.3
        return yaw, pitch, roll, 0.5 * agree * plausible


class Pnp5(PoseBackend):
    """solvePnP (SQPnP) по 5 точкам против средней 3D-модели лица (``quality.MODEL_POINTS``)."""

    name = "pnp5"
    family = "landmark"
    version = "pnp5-sqpnp-v2"  # v2: не сошлось — ещё попытки (другие методы и фокус)
    license = "код проекта"
    description = "solvePnP по 5 точкам детектора и средней 3D-модели лица"

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        from ...quality import solve_pose

        pts = _points(inp)
        x, y, w, h = inp.box
        width, height = inp.size
        solved = solve_pose(pts, width, height, (x + w / 2.0, y + h / 2.0))
        if solved is None:
            raise PoseFailure("pnp_failed")
        yaw, pitch, roll = solved
        return yaw, pitch, roll, 0.5
