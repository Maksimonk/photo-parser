"""Ревью 4.12 п. 8: «несколько лиц» — только настоящие лица; кроп у края кадра дополняется, а не растягивается."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from analysis_fakes import FakeFace  # noqa: E402
from parser.analysis.detectors import Detection  # noqa: E402
from parser.analysis.zoo.attributes import CvHeuristics  # noqa: E402
from parser.analysis.zoo.base import FaceContext  # noqa: E402
from test_analysis_pipeline import GOOD_BOX, add_photo, query, run  # noqa: E402
from test_analysis_pipeline import env as env  # noqa: E402,F401


def test_square_crop_at_frame_edge_is_padded_not_clipped():
    bgr = np.full((100, 200, 3), 200, np.uint8)
    bgr[40:60, 0:10] = 50  # лицо у левого края
    ctx = FaceContext(bgr, Detection(0.0, 40.0, 20.0, 20.0, 0.9))
    clipped, _ = ctx.crop(margin=0.4, square=True)
    square, (x0, y0) = ctx.square_crop(margin=0.4)
    assert clipped.shape[0] != clipped.shape[1]  # прежний кроп у края — не квадрат (модель его растягивала)
    assert square.shape[0] == square.shape[1] == 36 and (x0, y0) == (-8, 32)
    assert (square[:, :8] == 0).all()  # недостающее слева — чёрное поле
    # пиксель снимка (5, 50) — в квадрате там же со сдвигом
    assert tuple(square[50 - y0, 5 - x0]) == (50, 50, 50)
    inside = FaceContext(bgr, Detection(80.0, 40.0, 20.0, 20.0, 0.9))
    sq, off = inside.square_crop(margin=0.4)
    assert sq.shape[:2] == (36, 36) and off == (72, 32) and (sq == bgr[32:68, 72:108]).all()


def test_multiple_faces_counts_only_real_faces(env):
    # второе «лицо» детектор нашёл неуверенно — ложное срабатывание (low_confidence), не человек
    side = (0.7, 0.1, 0.2, 0.25)
    shot = add_photo(env, "one_real", (400, 300), 71, [FakeFace(GOOD_BOX, 0), FakeFace(side, 1, score=0.2)])
    two = add_photo(env, "two_real", (420, 320), 72, [FakeFace(GOOD_BOX, 2), FakeFace(side, 3)])
    run(env, attribute_models={"cv": CvHeuristics()})

    def answer(sha):
        rows = query("SELECT p.value FROM face_attribute_predictions p JOIN faces f ON f.face_id = p.face_id "
                     "WHERE f.sha256 = ? AND p.attribute = 'multiple_faces' "
                     "AND f.reject_reason IS NOT 'low_confidence'", (sha,))
        return {r["value"] for r in rows}

    reasons = {r["reject_reason"] for r in query("SELECT reject_reason FROM faces WHERE sha256 = ?",
                                                 (shot.sha256,))}
    assert "low_confidence" in reasons
    assert answer(shot.sha256) == {"no"}
    assert answer(two.sha256) == {"yes"}
