"""Резкость лица в пикселях снимка (D-095): крупное, но не в фокусе лицо — «размыто»."""

from __future__ import annotations

import os
import sys

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

sys.path.insert(0, os.path.dirname(__file__))

from parser.analysis import search, strict  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.detectors import Detection  # noqa: E402
from parser.analysis.quality import (REASON_BLURRY, assess_face, blur_radius_px, quality_reject_reason,  # noqa: E402
                                     sharp_height_px, soft_face)
from parser.analysis_db import initialize_analysis_database  # noqa: E402

CFG = AnalysisConfig(min_sharp_height_px=300, min_face_height_px=0, min_face_frame_px=0)


def _features(h=900, w=720, seed=3):
    """Резкие края, как у черт лица: пятна разной яркости и размера на ровном фоне."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 140, np.float32)
    for _ in range(70):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        ax, ay = int(rng.integers(8, 90)), int(rng.integers(6, 60))
        cv2.ellipse(img, (cx, cy), (ax, ay), float(rng.integers(0, 180)), 0, 360, float(rng.integers(20, 240)), -1)
    return img


def _shot(img, sigma, noise=3.0, seed=1):
    rng = np.random.default_rng(seed)
    out = cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0 else img.copy()
    out = np.clip(out + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])[1], cv2.IMREAD_GRAYSCALE)


def test_blur_radius_is_measured_in_source_pixels():
    img = _features()
    sharp = blur_radius_px(_shot(img, 0.5))
    assert sharp is not None and sharp < 2.6
    assert 3.0 < blur_radius_px(_shot(img, 4)) < 5.0
    assert 5.5 < blur_radius_px(_shot(img, 8)) < 9.5
    # зерно не делает размытое резким (лица №37878/№37879: σ 0,5 и 1,2 у первого способа)
    assert blur_radius_px(_shot(img, 6, noise=14)) > 4.0
    # ровный кроп — мерить нечего
    assert blur_radius_px(np.full((200, 160), 128, np.uint8)) is None


def test_big_defocused_face_is_blurry_though_sharp_at_112():
    """Лицо №31069: 825 px, не в фокусе. Резкость 112×112 его пропускала, резкая высота — нет."""
    gray = _shot(_features(1400, 1100), 6.5)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    det = Detection(x=200, y=200, w=640, h=800, score=0.95, face_height_px=825.0)
    quality = assess_face(bgr, det, CFG, gray=gray)
    assert quality.sharpness >= CFG.blur_min_sharpness  # по старой мере — резкое
    assert quality.blur_px > 4.5
    assert sharp_height_px(825.0, quality.blur_px) < 300
    assert quality_reject_reason(quality, det, CFG) == REASON_BLURRY
    # то же лицо в фокусе — годное
    sharp = _shot(_features(1400, 1100), 0.6)
    q2 = assess_face(cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR), det, CFG, gray=sharp)
    assert q2.blur_px < 2.6 and quality_reject_reason(q2, det, CFG) is None


def test_soft_face_rule():
    assert sharp_height_px(825, 6.4) == pytest.approx(257.8, abs=0.1)
    assert sharp_height_px(500, 1.5) == 500 and sharp_height_px(None, 3) is None
    assert soft_face(CFG, 825, 6.4)
    assert not soft_face(CFG, 900, 5.0)  # 360 px резкой высоты — годно
    assert not soft_face(CFG, 250, 2.2)  # мелкое, но резкое — дело порогов размера
    assert soft_face(CFG, 250, 3.5)
    assert not soft_face(AnalysisConfig(min_sharp_height_px=0), 825, 6.4)
    assert not soft_face(CFG, 825, None)


def _db(tmp_path, reason, sharpness, blur_px, height=825.0):
    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    db.execute("INSERT INTO analysis_images (sha256, path, width, height, status) VALUES ('s', 'p', 3000, 3000, 'done')")
    db.execute("INSERT INTO faces (sha256, x, y, w, h, det_score, detector, reject_reason, created_at, face_height_px) "
               "VALUES ('s', 10, 10, 600, 780, 0.95, 'consensus', ?, 1, ?)", (reason, height))
    fid = int(db.query_one("SELECT face_id FROM faces")["face_id"])
    db.execute("INSERT INTO face_quality (face_id, sharpness, blur_px, computed_at) VALUES (?, ?, ?, 1)",
               (fid, sharpness, blur_px))
    return db


@pytest.mark.parametrize("reason,blur_px,requeued", [
    (None, None, 1),  # лицо до D-095: размытие не мерилось — этап качества
    (None, 6.4, 1),  # годное, но теперь «размыто»
    (REASON_BLURRY, 1.8, 1),  # «размыто», а по новым правилам резкое
    (None, 1.8, 0),
    (REASON_BLURRY, 6.4, 0),
])
def test_refilter_requeues_quality_when_blur_verdict_changes(tmp_path, reason, blur_px, requeued):
    from parser.analysis.jobs import JobQueue

    db = _db(tmp_path, reason, 40.0, blur_px)
    try:
        assert strict.refilter(db, CFG, JobQueue(db), 5.0)["requeued"] == requeued
    finally:
        db.close()


def test_migration_and_reason_text(tmp_path):
    db = _db(tmp_path, REASON_BLURRY, 40.0, 6.4)
    try:
        row = db.query_one("SELECT blur_px FROM face_quality")
        assert row["blur_px"] == 6.4
    finally:
        db.close()
    text = search.why({"reject_reason": REASON_BLURRY, "sharp_px": 257.8, "size_px": 825.0, "blur_px": 6.4,
                       "sharpness": 37.0}, CFG)
    assert text == "размыто: резкое лишь как лицо 258 px (лицо 825 px, размытие 6.4 px), нужно от 300"
