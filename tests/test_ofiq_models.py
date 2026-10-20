"""Модели OFIQ (3DDFA, FaceExtraction, HSEmotion+AdaBoost) и BlazeFace полного диапазона."""

from __future__ import annotations

import os

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from parser.analysis import models  # noqa: E402
from parser.analysis.zoo import registry  # noqa: E402
from parser.analysis.zoo.ofiq import ddfa_angles, ddfa_crop, face_region_mask  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "faces", "astronaut.jpg")


def test_registry_has_ofiq_members_and_full_range_blazeface():
    for name in ("ofiq_pose", "ofiq_occlusion", "ofiq_hse_b0", "ofiq_hse_b2", "ofiq_expr_adaboost"):
        spec = models.get_spec(name)
        assert spec.archive_sha256 == models.OFIQ_SHA and spec.member.startswith("models/")
        assert spec.filename.startswith("ofiq/") and len(spec.sha256) == 64
    max_detectors = registry.select("max", task="detect")
    assert "mp_detector_full" in max_detectors and "mp_detector" not in max_detectors
    assert "mp_detector" in registry.select("max", task="detect", enable=["mp_detector"])
    assert {"ofiq_pose", "ofiq_occlusion", "ofiq_expression"} <= set(registry.select("max"))


def test_ddfa_crop_pads_with_black_and_is_square():
    img = np.full((100, 100, 3), 200, np.uint8)
    crop = ddfa_crop(img, -20, -10, 60, 60)
    assert crop.shape[0] == crop.shape[1] > 0
    assert int(crop[0, 0].max()) == 0  # за краем кадра — чёрное поле, как в OFIQ


def test_ddfa_angles_identity_is_frontal():
    # нормированные параметры, дающие r0 = (1, 0, 0), r1 = (0, 1, 0): анфас без наклона
    mean = np.array([3.4926363e-04, 2.5279013e-07, -6.8751979e-07, 6.0167957e+01,
                     -6.2955132e-07, 5.7572004e-04, -5.0853912e-05])
    std = np.array([1.76321526e-04, 6.73794348e-05, 4.47084894e-04, 2.65502319e+01,
                    1.23137695e-04, 4.49302170e-05, 7.92367064e-05])
    target = np.array([1.0, 0.0, 0.0, 60.0, 0.0, 1.0, 0.0])
    yaw, pitch, roll = ddfa_angles((target - mean) / std)
    assert max(abs(yaw), abs(pitch), abs(roll)) < 1e-3


def test_face_region_covers_reference_eyes_and_mouth():
    region = face_region_mask()
    for x, y in ((251, 272), (364, 272), (308, 336), (262, 402), (355, 402)):
        assert region[y, x]


def test_parsing_occlusion_types():
    """Разбор лица: волосы на лице → hair, одежда ниже глаз → mask, чистое лицо → none."""
    from parser.analysis.zoo.attributes import _C, occlusion_predictions

    inside = np.zeros((100, 100), bool)
    inside[20:80, 20:80] = True
    seg = np.full((100, 100), _C["skin"], np.uint8)
    clean = {p.attribute: p for p in occlusion_predictions(seg, inside, 40, 100.0)}
    assert clean["occlusion"].value == "none" and clean["occlusion_pct"].value_num < 5
    hair = seg.copy()
    hair[20:50, 20:80] = _C["hair"]
    got = {p.attribute: p for p in occlusion_predictions(hair, inside, 40, 50.0)}
    assert got["occlusion"].value == "hair" and got["occlusion_pct"].value_num > 40
    masked = seg.copy()
    masked[55:80, 20:80] = _C["cloth"]
    assert occlusion_predictions(masked, inside, 40, 58.0)[0].value == "mask"


@pytest.fixture
def ofiq_models():
    lacking = [w for n in ("ofiq_pose", "ofiq_occlusion", "ofiq_expression") for w in registry.ZOO[n].weights
               if not models.is_available(w)] + [w for w in ("yunet",) if not models.is_available(w)]
    if lacking:
        pytest.skip(f"нет весов {', '.join(lacking)}: python -m scraper models download")
    from parser.analysis.zoo import ofiq

    return ofiq


def _face(img):
    from parser.analysis.detectors import YuNetDetector
    from parser.analysis.zoo.base import FaceContext

    det = max(YuNetDetector(models.model_path("yunet")).detect(img), key=lambda d: d.score)
    return FaceContext(img, det)


def _num(preds, attr):
    return next(p.value_num for p in preds if p.attribute == attr)


def test_head_pose_signs_follow_analysis_convention(ofiq_models):
    pose = ofiq_models.OfiqHeadPose(models.model_path("ofiq_pose"))
    img = cv2.imread(FIXTURE)
    base = pose.predict(_face(img))
    assert abs(_num(base, "yaw")) < 15 and abs(_num(base, "roll")) < 10
    # cv2: положительный угол — против часовой; по соглашению анализа roll > 0 — по часовой
    h, w = img.shape[:2]
    turned = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1.0), (w, h),
                            borderMode=cv2.BORDER_REPLICATE)
    assert _num(pose.predict(_face(turned)), "roll") < _num(base, "roll") - 8


def test_occlusion_sees_covered_lower_face(ofiq_models):
    occ = ofiq_models.OfiqOcclusion(models.model_path("ofiq_occlusion"))
    img = cv2.imread(FIXTURE)
    clean = occ.predict(_face(img))
    assert _num(clean, "visible_pct") > 85
    ctx = _face(img)
    d = ctx.detection
    covered = img.copy()
    covered[int(d.y + d.h * 0.55):int(d.y + d.h), int(d.x):int(d.x + d.w)] = (40, 120, 200)
    preds = occ.predict(_face(covered))
    assert _num(preds, "occlusion_pct") > 30
    assert next(p for p in preds if p.attribute == "occlusion").value == "~none"


def test_expression_neutrality_marks_smile_not_neutral(ofiq_models):
    expr = ofiq_models.OfiqExpression(*(models.model_path(w) for w in registry.ZOO["ofiq_expression"].weights))
    preds = expr.predict(_face(cv2.imread(FIXTURE)))  # на портрете — широкая улыбка
    assert next(p for p in preds if p.attribute == "expression").value == "~neutral"
    assert _num(preds, "expression_neutrality") < 50
