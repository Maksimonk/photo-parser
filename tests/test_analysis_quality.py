"""Метрики качества лица на синтетических картинках (без моделей)."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from analysis_fakes import template_landmarks  # noqa: E402

from parser.analysis import quality as Q  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.detectors import Detection  # noqa: E402

CFG = AnalysisConfig()


def checkerboard(size: int = 112, cell: int = 8) -> np.ndarray:
    ys, xs = np.indices((size, size))
    return np.where(((xs // cell) + (ys // cell)) % 2 == 0, 40, 210).astype(np.uint8)


def textured(mean: float, size: int = 96, spread: float = 18.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(mean, spread, size=(size, size)), 0, 255).astype(np.uint8)


# --- резкость ----------------------------------------------------------------


def test_sharp_checkerboard_beats_blurred():
    sharp = checkerboard()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3.0)
    s_sharp = Q.sharpness_value(sharp)
    s_blur = Q.sharpness_value(blurred)
    assert s_sharp > 3 * s_blur  # LoG сжимает диапазон на контрастной синтетике
    assert Q.sharpness_score(s_sharp, CFG) > 0.95
    assert Q.sharpness_score(s_blur, CFG) < Q.sharpness_score(s_sharp, CFG)
    very_blurred = cv2.GaussianBlur(sharp, (0, 0), 8.0)
    assert Q.sharpness_value(very_blurred) < CFG.blur_min_sharpness <= s_sharp


def test_sharpness_ignores_brightness_and_is_size_normalized():
    sharp = checkerboard(224, 16)
    dimmer = (sharp.astype(np.float64) * 0.5 + 20).astype(np.uint8)
    assert Q.sharpness_value(dimmer) == pytest.approx(Q.sharpness_value(sharp), rel=0.05)
    # тот же узор крупнее: после приведения к 112×112 сравнимо
    assert Q.sharpness_value(sharp) == pytest.approx(Q.sharpness_value(checkerboard(112, 8)), rel=0.2)


def test_flat_crop_has_zero_sharpness():
    assert Q.sharpness_value(np.full((80, 80), 128, dtype=np.uint8)) == 0.0
    assert Q.sharpness_value(None) == 0.0


# --- экспозиция --------------------------------------------------------------


def test_exposure_prefers_mid_tones():
    good = Q.exposure_score(textured(130))
    dark = Q.exposure_score(textured(25, spread=8))
    bright = Q.exposure_score(textured(235, spread=8))
    assert good > 0.9
    assert dark < 0.2
    assert bright < 0.3
    assert good > bright and good > dark


def test_exposure_penalizes_clipping():
    face = textured(140)
    clipped = face.copy()
    clipped[:, : clipped.shape[1] // 2] = 255
    assert Q.exposure_score(clipped) < 0.3 < Q.exposure_score(face)


def test_exposure_penalizes_uneven_light():
    even = textured(130)
    uneven = even.copy().astype(np.int16)
    uneven[:, :48] -= 60
    uneven[:, 48:] += 60
    uneven = np.clip(uneven, 0, 255).astype(np.uint8)
    assert Q.exposure_score(uneven) < Q.exposure_score(even) - 0.1


# --- поза --------------------------------------------------------------------


def synthetic_detection(yaw=0.0, pitch=0.0, roll=0.0, *, size=(640, 480), score=0.95):
    center = (size[0] / 2, size[1] / 2)
    landmarks = Q.project_model(yaw, pitch, roll, image_size=size, center=center)
    xs, ys = landmarks[:, 0], landmarks[:, 1]
    width = (xs.max() - xs.min()) * 1.6
    height = (ys.max() - ys.min()) * 1.6
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    return Detection(cx - width / 2, cy - height / 2, width, height, score, landmarks)


def test_frontal_pose_is_near_zero():
    det = synthetic_detection()
    yaw, pitch, roll, method = Q.estimate_pose(det, 640, 480)
    assert method == "geometric"
    assert abs(yaw) < 2 and abs(pitch) < 2 and abs(roll) < 1
    assert Q.pose_score(yaw, pitch, roll, CFG) > 0.98


@pytest.mark.parametrize(
    "angles",
    [(30, 0, 0), (-30, 0, 0), (0, 15, 0), (0, -15, 0), (0, 0, 20), (20, 10, -15)],
)
def test_rotated_pose_is_recovered(angles):
    yaw, pitch, roll = angles
    det = synthetic_detection(yaw, pitch, roll)
    got_yaw, got_pitch, got_roll, _ = Q.estimate_pose(det, 640, 480)
    # геометрическое приближение: точность в несколько градусов
    assert got_yaw == pytest.approx(yaw, abs=5)
    assert got_pitch == pytest.approx(pitch, abs=4)
    assert got_roll == pytest.approx(roll, abs=3)
    frontal = Q.pose_score(*Q.estimate_pose(synthetic_detection(), 640, 480)[:3], CFG)
    assert Q.pose_score(got_yaw, got_pitch, got_roll, CFG) < frontal


def test_pnp_pose_is_exact_on_model_points():
    center = (320.0, 240.0)
    landmarks = Q.project_model(25, 10, -15, image_size=(640, 480), center=center)
    assert Q.solve_pose(landmarks, 640, 480, center) == pytest.approx((25, 10, -15), abs=0.1)
    # через estimate_pose: центр камеры — в центре рамки, отличие на доли градуса
    det = synthetic_detection(25, 10, -15)
    yaw, pitch, roll, method = Q.estimate_pose(det, 640, 480, method="pnp")
    assert method == "pnp"
    assert (yaw, pitch, roll) == pytest.approx((25, 10, -15), abs=1.5)


def test_extreme_pose_is_rejected():
    det = synthetic_detection(60, 0, 0)
    image = np.full((480, 640, 3), 128, dtype=np.uint8)
    quality = Q.assess_face(image, det, CFG)
    assert abs(quality.yaw) > CFG.max_yaw
    assert Q.quality_reject_reason(quality, det, CFG) in (Q.REASON_EXTREME_POSE, Q.REASON_BLURRY)
    reasons = Q.quality_reject_reason(quality, det, AnalysisConfig(blur_min_sharpness=-1))
    assert reasons == Q.REASON_EXTREME_POSE


def test_pose_without_landmarks_is_neutral():
    det = Detection(10, 10, 50, 50, 0.9, None)
    assert Q.estimate_pose(det, 100, 100) == (None, None, None, "none")
    assert Q.pose_score(None, None, None, CFG) == 0.5


# --- положение в кадре -------------------------------------------------------------


def test_centered_face_with_margins_scores_high():
    det = Detection(270, 190, 100, 100, 0.95, None)
    assert Q.centering_score(det, 640, 480, CFG) > 0.95


def test_face_cut_by_border_scores_low():
    cut = Detection(-30, 190, 100, 100, 0.95, None)
    touching = Detection(0, 190, 100, 100, 0.95, None)
    centered = Detection(270, 190, 100, 100, 0.95, None)
    assert Q.centering_score(cut, 640, 480, CFG) < 0.3
    assert Q.centering_score(touching, 640, 480, CFG) < 0.3
    assert Q.centering_score(cut, 640, 480, CFG) < Q.centering_score(centered, 640, 480, CFG)


# --- глаза, перекрытия, «не фото» ---------------------------------------------------------


def eye_image(open_eyes: bool) -> tuple[np.ndarray, Detection]:
    image = np.full((200, 200), 150, dtype=np.uint8)
    landmarks = template_landmarks(40, 40, 120, 120)
    for x, y in landmarks[:2]:
        center = (int(round(x)), int(round(y)))
        if open_eyes:
            cv2.ellipse(image, center, (11, 6), 0, 0, 360, 235, -1)
            cv2.circle(image, center, 5, 35, -1)
        else:
            cv2.line(image, (center[0] - 11, center[1]), (center[0] + 11, center[1]), 60, 2)
    return image, Detection(40, 40, 120, 120, 0.95, landmarks)


def test_open_eyes_score_higher_than_closed():
    open_img, det = eye_image(True)
    closed_img, _ = eye_image(False)
    open_score = Q.eyes_open_score(open_img, det)
    closed_score = Q.eyes_open_score(closed_img, det)
    assert open_score > closed_score + 0.3
    # без точек глаз — нейтрально
    assert Q.eyes_open_score(open_img, Detection(40, 40, 120, 120, 0.95, None)) == 0.5


def test_occlusion_indicators():
    good = Detection(40, 40, 120, 120, 0.95, template_landmarks(40, 40, 120, 120))
    unsure = Detection(40, 40, 120, 120, 0.7, template_landmarks(40, 40, 120, 120))
    broken_points = template_landmarks(40, 40, 120, 120)
    broken_points[[3, 4], 1] = 50  # рот выше глаз
    broken = Detection(40, 40, 120, 120, 0.95, broken_points)
    assert Q.occlusion_score(good) == pytest.approx(1.0)
    assert Q.occlusion_score(unsure) < 0.5
    assert Q.occlusion_score(broken) < 0.7


def test_cartoon_face_is_not_photo_but_photo_is():
    cartoon = np.zeros((240, 320, 3), dtype=np.uint8)
    cartoon[:] = (230, 200, 120)
    cv2.ellipse(cartoon, (160, 120), (60, 75), 0, 0, 360, (150, 190, 250), -1)
    cv2.circle(cartoon, (135, 105), 8, (40, 40, 40), -1)
    cv2.circle(cartoon, (185, 105), 8, (40, 40, 40), -1)
    cv2.ellipse(cartoon, (160, 150), (25, 10), 0, 0, 180, (60, 60, 200), -1)
    det = Detection(100, 45, 120, 150, 0.9, None)
    assert Q.flat_fraction(cartoon, det) > 0.8
    assert Q.looks_not_photo(cartoon, det, CFG)
    assert not Q.looks_not_photo(cartoon, det, AnalysisConfig(cartoon_filter=False))

    rng = np.random.default_rng(3)
    photo = np.clip(cartoon.astype(np.float64) + rng.normal(0, 4, cartoon.shape), 0, 255)
    photo = cv2.GaussianBlur(photo.astype(np.uint8), (0, 0), 0.8)
    assert Q.flat_fraction(photo, det) < 0.2
    assert not Q.looks_not_photo(photo, det, CFG)


def test_studio_white_background_is_still_a_photo():
    rng = np.random.default_rng(5)
    image = np.full((240, 320, 3), 255, dtype=np.uint8)
    face = np.clip(rng.normal(150, 12, size=(150, 120, 3)), 0, 255).astype(np.uint8)
    image[45:195, 100:220] = face
    det = Detection(90, 35, 140, 170, 0.9, None)  # рамка шире лица: захватывает белый фон
    assert not Q.looks_not_photo(image, det, CFG)


# --- детекция на уменьшенной копии ------------------------------------------------------


class RecordingDetector:
    name = "rec"
    version = "1"

    def __init__(self):
        self.shapes = []

    def detect(self, bgr):
        self.shapes.append(bgr.shape[:2])
        h, w = bgr.shape[:2]
        x, y, bw, bh = w * 0.25, h * 0.25, w * 0.5, h * 0.5
        return [Detection(x, y, bw, bh, 0.9, template_landmarks(x, y, bw, bh))]


def test_large_images_are_downscaled_and_boxes_mapped_back():
    from parser.analysis.detectors import detect_scaled

    detector = RecordingDetector()
    image = np.zeros((2000, 3000, 3), dtype=np.uint8)
    [det] = detect_scaled(detector, image, 1000)
    assert detector.shapes == [(667, 1000)]
    assert (det.x, det.y, det.w, det.h) == pytest.approx((750, 500, 1500, 1000), rel=0.01)
    assert det.landmarks[0] == pytest.approx((750 + 0.3 * 1500, 500 + 0.4 * 1000), rel=0.01)
    small = np.zeros((300, 400, 3), dtype=np.uint8)
    detect_scaled(detector, small, 1000)
    assert detector.shapes[-1] == (300, 400)  # маленькие кадры не трогаем


def test_detection_landmarks_roundtrip_with_unknown_points():
    from parser.analysis.detectors import landmarks_from_list

    points = template_landmarks(10, 10, 50, 50)
    points[2:] = np.nan
    det = Detection(10, 10, 50, 50, 0.9, points)
    assert det.has_eyes() and not det.has_full_landmarks()
    data = det.landmarks_list()
    assert data[2] == [None, None]
    back = landmarks_from_list(data)
    assert np.allclose(back[:2], points[:2]) and np.all(np.isnan(back[2:]))
    yaw, pitch, roll, method = Q.estimate_pose(det, 100, 100)
    assert method == "geometric" and (yaw, pitch) == (0.0, 0.0) and abs(roll) < 1e-6


# --- сборка --------------------------------------------------------------------------


def test_reject_severity_order():
    assert Q.most_severe(None, None) is None
    assert Q.most_severe("blurry", "too_small") == "too_small"
    assert Q.most_severe("extreme_pose", "low_confidence", "blurry") == "low_confidence"
    assert Q.most_severe("blurry", "duplicate") == "duplicate"


def test_weighted_total_normalizes_by_weights():
    components = {"pose": 1.0, "sharpness": 0.0}
    assert Q.weighted_total(components, {"pose": 3.0, "sharpness": 1.0}) == pytest.approx(0.75)
    assert Q.weighted_total(components, {}) == 0.0


def test_assess_face_on_photo_like_image():
    rng = np.random.default_rng(11)
    image = np.clip(rng.normal(130, 20, size=(480, 640, 3)), 0, 255).astype(np.uint8)
    det = synthetic_detection()
    quality = Q.assess_face(image, det, CFG)
    for name, value in quality.components().items():
        assert 0.0 <= value <= 1.0, name
    assert 0.0 <= quality.total <= 1.0
    assert quality.inter_eye_px == pytest.approx(
        math.dist(det.landmarks[0], det.landmarks[1]), rel=1e-6
    )
    assert Q.quality_reject_reason(quality, det, CFG) is None
    small = Detection(det.x, det.y, det.w, det.h, 0.95, det.landmarks * 0.1)
    small_quality = Q.assess_face(image, small, CFG)
    # межглазье по умолчанию не проверяется (D-083: 0 — выключено); включённое — по-прежнему отказ
    assert CFG.min_inter_eye_px == 0 and small_quality.inter_eye_px < 16
    assert Q.quality_reject_reason(small_quality, small, AnalysisConfig(blur_min_sharpness=-1,
                                                                        min_inter_eye_px=16)) == "too_small"
    assert Q.quality_reject_reason(small_quality, small, AnalysisConfig(blur_min_sharpness=-1)) != "too_small"



@pytest.mark.parametrize("angles", [(30, 20), (40, 15), (35, -20), (45, 25), (15, -10)])
def test_yaw_accounts_for_pitch(angles):
    """Ревью: yaw без учёта pitch ошибался вдвое (истинные 30/20 → 13.9).

    Портретная дистанция 1.5 м: слабая перспектива, на которой построена модель.
    """
    yaw, pitch = angles
    landmarks = Q.project_model(yaw, pitch, 0, image_size=(640, 480), center=(320, 240),
                                distance_mm=1500)
    got_yaw, got_pitch, _ = Q.geometric_pose(landmarks)
    assert got_yaw == pytest.approx(yaw, abs=6.5)
    assert got_pitch == pytest.approx(pitch, abs=4)



def test_noisy_blurred_real_face_is_still_blurry():
    """Ревью: шум размытого лица раньше выдавался за резкость (σ=4 + шум 6 → 96 > 30).

    Кроп лица портрета NASA (public domain) — без моделей, рамка замерена YuNet.
    """
    import os

    from PIL import Image, ImageFilter

    path = os.path.join(os.path.dirname(__file__), "fixtures", "faces", "astronaut.jpg")
    base = Image.open(path).convert("RGB")
    box = (177, 62, 177 + 90, 62 + 113)
    rng = np.random.default_rng(0)

    def gray(im, noise=0.0):
        arr = np.asarray(im.crop(box)).astype(np.float64)
        if noise:
            arr = arr + rng.normal(0, noise, arr.shape)
        rgb = np.clip(arr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    sharp = Q.sharpness_value(gray(base))
    blurred_noisy = Q.sharpness_value(gray(base.filter(ImageFilter.GaussianBlur(4)), noise=6))
    assert sharp >= CFG.blur_min_sharpness
    assert blurred_noisy < CFG.blur_min_sharpness
    # шум почти не влияет на оценку резкого лица
    assert abs(Q.sharpness_value(gray(base, noise=6)) - sharp) < 0.2 * sharp
