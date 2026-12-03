"""Качество лица как «похожесть на фото на документ»: компоненты 0..1 и взвешенный total.

Каждый компонент хранится в ``face_quality`` отдельно — веса можно поменять и
пересчитать total без повторного анализа. Все метрики — классическое CV на
numpy/OpenCV, без нейросетей.

Компоненты:

* ``pose`` — yaw/pitch/roll по 5 точкам: геометрическое приближение слабой
  перспективы по обобщённой 3D-модели лица (``geometric_pose``); вариант
  ``cv2.solvePnP`` (SQPnP) с той же моделью — ``pose_method = "pnp"``.
  Фронтально ≈ 0°, оценка спадает по Гауссу.
* ``sharpness`` — дисперсия лапласиана кропа лица, приведённого к 112×112 и
  нормированного по контрасту (среднее 0, СКО 50): сравнимо между лицами
  разного размера и яркости.
* ``resolution`` — межзрачковое расстояние в пикселях, насыщается к
  ``resolution_target_px``.
* ``exposure`` — средняя яркость лица, доля пересвета/провала, разница
  освещённости левой и правой половины.
* ``eyes_open`` — эвристика по патчам вокруг глаз (подробно — ``eyes_open_score``;
  надёжность низкая, вес маленький).
* ``occlusion`` — косвенно: низкая уверенность детектора и неправдоподобная
  геометрия точек (точки вне рамки, рот выше носа и т.п.).
* ``centering`` — лицо целиком в кадре и с полями; обрезанное краем — штраф.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Optional

import cv2
import numpy as np

from .config import AnalysisConfig
from .detectors import Detection

# --- причины отбраковки лица ---------------------------------------------------

REASON_DUPLICATE = "duplicate"
REASON_NOT_PHOTO = "not_photo"
# ложное срабатывание детектора: лица по разбору почти не видно, его нашёл один детектор
# без уверенности или точки лица неправдоподобны (экран гаджета, узор, ткань)
REASON_NOT_FACE = "not_face"
REASON_LOW_CONFIDENCE = "low_confidence"
REASON_TOO_SMALL = "too_small"
REASON_EXTREME_POSE = "extreme_pose"
# фильтр позы «анфас» (analysis/pose): направление лица вне конуса / голова завалена набок
REASON_POSE_NOT_FRONTAL = "pose_not_frontal"
REASON_POSE_TILTED = "pose_tilted"
REASON_BLURRY = "blurry"
# обученная оценка качества (face_quality, 0–100) ниже порога: маска, перекрытие, сильное
# размытие, не живое лицо — для фото «как на документы» не годится (порог — quality_bench)
REASON_LOW_QUALITY = "low_quality"
# строгий отбор (D-057, analysis/strict.py): не живое лицо на фото — рисунок, статуя, экран,
# плакат, маска, кукла (CLIP: face_realness)
REASON_NOT_LIVE = "not_live"
# не «как на паспорт»: грубое нарушение ICAO / ISO/IEC 29794-5 — глаза закрыты или не видны,
# рот широко открыт, лицо закрыто, лицо в темноте или пересвечено (analysis/passport.py)
REASON_PASSPORT = "passport"
# человек подтвердил отказ («не годно»), хотя фильтры сейчас лицо пропустили бы
REASON_MANUAL_REJECTED = "manual_rejected"
# файл исчез из коллектора (строки стали deleted): лицо выходит из персон
REASON_SOURCE_DELETED = "source_deleted"

# от самой тяжёлой к самой лёгкой: в faces.reject_reason попадает первая.
# «не лицо» и «детектор не уверен» — выше «не фото»: логотип, который один детектор из трёх неуверенно
# принял за лицо, — не лицо на рисунке, а не лицо вовсе (лицо 54993, D-098)
REJECT_SEVERITY = (
    REASON_DUPLICATE,
    REASON_NOT_FACE,
    REASON_LOW_CONFIDENCE,
    REASON_NOT_PHOTO,
    REASON_NOT_LIVE,
    REASON_TOO_SMALL,
    REASON_EXTREME_POSE,
    REASON_POSE_NOT_FRONTAL,
    REASON_POSE_TILTED,
    REASON_PASSPORT,
    # ставится только без другой причины (strict.final_reason): место в ряду ничего не решает
    REASON_MANUAL_REJECTED,
    REASON_BLURRY,
    REASON_LOW_QUALITY,
)

# эти лица не участвуют в кластеризации: по ним личность не определить надёжно
# (или это вообще не лицо/не фото). blurry и extreme_pose участвуют — человек
# узнаваем, — но лучшим кадром становятся только в крайнем случае.
# человек убрал лицо, которое сам добавил (строка остаётся для истории)
REASON_MANUAL_REMOVED = "manual_removed"

CLUSTER_EXCLUDED = frozenset(
    {REASON_DUPLICATE, REASON_NOT_PHOTO, REASON_NOT_FACE, REASON_LOW_CONFIDENCE, REASON_TOO_SMALL,
     REASON_SOURCE_DELETED, REASON_MANUAL_REMOVED, REASON_NOT_LIVE}
)
# «это не лицо» — как low_confidence везде (папки, счётчики людей): ложные срабатывания
FALSE_FACE_REASONS = frozenset({REASON_NOT_FACE, REASON_LOW_CONFIDENCE})
# не лица вовсе: ложные срабатывания и лица, убранные человеком (не рисуются, не выгружаются)
NOT_REAL_FACES = FALSE_FACE_REASONS | {REASON_MANUAL_REMOVED}


def most_severe(*reasons: Optional[str]) -> Optional[str]:
    """Самая тяжёлая из причин; незнакомая строка считается тяжелее всех."""
    present = [r for r in reasons if r]
    if not present:
        return None

    def rank(reason: str) -> int:
        return REJECT_SEVERITY.index(reason) if reason in REJECT_SEVERITY else -1

    return min(present, key=rank)


# --- поза --------------------------------------------------------------------

# Обобщённая 3D-модель (мм). Камера OpenCV: x вправо, y вниз, z от камеры.
# Фронтальная проекция повторяет пропорции шаблона выравнивания ArcFace
# (глаза–нос 0.57·IPD, нос–рот 0.58·IPD, ширина рта 0.83·IPD) при IPD = 63 мм;
# глубина: глаза на 24 мм, углы рта на 19 мм дальше кончика носа.
MODEL_POINTS = np.array(
    [
        [-31.5, -36.0, 24.0],  # правый глаз (на снимке слева)
        [31.5, -36.0, 24.0],  # левый глаз
        [0.0, 0.0, 0.0],  # кончик носа
        [-26.0, 36.8, 19.0],  # правый угол рта
        [26.0, 36.8, 19.0],  # левый угол рта
    ],
    dtype=np.float64,
)


def rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """R = Rz(roll)·Ry(yaw)·Rx(pitch), углы в градусах."""
    a, b, g = (math.radians(v) for v in (pitch, yaw, roll))
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(g), -math.sin(g), 0], [math.sin(g), math.cos(g), 0], [0, 0, 1]])
    return rz @ ry @ rx


def euler_from_matrix(r: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) в градусах для R = Rz·Ry·Rx."""
    yaw = math.degrees(math.asin(float(np.clip(-r[2, 0], -1.0, 1.0))))
    pitch = math.degrees(math.atan2(float(r[2, 1]), float(r[2, 2])))
    roll = math.degrees(math.atan2(float(r[1, 0]), float(r[0, 0])))
    return yaw, pitch, roll


def camera_matrix(image_w: int, image_h: int, center: tuple[float, float]) -> np.ndarray:
    """Фокус ≈ большая сторона кадра (угол обзора ~53°), оптический центр — в лице.

    Центр в лице: поза считается относительно луча «камера → лицо», а не оси
    объектива; иначе лицо у края широкого кадра, смотрящее в камеру, получило бы
    ложный поворот.
    """
    focal = float(max(image_w, image_h, 1))
    return np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1]], dtype=np.float64)


def project_model(
    yaw: float,
    pitch: float,
    roll: float,
    *,
    image_size: tuple[int, int],
    center: tuple[float, float],
    distance_mm: float = 600.0,
) -> np.ndarray:
    """5 точек 3D-модели, повёрнутой на заданные углы, — синтетические landmarks."""
    r = rotation_matrix(yaw, pitch, roll)
    rvec, _ = cv2.Rodrigues(r)
    tvec = np.array([0.0, 0.0, float(distance_mm)])
    k = camera_matrix(image_size[0], image_size[1], center)
    points, _ = cv2.projectPoints(MODEL_POINTS, rvec, tvec, k, None)
    return points.reshape(-1, 2).astype(np.float32)


PNP_FOCAL_SCALES = (1.0, 0.7, 1.5)  # допущения о фокусе камеры: обычный, широкий угол, узкий


def pnp_attempts(
    model: np.ndarray, points: np.ndarray, image_w: int, image_h: int, center: tuple[float, float],
    first: int, max_angle: float = 90.0,
) -> Optional[tuple[float, float, float]]:
    """solvePnP несколькими попытками: не сошлось — другие методы и другой фокус камеры.

    Владелец: «пусть пытается несколько раз — может, разовая ошибка». На тех же данных один и
    тот же метод даёт тот же отказ, поэтому повтор — с другими условиями: метод ``first``
    (как раньше — первая попытка, ответ не меняется), затем ITERATIVE, EPnP с уточнением
    ITERATIVE; каждый при фокусе из ``PNP_FOCAL_SCALES``. Первый правдоподобный ответ (лицо перед
    камерой, углы конечны и не больше ``max_angle``) — итог; иначе None.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    for scale in PNP_FOCAL_SCALES:
        k = camera_matrix(image_w, image_h, center)
        k[0, 0] *= scale
        k[1, 1] *= scale
        for flag in dict.fromkeys((first, cv2.SOLVEPNP_ITERATIVE, cv2.SOLVEPNP_EPNP)):
            try:
                ok, rvec, tvec = cv2.solvePnP(model, pts, k, None, flags=flag)
                if ok and flag == cv2.SOLVEPNP_EPNP:
                    ok, rvec, tvec = cv2.solvePnP(model, pts, k, None, rvec, tvec, True,
                                                  flags=cv2.SOLVEPNP_ITERATIVE)
            except cv2.error:
                continue
            if not ok or tvec is None or float(np.asarray(tvec).reshape(-1)[2]) <= 0:
                continue
            r, _ = cv2.Rodrigues(rvec)
            angles = euler_from_matrix(r)
            if all(math.isfinite(v) and abs(v) <= max_angle for v in angles):
                return angles
    return None


def solve_pose(
    landmarks: np.ndarray, image_w: int, image_h: int, center: tuple[float, float]
) -> Optional[tuple[float, float, float]]:
    """solvePnP по 5 точкам (сначала SQPnP; не сошлось — ``pnp_attempts``). None — не сошлось."""
    points = np.asarray(landmarks, dtype=np.float64).reshape(-1, 2)
    if points.shape != (5, 2) or not np.all(np.isfinite(points)):
        return None
    return pnp_attempts(MODEL_POINTS, points, image_w, image_h, center, cv2.SOLVEPNP_SQPNP)


# Для геометрического приближения: глубина глаз и рта относительно носа (мм)
_EYE_HALF = 31.5
_EYE_DEPTH = 24.0
_EYE_DROP = 36.0
_MOUTH_DROP = 36.8
_MOUTH_DEPTH = 19.0


def geometric_pose(landmarks: np.ndarray) -> Optional[tuple[float, float, float]]:
    """Слабая перспектива по той же модели, что и PnP.

    roll — наклон линии глаз; yaw — смещение носа от середины глаз в долях
    полу-IPD с поправкой на наклон: tan(yaw) = −d·31.5/(24·cos p − 36·sin p);
    pitch — где нос между линией глаз и линией рта:
    tan(pitch) = (72.8·r − 36)/(24 − 5·r). Без носа yaw/pitch = 0.
    """
    points = np.asarray(landmarks, dtype=np.float64).reshape(-1, 2)
    if points.shape != (5, 2) or not np.all(np.isfinite(points[:2])):
        return None
    right_eye, left_eye = points[0], points[1]
    delta = left_eye - right_eye
    iod = float(np.hypot(*delta))
    if iod < 1e-6:
        return None
    roll = math.degrees(math.atan2(delta[1], delta[0]))
    # повернуть всё так, чтобы линия глаз стала горизонтальной
    angle = -math.radians(roll)
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    mid = (right_eye + left_eye) / 2.0
    aligned = (points - mid) @ rot.T
    yaw = pitch = 0.0
    nose = aligned[2]
    if np.all(np.isfinite(nose)):
        d = nose[0] / (iod / 2.0)
        mouth = aligned[3:5]
        if np.all(np.isfinite(mouth)):
            mouth_y = float(mouth[:, 1].mean())
            if mouth_y > 1e-6:
                # pitch не зависит от yaw (поворот вокруг вертикали не меняет y) —
                # считаем его первым и подставляем в yaw
                r = float(nose[1]) / mouth_y
                span = _EYE_DROP + _MOUTH_DROP
                depth = _EYE_DEPTH - _MOUTH_DEPTH
                pitch = math.degrees(math.atan2(span * r - _EYE_DROP, _EYE_DEPTH - depth * r))
        # глубина середины глаз после наклона a: 24·cos a − 36·sin a (ревью: без
        # этого yaw при поднятой/опущенной голове ошибался в 2 раза)
        p = math.radians(pitch)
        yaw = math.degrees(
            math.atan2(-d * _EYE_HALF, _EYE_DEPTH * math.cos(p) - _EYE_DROP * math.sin(p))
        )
    return yaw, pitch, roll


def estimate_pose(
    detection: Detection, image_w: int, image_h: int, method: str = "geometric"
) -> tuple[Optional[float], Optional[float], Optional[float], str]:
    """(yaw, pitch, roll, метод). Метод: pnp / geometric / none.

    По умолчанию — геометрия: она опирается на отношения внутри одной оси
    (где нос между глазами, где между глазами и ртом) и терпит индивидуальные
    пропорции лица. PnP подгоняет абсолютные пропорции под обобщённую модель и
    на реальных снимках объясняет, например, улыбку (углы рта выше) как
    наклон головы на 30–40°. ``method="pnp"`` оставлен для экспериментов.
    """
    if detection.landmarks is None:
        return None, None, None, "none"
    center = (detection.x + detection.w / 2.0, detection.y + detection.h / 2.0)
    if method == "pnp" and detection.has_full_landmarks():
        solved = solve_pose(detection.landmarks, image_w, image_h, center)
        if solved is not None and all(abs(v) <= 90.0 for v in solved):
            return solved[0], solved[1], solved[2], "pnp"
    approx = geometric_pose(detection.landmarks)
    if approx is None:
        return None, None, None, "none"
    return approx[0], approx[1], approx[2], "geometric"


def pose_score(
    yaw: Optional[float], pitch: Optional[float], roll: Optional[float], cfg: AnalysisConfig
) -> float:
    """exp(−½Σ(угол/σ)²); позы нет вовсе — нейтральные 0.5."""
    if yaw is None or pitch is None or roll is None:
        return 0.5
    value = (
        (yaw / cfg.pose_sigma_yaw) ** 2
        + (pitch / cfg.pose_sigma_pitch) ** 2
        + (roll / cfg.pose_sigma_roll) ** 2
    )
    return float(math.exp(-0.5 * value))


# --- кропы -------------------------------------------------------------------


def clip_box(det: Detection, image_w: int, image_h: int, shrink: float = 0.0) -> Optional[tuple[int, int, int, int]]:
    """Целочисленная рамка (x0, y0, x1, y1) внутри кадра; ``shrink`` — доля с каждой стороны."""
    x0 = det.x + det.w * shrink
    y0 = det.y + det.h * shrink
    x1 = det.x + det.w * (1.0 - shrink)
    y1 = det.y + det.h * (1.0 - shrink)
    ix0, iy0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
    ix1, iy1 = min(image_w, int(math.ceil(x1))), min(image_h, int(math.ceil(y1)))
    if ix1 - ix0 < 2 or iy1 - iy0 < 2:
        return None
    return ix0, iy0, ix1, iy1


def _crop(image: np.ndarray, box: Optional[tuple[int, int, int, int]]) -> Optional[np.ndarray]:
    if box is None:
        return None
    x0, y0, x1, y1 = box
    return image[y0:y1, x0:x1]


# --- резкость ----------------------------------------------------------------

SHARPNESS_SIDE = 112
_SHARPNESS_STD = 50.0


def sharpness_value(gray_face: Optional[np.ndarray]) -> float:
    """Дисперсия лапласиана гауссианы (LoG, σ=1) кропа 112×112, нормированного к СКО 50.

    Нормировка по контрасту делает метрику нечувствительной к яркости:
    осветлённая копия не «резче» исходника. Сглаживание σ=1 перед лапласианом
    гасит пиксельный шум: без него нормировка усиливала шум размытого лица и
    шумное размытое лицо считалось резким (ревью; замер на портрете NASA:
    размытие σ=4 + шум σ=6 давало 96 при пороге 30, теперь 5). Почти
    однотонный кроп — 0.
    """
    if gray_face is None or gray_face.size == 0:
        return 0.0
    h, w = gray_face.shape[:2]
    interpolation = cv2.INTER_AREA if min(h, w) >= SHARPNESS_SIDE else cv2.INTER_CUBIC
    small = cv2.resize(gray_face, (SHARPNESS_SIDE, SHARPNESS_SIDE), interpolation=interpolation)
    values = cv2.GaussianBlur(small.astype(np.float64), (0, 0), 1.0)
    std = float(values.std())
    if std < 2.0:
        return 0.0
    normalized = (values - values.mean()) * (_SHARPNESS_STD / std)
    return float(cv2.Laplacian(normalized, cv2.CV_64F).var())


# степень размытости лица 0–100 (D-074): логарифмическая шкала по резкости (дисперсия лапласиана
# лица 112×112). 0 — резкость BLUR_SHARP_HI и выше, 100 — BLUR_SHARP_LO и ниже. На годных лицах
# копии базы резкость 22–107 (5–95 %) — это примерно 10–56 по шкале; порог отказа blurry (12) — ≈ 74.
BLUR_SHARP_LO = 5.0
BLUR_SHARP_HI = 150.0


def blur_degree(sharpness: Optional[float]) -> Optional[int]:
    """Резкость лица → размытость 0 (резкое) … 100 (сильно размыто); нет замера — None."""
    if sharpness is None:
        return None
    s = min(max(float(sharpness), BLUR_SHARP_LO), BLUR_SHARP_HI)
    return int(round(100.0 * math.log(BLUR_SHARP_HI / s) / math.log(BLUR_SHARP_HI / BLUR_SHARP_LO)))


def sharpness_for_blur(degree: float) -> float:
    """Обратно: размытость 0–100 → резкость (для условий в SQL)."""
    d = min(max(float(degree), 0.0), 100.0) / 100.0
    return float(BLUR_SHARP_HI * math.exp(-d * math.log(BLUR_SHARP_HI / BLUR_SHARP_LO)))


# --- размытие в пикселях снимка и «резкая высота» лица (D-095) ---------------------------------------
#
# Резкость выше мерится на кропе 112×112: крупное, но не в фокусе лицо (№31069: 825 px, размытие ≈ 8 px)
# после уменьшения выглядит резким. Здесь размытие меряется в пикселях самого снимка — выбором масштаба
# (Lindeberg): у края, размытого гауссианой σ, нормированный градиент √s·|∇(I∗g_s)| максимален при s = σ.
# Края выбираются на среднем масштабе (шум их не выбирает), уровень шума — по ровным местам того же лица и
# вычитается: зернистое размытое фото не считается резким. Синтетика (JPEG, шум до 16): σ 2 → 2,5;
# 4 → 4,1; 8 → 7,0; резкие края — 1,6…1,9. На лицах копии базы резкие — 1,6…2,6.
#
# «Резкая высота» = высота лица × min(1, SHARP_BLUR_PX / размытие): до какой высоты лицо можно уменьшить,
# чтобы оно стало резким. Резкое лицо 600 px → 600; лицо 825 px с размытием 8 px → ≈ 200.
BLUR_SCALES = tuple(float(2 ** (k / 4)) for k in range(-4, 19))  # σ 0,5 … 22,6 px
SHARP_BLUR_PX = 2.0  # размытие резкого снимка (так меряет этот способ: резкие края — 1,6…1,9)
# «размыто» — только если лицо и правда размыто сильнее резких лиц базы (1,6…2,6): мелкое, но резкое лицо —
# дело порогов размера, не этого правила
SOFT_BLUR_PX = 2.6
BLUR_MEASURE_SIDE = 700  # крупнее — уменьшается (быстрее); резкая высота тогда не больше ≈ 1000 px
BLUR_INNER = 0.15  # мерится середина рамки лица: черты лица, без фона и волос по краям
_BLUR_EDGE_SCALE = 2.83  # масштаб, на котором выбираются края
_BLUR_EDGES = 0.03  # доля самых сильных краёв
_BLUR_FLAT = 0.30  # доля самых ровных мест — уровень шума


def _scale_response(gray: np.ndarray, s: float) -> np.ndarray:
    smooth = cv2.GaussianBlur(gray, (0, 0), s)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy) * (math.sqrt(s) / 8.0)


def blur_radius_px(gray_face: Optional[np.ndarray]) -> Optional[float]:
    """Размытие краёв лица — σ гауссианы в пикселях снимка (≈ 1,6…2,6 — резко). Мало пикселей или лицо
    без краёв — None."""
    if gray_face is None or gray_face.size == 0 or min(gray_face.shape[:2]) < 24:
        return None
    g = gray_face.astype(np.float32)
    k = max(1.0, g.shape[0] / BLUR_MEASURE_SIDE)
    if k > 1.0:
        g = cv2.resize(g, (max(1, int(round(g.shape[1] / k))), max(1, int(round(g.shape[0] / k)))),
                       interpolation=cv2.INTER_AREA)
    if float(g.std()) < 2.0:
        return None
    resp = np.stack([_scale_response(g, s) for s in BLUR_SCALES])
    ref = resp[int(np.argmin(np.abs(np.asarray(BLUR_SCALES) - _BLUR_EDGE_SCALE)))]
    edges = ref >= np.quantile(ref, 1.0 - _BLUR_EDGES)
    flats = ref <= np.quantile(ref, _BLUR_FLAT)
    if not edges.any() or not flats.any():
        return None
    strength = resp[:, edges].mean(axis=1)
    noise = np.median(resp[:, flats], axis=1)
    curve = np.sqrt(np.maximum(strength ** 2 - noise ** 2, 1e-12))
    i = int(np.argmax(curve))
    log_s = math.log2(BLUR_SCALES[i])
    if 0 < i < len(BLUR_SCALES) - 1:  # вершина параболы по трём точкам (шаг 1/4 октавы)
        y0, y1, y2 = (math.log(float(v)) for v in curve[i - 1:i + 2])
        den = y0 - 2.0 * y1 + y2
        if den < 0:
            log_s += 0.25 * 0.5 * (y0 - y2) / den
    return float(2.0 ** log_s * k)


def blur_crop(gray: np.ndarray, det: Detection) -> Optional[np.ndarray]:
    """Середина рамки лица в пикселях снимка — то, на чём мерится размытие."""
    h, w = gray.shape[:2]
    return _crop(gray, clip_box(det, w, h, shrink=BLUR_INNER))


def sharp_height_px(face_height: Optional[float], blur_px: Optional[float]) -> Optional[float]:
    """Резкая высота лица (px): высота × min(1, SHARP_BLUR_PX / размытие). Нет замера — None."""
    if face_height is None or blur_px is None or blur_px <= 0:
        return None
    return float(face_height) * min(1.0, SHARP_BLUR_PX / float(blur_px))


def sharp_height_sql(size_expr: str, blur_expr: str = "q.blur_px") -> str:
    """То же в SQL (порог в запросах — без пересчёта лиц); NULL, если размытие не измерено."""
    return f"(({size_expr}) * MIN(1.0, {SHARP_BLUR_PX} / {blur_expr}))"


def sharpness_score(value: float, cfg: AnalysisConfig) -> float:
    return float(1.0 - math.exp(-max(0.0, value) / max(cfg.sharpness_scale, 1e-6)))


# --- разрешение --------------------------------------------------------------


def inter_eye_px(det: Detection) -> float:
    """Расстояние между глазами; без точек глаз — 0.5·ширины рамки (типично для YuNet)."""
    if det.has_eyes():
        points = np.asarray(det.landmarks, dtype=np.float64)
        return float(np.hypot(*(points[1] - points[0])))
    return 0.5 * float(det.w)


def resolution_score(iod: float, cfg: AnalysisConfig) -> float:
    return float(np.clip(iod / max(cfg.resolution_target_px, 1e-6), 0.0, 1.0))


# --- экспозиция --------------------------------------------------------------


def exposure_score(gray_face: Optional[np.ndarray]) -> float:
    """Яркость × (1 − пересвет/провал) × равномерность лево/право.

    * среднее в [90, 180] — 1; к 20 и к 240 линейно падает до 0;
    * доля пикселей ≤ 8 или ≥ 247, умноженная на 3, вычитается из 1;
    * разница средних левой и правой половин u = |L−R|/max(L,R):
      множитель 0.6 + 0.4·(1 − 1.5u).
    """
    if gray_face is None or gray_face.size == 0:
        return 0.0
    values = gray_face.astype(np.float64)
    mean = float(values.mean())
    if mean < 90.0:
        mean_term = (mean - 20.0) / 70.0
    elif mean > 180.0:
        mean_term = (240.0 - mean) / 60.0
    else:
        mean_term = 1.0
    mean_term = float(np.clip(mean_term, 0.0, 1.0))
    clipped = float(np.mean((values <= 8.0) | (values >= 247.0)))
    clip_term = float(np.clip(1.0 - 3.0 * clipped, 0.0, 1.0))
    half = values.shape[1] // 2
    if half >= 1:
        left = float(values[:, :half].mean())
        right = float(values[:, values.shape[1] - half :].mean())
        uneven = abs(left - right) / max(left, right, 1.0)
    else:
        uneven = 0.0
    even_term = float(np.clip(1.0 - 1.5 * uneven, 0.0, 1.0))
    return float(mean_term * clip_term * (0.6 + 0.4 * even_term))


# --- открытые глаза (эвристика) ------------------------------------------------


def _eye_patch(
    gray: np.ndarray, center: np.ndarray, iod: float, roll: float
) -> Optional[np.ndarray]:
    """Патч вокруг глаза, повёрнутый так, что линия глаз горизонтальна.

    Размер — от межзрачкового расстояния: 0.44·IPD в ширину, 0.26·IPD в высоту
    (сам глаз без брови).
    """
    half_w = max(3, int(round(0.22 * iod)))
    half_h = max(2, int(round(0.13 * iod)))
    cx, cy = float(center[0]), float(center[1])
    h, w = gray.shape[:2]
    if not (0 <= cx < w and 0 <= cy < h):
        return None
    matrix = cv2.getRotationMatrix2D((cx, cy), roll, 1.0)
    # сдвиг: центр глаза → центр выходного патча
    matrix[0, 2] += half_w - cx
    matrix[1, 2] += half_h - cy
    patch = cv2.warpAffine(
        gray,
        matrix,
        (2 * half_w + 1, 2 * half_h + 1),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return patch.astype(np.float64)


def _eye_patch_score(
    gray: np.ndarray, center: np.ndarray, iod: float, roll: float = 0.0
) -> Optional[float]:
    """Открытый глаз: тёмная радужка + светлый белок → вертикальные края и контраст.

    Закрытый глаз — одна тёмная горизонтальная линия ресниц: энергия градиента
    почти вся по вертикали (|∂/∂y|), контраст ниже. Оценка — произведение
    доли горизонтального градиента (|∂/∂x| к сумме) и контраста патча.
    """
    patch = _eye_patch(gray, center, iod, roll)
    if patch is None or patch.shape[1] < 5 or patch.shape[0] < 3:
        return None
    gx = np.abs(cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3))
    total = float(gx.mean() + gy.mean())
    if total < 1e-6:
        return 0.0
    ratio = float(gx.mean()) / total
    low, high = np.percentile(patch, [5, 95])
    contrast = float(high - low) / 255.0
    ratio_term = float(np.clip((ratio - 0.25) / 0.2, 0.0, 1.0))
    contrast_term = float(np.clip(contrast / 0.3, 0.0, 1.0))
    return ratio_term * contrast_term


def eyes_open_score(gray: np.ndarray, det: Detection) -> float:
    """Средняя оценка по двум глазам; глаз не найти или патч мал — нейтральные 0.5.

    Только 5 точек — век нет, поэтому это эвристика: очки, блики, тень,
    макияж и прищур её путают. Вес в total маленький (по умолчанию 0.05).
    """
    if not det.has_eyes():
        return 0.5
    points = np.asarray(det.landmarks, dtype=np.float64)
    delta = points[1] - points[0]
    iod = float(np.hypot(*delta))
    if iod < 12.0:
        return 0.5
    roll = math.degrees(math.atan2(delta[1], delta[0]))
    scores = [
        s
        for s in (_eye_patch_score(gray, points[i], iod, roll) for i in (0, 1))
        if s is not None
    ]
    if not scores:
        return 0.5
    return float(np.mean(scores))


# --- перекрытия (косвенно) -------------------------------------------------------


def occlusion_score(det: Detection) -> float:
    """1 — признаков перекрытия нет. Только косвенные признаки:

    * уверенность детектора: (score − 0.6)/0.35, обрезано к [0, 1];
    * каждая неправдоподобность геометрии точек умножает на 0.6–0.7:
      точка вне рамки (+10 %), нос не между линиями глаз и рта, ширина рта
      вне [0.5, 1.3]·IPD, IPD вне [0.25, 0.75]·ширины рамки;
    * точек нет вовсе — множитель 0.7 (проверить нечем).
    """
    confidence = float(np.clip((det.score - 0.6) / 0.35, 0.0, 1.0))
    if not det.has_full_landmarks():
        return confidence * 0.7
    points = np.asarray(det.landmarks, dtype=np.float64)
    factor = 1.0
    pad_x, pad_y = det.w * 0.1, det.h * 0.1
    inside = (
        (points[:, 0] >= det.x - pad_x)
        & (points[:, 0] <= det.x + det.w + pad_x)
        & (points[:, 1] >= det.y - pad_y)
        & (points[:, 1] <= det.y + det.h + pad_y)
    )
    if not bool(np.all(inside)):
        factor *= 0.6
    iod = float(np.hypot(*(points[1] - points[0])))
    eye_y = float(points[:2, 1].mean())
    mouth_y = float(points[3:, 1].mean())
    if not (eye_y < points[2, 1] < mouth_y):
        factor *= 0.6
    if iod > 1e-6:
        mouth_ratio = float(np.hypot(*(points[4] - points[3]))) / iod
        if not 0.5 <= mouth_ratio <= 1.3:
            factor *= 0.7
    if det.w > 1e-6:
        box_ratio = iod / det.w
        if not 0.25 <= box_ratio <= 0.75:
            factor *= 0.7
    return float(confidence * factor)


# --- положение в кадре -------------------------------------------------------------


def centering_score(det: Detection, image_w: int, image_h: int, cfg: AnalysisConfig) -> float:
    """0.75·поля + 0.25·центровка по горизонтали.

    Поле с каждой стороны сравнивается с ``margin_fraction``·размер лица; итог
    по полям — минимум по сторонам, так что лицо, обрезанное краем кадра
    (поле < 0), получает 0 за поля.
    """
    size = max(det.w, det.h, 1.0)
    wanted = max(cfg.margin_fraction * size, 1.0)
    margins = (
        det.x,
        det.y,
        image_w - (det.x + det.w),
        image_h - (det.y + det.h),
    )
    margin_term = min(float(np.clip(m / wanted, 0.0, 1.0)) for m in margins)
    center_x = det.x + det.w / 2.0
    offset = abs(center_x - image_w / 2.0) / max(image_w / 2.0, 1.0)
    center_term = float(np.clip(1.0 - offset, 0.0, 1.0))
    return float(0.75 * margin_term + 0.25 * center_term)


# --- «не фото» (эвристика) -----------------------------------------------------------


def flat_fraction(bgr: np.ndarray, det: Detection) -> float:
    """Доля «идеально плоских» пикселей внутри лица (без краёв рамки).

    Плоский пиксель — все три канала совпадают с соседом справа и снизу.
    У камеры есть шум и плавные градиенты кожи, поэтому на фото таких пикселей
    почти нет; у заливки мультфильма/векторной графики — большинство.
    Пересвет (≥ 250) и провал (≤ 5) не считаются: белый фон студийного
    портрета тоже плоский, но это фото. Если «живых» пикселей меньше
    четверти — судить не по чему, 0.
    """
    h, w = bgr.shape[:2]
    box = clip_box(det, w, h, shrink=0.15)
    patch = _crop(bgr, box)
    if patch is None or patch.shape[0] < 16 or patch.shape[1] < 16:
        return 0.0
    values = patch.astype(np.int16)
    same_right = np.all(values[:-1, :-1] == values[:-1, 1:], axis=2)
    same_down = np.all(values[:-1, :-1] == values[1:, :-1], axis=2)
    gray = values[:-1, :-1].mean(axis=2)
    alive = (gray > 5) & (gray < 250)
    alive_count = int(alive.sum())
    if alive_count < 0.25 * alive.size:
        return 0.0
    flat = same_right & same_down & alive
    return float(flat.sum()) / float(alive_count)


def looks_not_photo(bgr: np.ndarray, det: Detection, cfg: AnalysisConfig) -> bool:
    """Консервативно: срабатывает только на заливку без шума (мультфильм, вектор)."""
    if not cfg.cartoon_filter:
        return False
    return flat_fraction(bgr, det) >= cfg.cartoon_flat_fraction


# --- сборка --------------------------------------------------------------------------


@dataclass
class FaceQuality:
    yaw: Optional[float]
    pitch: Optional[float]
    roll: Optional[float]
    pose_score: float
    sharpness: float
    sharpness_score: float
    inter_eye_px: float
    resolution_score: float
    exposure_score: float
    eyes_open_score: float
    occlusion_score: float
    centering_score: float
    total: float
    pose_method: str = "none"
    blur_px: Optional[float] = None  # размытие краёв в px снимка (D-095); None — не измерено

    def components(self) -> dict[str, float]:
        return {
            "pose": self.pose_score,
            "sharpness": self.sharpness_score,
            "resolution": self.resolution_score,
            "exposure": self.exposure_score,
            "eyes_open": self.eyes_open_score,
            "occlusion": self.occlusion_score,
            "centering": self.centering_score,
        }

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def weighted_total(components: dict[str, float], weights: dict[str, float]) -> float:
    numerator = sum(weights.get(name, 0.0) * value for name, value in components.items())
    denominator = sum(weights.get(name, 0.0) for name in components)
    if denominator <= 0:
        return 0.0
    return float(numerator / denominator)


def weights_json(cfg: AnalysisConfig) -> str:
    return json.dumps(cfg.normalized_weights(), sort_keys=True)


def assess_face(
    bgr: np.ndarray,
    det: Detection,
    cfg: AnalysisConfig,
    *,
    gray: Optional[np.ndarray] = None,
) -> FaceQuality:
    """Все компоненты качества одного лица на полноразмерном кадре."""
    if gray is None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    yaw, pitch, roll, method = estimate_pose(det, w, h, cfg.pose_method)
    face = _crop(gray, clip_box(det, w, h))
    inner = _crop(gray, clip_box(det, w, h, shrink=0.1))
    sharp = sharpness_value(face)
    blur = blur_radius_px(blur_crop(gray, det))
    iod = inter_eye_px(det)
    quality = FaceQuality(
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        pose_score=pose_score(yaw, pitch, roll, cfg),
        sharpness=sharp,
        sharpness_score=sharpness_score(sharp, cfg),
        inter_eye_px=iod,
        resolution_score=resolution_score(iod, cfg),
        exposure_score=exposure_score(inner),
        eyes_open_score=eyes_open_score(gray, det),
        occlusion_score=occlusion_score(det),
        centering_score=centering_score(det, w, h, cfg),
        total=0.0,
        pose_method=method,
        blur_px=blur,
    )
    quality.total = weighted_total(quality.components(), cfg.normalized_weights())
    return quality


def implausible_landmarks(landmarks: Optional[np.ndarray], box_w: float) -> bool:
    """5 точек не похожи на лицо: в системе линии глаз нос не ниже глаз, рот не ниже носа,
    рот шире 1.6 или уже 0.35 расстояния между глазами, глаза занимают меньше 0.15 или
    больше 0.9 ширины рамки. Нет точек — проверить нечем (False).

    Пороги шире, чем у ``occlusion_score``: на живой базе ни одно годное лицо их не
    нарушает (аудит 2026-10-19), а повёрнутые лица отсекает extreme_pose.
    """
    if landmarks is None:
        return False
    points = np.asarray(landmarks, dtype=np.float64).reshape(-1, 2)
    if points.shape != (5, 2) or not np.all(np.isfinite(points)):
        return False
    delta = points[1] - points[0]
    iod = float(np.hypot(*delta))
    if iod < 1e-6:
        return True
    angle = -math.atan2(delta[1], delta[0])
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    local = (points - points[:2].mean(axis=0)) @ rot.T / iod
    nose_y = float(local[2, 1])
    mouth_y = float(local[3:, 1].mean())
    mouth_w = float(np.hypot(*(points[4] - points[3]))) / iod
    if nose_y <= 0.1 or mouth_y - nose_y <= 0.1:
        return True
    if not 0.35 <= mouth_w <= 1.6:
        return True
    return box_w > 0 and not 0.15 <= iod / box_w <= 0.9


def false_face_reason(
    cfg: AnalysisConfig,
    *,
    visible_pct: Optional[float] = None,
    found: Optional[int] = None,
    detectors: Optional[int] = None,
    best_score: Optional[float] = None,
    landmarks: Optional[np.ndarray] = None,
    box_w: float = 0.0,
) -> Optional[str]:
    """``not_face``, если это не лицо; None — похоже на лицо (или проверить нечем).

    * по разбору видно меньше ``not_face_visible_pct`` % лица;
    * детекторов несколько, нашёл один, и его уверенность ниже ``not_face_single_score``;
    * точки лица неправдоподобны (``implausible_landmarks``).
    """
    if visible_pct is not None and visible_pct < cfg.not_face_visible_pct:
        return REASON_NOT_FACE
    if (detectors or 0) >= 2 and found == 1 and best_score is not None \
            and best_score < cfg.not_face_single_score:
        return REASON_NOT_FACE
    if implausible_landmarks(landmarks, box_w):
        return REASON_NOT_FACE
    return None


def face_size_px(det: Detection) -> float:
    """Линейный размер лица (D-057, D-078): высота лица от линии роста волос до низа подбородка
    (``face_height``: по точкам MediaPipe с учётом наклона головы). Не измерена — высота рамки
    детекторов × поправка ``face_height.BOX_FACTOR`` (рамка идёт от подбородка почти до линии волос)."""
    from .face_height import size_of

    return float(size_of(det.face_height_px, det.h))


def frame_size_px(det: Detection, cfg: AnalysisConfig) -> float:
    """Высота кадра кропа лица (D-084): посчитанная по рамкам всех детекторов (``frame_height_px``),
    иначе — по одной рамке лица с теми же настройками кропа."""
    if det.frame_height_px is not None:
        return float(det.frame_height_px)
    from .folders import frame_height

    return frame_height({"x": det.x, "y": det.y, "w": det.w, "h": det.h}, cfg)


def frame_too_small(cfg: AnalysisConfig, det: Detection) -> bool:
    """Кадр лица ниже ``min_face_frame_px`` (D-084); порог 0 — не проверять."""
    limit = float(getattr(cfg, "min_face_frame_px", 0) or 0)
    return limit > 0 and frame_size_px(det, cfg) < limit


def size_reason(cfg: AnalysisConfig, det: Detection, image_w: Optional[float] = None,
                image_h: Optional[float] = None) -> Optional[str]:
    """``too_small``: кадр лица ниже ``min_face_frame_px`` (D-084), лицо ниже ``min_face_height_px`` по
    высоте лица (``face_size_px``; по умолчанию не проверяется), или меньшая сторона рамки меньше
    ``min_face_px`` / доли ``min_face_fraction`` кадра (размер кадра неизвестен — без доли)."""
    min_side = float(cfg.min_face_px)
    if image_w and image_h:
        min_side = max(min_side, cfg.min_face_fraction * min(float(image_w), float(image_h)))
    if min(det.w, det.h) < min_side:
        return REASON_TOO_SMALL
    if frame_too_small(cfg, det):
        return REASON_TOO_SMALL
    if cfg.min_face_height_px > 0 and face_size_px(det) < cfg.min_face_height_px:
        return REASON_TOO_SMALL
    return None


def quality_reject_reason(quality: FaceQuality, det: Detection, cfg: AnalysisConfig) -> Optional[str]:
    """Самая тяжёлая причина по порогам качества (или None)."""
    reasons: list[str] = []
    if det.score < cfg.min_det_score:
        reasons.append(REASON_LOW_CONFIDENCE)
    if cfg.min_inter_eye_px > 0 and quality.inter_eye_px < cfg.min_inter_eye_px:
        reasons.append(REASON_TOO_SMALL)
    if cfg.min_face_height_px > 0 and face_size_px(det) < cfg.min_face_height_px:
        reasons.append(REASON_TOO_SMALL)
    if det.frame_height_px is not None and frame_too_small(cfg, det):
        reasons.append(REASON_TOO_SMALL)
    if (quality.yaw is not None and abs(quality.yaw) > cfg.max_yaw) or (
        quality.pitch is not None and abs(quality.pitch) > cfg.max_pitch
    ):
        reasons.append(REASON_EXTREME_POSE)
    if quality.sharpness < cfg.blur_min_sharpness or soft_face(cfg, face_size_px(det), quality.blur_px):
        reasons.append(REASON_BLURRY)
    return most_severe(*reasons)


def soft_face(cfg: AnalysisConfig, face_height: Optional[float], blur_px: Optional[float]) -> bool:
    """Лицо не в фокусе для своей высоты (D-095): резкая высота ниже ``min_sharp_height_px``."""
    limit = float(getattr(cfg, "min_sharp_height_px", 0) or 0)
    sharp = sharp_height_px(face_height, blur_px)
    return limit > 0 and sharp is not None and sharp < limit and float(blur_px or 0) > SOFT_BLUR_PX
