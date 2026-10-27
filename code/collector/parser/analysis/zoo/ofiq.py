"""Модели из архива OFIQ (ISO/IEC 29794-5): поворот головы, перекрытие лица, выражение.

Предобработка повторяет эталон OFIQ (BSI-OFIQ/OFIQ-Project, ``OFIQlib/modules``):

* **Поворот головы** — 3DDFA_V2 MobileNet ``mb1_120x120.onnx``
  (``poseEstimators/src/HeadPose3DDFAV2.cpp``): квадрат вокруг рамки лица
  (верх — центр − 0.44·h, низ — центр + 0.51·h), поля за кадром — чёрные, 120×120,
  BGR, (x − 127.5)/128; первые 7 из 62 параметров × std + mean, строки поворота
  r0 = p[0:3], r1 = p[4:7], r2 = r0 × r1, матрица транспонируется, углы — формулами
  OFIQ. Переведены к соглашению анализа (yaw > 0 — нос к левому краю кадра,
  pitch > 0 — голова опущена, roll > 0 — по часовой): на этой модели формулы OFIQ
  кладут поворот головы в «pitch», а наклон — в «yaw» (замер против MediaPipe), знаки
  проверены на отражённом и повёрнутом портрете (тест ``test_ofiq_models``). Крен при
  повороте больше ~30° смешан с поворотом (разложение Эйлера) — такие лица и так
  отбраковываются как extreme_pose.
* **Перекрытие** — FaceExtraction ``face_occlusion_segmentation_ort.onnx``
  (``segmentations/src/FaceOcclusionSegmentation.cpp``): выровненный кадр 616×616 (5
  точек → опорные точки OFIQ), без полей по 96 px, 224×224, RGB, /255; выход ≥ 0 —
  видимая кожа лица. Отличие от OFIQ: «область лица» у OFIQ — выпуклая оболочка 98
  точек ADNet (их у нас нет), здесь — эллипс лица в выровненном кадре (по опорным
  точкам OFIQ: от бровей до подбородка). Доля видимого внутри эллипса —
  ``visible_pct``; тип перекрытия модель не различает (голос «грубый»: есть/нет).
* **Выражение** — два HSEmotion (EfficientNet-B0/B2) с обнулённым последним слоем
  (в архиве OFIQ веса классификатора эмоций занулены намеренно — 8 эмоций из них не
  получить) дают признаки 1280 + 1408, AdaBoost Grimmer et al. — сумму голосов
  (``measures/src/ExpressionNeutrality.cpp``): кроп (144, 148, 328×340) выровненного
  кадра, RGB, нормализация ImageNet, 224 и 260. Шкала OFIQ 0–100 (``h = 100,
  x0 = −5000, w = 5000``) — ``expression_neutrality``; голос по ``expression`` — грубый:
  «нейтральное / не нейтральное» (``~neutral``).
"""

from __future__ import annotations

import gzip
import math
import os
import tempfile
from typing import Optional

import cv2
import numpy as np

from .base import FaceContext, Prediction, head_pose_bins
from .faces import similarity_lstsq
from .fiqa import _OFIQ_REF, _points, ofiq_scale

COARSE_NOT_NEUTRAL = "~neutral"


def ofiq_aligned(ctx: FaceContext) -> Optional[np.ndarray]:
    """Выровненный кадр 616×616 (BGR) — как ``alignFaceImage`` OFIQ, подобие по 5 точкам."""
    key = "ofiq:aligned616"
    if key not in ctx._cache:
        points = _points(ctx)
        matrix = None if points is None else similarity_lstsq(points, _OFIQ_REF)
        ctx._cache[key] = None if matrix is None else cv2.warpAffine(ctx.bgr, matrix, (616, 616))
    return ctx._cache[key]


def _session(path: str):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


# --- 3DDFA_V2: поворот головы ---------------------------------------------------------------

_PARAM_MEAN = np.array([3.4926363e-04, 2.5279013e-07, -6.8751979e-07, 6.0167957e+01,
                        -6.2955132e-07, 5.7572004e-04, -5.0853912e-05], dtype=np.float32)
_PARAM_STD = np.array([1.76321526e-04, 6.73794348e-05, 4.47084894e-04, 2.65502319e+01,
                       1.23137695e-04, 4.49302170e-05, 7.92367064e-05], dtype=np.float32)


def ddfa_crop(bgr: np.ndarray, x: float, y: float, w: float, h: float) -> np.ndarray:
    """Кроп 3DDFA по рамке лица, как ``HeadPose3DDFAV2::CropImage`` (поля — чёрные)."""
    cx, cy = x + w / 2.0, y + h / 2.0
    top, bottom = int(cy - 0.44 * h), int(cy + 0.51 * h)
    side = bottom - top
    left = int(cx - side / 2.0)
    img_h, img_w = bgr.shape[:2]
    pad = max(0, -left, -top, left + side - img_w + 1, top + side - img_h + 1)
    if pad:
        bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        left, top = left + pad, top + pad
    return bgr[top:top + side, left:left + side]


def ddfa_angles(params: np.ndarray) -> tuple[float, float, float]:
    """Углы OFIQ (yaw, pitch, roll, градусы) из первых 7 параметров 3DDFA — без перевода знаков."""
    p = np.asarray(params, dtype=np.float32).reshape(-1)[:7] * _PARAM_STD + _PARAM_MEAN
    r0, r1 = p[0:3].astype(np.float64), p[4:7].astype(np.float64)
    r0, r1 = r0 / np.linalg.norm(r0), r1 / np.linalg.norm(r1)
    rot = np.vstack([r0, r1, np.cross(r0, r1)]).T
    r11, r12, r13 = rot[0]
    r21, r31, r32, r33 = rot[1, 0], rot[2, 0], rot[2, 1], rot[2, 2]
    thres = 0.9975
    if -thres <= r31 <= thres:
        pitch = math.asin(r31)
        s = 1.0 / math.cos(pitch)
        yaw = -math.atan2(s * r32, s * r33)
        roll = -math.atan2(s * r21, s * r11)
    elif r31 < -thres:
        pitch, yaw, roll = -0.5 * math.pi, -math.atan2(r12, r13), 0.0
    else:
        pitch, yaw, roll = 0.5 * math.pi, math.atan2(r12, r13), 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


ROLL_MAX_YAW = 30.0  # при повороте сильнее крен этой модели смешан с поворотом — не отвечаем


class OfiqHeadPose:
    name = "ofiq_pose"
    version = "3ddfa_v2-mb1/ofiq-crop/v2-pitch"
    attributes = ("yaw", "pitch", "roll", "head_pose")

    def __init__(self, model_path: str):
        self._session = _session(model_path)
        self._input = self._session.get_inputs()[0].name

    def angles(self, ctx: FaceContext) -> Optional[tuple[float, float, float]]:
        d = ctx.detection
        crop = ddfa_crop(ctx.bgr, d.x, d.y, d.w, d.h)
        if crop.size == 0 or min(crop.shape[:2]) < 8:
            return None
        x = cv2.resize(crop, (120, 120), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x = ((x - 127.5) / 128.0).transpose(2, 0, 1)[None]
        params = self._session.run(None, {self._input: np.ascontiguousarray(x)})[0]
        return ddfa_angles(params)

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        angles = self.angles(ctx)
        if angles is None:
            return [Prediction(a, null_reason="face_too_small") for a in self.attributes]
        ofiq_yaw, ofiq_pitch, ofiq_roll = angles
        # к соглашению анализа. Формулы OFIQ на этой модели дают поворот вокруг вертикали
        # в «pitch», а наклон — в «yaw» (замер: корреляция с MediaPipe −0.99 и −0.55 на 18
        # лицах — групповое фото InsightFace, портреты, их отражения); знаки — по
        # отражённому и повёрнутому кадру (тест test_ofiq_models)
        # знак pitch — по замеру на AFLW2000-3D (analysis/pose): у −yaw OFIQ он был обратный
        yaw, pitch, roll = -ofiq_pitch, ofiq_yaw, -ofiq_roll
        out = [Prediction.numeric("yaw", yaw, 0.8), Prediction.numeric("pitch", pitch, 0.7)]
        out.append(Prediction.numeric("roll", roll, 0.8) if abs(yaw) <= ROLL_MAX_YAW
                   else Prediction("roll", null_reason="pose"))
        out.append(Prediction.categorical("head_pose", head_pose_bins(yaw)))
        return out


# --- FaceExtraction: видимая кожа лица ----------------------------------------------------------

_CROP = 96  # поля OFIQ (m_cropLeft/Right/Top/Bottom)
_SIZE = 224
# эллипс лица в выровненном кадре OFIQ: глаза на y = 272 (x 251 и 364), рот — y = 402;
# брови ≈ 0.35, подбородок ≈ 0.6 расстояния «глаза–рот» от них; ширина щёк ≈ 1.9 IPD
FACE_ELLIPSE = ((308, 345), (98, 118))


OCCLUSION_MAX_YAW = 25.0  # градусы (по 5 точкам): поворот сильнее — модель не отвечает


def _geometric_yaw(ctx: FaceContext) -> Optional[float]:
    from .attributes import GeometricPose

    for p in GeometricPose().predict(ctx):
        if p.attribute == "yaw":
            return p.value_num
    return None


def face_region_mask() -> np.ndarray:
    mask = np.zeros((616, 616), np.uint8)
    cv2.ellipse(mask, FACE_ELLIPSE[0], FACE_ELLIPSE[1], 0, 0, 360, 1, -1)
    return mask.astype(bool)


class OfiqOcclusion:
    name = "ofiq_occlusion"
    version = "face_occlusion_segmentation_ort/ofiq-align-lstsq/ellipse-v1"
    attributes = ("visible_pct", "occlusion_pct", "occlusion", "face_visibility")

    def __init__(self, model_path: str):
        self._session = _session(model_path)
        self._input = self._session.get_inputs()[0].name
        self._region = face_region_mask()

    def visible_mask(self, aligned: np.ndarray) -> np.ndarray:
        """Маска видимой кожи лица в кадре 616×616 — как ``GetFaceOcclusionSegmentation``."""
        crop = aligned[_CROP:616 - _CROP, _CROP:616 - _CROP]
        resized = cv2.resize(crop, (_SIZE, _SIZE))
        blob = cv2.dnn.blobFromImage(resized, 1 / 255.0, (_SIZE, _SIZE), 0, swapRB=True)
        out = self._session.run(None, {self._input: blob})[-1].reshape(_SIZE, _SIZE)
        visible = (out >= 0).astype(np.uint8)
        full = np.zeros((616, 616), np.uint8)
        full[_CROP:616 - _CROP, _CROP:616 - _CROP] = cv2.resize(
            visible, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
        return full.astype(bool)

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        aligned = ofiq_aligned(ctx)
        if aligned is None:
            return [Prediction(a, null_reason="no_landmarks") for a in self.attributes]
        yaw = _geometric_yaw(ctx)
        if yaw is not None and abs(yaw) > OCCLUSION_MAX_YAW:
            # эллипс лица рассчитан на анфас: на повёрнутом лице «закрытой» окажется щека
            return [Prediction(a, null_reason="pose") for a in self.attributes]
        visible = self.visible_mask(aligned)
        pct = 100.0 * float((visible & self._region).sum()) / float(self._region.sum())
        p_none = 1.0 / (1.0 + math.exp(-(pct - 85.0) / 5.0))
        return [
            Prediction.numeric("visible_pct", pct, 0.7),
            Prediction.numeric("occlusion_pct", 100.0 - pct, 0.7),
            Prediction.categorical("occlusion", {"none": p_none, "~none": 1.0 - p_none}),
            Prediction.categorical("face_visibility", {
                "full": math.exp(-((pct - 100) / 10) ** 2), "mostly": math.exp(-((pct - 80) / 10) ** 2),
                "partial": math.exp(-((pct - 55) / 12) ** 2), "low": math.exp(-((pct - 25) / 15) ** 2)}),
        ]


# --- выражение: HSEmotion + AdaBoost -------------------------------------------------------------

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
NEUTRAL_X0, NEUTRAL_W = -5000.0, 5000.0  # сигмоида OFIQ (ofiq_config.jaxn)
# сумма голосов AdaBoost → вероятность «нейтрально»: граница классификатора — 0 (знак суммы)
NEUTRAL_SCALE = 4000.0


def load_boost(gz_path: str):
    """AdaBoost OpenCV из .yml.gz: распаковка во временный файл (≈ 230 МБ, удаляется сразу).

    OpenCV читает модель только из файла или строки; строка в 230 МБ в памяти Python
    дороже, чем временный файл.
    """
    fd, tmp = tempfile.mkstemp(suffix=".yml", prefix="ofiq-adaboost-")
    try:
        with os.fdopen(fd, "wb") as out, gzip.open(gz_path, "rb") as src:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        return cv2.ml.Boost_load(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


class OfiqExpression:
    name = "ofiq_expression"
    version = "hsemotion-b0+b2/grimmer-adaboost/ofiq-v1"
    attributes = ("expression", "expression_neutrality")

    def __init__(self, b0_path: str, b2_path: str, boost_path: str):
        self._b0 = _session(b0_path)
        self._b2 = _session(b2_path)
        self._boost = load_boost(boost_path)

    def raw(self, ctx: FaceContext) -> Optional[float]:
        aligned = ofiq_aligned(ctx)
        if aligned is None:
            return None
        crop = aligned[148:148 + 340, 144:144 + 328]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - _MEAN) / _STD
        feats = []
        for session, dim in ((self._b0, 224), (self._b2, 260)):
            x = cv2.resize(norm, (dim, dim), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)[None]
            feats.append(session.run(None, {session.get_inputs()[0].name: np.ascontiguousarray(x)})[0])
        features = np.hstack(feats).astype(np.float32)
        _, out = self._boost.predict(features, flags=cv2.ml.DTREES_PREDICT_SUM)
        return float(np.asarray(out).reshape(-1)[0])

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        raw = self.raw(ctx)
        if raw is None:
            return [Prediction(a, null_reason="no_landmarks") for a in self.attributes]
        z = max(-50.0, min(50.0, raw / NEUTRAL_SCALE))
        p_neutral = 1.0 / (1.0 + math.exp(-z))
        return [
            Prediction.categorical("expression", {"neutral": p_neutral, COARSE_NOT_NEUTRAL: 1.0 - p_neutral}),
            Prediction.numeric("expression_neutrality", round(ofiq_scale(raw, NEUTRAL_X0, NEUTRAL_W)), 1.0),
        ]
