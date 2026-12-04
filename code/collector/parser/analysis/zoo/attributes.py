"""Атрибутные модели зоопарка: поза, глаза, рот, выражение, пол/возраст, очки…

Каждая модель — независимое мнение; ансамбль (``ensemble.py``) сводит их и
поднимает флаг ручной проверки при расхождении. Модель, которая различает
меньше классов, чем таксономия, голосует «грубо»: ключ ``~none`` в ``scores`` —
«что угодно, кроме none» (разбор лица видит головной убор, но не его тип).

Знаки углов — как у ``quality.geometric_pose``: yaw > 0 — нос смещён к левому
краю кадра, pitch > 0 — голова опущена, roll > 0 — линия глаз по часовой.
Согласование знаков проверено на отражённом/повёрнутом кадре (тест zoo).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Optional

import cv2
import numpy as np

from . import appearance
from .base import FaceContext, Prediction, head_pose_bins, rotation_to_euler, sigmoid

COARSE_NOT_NONE = "~none"


def _pose_predictions(yaw: Optional[float], pitch: Optional[float], roll: Optional[float],
                      confidence: float) -> list[Prediction]:
    out = [Prediction.numeric("yaw", yaw, confidence), Prediction.numeric("pitch", pitch, confidence),
           Prediction.numeric("roll", roll, confidence)]
    bins = head_pose_bins(yaw)
    out.append(Prediction.categorical("head_pose", bins) if bins
               else Prediction("head_pose", null_reason="no_pose"))
    return out


# --- поза по 5 точкам консенсуса ------------------------------------------------


class GeometricPose:
    """yaw и roll из 5 точек консенсусной рамки.

    pitch не даём: формула ``quality.geometric_pose`` откалибрована по точкам YuNet,
    а нос у SCRFD/MediaPipe стоит ниже — на портрете NASA pitch выходил 36° вместо
    ~5°, и через поправку на наклон портил и yaw. Здесь yaw — без этой поправки.
    """

    name = "geometric5"
    version = "geometric-v2-yaw-roll"
    attributes = ("yaw", "roll", "head_pose")

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        points = ctx.detection.landmarks
        if points is None:
            return [Prediction(a, null_reason="no_landmarks") for a in self.attributes]
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if pts.shape != (5, 2) or not np.all(np.isfinite(pts[:3])):
            return [Prediction(a, null_reason="no_landmarks") for a in self.attributes]
        delta = pts[1] - pts[0]
        iod = float(np.hypot(*delta))
        if iod < 1e-6:
            return [Prediction(a, null_reason="no_landmarks") for a in self.attributes]
        roll = math.degrees(math.atan2(delta[1], delta[0]))
        angle = -math.radians(roll)
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        nose = (pts[2] - (pts[0] + pts[1]) / 2.0) @ rot.T
        d = float(nose[0]) / (iod / 2.0)
        yaw = math.degrees(math.atan2(-d * 31.5, 24.0))
        out = [Prediction.numeric("yaw", yaw, 0.6), Prediction.numeric("roll", roll, 0.8)]
        out.append(Prediction.categorical("head_pose", head_pose_bins(yaw)))
        return out


# --- InsightFace: пол/возраст, 3D-68 (поза), 2D-106 (глаза, рот) -------------------


def _insight_face(ctx: FaceContext):
    from insightface.app.common import Face

    x0, y0, x1, y1 = ctx.box
    kps = None if ctx.detection.landmarks is None else np.asarray(ctx.detection.landmarks, np.float32)
    return Face(bbox=np.array([x0, y0, x1, y1], dtype=np.float32), kps=kps,
                det_score=ctx.detection.score)


AGE_GROUPS = ("0-12", "13-17", "18-25", "26-35", "36-50", "51-65", "65+")
_AGE_CENTERS = (8.0, 15.0, 21.5, 30.5, 43.0, 58.0, 72.0)


def age_group_scores(age: float, sigma: float = 6.0) -> dict[str, float]:
    """Числовой возраст → мягкое распределение по группам (неуверенность у границ)."""
    return {g: math.exp(-((age - c) / sigma) ** 2) for g, c in zip(AGE_GROUPS, _AGE_CENTERS, strict=True)}


class InsightGenderAge:
    name = "genderage"
    version = "genderage/insightface-buffalo_l"
    attributes = ("gender", "age_estimate", "age_group")

    def __init__(self, model_path: str):
        from insightface.model_zoo.attribute import Attribute

        from ..models import ort_session

        self._net = Attribute(model_file=model_path, session=ort_session(model_path))
        self._net.prepare(ctx_id=-1)

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        from insightface.utils import face_align

        net = self._net
        x0, y0, x1, y1 = ctx.box
        w, h = x1 - x0, y1 - y0
        center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        scale = net.input_size[0] / (max(w, h) * 1.5)
        aimg, _ = face_align.transform(ctx.bgr, center, net.input_size[0], scale, 0)
        blob = cv2.dnn.blobFromImages([aimg], 1.0 / net.input_std, tuple(net.input_size),
                                      (net.input_mean,) * 3, swapRB=True)
        pred = net.session.run(net.output_names, {net.input_name: blob})[0][0]
        logits = np.asarray(pred[:2], dtype=np.float64)
        if not (np.all(logits >= 0) and abs(float(logits.sum()) - 1.0) < 1e-3):
            e = np.exp(logits - logits.max())
            logits = e / e.sum()
        age = float(pred[2]) * 100.0
        return [
            Prediction.categorical("gender", {"female": float(logits[0]), "male": float(logits[1])}),
            Prediction.numeric("age_estimate", age, 0.7),
            Prediction.categorical("age_group", age_group_scores(age)),
        ]


class FairFace:
    """FairFace ResNet34 (Kärkkäinen & Joo, 2021): пол и возраст (9 корзин).

    Независимое от InsightFace мнение: другой датасет (FairFace, сбалансирован по
    возрасту/полу) и другая архитектура. Предобработка — как у авторов: кроп,
    выровненный по глазам так же, как dlib ``get_face_chip(padding=0.25)``, 224×224,
    нормализация ImageNet, RGB. Выход сети — 18 чисел: первые 7 — «раса» FairFace по
    внешности (White, Black, Latino_Hispanic, East Asian, Southeast Asian, Indian, Middle
    Eastern). По решению владельца (2026-10-20) они хранятся как чувствительный атрибут
    ``ethnicity`` — оценка модели по внешности, не факт о человеке; флагов не даёт, в
    выгрузку — только по явному запросу. Тот же проход сети, без лишних вычислений.
    Веса — pickle PyTorch: грузятся только ``weights_only=True`` (без исполнения кода).
    """

    name = "fairface"
    version = "res34_fair_align_multi_7_20190809/dlibchip-pad0.25/race7"
    attributes = ("gender", "age_estimate", "age_group", "ethnicity")
    # порядок первых 7 выходов (README FairFace, race_7)
    ETHNICITY = ("white", "black", "latino_hispanic", "east_asian", "southeast_asian", "indian",
                 "middle_eastern")
    # корзины возраста FairFace: [от, до) лет и середина для матожидания
    AGE_BINS = ((0, 3), (3, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 90))

    def __init__(self, model_path: str):
        import torch
        import torchvision

        state = torch.load(model_path, map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        net = torchvision.models.resnet34(weights=None)
        net.fc = torch.nn.Linear(net.fc.in_features, 18)
        net.load_state_dict(state, strict=True)
        net.eval()
        self._torch = torch
        self._net = net
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    # центры глаз 5-точечного шаблона dlib (углы глаз, усреднённые) в долях кадра при
    # padding=0: у dlib глаза на 31 % высоты чипа, у шаблона ArcFace — на 46 %. С кропом
    # ArcFace сеть «видела» не то лицо (живая проверка: женщина 40 лет → «мужчина 70+»)
    _DLIB_EYES = np.array([[0.22733, 0.22140], [0.75281, 0.22123]], dtype=np.float32)
    PADDING = 0.25

    def _chip(self, ctx: FaceContext) -> Optional[np.ndarray]:
        lm = ctx.detection.landmarks
        if lm is not None:
            src = np.asarray(lm, dtype=np.float32).reshape(-1, 2)[:2]
            dst = (self._DLIB_EYES + self.PADDING) / (1 + 2 * self.PADDING) * 224
            if np.all(np.isfinite(src)) and float(np.linalg.norm(src[1] - src[0])) > 2:
                matrix, _ = cv2.estimateAffinePartial2D(src, dst)
                if matrix is not None:
                    return cv2.warpAffine(ctx.bgr, matrix, (224, 224), borderMode=cv2.BORDER_REPLICATE)
        crop, _ = ctx.crop(margin=0.1, square=True)
        if crop.size == 0 or min(crop.shape[:2]) < 16:
            return None
        return cv2.resize(crop, (224, 224))

    def logits(self, ctx: FaceContext) -> Optional[np.ndarray]:
        """18 выходов сети (7 — «раса», 2 — пол, 9 — возраст) или None (лицо не выровнять)."""
        chip = self._chip(ctx)
        if chip is None:
            return None
        rgb = cv2.cvtColor(chip, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((rgb - self._mean) / self._std).transpose(2, 0, 1)[None]
        with self._torch.no_grad():
            return self._net(self._torch.from_numpy(np.ascontiguousarray(x))).numpy()[0].astype(np.float64)

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        out = self.logits(ctx)
        if out is None:
            return [Prediction(a, null_reason="face_too_small") for a in self.attributes]
        race = _softmax(out[0:7])
        gender = _softmax(out[7:9])
        age = _softmax(out[9:18])
        estimate = sum(p * (lo + hi) / 2.0 for p, (lo, hi) in zip(age, self.AGE_BINS, strict=True))
        return [
            Prediction.categorical("gender", {"male": float(gender[0]), "female": float(gender[1])}),
            Prediction.numeric("age_estimate", estimate, float(age.max())),
            Prediction.categorical("age_group", rebin_age(age, self.AGE_BINS)),
            Prediction.categorical("ethnicity", dict(zip(self.ETHNICITY, (float(p) for p in race),
                                                         strict=True))),
        ]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


# границы групп таксономии: [от, до) лет
_AGE_GROUP_SPANS = ((0, 13), (13, 18), (18, 26), (26, 36), (36, 51), (51, 66), (66, 110))


def rebin_age(probs, bins) -> dict[str, float]:
    """Вероятности по чужим корзинам возраста → по группам таксономии (доля пересечения)."""
    out = dict.fromkeys(AGE_GROUPS, 0.0)
    for p, (lo, hi) in zip(probs, bins, strict=True):
        for group, (glo, ghi) in zip(AGE_GROUPS, _AGE_GROUP_SPANS, strict=True):
            overlap = max(0.0, min(hi, ghi) - max(lo, glo))
            out[group] += float(p) * overlap / (hi - lo)
    return out


class InsightLandmark3D:
    """1k3d68: 68 точек в 3D и поза из подгонки к средней модели."""

    name = "landmark3d68"
    version = "1k3d68/insightface-buffalo_l"
    attributes = ("yaw", "pitch", "roll", "head_pose")

    def __init__(self, model_path: str):
        from insightface.model_zoo.landmark import Landmark

        from ..models import ort_session

        self._net = Landmark(model_file=model_path, session=ort_session(model_path))
        self._net.prepare(ctx_id=-1)

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        face = _insight_face(ctx)
        self._net.get(ctx.bgr, face)
        pose = face.get("pose")
        if pose is None:
            return [Prediction(a, null_reason="no_pose") for a in self.attributes]
        pitch, yaw, roll = (float(v) for v in pose)
        # к соглашению анализа: см. тест согласования знаков
        return _pose_predictions(-yaw, -pitch, roll, confidence=0.8)


def openness(points: np.ndarray, axis_angle: float) -> Optional[float]:
    """Высота/ширина облака точек в системе координат линии глаз."""
    if len(points) < 4:
        return None
    c, s = math.cos(-axis_angle), math.sin(-axis_angle)
    rot = points @ np.array([[c, -s], [s, c]]).T
    width = float(rot[:, 0].max() - rot[:, 0].min())
    height = float(rot[:, 1].max() - rot[:, 1].min())
    return height / width if width > 1e-6 else None


# разметка 2d106 (замер на портрете NASA): контуры глаз и рта; брови 43–51 / 97–105
EYE_106 = (tuple(range(33, 43)), tuple(range(87, 97)))
MOUTH_106 = tuple(range(52, 72))


class InsightLandmark2D:
    """2d106: контуры глаз и рта → открытость глаз (EAR) и рта (MAR).

    EAR — высота/ширина контура глаза в системе линии глаз: открытый ≈ 0.35,
    закрытый ≈ 0.1. MAR по контуру губ различает «рот открыт» хуже (улыбка с
    приоткрытыми губами близка к открытому рту), поэтому категория рта — с
    мягким порогом; калибруется ``calibrate`` по ручным меткам.
    """

    name = "landmark2d106"
    version = "2d106det/insightface-buffalo_l/idx-v2"
    attributes = ("eyes", "eye_openness", "mouth", "mouth_openness")

    def __init__(self, model_path: str):
        from insightface.model_zoo.landmark import Landmark

        from ..models import ort_session

        self._net = Landmark(model_file=model_path, session=ort_session(model_path))
        self._net.prepare(ctx_id=-1)

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        if not ctx.detection.has_full_landmarks():
            return [Prediction(a, null_reason="no_landmarks") for a in self.attributes]
        face = _insight_face(ctx)
        self._net.get(ctx.bgr, face)
        pts = face.get("landmark_2d_106")
        if pts is None or len(pts) < 106:
            return [Prediction(a, null_reason="no_landmarks") for a in self.attributes]
        pts = np.asarray(pts, dtype=np.float64)
        five = np.asarray(ctx.detection.landmarks, dtype=np.float64)
        angle = math.atan2(five[1][1] - five[0][1], five[1][0] - five[0][0])
        ears = [openness(pts[list(idx)], angle) for idx in EYE_106]
        ears = [e for e in ears if e is not None]
        mar = openness(pts[list(MOUTH_106)], angle)
        out: list[Prediction] = []
        if ears:
            ear = float(np.mean(ears))
            out.append(Prediction.numeric("eye_openness", ear, 0.7))
            out.append(Prediction.binary("eyes", sigmoid((ear - 0.2) / 0.04), yes="open", no="closed"))
        else:
            out += [Prediction("eye_openness", null_reason="eyes_not_found"),
                    Prediction("eyes", null_reason="eyes_not_found")]
        if mar is not None:
            out.append(Prediction.numeric("mouth_openness", mar, 0.5))
            out.append(Prediction.binary("mouth", sigmoid((mar - 0.7) / 0.12), yes="open", no="closed"))
        else:
            out += [Prediction("mouth_openness", null_reason="mouth_not_found"),
                    Prediction("mouth", null_reason="mouth_not_found")]
        return out


# --- MediaPipe Face Landmarker: 478 точек, радужка, blendshapes, поза ------------


EYE_COLOR_MIN_IOD = 60.0  # px между глазами: мельче радужка — несколько пикселей


class MediaPipeLandmarker:
    name = "mp_landmarker"
    # /eyecolor-v1: + цвет радужки (чувствительный атрибут, appearance.eye_color)
    # /pitch-v2: знак pitch исправлен по замеру на AFLW2000-3D (голова опущена — pitch > 0)
    # /teeth-v1: видны ли зубы внутри контура губ (D-083, zoo/teeth.py)
    version = "face_landmarker/float16/1/eyecolor-v1/pitch-v2/teeth-v1"
    attributes = ("yaw", "pitch", "roll", "head_pose", "eyes", "mouth", "expression",
                  "gaze_at_camera", "eye_openness", "mouth_openness", "eye_color", "teeth")

    def __init__(self, model_path: str):
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=4,  # в кропе с запасом может быть и сосед: берётся лицо на месте рамки (D-063)
        )
        from ...quiet import quiet_native_stderr
        with quiet_native_stderr():  # служебные W0000-строки MediaPipe
            self._net = vision.FaceLandmarker.create_from_options(options)

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        import mediapipe as mp

        from ..pose.backends.landmark_models import pick_landmarks

        crop, (cx0, cy0) = ctx.crop(margin=0.5, square=True)
        if crop.size == 0 or min(crop.shape[:2]) < 24:
            return [Prediction(a, null_reason="face_too_small") for a in self.attributes]
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        result = self._net.detect(image)
        if not result.face_landmarks:
            return [Prediction(a, null_reason="landmarker_no_face") for a in self.attributes]
        d = ctx.detection
        i = pick_landmarks(result.face_landmarks, (d.x - cx0, d.y - cy0, d.w, d.h), crop.shape[1], crop.shape[0])
        if i is None:  # MediaPipe нашёл в кропе только соседа: ответ был бы о чужом лице
            return [Prediction(a, null_reason="other_face") for a in self.attributes]
        from .zones import MESH_KEY, mesh_points

        # точки — в кэш лица: видимость по зонам (face_zones) не гоняет MediaPipe второй раз
        ctx._cache[MESH_KEY] = (mesh_points(result, i, crop.shape, (cx0, cy0)), None)
        shapes = {c.category_name: float(c.score) for c in (result.face_blendshapes or [[]] * (i + 1))[i]}
        out: list[Prediction] = []
        yaw = pitch = roll = None
        if result.facial_transformation_matrixes:
            y, p, r = rotation_to_euler(np.asarray(result.facial_transformation_matrixes[i]))
            # pitch без смены знака: замер на AFLW2000-3D (analysis/pose) — у −p знак был обратный
            yaw, pitch, roll = -y, p, -r
        out += _pose_predictions(yaw, pitch, roll, confidence=0.85)
        blink = (shapes.get("eyeBlinkLeft", 0.0) + shapes.get("eyeBlinkRight", 0.0)) / 2.0
        out.append(Prediction.numeric("eye_openness", 1.0 - blink, 0.7))
        out.append(Prediction.binary("eyes", 1.0 - sigmoid((blink - 0.5) / 0.08), yes="open", no="closed"))
        jaw = shapes.get("jawOpen", 0.0)
        out.append(Prediction.numeric("mouth_openness", jaw, 0.7))
        out.append(Prediction.binary("mouth", sigmoid((jaw - 0.25) / 0.06), yes="open", no="closed"))
        smile = (shapes.get("mouthSmileLeft", 0.0) + shapes.get("mouthSmileRight", 0.0)) / 2.0
        other = max(shapes.get("browInnerUp", 0.0), shapes.get("mouthFrownLeft", 0.0),
                    shapes.get("mouthFrownRight", 0.0), shapes.get("eyeWideLeft", 0.0),
                    shapes.get("mouthPucker", 0.0), max(0.0, jaw - 0.3))
        p_smile = sigmoid((smile - 0.35) / 0.08)
        p_other = sigmoid((other - 0.45) / 0.08) * (1 - p_smile)
        out.append(Prediction.categorical(
            "expression", {"smile": p_smile, "other": p_other,
                           "neutral": max(0.0, 1 - p_smile - p_other)}))
        out.append(self._gaze(result.face_landmarks[i], yaw))
        out.append(self._eye_color(ctx, crop, result.face_landmarks[i], blink, shapes))
        from .teeth import from_mesh

        out.append(from_mesh(crop, result.face_landmarks[i]))
        return out

    @staticmethod
    def _eye_color(ctx: FaceContext, crop: np.ndarray, points, blink: float,
                   shapes: dict[str, float]) -> Prediction:
        """Цвет радужки: только крупное лицо (≥ 60 px между глазами) с открытыми глазами."""
        lm = ctx.detection.landmarks
        iod = float(np.hypot(*(np.asarray(lm[1]) - np.asarray(lm[0])))) if lm is not None else 0.0
        if iod < EYE_COLOR_MIN_IOD:
            return Prediction("eye_color", null_reason="too_small")
        if max(shapes.get("eyeBlinkLeft", 0.0), shapes.get("eyeBlinkRight", 0.0), blink) > 0.4:
            return Prediction("eye_color", null_reason="eyes_closed")
        h, w = crop.shape[:2]
        return appearance.eye_color(crop, appearance.iris_from_landmarks(points, w, h))

    @staticmethod
    def _gaze(points, yaw: Optional[float]) -> Prediction:
        # радужки: 468 (глаз на снимке слева) и 473; уголки глаз: 33/133 и 362/263
        if len(points) < 478:
            return Prediction("gaze_at_camera", null_reason="no_iris")
        ratios = []
        for iris, a, b in ((468, 33, 133), (473, 362, 263)):
            span = points[b].x - points[a].x
            if abs(span) > 1e-6:
                ratios.append((points[iris].x - points[a].x) / span)
        if not ratios:
            return Prediction("gaze_at_camera", null_reason="no_iris")
        offset = abs(float(np.mean(ratios)) - 0.5)
        p_eyes = math.exp(-((offset / 0.12) ** 2))
        p_head = math.exp(-(((yaw or 0.0) / 20.0) ** 2))
        return Prediction.binary("gaze_at_camera", p_eyes * p_head)


# --- разбор лица (BiSeNet, 19 классов CelebAMask-HQ) ------------------------------

# порядок классов yakhyo/face-parsing (CelebAMask-HQ)
PARSING_CLASSES = ("background", "skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g",
                   "l_ear", "r_ear", "ear_r", "nose", "mouth", "u_lip", "l_lip", "neck",
                   "neck_l", "cloth", "hair", "hat")
_FACE_PARTS = {1, 2, 3, 4, 5, 6, 10, 11, 12, 13}
_C = {name: i for i, name in enumerate(PARSING_CLASSES)}


def occlusion_predictions(seg: np.ndarray, inside: np.ndarray, eye_line: int,
                          visible: float) -> list[Prediction]:
    """Перекрытие по разбору: доля закрытого и чем — по классам «не лица» внутри эллипса.

    Волосы → hair, очки → glasses_sunglasses, одежда/шея ниже линии глаз → mask, прочее
    (фон, предметы) → other. Руку разбор не различает (её нет среди 19 классов
    CelebAMask-HQ) — рука попадает в other, отличит её CLIP.
    """
    # очки в разборе — «часть лица» (видимость их не вычитает), но для перекрытия они — предмет
    occluded = inside & (~np.isin(seg, list(_FACE_PARTS)) | (seg == _C["eye_g"]))
    area = max(1, int(inside.sum()))
    pct = min(100.0, max(100.0 - visible, 100.0 * float(occluded.sum()) / area / 0.92))
    p_none = sigmoid((15.0 - pct) / 5.0)  # закрыто до ~15 % — «ничем»
    lower = np.zeros_like(inside)
    lower[max(0, eye_line):, :] = True
    counts = {
        "hair": float((occluded & (seg == _C["hair"])).sum()),
        "glasses_sunglasses": float((occluded & (seg == _C["eye_g"])).sum()),
        "mask": float((occluded & lower & np.isin(seg, [_C["cloth"], _C["neck_l"]])).sum()),
    }
    counts["other"] = max(0.0, float(occluded.sum()) - sum(counts.values()))
    total = sum(counts.values())
    shares = {k: v / total for k, v in counts.items()} if total > 0 else {"other": 1.0}
    scores = {"none": p_none, **{k: (1.0 - p_none) * s for k, s in shares.items()}}
    return [Prediction.categorical("occlusion", scores), Prediction.numeric("occlusion_pct", pct, 0.7)]


class FaceParsing:
    """BiSeNet: маска частей лица → видимость, очки, головной убор, маска, серьги, перекрытие."""

    attributes = ("visible_pct", "face_visibility", "glasses", "headwear", "face_mask",
                  "piercing_visible", "hair_over_eyes", "occlusion", "occlusion_pct",
                  "skin_tone", "skin_ita", "teeth")

    def __init__(self, name: str, model_path: str):

        self.name = name
        # v2: + перекрытие лица (тип и доля) и тон кожи — старые ответы досчитываются по версии
        # teeth1: + видны ли зубы (класс «рот» разбора, D-083)
        # pad1: у края кадра кроп дополняется до квадрата, а не растягивается (ревью 4.12 п. 8)
        self.version = f"{os.path.basename(model_path)}/yakhyo-v0.0.1/v2-occl-skin-teeth1/pad1"
        # тон кожи — способом, выбранным замером (demographics select, D-058); нет правила — как было
        from .. import demographics

        tag = demographics.skin_method_tag()
        self._skin = appearance.SkinMethod.parse(tag) if tag else None
        self._monk_shift = demographics.monk_shift()
        if self._skin is not None:
            self.version += f"/skin-{self._skin.tag}-s{self._monk_shift:g}"
        from ..models import ort_session

        self._session = ort_session(model_path)
        self._input = self._session.get_inputs()[0].name

    def segment(self, ctx: FaceContext) -> tuple[np.ndarray, tuple[int, int], float]:
        key = f"seg:{self.name}"  # маска — в кэш лица: её же берёт видимость по зонам (face_zones)
        if key not in ctx._cache:
            ctx._cache[key] = self._segment(ctx)
        return ctx._cache[key]

    def _segment(self, ctx: FaceContext) -> tuple[np.ndarray, tuple[int, int], float]:
        crop, offset = ctx.square_crop(margin=0.4)  # квадрат: один масштаб на обе оси
        size = 512
        rgb = cv2.cvtColor(cv2.resize(crop, (size, size)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        logits = self._session.run(None, {self._input: rgb.transpose(2, 0, 1)[None]})[0][0]
        seg = logits.argmax(axis=0).astype(np.uint8)
        return seg, offset, size / float(max(crop.shape[:2]))

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        crop, _ = ctx.crop(margin=0.4, square=True)
        if crop.size == 0 or min(crop.shape[:2]) < 32:
            return [Prediction(a, null_reason="face_too_small") for a in self.attributes]
        seg, (ox, oy), k = self.segment(ctx)
        d = ctx.detection
        # эллипс лица (рамка детектора) в координатах маски 512×512
        ellipse = np.zeros_like(seg)
        center = (int((d.x + d.w / 2 - ox) * k), int((d.y + d.h / 2 - oy) * k))
        axes = (max(1, int(d.w * 0.45 * k)), max(1, int(d.h * 0.5 * k)))
        cv2.ellipse(ellipse, center, axes, 0, 0, 360, 1, -1)
        inside = ellipse.astype(bool)
        area = max(1, int(inside.sum()))
        face_px = np.isin(seg, list(_FACE_PARTS)) & inside
        visible = min(100.0, 100.0 * float(face_px.sum()) / area / 0.92)
        out = [Prediction.numeric("visible_pct", visible, 0.7)]
        out.append(Prediction.categorical("face_visibility", {
            "full": math.exp(-((visible - 100) / 10) ** 2),
            "mostly": math.exp(-((visible - 80) / 10) ** 2),
            "partial": math.exp(-((visible - 55) / 12) ** 2),
            "low": math.exp(-((visible - 25) / 15) ** 2),
        }))
        out += self._eyes(ctx, seg, ox, oy, k)
        # головной убор: класс hat над линией глаз
        top = seg[: max(1, center[1]), :]
        hat_frac = float((top == _C["hat"]).mean())
        p_hat = sigmoid((hat_frac - 0.05) / 0.015)
        out.append(Prediction.categorical("headwear", {"none": 1 - p_hat, COARSE_NOT_NONE: p_hat}))
        # маска: нижняя половина эллипса — нос/рот/губы не видны, видна одежда/фон
        lower = inside.copy()
        lower[: center[1], :] = False
        lower_area = max(1, int(lower.sum()))
        mouth_nose = float((np.isin(seg, [_C["nose"], _C["mouth"], _C["u_lip"], _C["l_lip"]]) & lower).sum())
        covered = float((np.isin(seg, [_C["cloth"], _C["background"], _C["neck_l"]]) & lower).sum())
        p_mask = sigmoid(((covered / lower_area) - 0.35) / 0.08) * sigmoid((0.04 - mouth_nose / lower_area) / 0.015)
        out.append(Prediction.categorical("face_mask", {"none": 1 - p_mask, COARSE_NOT_NONE: p_mask}))
        earring = float((seg == _C["ear_r"]).mean())
        out.append(Prediction.binary("piercing_visible", sigmoid((earring - 0.0008) / 0.0003)))
        out += occlusion_predictions(seg, inside, center[1], visible)
        crop, _ = ctx.square_crop(margin=0.4)  # тот же квадрат, что у маски разбора
        from .teeth import from_parsing

        out.append(from_parsing(crop, seg, _C["mouth"], (_C["u_lip"], _C["l_lip"])))
        if self._skin is not None:
            out += appearance.skin_tone_by_method(crop, seg, _C, ctx.bgr, self._skin, self._monk_shift)
        else:
            out += appearance.skin_tone(crop, appearance.skin_mask_for_crop(seg, _C["skin"], crop.shape[:2]),
                                        ctx.bgr)
        return out

    def _eyes(self, ctx: FaceContext, seg: np.ndarray, ox: int, oy: int, k: float) -> list[Prediction]:
        if not ctx.detection.has_eyes():
            return [Prediction("glasses", null_reason="no_eye_landmarks"),
                    Prediction("hair_over_eyes", null_reason="no_eye_landmarks")]
        pts = np.asarray(ctx.detection.landmarks, dtype=np.float64)
        iod = float(np.hypot(*(pts[1] - pts[0]))) * k
        radius = max(2, int(0.3 * iod))
        mask = np.zeros_like(seg)
        for i in (0, 1):
            cv2.circle(mask, (int((pts[i][0] - ox) * k), int((pts[i][1] - oy) * k)), radius, 1, -1)
        region = mask.astype(bool)
        n = max(1, int(region.sum()))
        glasses = float((seg[region] == _C["eye_g"]).sum()) / n
        eyes = float(np.isin(seg[region], [_C["l_eye"], _C["r_eye"]]).sum()) / n
        hair = float((seg[region] == _C["hair"]).sum()) / n
        p_glasses = sigmoid((glasses - 0.15) / 0.05)
        p_dark = sigmoid((0.03 - eyes) / 0.01)  # глаз под очками не видно — тёмные
        out = [Prediction.categorical("glasses", {
            "none": 1 - p_glasses,
            "eyeglasses": p_glasses * (1 - p_dark),
            "sunglasses": p_glasses * p_dark,
        })]
        out.append(Prediction.binary("hair_over_eyes", sigmoid((hair - 0.25) / 0.06)))
        return out


# --- CLIP zero-shot (две независимые модели) -----------------------------------------

_PROMPTS_PATH = os.path.join(os.path.dirname(__file__), "clip_prompts.json")


def load_prompts(path: str = _PROMPTS_PATH) -> dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {k: v for k, v in data.items() if not k.startswith("_")}


ETHNICITY_CLASSES = ("white", "black", "latino_hispanic", "east_asian", "southeast_asian", "indian", "middle_eastern")


class ClipZeroShot:
    """CLIP: средний текстовый эмбеддинг подсказок класса → softmax по классам.

    Атрибуты с классом ``none`` (очки, головной убор, маска, борода) — в два шага:
    сначала «none / что-то есть» (против среднего эмбеддинга всех остальных
    классов), потом — какой именно. Иначе ``none`` в одном softmax соревнуется с
    шестью видами головных уборов, их сумма почти всегда больше, и CLIP «видел»
    головной убор на 45 из 49 лиц Википедии (живая проверка, DECISIONS D-017).
    """

    def __init__(self, name: str, arch: str, pretrained: str, prompts: Optional[dict] = None):
        import open_clip
        import torch

        from ..config import apply_cache_env

        apply_cache_env(offline=True)
        self.name = name
        self.prompts = prompts or load_prompts()
        # хэш подсказок в версии: правка clip_prompts.json → reanalyze пересчитает CLIP
        digest = hashlib.sha256(json.dumps(self.prompts, sort_keys=True).encode()).hexdigest()[:8]
        self.version = f"{arch}/{pretrained}/open_clip-{open_clip.__version__}/none2step/p{digest}"
        self._torch = torch
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self._model.eval()
        tokenizer = open_clip.get_tokenizer(arch)
        self.attributes = tuple(self.prompts)
        self._text: dict[str, tuple[list[str], np.ndarray]] = {}
        with torch.no_grad():
            for attr, spec in self.prompts.items():
                classes = list(spec["classes"])
                vectors = []
                for cls in classes:
                    tokens = tokenizer(spec["classes"][cls])
                    emb = self._model.encode_text(tokens).float()
                    emb = emb / emb.norm(dim=-1, keepdim=True)
                    mean = emb.mean(dim=0)
                    vectors.append((mean / mean.norm()).numpy())
                self._text[attr] = (classes, np.stack(vectors))
        self.logit_scale = float(self._model.logit_scale.exp().item())
        # этническая группа по внешности — линейная голова по эмбеддингу лица (D-058), если её
        # выбрал замер (demographics select): тот же проход CLIP, без лишних вычислений
        self._eth = None
        if prompts is None:
            from .. import demographics

            got = demographics.head_for(name)
            if got is not None:
                self._eth = got[0]
                self.version += f"/eth{got[1]}"
                self.attributes = (*self.attributes, "ethnicity")

    def encode(self, bgr: np.ndarray) -> np.ndarray:
        from PIL import Image

        image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        with self._torch.no_grad():
            emb = self._model.encode_image(self._preprocess(image).unsqueeze(0)).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.numpy().reshape(-1)

    def _none_two_step(self, classes: list[str], text: np.ndarray, emb: np.ndarray) -> dict[str, float]:
        idx_none = classes.index("none")
        others = [i for i in range(len(classes)) if i != idx_none]
        any_vec = text[others].mean(axis=0)
        any_vec = any_vec / (np.linalg.norm(any_vec) or 1.0)
        two = self.logit_scale * np.array([text[idx_none] @ emb, any_vec @ emb])
        e2 = np.exp(two - two.max())
        p_none = float(e2[0] / e2.sum())
        sub = self.logit_scale * (text[others] @ emb)
        e = np.exp(sub - sub.max())
        q = e / e.sum()
        scores = {"none": p_none}
        for i, p in zip(others, q, strict=True):
            scores[classes[i]] = (1.0 - p_none) * float(p)
        return scores

    def image_embedding(self, ctx: FaceContext) -> np.ndarray:
        key = f"clip:{self.name}:image"
        if key not in ctx._cache:
            ctx._cache[key] = self.encode(ctx.bgr)
        return ctx._cache[key]

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        crop, _ = ctx.crop(margin=0.5, square=True)
        if crop.size == 0 or min(crop.shape[:2]) < 16:
            return [Prediction(a, null_reason="face_too_small") for a in self.attributes]
        face_emb = self.encode(crop)
        image_emb = self.image_embedding(ctx)
        out = []
        for attr, (classes, text) in self._text.items():
            emb = image_emb if self.prompts[attr].get("scope") == "image" else face_emb
            logits = self.logit_scale * (text @ emb)
            if "none" in classes and len(classes) > 2:
                scores = self._none_two_step(classes, text, emb)
            else:
                e = np.exp(logits - logits.max())
                probs = e / e.sum()
                scores = dict(zip(classes, (float(p) for p in probs), strict=True))
            out.append(Prediction.categorical(attr, scores))
            if attr == "age_group":
                # второе числовое мнение о возрасте: матожидание по центрам групп
                age = sum(scores.get(g, 0.0) * c for g, c in zip(AGE_GROUPS, _AGE_CENTERS, strict=True))
                out.append(Prediction.numeric("age_estimate", age, max(scores.values())))
        if self._eth is not None:
            p = np.exp(self._eth.log_proba(face_emb.astype(np.float64)[None])[0])
            out.append(Prediction.categorical("ethnicity", dict(zip(ETHNICITY_CLASSES, (float(x) for x in p),
                                                                    strict=True))))
        return out


# --- эвристики OpenCV ---------------------------------------------------------------


class CvHeuristics:
    """Свет, фон, тип изображения, цвет, несколько лиц — классика OpenCV, без обучения."""

    name = "cv"
    version = "cv-heuristics-v3-realfaces"  # v3: «несколько лиц» — только настоящие (ревью 4.12 п. 8)
    attributes = ("lighting", "background", "image_type", "color_mode", "multiple_faces")

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        out = []
        x0, y0, x1, y1 = ctx.box
        face = cv2.cvtColor(ctx.bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if face.size < 64:
            out.append(Prediction("lighting", null_reason="face_too_small"))
        else:
            mean = float(face.mean())
            half = face.shape[1] // 2
            left, right = float(face[:, :half].mean()), float(face[:, half:].mean())
            imbalance = abs(left - right) / max(1.0, left + right)
            clipped = float((face > 245).mean())
            p_dark = sigmoid((60 - mean) / 10)
            p_over = max(sigmoid((mean - 205) / 10), sigmoid((clipped - 0.25) / 0.05))
            p_uneven = sigmoid((imbalance - 0.18) / 0.04) * (1 - p_dark) * (1 - p_over)
            p_even = max(0.0, (1 - p_dark) * (1 - p_over) * (1 - p_uneven))
            out.append(Prediction.categorical("lighting", {
                "even": p_even, "uneven": p_uneven, "too_dark": p_dark, "overexposed": p_over}))
        out.append(self._background(ctx))
        out.append(self._image_type(ctx))
        out.append(color_mode(ctx.bgr))
        out.append(Prediction.categorical("multiple_faces", {
            "yes": 1.0 if ctx.face_count > 1 else 0.0, "no": 0.0 if ctx.face_count > 1 else 1.0}))
        return out

    @staticmethod
    def _background(ctx: FaceContext) -> Prediction:
        gray = cv2.cvtColor(ctx.bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160) > 0
        mask = np.ones_like(edges, dtype=bool)
        d = ctx.detection
        h, w = gray.shape
        # лицо и примерный силуэт (ниже лица) — не фон
        mx0, mx1 = int(max(0, d.x - d.w * 0.8)), int(min(w, d.x + d.w * 1.8))
        my0 = int(max(0, d.y - d.h * 0.6))
        mask[my0:h, mx0:mx1] = False
        if mask.sum() < 0.05 * mask.size:
            return Prediction("background", null_reason="face_fills_frame")
        density = float(edges[mask].mean())
        return Prediction.binary("background", sigmoid((0.05 - density) / 0.015), yes="plain", no="busy")

    @staticmethod
    def _image_type(ctx: FaceContext) -> Prediction:
        crop, _ = ctx.crop(margin=0.0)
        if crop.size == 0:
            return Prediction("image_type", null_reason="face_too_small")
        small = cv2.resize(crop, (64, 64)).astype(np.int16)
        flat = (np.abs(np.diff(small, axis=1)).sum(axis=2) < 6).mean()
        p_drawing = sigmoid((float(flat) - 0.55) / 0.06)
        # различает только фото/рисунок: screenshot/render решают модели CLIP
        return Prediction.categorical("image_type", {"photo": 1 - p_drawing, "drawing": p_drawing})


def color_mode(bgr: np.ndarray) -> Prediction:
    """Цветное / чёрно-белое / тонированное (сепия, циан) — по цветности всего кадра.

    Чёрно-белое: почти нет цветности (95-й перцентиль хромы в Lab < ~6, шум JPEG
    ниже). Тонированное: цветность есть, но один оттенок на весь кадр (длина
    среднего вектора оттенка близка к 1) и она слабая. Цветной портрет крупным
    планом тоже «оранжевый» (кожа), поэтому тонированным считается только
    слабая хрома с очень узким оттенком; спорное решают модели CLIP.
    """
    if bgr is None or bgr.size == 0 or bgr.ndim != 3:
        return Prediction("color_mode", null_reason="no_image")
    h, w = bgr.shape[:2]
    k = 256.0 / max(h, w)
    small = cv2.resize(bgr, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA) \
        if k < 1 else bgr
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    light, a, b = lab[..., 0], lab[..., 1] - 128.0, lab[..., 2] - 128.0
    # в почти чёрном и почти белом хрома ненадёжна
    valid = (light > 20) & (light < 245)
    if int(valid.sum()) < 100:
        valid = np.ones_like(light, dtype=bool)
    a, b = a[valid], b[valid]
    chroma = np.hypot(a, b)
    p95 = float(np.percentile(chroma, 95))
    colored = chroma > 6.0
    if int(colored.sum()) >= 50:
        wts = chroma[colored]
        angle = np.arctan2(b[colored], a[colored])
        spread = float(np.hypot((wts * np.cos(angle)).sum(), (wts * np.sin(angle)).sum()) / wts.sum())
    else:
        spread = 1.0
    # почти без цвета; или цветных пикселей единицы и они бледные (рисунок на тонированной бумаге)
    frac = float(colored.mean())
    p_mono = max(sigmoid((6.0 - p95) / 1.5), sigmoid((0.15 - frac) / 0.03) * sigmoid((12.0 - p95) / 2.0))
    # пороги — по живой проверке (Википедия): сепия-рисунок p95 23, R 0.995; цветная
    # живопись в золотой раме p95 37, R 0.96; цветные фото p95 > 45
    p_toned = sigmoid((spread - 0.95) / 0.02) * sigmoid((28.0 - p95) / 3.0)
    return Prediction.categorical("color_mode", {
        "black_and_white": p_mono,
        "toned": (1 - p_mono) * p_toned,
        "color": (1 - p_mono) * (1 - p_toned),
    })
