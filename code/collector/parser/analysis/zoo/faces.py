"""Детекторы и эмбеддеры зоопарка: SCRFD, MediaPipe BlazeFace, ArcFace, FaceNet.

YuNet и SFace — в ``detectors.py`` / ``embedders.py`` (первая версия анализа).
Все детекторы отдают ``Detection`` с 5 точками в порядке YuNet: глаз и угол
рта на снимке слева идут первыми (так же, как шаблон выравнивания ArcFace).
Веса открываются только явным путём из реестра — сами библиотеки в сеть не ходят.
"""

from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np

from .. import models
from ..detectors import Detection
from ..embedders import l2_normalize

# шаблон 5 точек ArcFace для кропа 112×112 (InsightFace face_align.arcface_dst)
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32,
)


def similarity_lstsq(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    """Подобие (поворот, масштаб, сдвиг) по всем точкам методом наименьших квадратов.

    Umeyama (1991) — как ``skimage.transform.SimilarityTransform``, которым выравнивает
    InsightFace. В отличие от ``cv2.estimateAffinePartial2D(LMEDS)`` результат не
    зависит от случайного выбора пары точек: почти одинаковые точки дают почти
    одинаковый кроп (с LMEDS MagFace давал одному лицу 46 и 29).
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if src.shape != dst.shape or len(src) < 2 or not np.all(np.isfinite(src)):
        return None
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    s0, d0 = src - mu_s, dst - mu_d
    var_s = (s0 ** 2).sum() / len(src)
    if var_s <= 1e-12:
        return None
    cov = d0.T @ s0 / len(src)
    u, sig, vt = np.linalg.svd(cov)
    sign = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1
    rot = u @ np.diag(sign) @ vt
    scale = float((sig * sign).sum() / var_s)
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rot
    matrix[:, 2] = mu_d - scale * rot @ mu_s
    return matrix


def align_crop(bgr: np.ndarray, landmarks: np.ndarray, size: int = 112,
               padding: float = 0.0) -> Optional[np.ndarray]:
    """Выравнивание по 5 точкам подобием на шаблон ArcFace, масштабированный под ``size``.

    ``padding`` — поле вокруг шаблона (доля его размера с каждой стороны), как у
    dlib ``get_face_chip(padding=…)``.
    """
    points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    if points.shape != (5, 2) or not np.all(np.isfinite(points)):
        return None
    base = size / (1.0 + 2.0 * padding)
    template = ARCFACE_TEMPLATE * (base / 112.0) + padding * base
    matrix, _ = cv2.estimateAffinePartial2D(points, template, method=cv2.LMEDS)
    if matrix is None:
        return None
    return cv2.warpAffine(bgr, matrix, (size, size), borderValue=0.0)


# --- детекторы ----------------------------------------------------------------


class ScrfdDetector:
    """SCRFD-10G (InsightFace buffalo_l): рамки + 5 точек."""

    name = "scrfd"

    def __init__(self, model_path: str, score_threshold: float = 0.5, input_size: int = 640):
        from insightface.model_zoo.scrfd import SCRFD

        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        from ..models import ort_session

        self._net = SCRFD(model_file=model_path, session=ort_session(model_path))
        self._net.prepare(ctx_id=-1, input_size=(input_size, input_size), det_thresh=score_threshold)
        self.version = f"det_10g/insightface-buffalo_l/in{input_size}"

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        boxes, kpss = self._net.detect(bgr, max_num=0)
        out: list[Detection] = []
        if boxes is None:
            return out
        for i, row in enumerate(boxes):
            x0, y0, x1, y1, score = (float(v) for v in row[:5])
            points = None
            if kpss is not None and len(kpss) > i:
                points = np.asarray(kpss[i], dtype=np.float32).reshape(5, 2)
            out.append(Detection(x=x0, y=y0, w=x1 - x0, h=y1 - y0, score=score, landmarks=points))
        return out


class MediaPipeDetector:
    """MediaPipe BlazeFace (ближний план): рамка + 6 точек → наши 5."""

    name = "mp_detector"

    def __init__(self, model_path: str, score_threshold: float = 0.5, *,
                 name: str = "mp_detector", version: str = "blaze_face_short_range/float16/1"):
        from mediapipe.tasks.python import BaseOptions, vision

        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            min_detection_confidence=score_threshold,
        )
        from ...quiet import quiet_native_stderr
        with quiet_native_stderr():  # служебные W0000-строки MediaPipe
            self._net = vision.FaceDetector.create_from_options(options)
        # тот же класс — и для полного диапазона (mp_detector_full): другой файл весов
        self.name = name
        self.version = version

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        import mediapipe as mp

        h, w = bgr.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        result = self._net.detect(image)
        out: list[Detection] = []
        for det in result.detections or []:
            box = det.bounding_box
            score = float(det.categories[0].score) if det.categories else 0.0
            kp = det.keypoints or []
            points = None
            if len(kp) >= 4:
                # BlazeFace: 0 — глаз, что на снимке слева, 1 — справа, 2 — нос, 3 — рот
                right_eye = (kp[0].x * w, kp[0].y * h)
                left_eye = (kp[1].x * w, kp[1].y * h)
                nose = (kp[2].x * w, kp[2].y * h)
                mouth = np.array([kp[3].x * w, kp[3].y * h])
                half = 0.35 * float(np.hypot(left_eye[0] - right_eye[0], left_eye[1] - right_eye[1]))
                points = np.array([right_eye, left_eye, nose,
                                   (mouth[0] - half, mouth[1]), (mouth[0] + half, mouth[1])],
                                  dtype=np.float32)
            out.append(Detection(x=float(box.origin_x), y=float(box.origin_y),
                                 w=float(box.width), h=float(box.height), score=score,
                                 landmarks=points))
        return out


# --- эмбеддеры ------------------------------------------------------------------


class ArcFaceEmbedder:
    """ArcFace R50 (WebFace600K, InsightFace buffalo_l): 512 чисел."""

    name = "arcface"
    dim = 512

    def __init__(self, model_path: str):
        from insightface.model_zoo.arcface_onnx import ArcFaceONNX

        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        from ..models import ort_session

        self._net = ArcFaceONNX(model_file=model_path, session=ort_session(model_path))
        self._net.prepare(ctx_id=-1)
        self.version = "w600k_r50/insightface-buffalo_l"

    def embed(self, bgr: np.ndarray, detection: Detection) -> Optional[np.ndarray]:
        if not detection.has_full_landmarks():
            return None
        aligned = align_crop(bgr, detection.landmarks, 112)
        if aligned is None:
            return None
        feature = self._net.get_feat(aligned)
        return l2_normalize(np.asarray(feature, dtype=np.float32).reshape(-1))


class FaceNetEmbedder:
    """FaceNet InceptionResnetV1 (VGGFace2, facenet-pytorch): 512 чисел, кроп 160."""

    name = "facenet"
    dim = 512

    def __init__(self) -> None:
        import torch
        from facenet_pytorch import InceptionResnetV1

        from ..config import apply_cache_env

        apply_cache_env(offline=True)
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        self._torch = torch
        self._net = InceptionResnetV1(pretrained="vggface2").eval()
        self.version = "inception_resnet_v1/vggface2/facenet-pytorch"

    def embed(self, bgr: np.ndarray, detection: Detection) -> Optional[np.ndarray]:
        if not detection.has_full_landmarks():
            return None
        aligned = align_crop(bgr, detection.landmarks, 160)
        if aligned is None:
            return None
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        tensor = self._torch.from_numpy((rgb - 127.5) / 128.0).permute(2, 0, 1).unsqueeze(0)
        with self._torch.no_grad():
            feature = self._net(tensor).numpy().reshape(-1)
        return l2_normalize(feature)


def model_file(name: str) -> str:
    return models.model_path(name)
