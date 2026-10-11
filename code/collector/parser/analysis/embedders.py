"""Эмбеддинги лиц: протокол и SFace (OpenCV Zoo).

Протокол ``FaceEmbedder``: ``name``, ``version``, ``dim`` и
``embed(bgr, detection) -> float32[dim]`` с L2-нормой 1 (или None, если
лицо не выровнять — например, нет пяти точек). Косинус двух векторов тогда —
просто скалярное произведение.

В БД вектор хранится как сырые байты float32 (little-endian): 128 чисел SFace
= 512 байт на лицо.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import cv2
import numpy as np

from . import models
from .config import AnalysisConfig
from .detectors import Detection, quiet_opencv


class FaceEmbedder(Protocol):
    name: str
    version: str
    dim: int

    def embed(self, bgr: np.ndarray, detection: Detection) -> Optional[np.ndarray]: ...


def l2_normalize(vector: np.ndarray) -> Optional[np.ndarray]:
    values = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return (values / norm).astype(np.float32)


def to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype="<f4").reshape(-1).tobytes()


def from_blob(blob: Optional[bytes], dim: Optional[int] = None) -> Optional[np.ndarray]:
    if not blob:
        return None
    vector = np.frombuffer(blob, dtype="<f4").astype(np.float32)
    if dim is not None and vector.size != int(dim):
        return None
    return vector


class SFaceEmbedder:
    """cv2.FaceRecognizerSF: alignCrop по 5 точкам YuNet → feature (128)."""

    name = "sface"
    dim = 128

    def __init__(self, model_path: str):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        self.model_path = model_path
        self.version = f"2021dec/opencv-{cv2.__version__}"
        with quiet_opencv():
            self._net = cv2.FaceRecognizerSF.create(model_path, "")

    def embed(self, bgr: np.ndarray, detection: Detection) -> Optional[np.ndarray]:
        if not detection.has_full_landmarks():
            return None
        aligned = self._net.alignCrop(bgr, detection.yunet_row())
        feature = self._net.feature(aligned)
        return l2_normalize(np.asarray(feature, dtype=np.float32))


@dataclass
class EmbedderChoice:
    embedder: Optional[FaceEmbedder]
    message: str


def create_embedder(
    cfg: AnalysisConfig,
    *,
    download: bool = False,
    log: Callable[[str], None] = print,
) -> EmbedderChoice:
    if download and not models.verify_model("sface"):
        models.download_model("sface", log=log, force=True)
    if models.is_available("sface"):
        try:
            embedder = SFaceEmbedder(models.model_path("sface"))
        except (cv2.error, OSError) as exc:
            raise models.ModelError(
                f"не удалось загрузить SFace ({models.model_path('sface')}): {exc}; "
                f"перекачайте: {models.download_hint('sface')} "
                "(analyze --download-models перекачает при несовпадении sha256)"
            ) from exc
        return EmbedderChoice(embedder, f"эмбеддер: sface ({models.model_path('sface')})")
    return EmbedderChoice(
        None,
        f"нет весов SFace в {models.models_dir()} — эмбеддинги и кластеризация "
        f"пропущены; скачайте: {models.download_hint('sface')} (или analyze --download-models)",
    )
