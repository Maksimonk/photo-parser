"""Детекторы лиц: общий протокол, YuNet (основной) и Haar (запасной).

Протокол ``FaceDetector``: ``name``, ``version`` и ``detect(bgr) -> list[Detection]``.
Любой детектор (в тестах — поддельный) подключается без правки конвейера.

Точки лица (5×2, порядок YuNet, «правый/левый» — со стороны человека на фото):
0 — правый глаз (на снимке слева), 1 — левый глаз (на снимке справа),
2 — кончик носа, 3 — правый угол рта, 4 — левый угол рта.
``NaN`` — точка неизвестна (Haar находит только глаза, и то не всегда).

Большие кадры уменьшаются до ``detect_max_side`` перед детекцией, рамки и
точки пересчитываются обратно в координаты исходника.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Protocol, Sequence

import cv2
import numpy as np

from . import models
from .config import AnalysisConfig

N_LANDMARKS = 5


@contextmanager
def quiet_opencv() -> Iterator[None]:
    """Приглушить WARN OpenCV на время создания сети.

    OpenCV 5 при загрузке ONNX печатает «Targets are not supported by the new
    graph engine» — к делу не относится и засоряет вывод CLI. Уровень
    возвращается как был.
    """
    logging_api = getattr(getattr(cv2, "utils", None), "logging", None)
    if logging_api is None:
        yield
        return
    try:
        previous = logging_api.getLogLevel()
        logging_api.setLogLevel(logging_api.LOG_LEVEL_ERROR)
    except Exception:  # noqa: BLE001 — сборка без утилит логирования
        yield
        return
    try:
        yield
    finally:
        logging_api.setLogLevel(previous)


@dataclass
class Detection:
    x: float
    y: float
    w: float
    h: float
    score: float
    landmarks: Optional[np.ndarray] = None  # 5×2 float32, NaN — неизвестная точка
    # высота лица (D-078, analysis/face_height): от линии роста волос до низа подбородка, px;
    # None — не измерена (тогда размер лица — рамка × поправка, ``face_height.from_box``)
    face_height_px: Optional[float] = None
    # высота кадра кропа лица (D-084, folders.frame_height): общая рамка детекторов + запас, 3:4, px;
    # None — не посчитана (тогда — по одной рамке лица)
    frame_height_px: Optional[float] = None

    def scaled(self, factor: float) -> "Detection":
        """Координаты, умноженные на ``factor`` (обратно к исходному размеру)."""
        points = None
        if self.landmarks is not None:
            points = (np.asarray(self.landmarks, dtype=np.float32) * factor).astype(np.float32)
        return Detection(
            x=self.x * factor,
            y=self.y * factor,
            w=self.w * factor,
            h=self.h * factor,
            score=self.score,
            landmarks=points,
            face_height_px=None if self.face_height_px is None else self.face_height_px * factor,
            frame_height_px=None if self.frame_height_px is None else self.frame_height_px * factor,
        )

    def has_full_landmarks(self) -> bool:
        if self.landmarks is None:
            return False
        points = np.asarray(self.landmarks, dtype=np.float64)
        return points.shape == (N_LANDMARKS, 2) and bool(np.all(np.isfinite(points)))

    def has_eyes(self) -> bool:
        if self.landmarks is None:
            return False
        points = np.asarray(self.landmarks, dtype=np.float64)
        return points.shape == (N_LANDMARKS, 2) and bool(np.all(np.isfinite(points[:2])))

    def landmarks_list(self) -> Optional[list[list[Optional[float]]]]:
        """Для landmarks_json: NaN → null (JSON не знает NaN)."""
        if self.landmarks is None:
            return None
        result: list[list[Optional[float]]] = []
        for x, y in np.asarray(self.landmarks, dtype=np.float64).reshape(-1, 2):
            result.append([
                round(float(x), 2) if math.isfinite(x) else None,
                round(float(y), 2) if math.isfinite(y) else None,
            ])
        return result

    def yunet_row(self) -> np.ndarray:
        """Строка формата YuNet (15 чисел) — её ждёт ``FaceRecognizerSF.alignCrop``."""
        points = np.asarray(self.landmarks, dtype=np.float32).reshape(-1)
        return np.array(
            [self.x, self.y, self.w, self.h, *points.tolist(), self.score],
            dtype=np.float32,
        )


def landmarks_from_list(data: Optional[Sequence[Sequence[Optional[float]]]]) -> Optional[np.ndarray]:
    if not data:
        return None
    points = np.full((N_LANDMARKS, 2), np.nan, dtype=np.float32)
    for index, pair in enumerate(list(data)[:N_LANDMARKS]):
        for axis in range(2):
            value = pair[axis] if pair is not None and len(pair) > axis else None
            if value is not None:
                points[index, axis] = float(value)
    return points


class FaceDetector(Protocol):
    name: str
    version: str

    def detect(self, bgr: np.ndarray) -> list[Detection]: ...


class YuNetDetector:
    """cv2.FaceDetectorYN + face_detection_yunet_2023mar.onnx."""

    name = "yunet"

    def __init__(
        self,
        model_path: str,
        *,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        self.model_path = model_path
        self.version = f"2023mar/opencv-{cv2.__version__}"
        # сеть OpenCV не потокобезопасна (setInputSize + detect): дашборд отдаёт миниатюры из
        # нескольких потоков — иначе «buf.shape() == m.shape()» в forwardGraph
        import threading

        self._lock = threading.Lock()
        with quiet_opencv():
            self._net = cv2.FaceDetectorYN.create(
                model_path, "", (320, 320), float(score_threshold), float(nms_threshold), int(top_k)
            )

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        height, width = bgr.shape[:2]
        with self._lock:
            self._net.setInputSize((int(width), int(height)))
            _, faces = self._net.detect(bgr)
        if faces is None:
            return []
        result = []
        for row in np.asarray(faces, dtype=np.float32).reshape(-1, 15):
            result.append(
                Detection(
                    x=float(row[0]),
                    y=float(row[1]),
                    w=float(row[2]),
                    h=float(row[3]),
                    score=float(row[14]),
                    landmarks=row[4:14].reshape(N_LANDMARKS, 2).copy(),
                )
            )
        return result


def _haar_file(filename: str) -> Optional[str]:
    """Каскад из поставки cv2 (cv2.data.haarcascades) или из models/."""
    candidates = []
    data = getattr(cv2, "data", None)
    base = getattr(data, "haarcascades", None)
    if base:
        candidates.append(os.path.join(base, filename))
    candidates.append(os.path.join(models.models_dir(), filename))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


class HaarDetector:
    """Запасной детектор: каскады Хаара (лицо анфас + глаза).

    Оценки уверенности у каскада нет; ``score`` — сигмоида от веса уровня
    (``detectMultiScale3``), это лишь грубый порядок. Глаза ищутся отдельным
    каскадом в верхней половине лица; нос и рот остаются неизвестны (NaN).
    В OpenCV 5 класс CascadeClassifier из основной сборки убран — тогда
    ``available()`` честно возвращает False.
    """

    name = "haar"
    FACE_CASCADE = "haarcascade_frontalface_default.xml"
    EYE_CASCADE = "haarcascade_eye.xml"

    @classmethod
    def available(cls) -> bool:
        return hasattr(cv2, "CascadeClassifier") and _haar_file(cls.FACE_CASCADE) is not None

    def __init__(self) -> None:
        if not self.available():
            raise RuntimeError("каскады Хаара недоступны в этой сборке OpenCV")
        self.version = f"opencv-{cv2.__version__}"
        self._face = cv2.CascadeClassifier(_haar_file(self.FACE_CASCADE))
        eye_path = _haar_file(self.EYE_CASCADE)
        self._eye = cv2.CascadeClassifier(eye_path) if eye_path else None

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        found = self._face.detectMultiScale3(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24), outputRejectLevels=True
        )
        boxes, _levels, weights = found
        result = []
        for index, (x, y, w, h) in enumerate(np.asarray(boxes).reshape(-1, 4)):
            weight = float(np.asarray(weights).reshape(-1)[index]) if len(weights) else 0.0
            score = 1.0 / (1.0 + math.exp(-weight / 2.0))
            result.append(
                Detection(float(x), float(y), float(w), float(h), score, self._eyes(gray, x, y, w, h))
            )
        return result

    def _eyes(self, gray: np.ndarray, x: int, y: int, w: int, h: int) -> Optional[np.ndarray]:
        if self._eye is None:
            return None
        top = gray[y : y + h // 2, x : x + w]
        eyes = self._eye.detectMultiScale(top, scaleFactor=1.1, minNeighbors=5)
        if len(eyes) < 2:
            return None
        centers = sorted(
            ((ex + ew / 2.0 + x, ey + eh / 2.0 + y) for ex, ey, ew, eh in eyes[:2]),
            key=lambda point: point[0],
        )
        points = np.full((N_LANDMARKS, 2), np.nan, dtype=np.float32)
        points[0] = centers[0]
        points[1] = centers[1]
        return points


def detect_scaled(detector: FaceDetector, bgr: np.ndarray, max_side: int) -> list[Detection]:
    """Детекция на уменьшенной копии большого кадра; результат — в исходных координатах."""
    height, width = bgr.shape[:2]
    longest = max(height, width)
    if max_side <= 0 or longest <= max_side:
        return detector.detect(bgr)
    factor = max_side / float(longest)
    small = cv2.resize(
        bgr,
        (max(1, int(round(width * factor))), max(1, int(round(height * factor)))),
        interpolation=cv2.INTER_AREA,
    )
    back = 1.0 / factor
    return [det.scaled(back) for det in detector.detect(small)]


@dataclass
class DetectorChoice:
    detector: Optional[FaceDetector]
    message: str


def create_detector(
    choice: str,
    cfg: AnalysisConfig,
    *,
    download: bool = False,
    log: Callable[[str], None] = print,
) -> DetectorChoice:
    """auto/yunet: YuNet, если веса на месте, иначе — ничего и подсказка (задания ждут).

    haar — только явно: запасной детектор без носа/рта (лица не встраиваются).
    """
    choice = (choice or "auto").lower()
    if choice not in ("auto", "yunet", "haar"):
        raise ValueError(f"неизвестный детектор: {choice}")
    if choice in ("auto", "yunet"):
        if download and not models.verify_model("yunet"):
            models.download_model("yunet", log=log, force=True)
        if models.is_available("yunet"):
            try:
                detector = YuNetDetector(
                    models.model_path("yunet"),
                    score_threshold=cfg.detect_score_floor,
                    nms_threshold=cfg.detect_nms_threshold,
                    top_k=cfg.detect_top_k,
                )
            except (cv2.error, OSError) as exc:
                # размер совпал, а файл битый: понятная ошибка вместо трейса OpenCV
                raise models.ModelError(
                    f"не удалось загрузить YuNet ({models.model_path('yunet')}): {exc}; "
                    f"перекачайте: {models.download_hint('yunet')} "
                    "(analyze --download-models перекачает при несовпадении sha256)"
                ) from exc
            return DetectorChoice(detector, f"детектор: yunet ({models.model_path('yunet')})")
        # auto без весов YuNet НЕ уходит на Хаара: у его лиц нет носа/рта, SFace их
        # не встроит, а после появления YuNet картинки уже не переразметятся (ревью).
        # Задания detect ждут в очереди; Хаар — только явным --detector haar.
        return DetectorChoice(
            None,
            f"нет весов YuNet в {models.models_dir()}: {models.download_hint('yunet')} "
            "(или analyze --download-models); детекция ждёт в очереди",
        )
    if choice == "haar" and not HaarDetector.available():
        raise models.ModelError(
            f"каскады Хаара недоступны в OpenCV {cv2.__version__} (в 5.x убраны из пакета); "
            "используйте --detector auto или yunet"
        )
    if HaarDetector.available():
        return DetectorChoice(
            HaarDetector(),
            f"детектор: haar (запасной, явно выбран); для YuNet: {models.download_hint('yunet')}",
        )
    return DetectorChoice(
        None,
        "нет ни весов YuNet, ни каскадов Хаара в этой сборке OpenCV; "
        f"скачайте модель: {models.download_hint('yunet')} "
        "(или analyze --download-models)",
    )
