"""Оценщики по плотным точкам и 3D-подгонке: MediaPipe Face Mesh, InsightFace 1k3d68, 3DDFA_V2.

Предобработка и разбор выходов — те же, что у моделей зоопарка анализа
(``zoo/attributes.py``, ``zoo/ofiq.py``): одна правда на проект.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..types import PoseInput
from .base import PoseBackend, PoseFailure

# загруженные сети — одна на процесс (1k3d68 — 143 МБ; два оценщика по нему не грузят дважды)
_NETS: dict[tuple[str, str], Any] = {}


def _shared(kind: str, path: str, build) -> Any:
    key = (kind, path)
    if key not in _NETS:
        _NETS[key] = build()
    return _NETS[key]


def face_context(inp: PoseInput):
    """``FaceContext`` зоопарка для этого лица (рамка и 5 точек детектора)."""
    from ...detectors import Detection
    from ...zoo.base import FaceContext

    if "zoo_ctx" not in inp.cache:
        x, y, w, h = inp.box
        lm = None if inp.landmarks5 is None else np.asarray(inp.landmarks5, np.float32).reshape(5, 2)
        inp.cache["zoo_ctx"] = FaceContext(inp.bgr, Detection(x, y, w, h, inp.det_score, lm))
    return inp.cache["zoo_ctx"]


MP_FACES = 4  # MediaPipe ищет в кропе до стольких лиц; берётся то, что на месте целевой рамки (D-063)


def pick_landmarks(faces: Any, box: tuple[float, float, float, float], width: int, height: int) -> Optional[int]:
    """Какое из найденных MediaPipe лиц — целевое: номер в ``faces`` или None.

    ``box`` — рамка целевого лица (x, y, w, h) в пикселях кропа, точки MediaPipe — доли кропа.
    Берётся лицо с наибольшим IoU рамки его точек с целевой; центр его точек должен лежать
    внутри целевой рамки — иначе MediaPipe нашёл только соседа (None: «рядом другое лицо»).
    """
    from ...frame import _iou

    x, y, w, h = box
    best, best_iou = None, 0.0
    for i, pts in enumerate(faces or []):
        xs = [p.x * width for p in pts]
        ys = [p.y * height for p in pts]
        if not xs:
            continue
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        if not (x <= cx <= x + w and y <= cy <= y + h):
            continue
        iou = _iou((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)), box)
        if best is None or iou > best_iou:
            best, best_iou = i, iou
    return best


class MediaPipeMesh(PoseBackend):
    """MediaPipe Face Landmarker: 478 точек и матрица поворота головы (Face Mesh + геометрия)."""

    name = "mediapipe"
    family = "landmark"
    version = "face_landmarker/float16/1/matrix-v2"
    license = "Apache-2.0"
    weights = ("mp_landmarker",)
    description = "MediaPipe Face Mesh: матрица поворота из подгонки канонической 3D-модели"

    def _load(self) -> None:
        from ... import models
        from mediapipe.tasks.python import BaseOptions, vision

        path = models.model_path("mp_landmarker")

        def build():
            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=path),
                output_facial_transformation_matrixes=True, num_faces=MP_FACES)
            from ....quiet import quiet_native_stderr
            with quiet_native_stderr():  # служебные W0000-строки MediaPipe
                return vision.FaceLandmarker.create_from_options(options)

        self._net = build()  # у MediaPipe свой граф на экземпляр: не делим между потоками

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        import cv2
        import mediapipe as mp

        from ...zoo.base import rotation_to_euler

        crop, (cx0, cy0) = face_context(inp).crop(margin=0.5, square=True)
        if crop.size == 0 or min(crop.shape[:2]) < 24:
            raise PoseFailure("face_too_small")
        ch, cw = crop.shape[:2]
        inp.note(crop=[cx0, cy0, cx0 + cw, cy0 + ch], crop_text="кроп лица +50 %")
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        result = self._net.detect(image)
        if not result.facial_transformation_matrixes or not result.face_landmarks:
            raise PoseFailure("landmarker_no_face")
        # в кропе с запасом может быть и сосед: берётся лицо на месте целевой рамки (D-063)
        bx, by, bw, bh = inp.box
        i = pick_landmarks(result.face_landmarks, (bx - cx0, by - cy0, bw, bh), cw, ch)
        if i is None:
            raise PoseFailure("other_face")
        inp.note(points=[[round(cx0 + p.x * cw, 1), round(cy0 + p.y * ch, 1)] for p in result.face_landmarks[i]],
                 points_text="478 точек сетки лица MediaPipe (овал до ушей, глаза, рот); по ним подгоняется 3D-модель")
        y, p, r = rotation_to_euler(np.asarray(result.facial_transformation_matrixes[i]))
        # знаки yaw/roll — как в зоопарке; pitch — без смены знака (замер на AFLW2000: у -p знак обратный)
        return -y, p, -r, 0.85


def _insight_landmark():
    from ... import models
    from insightface.model_zoo.landmark import Landmark

    path = models.model_path("landmark3d68")

    def build():
        from ...models import ort_session

        net = Landmark(model_file=path, session=ort_session(path))
        net.prepare(ctx_id=-1)
        return net

    return _shared("insight68", path, build)


def _insight_points(net, inp: PoseInput) -> tuple[np.ndarray, Any]:
    from ...zoo.attributes import _insight_face

    face = _insight_face(face_context(inp))
    pred = np.asarray(net.get(inp.bgr, face), dtype=np.float64)
    if np.all(np.isfinite(pred[:, :2])):
        inp.note(points=[[round(float(x), 1), round(float(y), 1)] for x, y in pred[:, :2]], points_kind="68",
                 points_text="68 точек InsightFace: контур лица от уха до уха, брови, глаза, нос, рот")
    return pred, face


class Insight3D68(PoseBackend):
    """InsightFace 1k3d68: 68 точек в 3D, поза — аффинная подгонка средней 3D-модели (как в библиотеке)."""

    name = "insight3d68"
    family = "landmark"
    version = "1k3d68/affine-meanshape"
    license = "код MIT; веса InsightFace — только некоммерческие исследования"
    weights = ("landmark3d68",)
    description = "InsightFace 1k3d68: 68 точек 3D + аффинная подгонка средней модели"

    def _load(self) -> None:
        self._net = _insight_landmark()

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        _, face = _insight_points(self._net, inp)
        pose = face.get("pose")
        if pose is None:
            raise PoseFailure("no_pose")
        pitch, yaw, roll = (float(v) for v in pose)
        return -yaw, -pitch, roll, 0.8


class Insight68Pnp(PoseBackend):
    """Те же 68 точек 1k3d68 (их проекция на кадр) + solvePnP против средней 3D-модели InsightFace.

    Перспективная камера вместо аффинной: фокус ≈ большая сторона кадра, центр — в лице
    (как ``quality.camera_matrix``). Средняя модель InsightFace: x вправо, y вниз, z к
    камере → в систему OpenCV (z от камеры) переводится сменой знака z.
    """

    name = "insight68_pnp"
    family = "landmark"
    version = "1k3d68/pnp-iterative-meanshape-v2"  # v2: не сошлось — ещё попытки
    license = "код MIT; веса InsightFace — только некоммерческие исследования"
    weights = ("landmark3d68",)
    description = "InsightFace 1k3d68: 68 точек + solvePnP против средней 3D-модели"

    def _load(self) -> None:
        self._net = _insight_landmark()
        self._model = np.ascontiguousarray(np.asarray(self._net.mean_lmk, dtype=np.float64) * np.array([1.0, 1.0, -1.0]))

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        import cv2

        from ...quality import pnp_attempts

        pred, _ = _insight_points(self._net, inp)
        pts2d = np.ascontiguousarray(pred[:, :2], dtype=np.float64)
        if not np.all(np.isfinite(pts2d)):
            raise PoseFailure("no_landmarks")
        x, y, w, h = inp.box
        width, height = inp.size
        # не сошлось — ещё попытки другими методами и фокусом (pnp_attempts)
        solved = pnp_attempts(self._model, pts2d, width, height, (x + w / 2.0, y + h / 2.0),
                              cv2.SOLVEPNP_ITERATIVE, max_angle=180.0)
        if solved is None:
            raise PoseFailure("pnp_failed")
        yaw, pitch, roll = solved
        return yaw, pitch, roll, 0.8


class Ddfa(PoseBackend):
    """3DDFA_V2 (MobileNet, из архива OFIQ): 62 параметра 3DMM → поза; кроп и разбор — как в OFIQ."""

    name = "ddfa"
    family = "deep"
    version = "3ddfa_v2-mb1/ofiq-crop/v2-axes"
    license = "MIT (3DDFA_V2, OFIQ)"
    weights = ("ofiq_pose",)
    description = "3DDFA_V2 MobileNet (OFIQ): регрессия параметров 3D-модели лица"

    def _load(self) -> None:
        from ... import models
        from ...zoo.ofiq import OfiqHeadPose

        path = models.model_path("ofiq_pose")
        self._net = _shared("ofiq_pose", path, lambda: OfiqHeadPose(path))

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        x, y, w, h = inp.box  # кадр как у OFIQ (ddfa_crop): квадрат от 0.44 высоты над центром до 0.51 под ним
        top, bottom = int(y + h / 2.0 - 0.44 * h), int(y + h / 2.0 + 0.51 * h)
        left = int(x + w / 2.0 - (bottom - top) / 2.0)
        inp.note(crop=[left, top, left + bottom - top, bottom], crop_text="кроп OFIQ → 120×120, параметры 3D-модели лица")
        angles = self._net.angles(face_context(inp))
        if angles is None:
            raise PoseFailure("face_too_small")
        ofiq_yaw, ofiq_pitch, ofiq_roll = angles
        # к соглашению анализа: у этой модели оси yaw/pitch в формулах OFIQ переставлены (zoo/ofiq.py);
        # знак pitch — по замеру на AFLW2000 (у −yaw он обратный)
        return -ofiq_pitch, ofiq_yaw, -ofiq_roll, 0.8
