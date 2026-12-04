"""Модель зоопарка «видимость по зонам» (D-075): точки MediaPipe + разбор BiSeNet → ``visibility``.

Своих весов нет: те же MediaPipe Face Landmarker и BiSeNet ``parsing_r18``, что у моделей
``mp_landmarker`` и ``parsing_r18``. Когда они уже посмотрели это лицо в том же проходе, точки
и маска берутся из кэша контекста лица (``FaceContext._cache``) — второй раз модели не идут.
На старых лицах (ответы есть, нет только зон) модель считает их сама.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import cv2
import numpy as np

from .. import visibility as vis
from .base import FaceContext, Prediction

MESH_KEY = "mp_mesh"  # кэш контекста: точки MediaPipe лица (px снимка, 478×3) или причина «нет»


def mesh_points(result: Any, index: int, crop_shape: tuple[int, ...], offset: tuple[int, int]) -> np.ndarray:
    """Точки MediaPipe (доли кропа) → px снимка; z — в px шкалы x (как у MediaPipe)."""
    h, w = crop_shape[:2]
    pts = result.face_landmarks[index]
    return np.array([[p.x * w + offset[0], p.y * h + offset[1], p.z * w] for p in pts], dtype=np.float64)


class FaceZones:
    name = "face_zones"
    attributes = vis.ATTRIBUTES

    def __init__(self, mesh_path: str, parsing_path: str, occlusion_path: Optional[str] = None):
        from mediapipe.tasks.python import BaseOptions, vision

        from .attributes import FaceParsing

        self.version = f"{os.path.basename(mesh_path)}+{os.path.basename(parsing_path)}"
        # модель перекрытий OFIQ (если её веса скачаны): ловит предмет, который разбор принял за лицо
        self._occlusion = None
        if occlusion_path and os.path.isfile(occlusion_path):
            from .ofiq import OfiqOcclusion

            self._occlusion = OfiqOcclusion(occlusion_path)
            self.version += f"+{os.path.basename(occlusion_path)}"
        self.version += f"/{vis.VERSION}/pad1"  # квадратный кроп разбора у края кадра (ревью 4.12 п. 8)
        from ...quiet import quiet_native_stderr
        with quiet_native_stderr():  # служебные W0000-строки MediaPipe
            self._mesh = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=mesh_path), num_faces=4))
        # имя как у модели parsing_r18: маска из её кэша на этом лице подходит
        self._parsing = FaceParsing("parsing_r18", parsing_path)

    def points(self, ctx: FaceContext) -> tuple[Optional[np.ndarray], Optional[str]]:
        """Точки лица из кэша (их уже нашёл mp_landmarker) или своим проходом MediaPipe."""
        cached = ctx._cache.get(MESH_KEY)
        if cached is not None:
            return cached
        import mediapipe as mp

        from ..pose.backends.landmark_models import pick_landmarks

        crop, (cx0, cy0) = ctx.crop(margin=0.5, square=True)
        if crop.size == 0 or min(crop.shape[:2]) < 24:
            out: tuple[Optional[np.ndarray], Optional[str]] = (None, vis.TOO_SMALL)
        else:
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
            result = self._mesh.detect(image)
            d = ctx.detection
            i = pick_landmarks(result.face_landmarks, (d.x - cx0, d.y - cy0, d.w, d.h), crop.shape[1],
                               crop.shape[0]) if result.face_landmarks else None
            if i is None:
                out = (None, vis.NO_MESH if not result.face_landmarks else "other_face")
            else:
                out = (mesh_points(result, i, crop.shape, (cx0, cy0)), None)
        ctx._cache[MESH_KEY] = out
        return out

    def grid(self, ctx: FaceContext) -> Optional[vis.Grid]:
        crop, _ = ctx.crop(margin=0.4, square=True)
        if crop.size == 0 or min(crop.shape[:2]) < 32:
            return None
        seg, offset, _ = self._parsing.segment(ctx)
        square, _ = ctx.square_crop(margin=0.4)  # тот же квадрат, что у разбора лица
        grid = vis.Grid.from_segmentation(seg, offset, (square.shape[1], square.shape[0]))
        gh, gw = grid.labels.shape
        grid.gray = cv2.resize(cv2.cvtColor(square, cv2.COLOR_BGR2GRAY), (gw, gh), interpolation=cv2.INTER_AREA)
        grid.occ = self.occlusion(ctx, grid)
        return grid

    def occlusion(self, ctx: FaceContext, grid: vis.Grid) -> Optional[np.ndarray]:
        """Маска OFIQ (видно / закрыто) на сетке разбора: выровненный кадр 616×616 → снимок → сетка."""
        if self._occlusion is None:
            return None
        from .fiqa import _OFIQ_REF, _points
        from .faces import similarity_lstsq
        from .ofiq import _CROP, ofiq_aligned

        aligned = ofiq_aligned(ctx)
        points = _points(ctx)
        matrix = None if points is None else similarity_lstsq(points, _OFIQ_REF)
        if aligned is None or matrix is None:
            return None
        visible = self._occlusion.visible_mask(aligned).astype(np.uint8)
        known = np.full((616, 616), 2, np.uint8)  # 2 — за кадром модели
        inner = slice(_CROP, 616 - _CROP)
        known[inner, inner] = visible[inner, inner]
        inv = cv2.invertAffineTransform(np.asarray(matrix, dtype=np.float64))
        s = grid.scale
        to_grid = np.vstack([inv * s, [0, 0, 1]])[:2]
        to_grid[:, 2] -= np.array([grid.x0, grid.y0]) * s
        gh, gw = grid.labels.shape
        return cv2.warpAffine(known, to_grid, (gw, gh), flags=cv2.INTER_NEAREST, borderValue=2)

    def analyse(self, ctx: FaceContext) -> Optional[tuple[dict[str, vis.ZoneResult], vis.Head,
                                                          dict[str, np.ndarray], vis.Grid]]:
        """Полный разбор (для листа и дашборда); нет точек или кроп мал — None."""
        points, _ = self.points(ctx)
        grid = self.grid(ctx) if points is not None else None
        if points is None or grid is None:
            return None
        return vis.measure(grid, points)

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        points, reason = self.points(ctx)
        if points is None:
            return vis.null_predictions(reason or vis.NO_MESH)
        grid = self.grid(ctx)
        if grid is None:
            return vis.null_predictions(vis.TOO_SMALL)
        return vis.predictions(vis.measure(grid, points)[0])


# --- живой разбор для карточки лица (дашборд) ----------------------------------------------------

EXPLAIN_VERSION = 1


def explain(db: Any, face_id: int, cfg: Any, *, data_dir: str, cache_dir: str,
            log: Any = None) -> Optional[dict[str, Any]]:
    """Зоны лица на снимке: картинка (JPEG, data URL) и видимость по зонам — посчитано сейчас, как в
    анализе (соседние лица закрыты, D-063). Кэш на диске: тот же кадр и та же версия — без моделей.

    Нужен и для отбракованных лиц (им признаки в анализе не считаются, а посмотреть хочется:
    например №4148, микрофон у рта)."""
    import base64
    import hashlib
    import json

    from .. import isolate
    from ..decode import decode, read_bytes, to_bgr
    from ..pipeline import _detection_from_row
    from ..quality import NOT_REAL_FACES
    from . import registry

    row = db.query_one("SELECT f.*, a.path FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 "
                       "WHERE f.face_id = ?", (int(face_id),))
    if row is None:
        return None
    me = None
    if getattr(cfg, "face_isolate_models", True):
        me = isolate.image_faces(db.query_all, row["sha256"], NOT_REAL_FACES).get(int(face_id))
    hidden = sorted(o["face_id"] for o in isolate.neighbours(me, me["others"])) if me else []
    loaded = registry.load(["face_zones"], log=log or (lambda _m: None), reuse=True, flip=False)
    model = loaded.instances.get("face_zones")
    if model is None:
        return {"error": "модель видимости не загружается: " + "; ".join(loaded.skipped.values())}
    key = hashlib.sha1(json.dumps([EXPLAIN_VERSION, model.version, row["x"], row["y"], row["w"], row["h"],
                                   row["landmarks_json"], hidden]).encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, f"{int(face_id)}-{key}.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    if not row["path"]:
        return {"error": "исходный файл не найден"}
    try:
        bgr = to_bgr(decode(read_bytes(os.path.join(data_dir, row["path"]))).rgb)
    except Exception as exc:  # noqa: BLE001 — файла нет / битый
        return {"error": f"исходник не читается ({type(exc).__name__})"}
    if me is not None and hidden:
        bgr, _ = isolate.isolate(bgr, me, me["others"])
    det = _detection_from_row(row)
    got = model.analyse(FaceContext(bgr, det))
    if got is None:
        points, reason = model.points(FaceContext(bgr, det))
        return {"error": {"no_mesh": "точки лица не найдены (MediaPipe)", "other_face": "точки нашлись только у соседа",
                          "too_small": "лицо слишком мелкое"}.get(reason or "", "зоны не построить")}
    results, head, polys, grid = got
    image = vis.render(bgr, grid, results, polys, box=(det.x, det.y, det.w, det.h), size=420)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    out = vis.as_dict(results, head)
    out["image"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None
    out["version"] = model.version
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    os.replace(tmp, path)
    return out
