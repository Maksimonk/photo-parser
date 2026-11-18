"""Высота лица (D-078): от линии роста волос до низа подбородка, px исходного снимка.

Правило владельца: годно лицо, которое само (не фото) не ниже ``min_face_height_px`` (400 px) по высоте.

Как мерится:

* точки MediaPipe Face Landmarker (478): 10 — верх овала сетки, 152 — низ подбородка. Расстояние —
  в 3D (z у MediaPipe в масштабе x): наклон головы набок (roll) и кивок вверх/вниз (pitch) лицо не
  укорачивают, поворот (yaw) на средней линии лица не влияет. Замер на копии рабочей базы: при
  |pitch| > 20° проекция 10–152 в кадре короче 3D-расстояния на 8–11 %, при |pitch| < 10° — на 0–1 %;
* сетка MediaPipe кончается посреди лба, ниже линии роста волос. Где линия волос — замерено разбором
  лица (BiSeNet: граница кожа → волосы по средней линии над точкой 10) на 517 лицах анфас копии базы:
  от подбородка в ``HAIRLINE_FACTOR`` = 1,15 расстояния 152→10 (медиана 1,149, квартили 1,09–1,18; без
  чёлки — 1,157). Своя граница по разбору у каждого лица не берётся: чёлка (≈ 5 % лиц) прячет её, у
  лысых и в головных уборах (≈ 12 %) её нет — поправка одна на всех (среднее лицо);
* точек нет (MediaPipe не нашёл лицо, лицо мельче 24 px, нет весов) — рамка детекторов ×
  ``BOX_FACTOR`` = 1,05: медиана отношения «высота по точкам / высота рамки» на 2 513 лицах копии
  базы (квартили 1,01–1,09, 5–95 % — 0,96–1,17). Рамка детекторов (YuNet/SCRFD/BlazeFace, консенсус)
  идёт от подбородка почти до линии волос — потому поправка близка к 1.

Значение хранится в ``faces.face_height_px`` (``face_height_src``: ``mesh`` — по точкам, ``box`` — по
рамке, точки не нашлись). Новые лица мерятся на этапе поиска лиц (до отбора по размеру), разобранные
раньше — ``backfill`` в начале прохода анализа (до ``strict.refilter``).
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

TOP, CHIN = 10, 152  # точки MediaPipe: верх овала сетки, низ подбородка
HAIRLINE_FACTOR = 1.15  # линия волос — в 1,15 расстояния 152→10 от подбородка (разбор лица, D-078)
BOX_FACTOR = 1.05  # высота лица ≈ рамка детекторов × 1,05 (когда точек нет)
# высота по точкам вне этих долей рамки — MediaPipe ошибся (чужое лицо, сбой сетки): берётся рамка
MESH_BOX_RANGE = (0.65, 1.8)
MIN_CROP_PX = 24  # мельче MediaPipe лицо не находит
MAX_SIDE = 512  # кроп уменьшается до этого перед MediaPipe (сетка всё равно строится на 256×256)
SRC_MESH, SRC_BOX = "mesh", "box"
SOURCE_RU = {SRC_MESH: "по точкам лица", SRC_BOX: "по рамке лица"}


def from_mesh(points: np.ndarray) -> float:
    """Высота лица по точкам MediaPipe (px снимка, 478×3: x, y, z в масштабе x)."""
    p = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(p[TOP] - p[CHIN]) * HAIRLINE_FACTOR)


def from_box(box_h: float) -> float:
    """Высота лица по высоте рамки детекторов (точек нет)."""
    return float(box_h) * BOX_FACTOR


def plausible(height: float, box_h: float) -> bool:
    """Высота по точкам согласуется с рамкой (иначе MediaPipe взял не то лицо)."""
    if box_h <= 0:
        return False
    k = height / HAIRLINE_FACTOR / float(box_h)
    return MESH_BOX_RANGE[0] <= k <= MESH_BOX_RANGE[1]


class Meter:
    """MediaPipe Face Landmarker для высоты лица (свой экземпляр: этап поиска лиц идёт без зоопарка)."""

    def __init__(self, model_path: str):
        from mediapipe.tasks.python import BaseOptions, vision

        from ..quiet import quiet_native_stderr
        with quiet_native_stderr():  # служебные W0000-строки MediaPipe
            self._net = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                num_faces=4))  # в кропе с запасом бывает и сосед: берётся лицо на месте рамки

    @classmethod
    def create(cls, log: Callable[[str], None] = lambda _m: None) -> Optional["Meter"]:
        """Измеритель или None (нет весов / нет mediapipe): тогда высота — по рамке."""
        from . import models

        try:
            if not models.is_available("mp_landmarker"):
                log("[!] высота лица: нет весов MediaPipe Face Landmarker — высота по рамке лица "
                    "(скачать: python -m scraper models download mp_landmarker)")
                return None
            return cls(models.model_path("mp_landmarker"))
        except Exception as exc:  # noqa: BLE001 — нет mediapipe / не грузится: высота по рамке
            log(f"[!] высота лица: MediaPipe не загружается ({type(exc).__name__}: {exc}) — высота по рамке лица")
            return None

    def points(self, bgr: np.ndarray, box: tuple[float, float, float, float]) -> Optional[np.ndarray]:
        """Точки MediaPipe лица в рамке ``box`` (px снимка, 478×3) или None."""
        import cv2
        import mediapipe as mp

        from .pose.backends.landmark_models import pick_landmarks

        x, y, w, h = (float(v) for v in box)
        img_h, img_w = bgr.shape[:2]
        half = max(w, h)  # квадрат с запасом в половину лица (как у модели mp_landmarker)
        cx, cy = x + w / 2.0, y + h / 2.0
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        x1, y1 = int(min(img_w, cx + half)), int(min(img_h, cy + half))
        crop = bgr[y0:y1, x0:x1]
        if crop.size == 0 or min(crop.shape[:2]) < MIN_CROP_PX:
            return None
        k = min(1.0, MAX_SIDE / float(max(crop.shape[:2])))
        small = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1.0 else crop
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        result = self._net.detect(image)
        if not result.face_landmarks:
            return None
        cw, ch = crop.shape[1], crop.shape[0]
        i = pick_landmarks(result.face_landmarks, (x - x0, y - y0, w, h), cw, ch)
        if i is None:
            return None
        return np.array([[p.x * cw + x0, p.y * ch + y0, p.z * cw] for p in result.face_landmarks[i]],
                        dtype=np.float64)

    def measure(self, bgr: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, str]:
        """(высота лица, источник): по точкам или — не нашлись / не сходятся с рамкой — по рамке."""
        try:
            pts = self.points(bgr, box)
        except Exception:  # noqa: BLE001 — сбой MediaPipe на одном лице: высота по рамке
            pts = None
        if pts is not None and len(pts) > CHIN:
            height = from_mesh(pts)
            if plausible(height, box[3]):
                return height, SRC_MESH
        return from_box(box[3]), SRC_BOX


def measure_all(meter: Optional[Meter], bgr: np.ndarray, boxes: Sequence[tuple[float, float, float, float]]
                ) -> list[tuple[Optional[float], Optional[str]]]:
    """Высота каждого лица снимка; без измерителя — (None, None): мерить потом, по рамке до тех пор."""
    if meter is None:
        return [(None, None)] * len(boxes)
    return [meter.measure(bgr, box) for box in boxes]


def size_of(face_height_px: Optional[float], box_h: Optional[float]) -> Optional[float]:
    """Размер лица для отбора и показа: измеренная высота, иначе рамка × поправка."""
    if face_height_px is not None:
        return float(face_height_px)
    return from_box(float(box_h)) if box_h is not None else None


SIZE_SQL = f"COALESCE({{t}}face_height_px, {{t}}h * {BOX_FACTOR})"


def size_sql(alias: str = "f") -> str:
    """SQL-выражение размера лица (как ``size_of``) для таблицы faces с псевдонимом ``alias``."""
    return SIZE_SQL.format(t=f"{alias}." if alias else "")


def backfill(db: Any, data_dir: str, meter: Optional[Meter], *, log: Callable[[str], None] = print,
             chunk: int = 50) -> dict[str, int]:
    """Измерить высоту у лиц, разобранных до D-078 (или без измерителя): по снимку — одно чтение файла.

    Только снимки в анализе (не отбракованные целиком: склеенные копии, удалённые из сбора, «лиц нет»).
    Файл не читается — высота по рамке (источник ``box``), чтобы не пробовать каждый проход.
    """
    from .decode import decode, read_bytes, to_bgr

    stats = {"faces": 0, "mesh": 0, "box": 0, "unreadable": 0}
    if meter is None:
        return stats
    rows = db.query_all(
        "SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, a.path FROM faces f "
        "JOIN analysis_images a ON a.sha256 = f.sha256 AND a.status != 'rejected' "
        "WHERE f.face_height_px IS NULL ORDER BY f.sha256, f.face_id")
    if not rows:
        return stats
    by_image: dict[str, list[Any]] = {}
    for r in rows:
        by_image.setdefault(str(r["sha256"]), []).append(r)
    log(f"[*] высота лица (D-078): замер у {len(rows)} лиц на {len(by_image)} снимках, разобранных раньше")
    started = time.monotonic()
    pending: list[tuple[float, str, int]] = []

    def flush() -> None:
        if pending:
            with db.transaction():
                for height, src, face_id in pending:
                    db.execute("UPDATE faces SET face_height_px = ?, face_height_src = ? WHERE face_id = ?",
                               (round(height, 1), src, face_id))
            pending.clear()

    for n, (_sha, faces) in enumerate(by_image.items(), 1):
        try:
            bgr = to_bgr(decode(read_bytes(os.path.join(data_dir, faces[0]["path"] or ""))).rgb)
        except Exception:  # noqa: BLE001 — файла нет / битый: по рамке
            bgr = None
            stats["unreadable"] += len(faces)
        for r in faces:
            box = (float(r["x"] or 0), float(r["y"] or 0), float(r["w"] or 0), float(r["h"] or 0))
            height, src = meter.measure(bgr, box) if bgr is not None else (from_box(box[3]), SRC_BOX)
            pending.append((height, src, int(r["face_id"])))
            stats["faces"] += 1
            stats[src] += 1
        if n % chunk == 0:
            flush()
        if n % 500 == 0:
            log(f"[*] высота лица: {n} из {len(by_image)} снимков ({time.monotonic() - started:.0f} с)")
    flush()
    return stats


def stale_count(db: Any) -> int:
    """Сколько лиц в анализе ещё без измеренной высоты (проверка полноты)."""
    row = db.query_one("SELECT COUNT(*) AS n FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 "
                       "AND a.status != 'rejected' WHERE f.face_height_px IS NULL")
    return int(row["n"] or 0) if row else 0


def text(height: Optional[float], src: Optional[str] = None) -> str:
    """«высота лица 412 px» (+ «по рамке лица», если точек не было)."""
    if height is None:
        return ""
    out = f"высота лица {height:.0f} px"
    return out + (f" ({SOURCE_RU[src]})" if src == SRC_BOX else "")


__all__ = ["HAIRLINE_FACTOR", "BOX_FACTOR", "Meter", "from_mesh", "from_box", "measure_all", "size_of", "size_sql",
           "backfill", "stale_count", "text"]



# --- «Разбор высоты» в карточке лица (D-083): как программа мерит, точками на снимке ------------
_EXPLAIN: dict[str, Any] = {}


def explain(bgr: np.ndarray, box: tuple[float, float, float, float]) -> dict[str, Any]:
    """Что берёт код: подбородок (152), верх сетки (10), линия волос (×``HAIRLINE_FACTOR``) — px снимка.

    Нет точек или они не сходятся с рамкой — высота по рамке (``BOX_FACTOR``), рисуется рамка.
    """
    import threading

    lock = _EXPLAIN.setdefault("lock", threading.Lock())
    with lock:  # один MediaPipe на дашборд, вызовы по очереди (граф не потокобезопасен)
        if "meter" not in _EXPLAIN:
            _EXPLAIN["meter"] = Meter.create()
        meter = _EXPLAIN["meter"]
        try:
            pts = meter.points(bgr, box) if meter is not None else None
        except Exception:  # noqa: BLE001
            pts = None
    x, y, w, h = (float(v) for v in box)
    out: dict[str, Any] = {"box": [x, y, w, h], "box_factor": BOX_FACTOR, "hairline_factor": HAIRLINE_FACTOR}
    if pts is not None and len(pts) > CHIN:
        height = from_mesh(pts)
        if plausible(height, h):
            top, chin = pts[TOP][:2], pts[CHIN][:2]
            hair = chin + (top - chin) * HAIRLINE_FACTOR  # на снимке (проекция; сама высота — в 3D)
            out.update(source=SRC_MESH, height=round(height, 1), chin=[float(v) for v in chin],
                       top=[float(v) for v in top], hairline=[float(v) for v in hair],
                       mesh_3d=round(float(np.linalg.norm(pts[TOP] - pts[CHIN])), 1))
            return out
    out.update(source=SRC_BOX, height=round(from_box(h), 1))
    return out
