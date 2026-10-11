"""Выгрузка лучших кадров персон: ``<export>/best/``.

На каждую персону с лучшим кадром:

* ``<person_id>.jpg`` — исходная картинка целиком (EXIF-поворот применён, RGB, JPEG);
* ``<person_id>_face.jpg`` — кроп лица с полями (``face_crop_margin``);
* строка в ``manifest.csv`` и ``manifest.json``: откуда кадр, рамка, все
  компоненты качества и total.

Атомарность: всё пишется во временный каталог рядом, затем он подменяет
``best/`` двумя переименованиями (старый → .old, новый → best). Читатель видит
либо прежний полный набор, либо новый — не смесь; устаревшие персоны (после
перекластеризации) не остаются лежать. Исходники не копируются байт-в-байт:
они перекодируются, потому что EXIF-поворот нужно «впечь» в пиксели.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import uuid
from typing import Any, Callable, Optional

from .. import config as base_config
from ..activity import log as activity_log
from ..analysis_db import initialize_analysis_database
from ..db.connection import Database
from .config import AnalysisConfig, export_dir, load_config
from .decode import DecodeError, MissingFileError, load_rgb
from .source import CollectorUnavailableError, open_collector_readonly, source_rows

BEST_DIRNAME = "best"

QUALITY_FIELDS = (
    "yaw",
    "pitch",
    "roll",
    "pose_score",
    "sharpness",
    "sharpness_score",
    "inter_eye_px",
    "resolution_score",
    "exposure_score",
    "eyes_open_score",
    "occlusion_score",
    "centering_score",
    "total",
)

MANIFEST_FIELDS = (
    "person_id",
    "face_id",
    "n_faces",
    "best_fallback",
    "reject_reason",
    "sha256",
    "image_id",
    "source_path",
    "source_url",
    "page_url",
    "file",
    "face_file",
    "x",
    "y",
    "w",
    "h",
    "det_score",
    "detector",
    "embedder",
    *QUALITY_FIELDS,
)

_BEST_SQL = """
    SELECT p.person_id AS person_id, p.n_faces AS n_faces, p.best_fallback AS best_fallback,
           f.face_id AS face_id, f.sha256 AS sha256, f.image_id AS image_id,
           f.x AS x, f.y AS y, f.w AS w, f.h AS h, f.det_score AS det_score,
           f.detector AS detector, f.embedder AS embedder, f.reject_reason AS reject_reason,
           a.path AS source_path,
           q.yaw AS yaw, q.pitch AS pitch, q.roll AS roll, q.pose_score AS pose_score,
           q.sharpness AS sharpness, q.sharpness_score AS sharpness_score,
           q.inter_eye_px AS inter_eye_px, q.resolution_score AS resolution_score,
           q.exposure_score AS exposure_score, q.eyes_open_score AS eyes_open_score,
           q.occlusion_score AS occlusion_score, q.centering_score AS centering_score,
           q.total AS total
      FROM persons AS p
      JOIN faces AS f ON f.face_id = p.best_face_id
      JOIN analysis_images AS a ON a.sha256 = f.sha256
      LEFT JOIN face_quality AS q ON q.face_id = f.face_id
     WHERE p.n_faces > 0
     ORDER BY p.person_id
"""


def face_crop_box(
    x: float, y: float, w: float, h: float, image_w: int, image_h: int, margin: float
) -> Optional[tuple[int, int, int, int]]:
    """Рамка лица с полями ``margin``·max(w, h) с каждой стороны, обрезанная кадром."""
    pad = max(0.0, margin) * max(w, h)
    x0 = max(0, int(math.floor(x - pad)))
    y0 = max(0, int(math.floor(y - pad)))
    x1 = min(image_w, int(math.ceil(x + w + pad)))
    y1 = min(image_h, int(math.ceil(y + h + pad)))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return x0, y0, x1, y1


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    return value


def _sources(collector_db: str, image_ids: list[int], log: Callable[[str], None]) -> dict[int, dict[str, Any]]:
    try:
        conn = open_collector_readonly(collector_db)
    except CollectorUnavailableError as exc:
        log(f"[!] манифест без source_url/page_url: {exc}")
        return {}
    try:
        return source_rows(conn, image_ids)
    finally:
        conn.close()


def _swap_dirs(fresh: str, target: str) -> None:
    previous = None
    if os.path.exists(target):
        previous = f"{target}.old-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        os.replace(target, previous)
    os.replace(fresh, target)
    if previous:
        shutil.rmtree(previous, ignore_errors=True)


def _write_manifest(directory: str, rows: list[dict[str, Any]]) -> None:
    with open(os.path.join(directory, "manifest.csv"), "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in MANIFEST_FIELDS})
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def export_best(
    cfg: Optional[AnalysisConfig] = None,
    out_dir: Optional[str] = None,
    *,
    analysis_db: Optional[str] = None,
    collector_db: Optional[str] = None,
    data_dir: Optional[str] = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Выгрузить лучшие кадры всех персон. Возвращает сводку."""
    cfg = cfg or load_config(warn=log)
    root = os.path.abspath(out_dir or export_dir())
    analysis_path = analysis_db or base_config.analysis_db_path()
    collector_path = collector_db or base_config.db_path()
    dataset_root = data_dir or base_config.data_dir()
    target = os.path.join(root, BEST_DIRNAME)
    if not os.path.isfile(analysis_path):
        return {"dir": target, "exported": 0, "skipped": [], "error": f"нет {analysis_path}"}
    db: Database = initialize_analysis_database(analysis_path)
    try:
        persons = [dict(row) for row in db.query_all(_BEST_SQL)]
    finally:
        db.close()
    sources = _sources(collector_path, [int(p["image_id"]) for p in persons if p["image_id"]], log)
    os.makedirs(root, exist_ok=True)
    staging = os.path.join(root, f".{BEST_DIRNAME}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    os.makedirs(staging)
    manifest: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    try:
        for person in persons:
            person_id = int(person["person_id"])
            source_file = os.path.join(dataset_root, person["source_path"] or "")
            try:
                image = load_rgb(source_file)
            except (MissingFileError, DecodeError) as exc:
                skipped.append({"person_id": person_id, "reason": f"{type(exc).__name__}: {exc}"})
                log(f"[!] export: персона {person_id}: исходник недоступен ({source_file})")
                continue
            full_name = f"{person_id}.jpg"
            face_name = f"{person_id}_face.jpg"
            image.save(os.path.join(staging, full_name), "JPEG", quality=cfg.export_jpeg_quality)
            box = face_crop_box(
                float(person["x"]),
                float(person["y"]),
                float(person["w"]),
                float(person["h"]),
                image.width,
                image.height,
                cfg.face_crop_margin,
            )
            if box is not None:
                image.crop(box).save(
                    os.path.join(staging, face_name), "JPEG", quality=cfg.export_jpeg_quality
                )
            source = sources.get(int(person["image_id"])) if person["image_id"] else None
            entry = {key: _round(person.get(key)) for key in MANIFEST_FIELDS if key in person}
            entry.update(
                {
                    "best_fallback": int(person["best_fallback"] or 0),
                    "source_url": (source or {}).get("source_url"),
                    "page_url": (source or {}).get("page_url"),
                    "file": full_name,
                    "face_file": face_name if box is not None else None,
                }
            )
            manifest.append({key: entry.get(key) for key in MANIFEST_FIELDS})
        _write_manifest(staging, manifest)
        _swap_dirs(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    log(f"[+] export: {len(manifest)} персон → {target}")
    activity_log(
        "analysis_export", target, f"персон: {len(manifest)}, пропущено: {len(skipped)}", level="ok"
    )
    return {
        "dir": target,
        "exported": len(manifest),
        "skipped": skipped,
        "manifest_csv": os.path.join(target, "manifest.csv"),
        "manifest_json": os.path.join(target, "manifest.json"),
    }
