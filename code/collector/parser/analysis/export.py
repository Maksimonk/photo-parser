"""Выгрузка лучших кадров персон: ``<export>/best/``.

На каждую персону с лучшим кадром:

* ``<person_id>.jpg`` — исходная картинка целиком (EXIF-поворот применён, RGB, JPEG);
* ``<person_id>_face.jpg`` — кроп лица с полями (``face_crop_margin``);
* строка в ``manifest.csv`` и ``manifest.json``: откуда кадр, рамка, все
  компоненты качества и total. Ни один исходник персоны не читается — прежние файлы
  остаются, строка прежней выгрузки — тоже, с ``stale = 1``.

``accepted_only`` (``scraper export --accepted-only``) — только годные кадры: по «Критериям
годных» владельца, если включены (D-088), иначе по правилам анализа; персоны без годного кадра
не выгружаются (без флага лучший кадр — «наименее плохой», в том числе из отбракованных).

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
import time
import uuid
from typing import Any, Callable, Optional

from .. import config as base_config
from ..activity import log as activity_log
from ..analysis_db import initialize_analysis_database
from ..db.connection import Database
from .config import AnalysisConfig, export_dir, load_config
from .decode import DecodeError, MissingFileError, load_rgb
from .source import CollectorUnavailableError, current_paths, open_collector_readonly, source_rows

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
    "export_fallback",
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
    "stale",
)

# Кандидаты на выгрузку: все не убранные лица персоны, лучший — первым, затем годные.
# Если исходник лучшего недоступен, берётся следующий (а не пропуск всей персоны);
# best_face_id = NULL на миг перекластеризации тоже не мешает.
_CANDIDATES_SQL = """
    SELECT p.person_id AS person_id, p.n_faces AS n_faces, p.best_fallback AS best_fallback,
           p.best_face_id AS best_face_id,
           f.face_id AS face_id, f.sha256 AS sha256, f.image_id AS image_id,
           f.x AS x, f.y AS y, f.w AS w, f.h AS h, f.det_score AS det_score,
           f.detector AS detector, p.embedder AS embedder, f.reject_reason AS reject_reason,
           a.path AS source_path,
           q.yaw AS yaw, q.pitch AS pitch, q.roll AS roll, q.pose_score AS pose_score,
           q.sharpness AS sharpness, q.sharpness_score AS sharpness_score,
           q.inter_eye_px AS inter_eye_px, q.resolution_score AS resolution_score,
           q.exposure_score AS exposure_score, q.eyes_open_score AS eyes_open_score,
           q.occlusion_score AS occlusion_score, q.centering_score AS centering_score,
           q.total AS total
      FROM persons AS p
      JOIN face_person AS fp ON fp.person_id = p.person_id
      JOIN faces AS f ON f.face_id = fp.face_id
      JOIN analysis_images AS a ON a.sha256 = f.sha256
      LEFT JOIN face_quality AS q ON q.face_id = f.face_id
     WHERE p.n_faces > 0
       -- лица, убранные решениями по дублям, не выгружаются (и запасным выбором тоже)
       AND f.face_id NOT IN (SELECT x.face_id FROM excluded_faces x
                              LEFT JOIN face_dup_face_decisions dd ON dd.id = x.decision_id AND x.decision = 'drop'
                             WHERE COALESCE(dd.reviewer, '') != 'auto:person')
     ORDER BY p.person_id,
              (f.face_id = p.best_face_id) DESC,
              (f.reject_reason IS NULL) DESC,
              COALESCE(q.total, -1) DESC,
              f.face_id
"""
EXPORT_LOCK = ".export.lock"
# обрывки выгрузки, убитой SIGKILL, старше этого — мусор
STALE_SECONDS = 3600.0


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


def _collector_paths(collector_db: str, sha256s: list[str]) -> dict[str, str]:
    try:
        conn = open_collector_readonly(collector_db)
    except CollectorUnavailableError:
        return {}
    try:
        return current_paths(conn, sha256s)
    finally:
        conn.close()


def _clean_leftovers(root: str) -> None:
    """Каталоги прошлых выгрузок, убитых посреди работы (SIGKILL), — убрать."""
    now = time.time()
    for name in os.listdir(root):
        if not (name.startswith(f".{BEST_DIRNAME}.tmp-") or name.startswith(f"{BEST_DIRNAME}.old-")):
            continue
        path = os.path.join(root, name)
        try:
            if now - os.path.getmtime(path) >= STALE_SECONDS or name.startswith(f"{BEST_DIRNAME}.old-"):
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            continue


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


def _load_first(candidates: list[dict[str, Any]], fresh_paths: dict[str, str], dataset_root: str):
    """Первое лицо персоны, чей исходник читается: (строка, картинка) или (None, ошибки)."""
    errors = []
    for cand in candidates:
        rel = fresh_paths.get(cand["sha256"]) or cand["source_path"] or ""
        path = os.path.join(dataset_root, rel)
        try:
            return cand, load_rgb(path), rel
        except (MissingFileError, DecodeError) as exc:
            errors.append(f"{cand['face_id']}: {type(exc).__name__}")
    return None, errors, None


def _previous_rows(target: str) -> dict[int, dict[str, Any]]:
    """Строки прошлой выгрузки по персонам (для персон, чьи исходники сейчас не читаются)."""
    try:
        with open(os.path.join(target, "manifest.json"), encoding="utf-8") as fh:
            rows = json.load(fh)
        return {int(r["person_id"]): r for r in rows if isinstance(r, dict) and r.get("person_id") is not None}
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def _export_into(cfg, root, target, by_person, fresh_paths, dataset_root, collector_path, log):
    staging = os.path.join(root, f".{BEST_DIRNAME}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    os.makedirs(staging)
    manifest: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    chosen: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    previous = _previous_rows(target)
    try:
        for person_id, candidates in sorted(by_person.items()):
            person, image, rel = _load_first(candidates, fresh_paths, dataset_root)
            if person is None:
                skipped.append({"person_id": person_id, "reason": "; ".join(image)})
                log(f"[!] export: персона {person_id}: ни один исходник не читается")
                # прошлую выгрузку этой персоны не теряем — и её строку в манифесте (stale = 1)
                copied = []
                for name in (f"{person_id}.jpg", f"{person_id}_face.jpg"):
                    old = os.path.join(target, name)
                    if os.path.isfile(old):
                        shutil.copy2(old, os.path.join(staging, name))
                        copied.append(name)
                if copied:
                    row = dict(previous.get(int(person_id)) or {
                        key: _round(candidates[0].get(key)) for key in MANIFEST_FIELDS if key in candidates[0]})
                    row.update({"person_id": person_id, "stale": 1,
                                "file": f"{person_id}.jpg" if f"{person_id}.jpg" in copied else None,
                                "face_file": f"{person_id}_face.jpg" if f"{person_id}_face.jpg" in copied else None})
                    kept.append(row)
                continue
            full_name = f"{person_id}.jpg"
            face_name = f"{person_id}_face.jpg"
            image.save(os.path.join(staging, full_name), "JPEG", quality=cfg.export_jpeg_quality)
            box = face_crop_box(
                float(person["x"]), float(person["y"]), float(person["w"]), float(person["h"]),
                image.width, image.height, cfg.face_crop_margin,
            )
            if box is not None:
                image.crop(box).save(
                    os.path.join(staging, face_name), "JPEG", quality=cfg.export_jpeg_quality
                )
            entry = {key: _round(person.get(key)) for key in MANIFEST_FIELDS if key in person}
            entry.update(
                {
                    "source_path": rel,
                    "best_fallback": int(person["best_fallback"] or 0),
                    "export_fallback": int(person["face_id"] != person["best_face_id"]),
                    "file": full_name,
                    "face_file": face_name if box is not None else None,
                    "stale": 0,
                }
            )
            chosen.append(entry)
        sources = _sources(collector_path, [int(e["image_id"]) for e in chosen if e.get("image_id")], log)
        for entry in chosen:
            source = sources.get(int(entry["image_id"])) if entry.get("image_id") else None
            entry["source_url"] = (source or {}).get("source_url")
            entry["page_url"] = (source or {}).get("page_url")
            manifest.append({key: entry.get(key) for key in MANIFEST_FIELDS})
        manifest += [{key: row.get(key) for key in MANIFEST_FIELDS} for row in kept]
        manifest.sort(key=lambda r: int(r["person_id"]))
        _write_manifest(staging, manifest)
        _swap_dirs(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest, skipped


def _accepted_faces(db: Database, cfg: AnalysisConfig, collector_path: str, log: Callable[[str], None]) -> set[int]:
    """Годные лица: вердикт «Критериев годных» (свежий — устаревший пересчитывается), иначе правила анализа."""
    from . import criteria

    if criteria.custom_good():
        try:
            criteria.refresh_if_stale(db, cfg, collector_path=collector_path)
        except Exception as exc:  # noqa: BLE001 — база занята: по прежним вердиктам
            log(f"[!] export: вердикты критериев не пересчитаны ({type(exc).__name__}) — могли устареть")
        return {int(r["face_id"]) for r in db.query_all("SELECT face_id FROM face_verdicts WHERE good = 1")}
    return {int(r["face_id"]) for r in db.query_all("SELECT face_id FROM faces WHERE reject_reason IS NULL")}


def export_best(
    cfg: Optional[AnalysisConfig] = None,
    out_dir: Optional[str] = None,
    *,
    analysis_db: Optional[str] = None,
    collector_db: Optional[str] = None,
    data_dir: Optional[str] = None,
    accepted_only: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Выгрузить лучшие кадры всех персон (``accepted_only`` — только годные кадры). Возвращает сводку."""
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
        rows = [dict(row) for row in db.query_all(_CANDIDATES_SQL)]
        if accepted_only:
            good = _accepted_faces(db, cfg, collector_path, log)
            rows = [r for r in rows if int(r["face_id"]) in good]
    finally:
        db.close()
    by_person: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_person.setdefault(int(row["person_id"]), []).append(row)
    # путь — на момент выгрузки, из коллектора (файл мог переехать после анализа)
    fresh_paths = _collector_paths(collector_path, [r["sha256"] for r in rows])
    os.makedirs(root, exist_ok=True)
    from .lock import analysis_lock

    with analysis_lock(os.path.join(root, EXPORT_LOCK)):
        _clean_leftovers(root)
        manifest, skipped = _export_into(
            cfg, root, target, by_person, fresh_paths, dataset_root, collector_path, log
        )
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
