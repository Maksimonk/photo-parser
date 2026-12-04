"""Общая база фото — вкладка «База фото» в «Разметке» и её выгрузка в CSV.

Строка — каждая собранная картинка (база сбора, в том числе не скачанные и ещё не разобранные),
к ней — что о ней знает анализ: статус, сколько лиц найдено, сколько годных, лучший поворот
головы среди годных. Только чтение обеих баз. В папке ``Excel/`` — только список доменов
(``domains.xlsx``), базы фото там нет (решение владельца).
"""

from __future__ import annotations

import csv
import io
import os
from typing import Any, Callable, Iterator, Optional

from ..db.connection import Database
from .quality import NOT_REAL_FACES

_FALSE = ", ".join(f"'{r}'" for r in sorted(NOT_REAL_FACES))
_REAL = f"COALESCE(f.reject_reason, '') NOT IN ({_FALSE})"
_GOOD = "f.reject_reason IS NULL AND f.face_id NOT IN (SELECT face_id FROM excluded_faces)"

# вид таблицы: (подпись, условие на строку выборки «p»)
KINDS = {
    "all": ("все снимки", "1 = 1"),
    "good": ("с годными лицами", "p.good > 0"),
    "faces": ("с лицами", "p.faces > 0"),
    "no_face": ("лиц нет", "p.a_status IS NOT NULL AND p.faces = 0 AND COALESCE(p.a_reason, '') IN ('', 'no_face')"),
    "pending": ("ещё не разобраны", "p.download_status IN ('downloaded', 'duplicate') AND "
                                    "(p.a_status IS NULL OR p.a_status = 'pending')"),
    "skipped": ("не скачаны / отбракованы", "p.download_status NOT IN ('downloaded', 'duplicate') OR "
                                            "(p.a_status = 'rejected' AND COALESCE(p.a_reason, '') != 'no_face')"),
}
STATUS_RU = {"pending": "ждёт анализа", "done": "разобрано", "rejected": "отбраковано"}
DOWNLOAD_RU = {"downloaded": "скачано", "duplicate": "повтор файла", "pending": "в очереди", "downloading": "качается",
               "failed": "ошибка", "skipped": "пропущено", "deleted": "удалено"}
REASON_RU = {"no_face": "лиц нет", "duplicate": "почти такой же снимок уже есть", "too_small": "слишком мелкая картинка",
             "missing_file": "файла нет", "decode_error": "не читается", "source_deleted": "удалено из сбора",
             "merged": "склеено с лучшей копией этого снимка"}


def _attach(db: Database, collector_path: str) -> bool:
    if not collector_path or not os.path.isfile(collector_path):
        return False
    try:
        db.execute("ATTACH DATABASE ? AS col", (collector_path,))
    except Exception:  # noqa: BLE001 — уже подключена
        pass
    return True


# строка сбора — худшая копия, склеенная с лучшей (D-076): deleted + duplicate_of + metadata_json.merged
_MERGED_ROW = ("({t}.download_status = 'deleted' AND {t}.duplicate_of IS NOT NULL "
               "AND json_extract({t}.metadata_json, '$.merged') IS NOT NULL)")

_BASE = f"""
    SELECT ci.image_id, ci.domain AS page_domain, ci.page_url, ci.page_title, ci.source_url,
           json_extract(ci.metadata_json, '$.page.link') AS link_url, ci.alt_text, ci.format,
           ci.width, ci.height, ci.file_size, ci.download_status, ci.downloaded_at, ci.created_at, ci.sha256,
           ci.source_type, a.status AS a_status, a.reject_reason AS a_reason,
           (SELECT COUNT(*) FROM faces f WHERE f.sha256 = ci.sha256 AND {_REAL}) AS faces,
           (SELECT COUNT(*) FROM faces f WHERE f.sha256 = ci.sha256 AND {_GOOD}) AS good,
           (SELECT MIN(d.cone) FROM faces f JOIN face_pose_decision d ON d.face_id = f.face_id
             WHERE f.sha256 = ci.sha256 AND {_GOOD}) AS best_cone,
           (SELECT COUNT(*) FROM col.images o WHERE o.sha256 = ci.sha256 AND o.image_id != ci.image_id) AS copies
      FROM col.images ci
      LEFT JOIN analysis_images a ON a.sha256 = ci.sha256
     -- один файл — одна строка (D-074): тот же снимок, найденный повторно (другой адрес, повторный
     -- проход сайта, параллельные браузеры), склеивается с первой записью; число повторов — copies
     WHERE (ci.sha256 IS NULL OR NOT EXISTS (
           SELECT 1 FROM col.images o WHERE o.sha256 = ci.sha256 AND o.image_id < ci.image_id
             AND o.download_status IS NOT 'deleted'))
       -- худшие копии снимка, склеенные с лучшей (D-076, photo_dups): показываются в её окне
       AND NOT {_MERGED_ROW.format(t='ci')}
       -- удалённые в карантин (без лиц, D-065/D-078) в базе фото не показываются
       AND ci.download_status IS NOT 'deleted'
"""


def analysis_text(row: dict[str, Any]) -> str:
    """Что показал анализ — словами."""
    if row.get("download_status") not in ("downloaded", "duplicate"):
        return "не скачано"
    status = row.get("a_status")
    if status is None:
        return "ещё не в анализе"
    if status == "rejected":
        return REASON_RU.get(row.get("a_reason") or "", row.get("a_reason") or "отбраковано")
    if status == "pending":
        return "ждёт анализа"
    if not row.get("faces"):
        return "лиц нет"
    return f"лиц {row['faces']}, годных {row['good']}"


def rows(db: Database, collector_path: str, *, kind: str = "all", after: Optional[int] = None,
         limit: Optional[int] = 60, image_id: Optional[int] = None) -> dict[str, Any]:
    """Страница таблицы (новые сверху, keyset по номеру фото) и счётчики по видам; ``image_id`` — одна строка."""
    if kind not in KINDS:
        raise ValueError(f"вид {kind!r}: есть {', '.join(KINDS)}")
    if not _attach(db, collector_path):
        return {"items": [], "next": None, "counts": {}, "kinds": {k: t for k, (t, _) in KINDS.items()},
                "error": "нет базы сбора"}
    where, params = [KINDS[kind][1]], []
    if after is not None:
        where.append("p.image_id < ?")
        params.append(int(after))
    if image_id is not None:
        where.append("p.image_id = ?")
        params.append(int(image_id))
    sql = f"SELECT * FROM ({_BASE}) p WHERE {' AND '.join(where)} ORDER BY p.image_id DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    items = [dict(r) for r in db.query_all(sql, params)]
    merged = _merged_counts(db, [it["image_id"] for it in items])
    for it in items:
        it["analysis"] = analysis_text(it)
        it["download"] = DOWNLOAD_RU.get(it["download_status"], it["download_status"])
        it["merged"] = merged.get(int(it["image_id"]), 0)
    counts = _counts(db)
    nxt = items[-1]["image_id"] if limit is not None and len(items) == limit else None
    return {"items": items, "next": nxt, "counts": counts, "kinds": {k: t for k, (t, _) in KINDS.items()}}


def _counts(db: Database) -> dict[str, int]:
    """Счётчики всех видов за один проход выборки (D-083: было по проходу на вид — 6 полных
    проходов с подзапросами на каждую строку при каждом открытии и автообновлении)."""
    cols = ", ".join(f"COALESCE(SUM(CASE WHEN {cond} THEN 1 ELSE 0 END), 0) AS \"{k}\"" for k, (_, cond) in KINDS.items())
    row = db.query_one(f"SELECT {cols} FROM ({_BASE}) p")
    return {k: int(row[k] or 0) for k in KINDS}


def _merged_counts(db: Database, image_ids: list[int]) -> dict[int, int]:
    """Сколько худших копий склеено с каждой строкой (D-076)."""
    out: dict[int, int] = {}
    for start in range(0, len(image_ids), 900):
        chunk = [int(i) for i in image_ids[start:start + 900]]
        if not chunk:
            continue
        for r in db.query_all(
                f"SELECT m.duplicate_of AS k, COUNT(*) AS n FROM col.images m WHERE m.duplicate_of IN "
                f"({','.join('?' * len(chunk))}) AND {_MERGED_ROW.format(t='m')} GROUP BY m.duplicate_of", chunk):
            out[int(r["k"])] = int(r["n"])
    return out


HEAD = ["фото №", "сайт", "страница", "заголовок страницы", "адрес картинки", "alt", "формат", "ширина", "высота",
        "байт", "скачивание", "скачано", "найдено", "анализ", "лиц", "годных лиц", "лучший поворот годного лица, °",
        "sha256"]


def _line(it: dict[str, Any]) -> list[Any]:
    return [it["image_id"], it["page_domain"] or "", it["page_url"] or "", it["page_title"] or "",
            it["source_url"], it["alt_text"] or "", it["format"] or "", it["width"] or "", it["height"] or "",
            it["file_size"] or "", it["download"], it["downloaded_at"] or "", it["created_at"],
            it["analysis"], it["faces"], it["good"],
            "" if it["best_cone"] is None else round(float(it["best_cone"]), 1), it["sha256"] or ""]


def table_csv(db: Database, collector_path: str, *, kind: str = "all") -> Iterator[bytes]:
    """Вся выборка — CSV для Excel (UTF-8 с BOM, разделитель «;»)."""
    data = rows(db, collector_path, kind=kind, limit=None)
    buf = io.StringIO()
    out = csv.writer(buf, delimiter=";")
    out.writerow(HEAD)
    yield ("﻿" + buf.getvalue()).encode("utf-8")
    for it in data["items"]:
        buf.seek(0)
        buf.truncate()
        out.writerow(_line(it))
        yield buf.getvalue().encode("utf-8")



# --- удаление снимков без лиц (вкладка «База фото» → «лиц нет»; автоматически — D-078) -------------

DELETED_DIRNAME = "deleted"  # карантин рядом с orphans/: файлы переносятся, а не стираются
MANUAL_REASON = "лиц нет — удалено из «Базы фото»"
AUTO_REASON = ("лиц нет — удалено автоматически после анализа "
               "(настройка «Автоматически удалять фотографии без лиц»)")
KEEP_KEY = "keep_no_face"  # metadata_json строки сбора: снимок возвращён из карантина — сам больше не удалять

# автоудаление (D-078) — строже вкладки «лиц нет»: анализ закончен (не «ждёт анализа», заданий
# этапов нет), файл скачан, не кадр видео, на снимке нет ручных лиц и ручных меток, снимок не
# возвращали из карантина. Лица с причинами качества (мелкое, поворот…) — лица: такие снимки не «лиц нет»
_AUTO_ONLY = f"""
    p.download_status IN ('downloaded', 'duplicate')
    AND (p.a_status = 'done' OR (p.a_status = 'rejected' AND p.a_reason = 'no_face'))
    AND COALESCE((SELECT a.source_kind FROM analysis_images a WHERE a.sha256 = p.sha256), 'image') != 'video_frame'
    AND NOT EXISTS (SELECT 1 FROM analysis_jobs j WHERE j.sha256 = p.sha256
                    AND j.status IN ('pending', 'in_progress'))
    AND NOT EXISTS (SELECT 1 FROM manual_faces m WHERE m.sha256 = p.sha256)
    AND NOT EXISTS (SELECT 1 FROM faces f WHERE f.sha256 = p.sha256 AND (f.detector = 'manual'
                    OR EXISTS (SELECT 1 FROM manual_labels l WHERE l.face_id = f.face_id)))
    AND NOT EXISTS (SELECT 1 FROM col.images o WHERE o.sha256 = p.sha256
                    AND json_extract(o.metadata_json, '$.{KEEP_KEY}') IS NOT NULL)
"""


# «лиц нет» — только перепроверенные текущим набором детекторов (F12): разобранные прежним набором ждут
# ``analyze --redetect``
_CHECKED = "(SELECT a.detector_version FROM analysis_images a WHERE a.sha256 = p.sha256) IS ?"


def auto_candidates(db: Database, collector_path: str, *, detector_version: Optional[str] = None,
                    stale: bool = False) -> list[int]:
    """Номера снимков, которые автоудаление (D-078) убрало бы сейчас.

    ``detector_version`` — текущий набор детекторов (не задан — записанный последним проходом с поиском
    лиц; прохода не было — без проверки). ``stale`` — наоборот: «лиц нет» по прежнему набору детекторов."""
    if not _attach(db, collector_path):
        return []
    if detector_version is None:
        from .redetect import checked_version

        detector_version = checked_version(db)
    where = f"{KINDS['no_face'][1]} AND {_AUTO_ONLY}"
    params: list[Any] = []
    if detector_version:
        where += f" AND {'NOT ' if stale else ''}{_CHECKED}"
        params.append(detector_version)
    elif stale:
        return []
    rows = db.query_all(f"SELECT p.image_id FROM ({_BASE}) p WHERE {where} ORDER BY p.image_id", params)
    return [int(r["image_id"]) for r in rows]


def delete_no_face(db: Database, collector_path: str, image_ids: list[int], *, data_dir: str,
                   now: float, auto: bool = False, quarantine_root: Optional[str] = None) -> dict[str, Any]:
    """Убрать выбранные снимки «лиц нет»: файлы — в карантин ``collector/deleted/<время>/``
    (со списком, что откуда), строки сбора — ``deleted`` (метаданные остаются; анализ при
    следующем проходе отметит их «удалено из сбора»).

    Берутся только снимки, которые и сейчас в виде «лиц нет» (анализ разобрал, лиц не нашёл);
    остальные номера пропускаются. ``auto`` — ещё и условия автоудаления (``_AUTO_ONLY``). Пока
    идёт сбор — отказ (в базу сбора пишет он). Вернуть — ``restore_deleted`` (``scraper restore-deleted``).
    """
    from ..locks import any_collecting

    if any_collecting():
        raise RuntimeError("идёт сбор — удалять можно, когда он закончится")
    ids = sorted({int(i) for i in image_ids})
    if not ids:
        return {"deleted": 0, "skipped": 0, "files": 0, "photos": 0}
    if not _attach(db, collector_path):
        raise RuntimeError("нет базы сбора")
    rows: list[Any] = []
    for start in range(0, len(ids), 900):
        chunk = ids[start:start + 900]
        rows += db.query_all(f"SELECT p.image_id, p.sha256 FROM ({_BASE}) p WHERE {KINDS['no_face'][1]} "
                             + (f"AND {_AUTO_ONLY} " if auto else "")
                             + f"AND p.image_id IN ({', '.join('?' * len(chunk))})", chunk)
    shas = sorted({r["sha256"] for r in rows if r["sha256"]})
    if not shas:
        return {"deleted": 0, "skipped": len(ids), "files": 0, "photos": 0}
    res = quarantine_photos(collector_path, shas, data_dir=data_dir, now=now, tag="no-face" if auto else "",
                            reason=AUTO_REASON if auto else MANUAL_REASON, quarantine_root=quarantine_root)
    return {**res, "skipped": len(ids) - len(rows)}


def quarantine_photos(collector_path: str, shas: list[str], *, data_dir: str, now: float, tag: str, reason: str,
                      quarantine_root: Optional[str] = None) -> dict[str, Any]:
    """Файлы снимков ``shas`` — в карантин ``collector/deleted/<время>[-tag]/`` (``manifest.json``: что
    откуда), строки сбора — ``deleted``. Вернуть — ``restore_deleted``. Пока идёт сбор — отказ."""
    import datetime as _dt
    import json
    import shutil

    from .. import config as base_config
    from ..db import ImageRepository
    from ..locks import any_collecting

    if any_collecting():
        raise RuntimeError("идёт сбор — удалять можно, когда он закончится")
    cdb = Database(collector_path)
    try:
        # файл один на содержимое: все строки с этим sha (повторы картинки) уходят вместе
        files: list[Any] = []
        for start in range(0, len(shas), 900):
            chunk = shas[start:start + 900]
            files += cdb.query_all(
                f"SELECT image_id, path, source_url, sha256, download_status FROM images WHERE sha256 IN "
                f"({', '.join('?' * len(chunk))}) AND path IS NOT NULL "
                "AND download_status IN ('downloaded', 'duplicate')", chunk)
        stamp = _dt.datetime.fromtimestamp(now).strftime("%Y%m%d-%H%M%S")
        root = quarantine_root or os.path.join(base_config.collector_dir(), DELETED_DIRNAME)
        quarantine = os.path.join(root, stamp + (f"-{tag}" if tag else ""))
        moved, manifest = 0, []
        for path in sorted({r["path"] for r in files}):
            src = os.path.join(data_dir, path)
            dest = os.path.join(quarantine, path)
            if os.path.isfile(src) and not os.path.exists(dest):
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.move(src, dest)
                moved += 1
            manifest.append({"path": path, "images": [{"image_id": int(r["image_id"]), "source_url": r["source_url"],
                                                       "sha256": r["sha256"], "status": r["download_status"]}
                                                      for r in files if r["path"] == path]})
        if manifest:
            os.makedirs(quarantine, exist_ok=True)
            with open(os.path.join(quarantine, "manifest.json"), "w", encoding="utf-8") as fh:
                json.dump({"deleted_at": now, "reason": reason, "files": manifest}, fh, ensure_ascii=False, indent=1)
        touched = ImageRepository(cdb).mark_files_deleted({r["path"] for r in files})
    finally:
        cdb.close()
    return {"deleted": touched, "files": moved, "photos": len(set(shas)), "quarantine": quarantine if manifest else None}


def auto_delete_no_face(db: Database, collector_path: str, *, data_dir: str, now: float,
                        quarantine_root: Optional[str] = None,
                        log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """После прохода анализа (D-078): снимки без лиц — в карантин. Идёт сбор — отложить (не ошибка).

    Журнал — строкой в журнал прохода (``analysis.log``) и в ``activity.log``."""
    from ..activity import log as activity_log

    ids = auto_candidates(db, collector_path)
    if not ids:
        return {"deleted": 0, "photos": 0, "files": 0}
    if _collecting():
        log(f"[*] фото без лиц: {len(ids)} ждут удаления — идёт сбор, удалю после него")
        return {"deferred": len(ids), "deleted": 0, "photos": 0, "files": 0}
    res = delete_no_face(db, collector_path, ids, data_dir=data_dir, now=now, auto=True,
                         quarantine_root=quarantine_root)
    if res.get("photos"):
        where = res.get("quarantine") or ""
        log(f"[+] фото без лиц: удалено автоматически {res['photos']} снимков (файлов {res['files']}, строк "
            f"сбора {res['deleted']}) → карантин {where}; вернуть: python -m scraper restore-deleted \"{where}\"")
        activity_log("photos_no_face_deleted", where,
                     f"снимков {res['photos']}, файлов {res['files']}, строк сбора {res['deleted']}", level="warn")
    return res


def restore_deleted(quarantine: str, collector_path: str, *, data_dir: str) -> dict[str, Any]:
    """Вернуть снимки из карантина «лиц нет» (``manifest.json`` с ``files``): файлы — на место, строки
    сбора — снова скачанными, с пометкой ``keep_no_face`` (автоудаление их больше не трогает). Анализ
    при следующем проходе увидит файлы и разберёт снимки заново. Пока идёт сбор — отказ."""
    import json
    import shutil


    if _collecting():
        raise RuntimeError("идёт сбор — возвращать можно, когда он закончится")
    with open(os.path.join(quarantine, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    if "files" not in manifest:
        raise ValueError("это не карантин «лиц нет»: склеенные копии фото (D-076) так не возвращаются")
    out = {"files": 0, "rows": 0, "missing": 0, "occupied": 0}
    keep = f"$.{KEEP_KEY}"
    cdb = Database(collector_path)
    try:
        for item in manifest["files"]:
            rel = item["path"]
            src, dest = os.path.join(quarantine, rel), os.path.join(data_dir, rel)
            if os.path.exists(dest):
                out["occupied"] += 1  # на месте уже другой файл — не затираем
                continue
            if not os.path.isfile(src):
                out["missing"] += 1
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.move(src, dest)
            out["files"] += 1
            with cdb.transaction():
                for im in item.get("images") or []:
                    cur = cdb.execute(
                        "UPDATE images SET download_status = ?, metadata_json = json_set(COALESCE(metadata_json, "
                        "'{}'), ?, ?) WHERE image_id = ? AND path = ? AND download_status = 'deleted'",
                        (im.get("status") or "downloaded", keep, manifest.get("deleted_at"), int(im["image_id"]), rel))
                    out["rows"] += cur.rowcount or 0
    finally:
        cdb.close()
    return out


def _collecting() -> bool:
    from ..locks import any_collecting

    return any_collecting()  # любой из сборов, в т.ч. параллельные (D-082)
