"""Общая база фото — вкладка «База фото» в «Разметке», её выгрузка и файл ``Excel/photos.xlsx``.

Строка — каждая собранная картинка (база сбора, в том числе не скачанные и ещё не разобранные),
к ней — что о ней знает анализ: статус, сколько лиц найдено, сколько годных, лучший поворот
головы среди годных. Только чтение обеих баз.

``Excel/photos.xlsx`` (рядом с ``domains.xlsx``) — копия «на всякий случай»: переписывается после
каждого прохода анализа и командой ``python -m scraper photos``, если в базе что-то поменялось или
файл тронули руками. Из файла в базы ничего не идёт.
"""

from __future__ import annotations

import csv
import hashlib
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
             "missing_file": "файла нет", "decode_error": "не читается", "source_deleted": "удалено из сбора"}


def _attach(db: Database, collector_path: str) -> bool:
    if not collector_path or not os.path.isfile(collector_path):
        return False
    try:
        db.execute("ATTACH DATABASE ? AS col", (collector_path,))
    except Exception:  # noqa: BLE001 — уже подключена
        pass
    return True


_BASE = f"""
    SELECT ci.image_id, ci.page_domain, ci.page_url, ci.page_title, ci.source_url, ci.alt_text, ci.format,
           ci.width, ci.height, ci.file_size, ci.download_status, ci.downloaded_at, ci.created_at, ci.sha256,
           ci.source_type, a.status AS a_status, a.reject_reason AS a_reason,
           (SELECT COUNT(*) FROM faces f WHERE f.sha256 = ci.sha256 AND {_REAL}) AS faces,
           (SELECT COUNT(*) FROM faces f WHERE f.sha256 = ci.sha256 AND {_GOOD}) AS good,
           (SELECT MIN(d.cone) FROM faces f JOIN face_pose_decision d ON d.face_id = f.face_id
             WHERE f.sha256 = ci.sha256 AND {_GOOD}) AS best_cone
      FROM col.images ci
      LEFT JOIN analysis_images a ON a.sha256 = ci.sha256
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
         limit: Optional[int] = 60) -> dict[str, Any]:
    """Страница таблицы (новые сверху, keyset по номеру фото) и счётчики по видам."""
    if kind not in KINDS:
        raise ValueError(f"вид {kind!r}: есть {', '.join(KINDS)}")
    if not _attach(db, collector_path):
        return {"items": [], "next": None, "counts": {}, "kinds": {k: t for k, (t, _) in KINDS.items()},
                "error": "нет базы сбора"}
    where, params = [KINDS[kind][1]], []
    if after is not None:
        where.append("p.image_id < ?")
        params.append(int(after))
    sql = f"SELECT * FROM ({_BASE}) p WHERE {' AND '.join(where)} ORDER BY p.image_id DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    items = [dict(r) for r in db.query_all(sql, params)]
    for it in items:
        it["analysis"] = analysis_text(it)
        it["download"] = DOWNLOAD_RU.get(it["download_status"], it["download_status"])
    counts = {k: int(db.query_one(f"SELECT COUNT(*) AS n FROM ({_BASE}) p WHERE {cond}")["n"]) for k, (_, cond) in KINDS.items()}
    nxt = items[-1]["image_id"] if limit is not None and len(items) == limit else None
    return {"items": items, "next": nxt, "counts": counts, "kinds": {k: t for k, (t, _) in KINDS.items()}}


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


def table_xlsx(db: Database, collector_path: str, *, kind: str = "all") -> bytes:
    """Вся выборка — файл Excel (.xlsx), первая строка — заголовки."""
    from ..dashboard.xlsx import build_xlsx

    return build_xlsx(HEAD, [_line(it) for it in rows(db, collector_path, kind=kind, limit=None)["items"]],
                      sheet_name="База фото")


FILE_NAME = "photos.xlsx"
_written: dict[str, tuple[str, float]] = {}  # путь → (отпечаток строк, mtime после записи)


def file_path() -> str:
    from ..domains_file import excel_dir

    return os.path.join(excel_dir(), FILE_NAME)


def write_file(db: Database, collector_path: str, *, path: Optional[str] = None,
               log: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
    """Переписать ``Excel/photos.xlsx``, если база поменялась или файл тронули. → {path, changed, rows}."""
    path = path or file_path()
    items = rows(db, collector_path, limit=None)["items"]
    if not items and not os.path.isfile(path):
        return {"path": path, "changed": False, "rows": 0}
    lines = [_line(it) for it in items]
    sig = hashlib.sha256(repr(lines).encode("utf-8")).hexdigest()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = None
    if _written.get(path) == (sig, mtime):
        return {"path": path, "changed": False, "rows": len(lines)}
    from ..dashboard.xlsx import build_xlsx

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(build_xlsx(HEAD, lines, sheet_name="База фото"))
    os.replace(tmp, path)
    _written[path] = (sig, os.path.getmtime(path))
    if log:
        log(f"[+] база фото: {path} ({len(lines)} строк)")
    return {"path": path, "changed": True, "rows": len(lines)}
