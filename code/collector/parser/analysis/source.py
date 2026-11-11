"""Чтение базы коллектора — строго read-only.

Анализ никогда не пишет в ``database.sqlite`` и не накатывает её миграции:
соединение открывается URI ``file:…?mode=ro`` плюс ``PRAGMA query_only``.
Коллектор может параллельно собирать фото — WAL позволяет читать на ходу.

Единица работы — уникальное содержимое (sha256): одна картинка, найденная по
десяти URL, анализируется один раз; представитель — минимальный ``image_id``.
"""

from __future__ import annotations

import os
import sqlite3
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Optional


class CollectorUnavailableError(RuntimeError):
    """Файла базы коллектора нет или он не открывается на чтение."""


@dataclass(frozen=True)
class WorkUnit:
    sha256: str
    image_id: int
    path: str
    width: Optional[int] = None
    height: Optional[int] = None
    format: Optional[str] = None
    source_url: Optional[str] = None
    page_url: Optional[str] = None
    phash: Optional[str] = None


# SQLite: при единственном агрегате MIN() «голые» колонки берутся из той же
# строки, где достигнут минимум, — path/source_url относятся к MIN(image_id).
WORK_UNITS_SQL = """
    SELECT sha256, MIN(image_id) AS image_id, path, width, height, format,
           source_url, page_url, phash
      FROM images
     WHERE download_status IN ('downloaded', 'duplicate')
       AND path IS NOT NULL
       AND sha256 IS NOT NULL
     GROUP BY sha256
     ORDER BY image_id
"""


def readonly_uri(path: str) -> str:
    absolute = os.path.abspath(path)
    return f"file:{urllib.request.pathname2url(absolute)}?mode=ro"


def open_collector_readonly(path: str) -> sqlite3.Connection:
    """Соединение только на чтение; отсутствующий файл не создаётся."""
    if not os.path.isfile(path):
        raise CollectorUnavailableError(f"нет базы коллектора: {os.path.abspath(path)}")
    try:
        conn = sqlite3.connect(readonly_uri(path), uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        conn.execute("SELECT 1 FROM images LIMIT 1").fetchall()
    except sqlite3.Error as exc:
        raise CollectorUnavailableError(
            f"не удалось открыть базу коллектора {path} на чтение: {exc}"
        ) from exc
    return conn


def iter_work_units(conn: sqlite3.Connection) -> Iterator[WorkUnit]:
    for row in conn.execute(WORK_UNITS_SQL):
        yield _unit(row)


def work_unit_shas(conn: sqlite3.Connection) -> set[str]:
    """sha256 всех единиц работы (те же условия, что ``WORK_UNITS_SQL``) — для проверки полноты."""
    return {str(row[0]) for row in conn.execute(
        "SELECT DISTINCT sha256 FROM images WHERE download_status IN ('downloaded', 'duplicate') "
        "AND path IS NOT NULL AND sha256 IS NOT NULL")}


def _unit(row: Any) -> WorkUnit:
    return WorkUnit(
        sha256=str(row["sha256"]),
        image_id=int(row["image_id"]),
        path=str(row["path"]),
        width=row["width"],
        height=row["height"],
        format=row["format"],
        source_url=row["source_url"],
        page_url=row["page_url"],
        phash=row["phash"],
    )


def source_rows(conn: sqlite3.Connection, image_ids: Iterable[int]) -> dict[int, dict[str, Any]]:
    """source_url / page_url / path по image_id — для манифеста выгрузки."""
    ids = sorted({int(i) for i in image_ids})
    result: dict[int, dict[str, Any]] = {}
    for start in range(0, len(ids), 500):
        chunk = ids[start : start + 500]
        marks = ", ".join("?" for _ in chunk)
        for row in conn.execute(
            f"SELECT image_id, source_url, page_url, path, domain FROM images "
            f"WHERE image_id IN ({marks})",
            chunk,
        ):
            result[int(row["image_id"])] = dict(row)
    return result


def current_paths(conn: sqlite3.Connection, sha256s: Iterable[str]) -> dict[str, str]:
    """Где сейчас лежат байты: реестр image_files (схема коллектора v10+), иначе images."""
    shas = sorted({str(s) for s in sha256s if s})
    result: dict[str, str] = {}
    has_registry = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'image_files'"
    ).fetchone() is not None
    for start in range(0, len(shas), 500):
        chunk = shas[start : start + 500]
        marks = ", ".join("?" for _ in chunk)
        if has_registry:
            for row in conn.execute(
                f"SELECT sha256, path FROM image_files WHERE sha256 IN ({marks})", chunk
            ):
                result[str(row["sha256"])] = str(row["path"])
        for row in conn.execute(
            f"SELECT sha256, path FROM images WHERE sha256 IN ({marks}) AND path IS NOT NULL "
            f"AND download_status IN ('downloaded', 'duplicate') ORDER BY image_id",
            chunk,
        ):
            result.setdefault(str(row["sha256"]), str(row["path"]))
    return result


def iter_videos(conn: sqlite3.Connection) -> Iterator[tuple[str, int, str]]:
    """Скачанные видео коллектора (режим video_mode=frames): (sha256, video_id, path)."""
    has = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'videos'").fetchone()
    if not has:
        return
    for row in conn.execute(
        "SELECT sha256, MIN(video_id) AS video_id, path FROM videos GROUP BY sha256 ORDER BY video_id"
    ):
        yield row[0], int(row[1]), row[2]
