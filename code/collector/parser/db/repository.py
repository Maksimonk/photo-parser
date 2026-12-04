"""Repositories: all SQL for images/runs lives here, nowhere else."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Iterable, Iterator, Optional, Sequence

from .. import urls
from ..activity import log as activity_log
from .connection import SUPPORTS_RETURNING, Database, DatabaseError
from .models import (
    DEFAULT_MAX_ATTEMPTS,
    DOWNLOAD_DELETED,
    DOWNLOAD_DOWNLOADED,
    DOWNLOAD_FAILED,
    DOWNLOAD_PENDING,
    LINK_BLOCKED,
    LINK_CAPTCHA,
    LINK_DEAD,
    LINK_GONE,
    LINK_POPUP_CLOSED,
    LINK_ROBOTS,
    ImageRecord,
    utcnow,
)

# колонки, которые нельзя перетирать при повторной встрече того же URL:
# первое обнаружение и создание записи — исторические факты
_UPSERT_KEEP_ORIGINAL = frozenset({"image_id", "source_url_key", "created_at"})

# скачанный/удалённый файл нельзя «понизить» повторным 404 того же URL:
# байты на диске и решение --delete-run важнее транзитной ошибки сети
_KEEP_STATUS_SQL = (
    "CASE WHEN images.download_status IN ('downloaded','duplicate','deleted') "
    "AND excluded.download_status IN ('failed','skipped','pending','downloading') "
    "THEN images.download_status ELSE excluded.download_status END"
)
_KEEP_IF_WEAK_SQL = (
    "CASE WHEN images.download_status IN ('downloaded','duplicate','deleted') "
    "AND excluded.download_status IN ('failed','skipped','pending','downloading') "
    "THEN images.{column} ELSE excluded.{column} END"
)


def _loose_key(key: str) -> str:
    """Ключ URL без параметров: варианты одной картинки разных размеров (CDN ?w=…)."""
    return (key or "").split("?", 1)[0]


class ImageRepository:
    def __init__(self, db: Database):
        self.db = db

    # --- запись --------------------------------------------------------------

    def save(self, record: ImageRecord) -> int:
        """Вставить или обновить запись по нормализованному URL. Возвращает image_id."""
        row = self._prepare(record)
        return self._upsert(row)

    def save_many(self, records: Sequence[ImageRecord]) -> list[int]:
        """Батч в одной транзакции: один fsync на пачку, а не на строку."""
        if not records:
            return []
        ids: list[int] = []
        with self.db.transaction():
            for record in records:
                ids.append(self._upsert(self._prepare(record)))
        return ids

    def _prepare(self, record: ImageRecord) -> dict[str, Any]:
        row = record.as_row()
        source_url = urls.stored_http_url(row["source_url"])
        row["source_url"] = source_url
        row["source_url_key"] = urls.url_key(source_url)
        page_url = row.get("page_url")
        page_domain = None
        if page_url:
            page_url = urls.stored_http_url(page_url)
            row["page_url"] = page_url
            page_domain = urls.normalize_domain(page_url)
        # domain = домен страницы, а не CDN: датасет группируется по сайтам-источникам,
        # а картинки одного сайта могут лежать на десятке разных CDN (нет страницы — домен картинки)
        row.setdefault("domain", page_domain or urls.normalize_domain(source_url))
        now = utcnow()
        row["created_at"] = row.get("created_at") or now
        row["updated_at"] = now
        if row.get("download_status") == DOWNLOAD_DOWNLOADED:
            # своя копия файла: строка больше не дубликат (тот же URL мог раньше
            # отдавать чужие байты) — устаревший duplicate_of сбрасываем явно
            row["duplicate_of"] = None
        return row

    def _upsert(self, row: dict[str, Any]) -> int:
        columns = list(row)
        placeholders = ", ".join("?" for _ in columns)
        assignments = []
        for column in columns:
            if column in _UPSERT_KEEP_ORIGINAL:
                continue
            if column == "download_attempts":
                # попытки накапливаются, а не заменяются: история важнее последнего числа
                assignments.append(
                    "download_attempts=images.download_attempts + excluded.download_attempts"
                )
            elif column == "download_status":
                assignments.append(f"download_status={_KEEP_STATUS_SQL}")
            elif column == "metadata_json":
                # дописать (EXIF файла), не затирая контекст страницы из прошлых проходов
                assignments.append(
                    "metadata_json=json_patch(COALESCE(images.metadata_json, '{}'), excluded.metadata_json)"
                )
            elif column in ("error", "http_status"):
                # не затираем пустым error у уже скачанной строки
                assignments.append(f"{column}={_KEEP_IF_WEAK_SQL.format(column=column)}")
            else:
                assignments.append(f"{column}=excluded.{column}")
        updates = ", ".join(assignments)
        sql = (
            f"INSERT INTO images ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(source_url_key) DO UPDATE SET {updates}"
        )
        params = [row[c] for c in columns]
        if SUPPORTS_RETURNING:
            fetched = self.db.execute_returning(f"{sql} RETURNING image_id", params)
            if fetched:
                return int(fetched[0][0])
        self.db.execute(sql, params)
        existing = self.db.query_one(
            "SELECT image_id FROM images WHERE source_url_key = ?", (row["source_url_key"],)
        )
        return int(existing["image_id"]) if existing else 0

    # --- реестр содержимого (image_files) и вхождения на страницах ---------

    def register_file(
        self,
        *,
        sha256: str,
        path: str,
        file_size: Optional[int],
        width: Optional[int],
        height: Optional[int],
        format: Optional[str],
        phash: Optional[str] = None,
        phash_algo: Optional[str] = None,
    ) -> bool:
        """Файл с этим содержимым лежит по ``path`` (проверено вызывающим).

        Идемпотентно: повторная регистрация того же sha256 только обновляет путь
        и время проверки — например, если старый файл пропал и записан заново.
        Возвращает True, если строка реестра создана этим вызовом (мы — первый
        владелец содержимого), False — если её уже завёл кто-то раньше.
        """
        import time as _time

        existed = self.db.query_one("SELECT 1 AS x FROM image_files WHERE sha256 = ?", (sha256,))
        self.db.execute(
            """
            INSERT INTO image_files
                (sha256, path, file_size, width, height, format, phash, phash_algo,
                 first_seen_at, verified_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(sha256) DO UPDATE SET
                path = excluded.path,
                verified_at = excluded.verified_at,
                phash = COALESCE(image_files.phash, excluded.phash),
                phash_algo = COALESCE(image_files.phash_algo, excluded.phash_algo)
            """,
            (sha256, path, file_size, width, height, format, phash, phash_algo,
             utcnow(), _time.time()),
        )
        return existed is None

    def file_for_sha(self, sha256: str) -> Optional[sqlite3.Row]:
        if not sha256:
            return None
        return self.db.query_one("SELECT * FROM image_files WHERE sha256 = ?", (sha256,))

    def add_occurrence(self, image_id: int, page_url: Optional[str], run_id: Optional[int]) -> None:
        """Картинка встретилась на странице (повтор той же пары ничего не меняет)."""
        if not page_url:
            return
        key = urls.page_url_key(urls.stored_http_url(page_url))
        if not key:
            return
        import time as _time

        self.db.execute(
            "INSERT OR IGNORE INTO image_occurrences "
            "(image_id, page_key, page_url, run_id, first_seen_at) VALUES (?, ?, ?, ?, ?)",
            (image_id, key, page_url, run_id, _time.time()),
        )

    def update(self, image_id: int, **fields: Any) -> None:
        """Частичный апдейт. Пустой вызов — no-op, чтобы не плодить проверок у вызывающих."""
        if not fields:
            return
        fields["updated_at"] = fields.get("updated_at") or utcnow()
        assignments = ", ".join(f"{k} = ?" for k in fields)
        self.db.execute(
            f"UPDATE images SET {assignments} WHERE image_id = ?",
            [*fields.values(), image_id],
        )

    def fill_page_title_for_url(self, page_url: str, title: str) -> int:
        """Дописать title строкам этой страницы, где он ещё пустой."""
        title = (title or "").strip()
        if not page_url or not title:
            return 0
        cursor = self.db.execute(
            """
            UPDATE images
               SET page_title = ?, updated_at = ?
             WHERE page_url = ?
               AND (page_title IS NULL OR page_title = '')
            """,
            (title, utcnow(), page_url),
        )
        return cursor.rowcount or 0

    def fill_missing_page_titles(self) -> int:
        """Взять page_title у соседа с тем же page_url. Сами страницы не открываем."""
        cursor = self.db.execute(
            """
            UPDATE images
               SET page_title = (
                     SELECT src.page_title FROM images AS src
                      WHERE src.page_url = images.page_url
                        AND src.page_title IS NOT NULL
                        AND src.page_title != ''
                      LIMIT 1
                   ),
                   updated_at = ?
             WHERE (page_title IS NULL OR page_title = '')
               AND page_url IS NOT NULL AND page_url != ''
               AND EXISTS (
                     SELECT 1 FROM images AS src
                      WHERE src.page_url = images.page_url
                        AND src.page_title IS NOT NULL
                        AND src.page_title != ''
                   )
            """,
            (utcnow(),),
        )
        return cursor.rowcount or 0

    # --- чтение --------------------------------------------------------------

    _RECENT_COLUMNS = (
        "image_id, path, source_url, page_url, domain, download_status, "
        "width, height, file_size, format, created_at, run_id, duplicate_of, page_title, sha256"
    )

    def get(self, image_id: int) -> Optional[sqlite3.Row]:
        return self.db.query_one("SELECT * FROM images WHERE image_id = ?", (image_id,))

    def dashboard_rows(self) -> list[sqlite3.Row]:
        """Все строки для фильтра и Excel. Порядок как на дашборде."""
        # удалённые (карантин D-065/D-076/D-078) на дашборде не показываются
        return self.db.query_all(
            f"SELECT {self._RECENT_COLUMNS} FROM images WHERE download_status IS NOT 'deleted' "
            "ORDER BY image_id DESC"
        )

    def page(self, *, limit: int = 40, offset: int = 0, photos_only: bool = False) -> tuple[list[sqlite3.Row], int]:
        """Страница таблицы дашборда: свежий SELECT + общее число строк.

        ``photos_only`` — только настоящие фото с файлом («Последние фото»): без failed, skipped и т. п.
        """
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        where = ("download_status IN ('downloaded', 'duplicate') AND path IS NOT NULL" if photos_only
                 else "download_status IS NOT 'deleted'")
        total = int(self.db.query_one(f"SELECT COUNT(*) AS n FROM images WHERE {where}")["n"])
        rows = self.db.query_all(
            f"SELECT {self._RECENT_COLUMNS} FROM images WHERE {where} "
            "ORDER BY image_id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        return rows, total

    def find_by_url(self, source_url: str) -> Optional[sqlite3.Row]:
        return self.db.query_one(
            "SELECT * FROM images WHERE source_url_key = ?", (urls.url_key(source_url),)
        )

    def find_by_sha256(self, sha256: str) -> Optional[sqlite3.Row]:
        """Первая (самая ранняя) запись с таким содержимым — она считается оригиналом."""
        if not sha256:
            return None
        return self.db.query_one(
            "SELECT * FROM images WHERE sha256 = ? ORDER BY image_id LIMIT 1", (sha256,)
        )

    def find_stored_by_sha256(self, sha256: str, limit: int = 5) -> list[sqlite3.Row]:
        """Кандидаты на «файл с таким содержимым уже лежит на диске».

        Сначала строки со своей копией (``downloaded``), потом остальные:
        у ранней записи файл мог быть удалён вместе с прогоном.
        """
        if not sha256:
            return []
        return self.db.query_all(
            """
            SELECT * FROM images
             WHERE sha256 = ? AND path IS NOT NULL
               AND download_status IN ('downloaded', 'duplicate')
             ORDER BY (download_status = 'downloaded') DESC, image_id
             LIMIT ?
            """,
            (sha256, limit),
        )

    def iter_where(
        self,
        where: str,
        params: Sequence[Any] = (),
        *,
        columns: str = "image_id, path",
        batch_size: int = 500,
    ) -> Iterator[sqlite3.Row]:
        """Курсорная пагинация по image_id: не тянет таблицу в память.

        Используется пайплайнами обогащения: ``iter_where("phash IS NULL")``.
        """
        last_id = 0
        while True:
            rows = self.db.query_all(
                f"SELECT {columns} FROM images WHERE ({where}) AND image_id > ? "
                f"ORDER BY image_id LIMIT ?",
                [*params, last_id, batch_size],
            )
            if not rows:
                return
            for row in rows:
                yield row
            last_id = int(rows[-1]["image_id"])

    # --- жизненный цикл скачивания ------------------------------------------

    def mark_downloading(self, image_id: int) -> None:
        self.update(image_id, download_status="downloading")

    def mark_downloaded(self, image_id: int, **fields: Any) -> None:
        fields.setdefault("downloaded_at", utcnow())
        fields["download_status"] = DOWNLOAD_DOWNLOADED
        fields["error"] = None
        self.update(image_id, **fields)

    def mark_failed(
        self,
        image_id: int,
        *,
        http_status: Optional[int] = None,
        error: Optional[str] = None,
        status: str = DOWNLOAD_FAILED,
    ) -> None:
        """Счётчик попыток растёт, прошлая запись не удаляется — только перезаписывается error."""
        self.db.execute(
            """
            UPDATE images
               SET download_attempts = download_attempts + 1,
                   http_status = CASE
                       WHEN download_status IN ('downloaded','duplicate','deleted')
                       THEN http_status ELSE COALESCE(?, http_status) END,
                   error = CASE
                       WHEN download_status IN ('downloaded','duplicate','deleted')
                       THEN error ELSE ? END,
                   download_status = CASE
                       WHEN download_status IN ('downloaded','duplicate','deleted')
                       THEN download_status ELSE ? END,
                   updated_at = ?
             WHERE image_id = ?
            """,
            (http_status, error, status, utcnow(), image_id),
        )

    def record_failure(self, record: ImageRecord) -> int:
        """Сохранить сам факт неудачной попытки — URL остаётся в истории."""
        if record.download_status in (None, DOWNLOAD_PENDING):
            record.download_status = DOWNLOAD_FAILED
        if record.download_attempts is None:
            record.download_attempts = 1
        return self.save(record)

    # --- дедупликация --------------------------------------------------------

    def resolve_original(self, image_id: int, max_hops: int = 16) -> int:
        """Идём по цепочке duplicate_of до оригинала.

        Ограничение по числу шагов — страховка от циклов, если строки правили руками.
        """
        seen = {image_id}
        current = image_id
        for _ in range(max_hops):
            row = self.db.query_one(
                "SELECT duplicate_of FROM images WHERE image_id = ?", (current,)
            )
            parent = row["duplicate_of"] if row else None
            if not parent or parent in seen:
                return current
            seen.add(parent)
            current = int(parent)
        return current

    def mark_duplicate(
        self, image_id: int, original_id: int, *, reason: str = "duplicate"
    ) -> None:
        """Пометить копию. Ссылка всегда ведёт на корень цепочки, циклы невозможны."""
        original = self.resolve_original(original_id)
        if original == image_id:
            return
        self.update(
            image_id,
            duplicate_of=original,
            download_status="duplicate",
        )

    def iter_phash_duplicate_groups(
        self, batch_size: int = 200
    ) -> Iterator[tuple[int, list[int]]]:
        """Группы строк с одинаковым phash: (оригинал, список копий).

        Оригинал — минимальный image_id группы. Группы считает SQLite по индексу
        phash, пагинация keyset'ом по phash — таблица в память не загружается.
        """
        last = ""
        while True:
            groups = self.db.query_all(
                """
                SELECT phash FROM images
                 WHERE phash IS NOT NULL AND duplicate_of IS NULL AND phash > ?
                 GROUP BY phash HAVING COUNT(*) > 1
                 ORDER BY phash LIMIT ?
                """,
                (last, batch_size),
            )
            if not groups:
                return
            for group in groups:
                members = self.db.query_all(
                    "SELECT image_id FROM images "
                    "WHERE phash = ? AND duplicate_of IS NULL ORDER BY image_id",
                    (group["phash"],),
                )
                ids = [int(row["image_id"]) for row in members]
                if len(ids) > 1:
                    yield ids[0], ids[1:]
            last = groups[-1]["phash"]

    def update_dom_meta(self, meta_by_url: dict[str, dict[str, Any]],
                        page_url: Optional[str] = None) -> int:
        """Дописать alt/title/caption и контекст со страницы к уже сохранённым строкам.

        DOM разбирается после скролла, когда картинки давно скачаны, поэтому
        подписи приходят отдельным апдейтом. Сохраняется обычно самый крупный
        вариант (``?imwidth=2048``), а на странице показан другой (``?imwidth=640``):
        сначала точный ключ URL, затем — тот же хост и путь без параметров среди
        картинок этой страницы, если такая строка одна.
        """
        if not meta_by_url:
            return 0
        touched = 0
        now = utcnow()
        loose: dict[str, list[str]] = {}
        if page_url:
            for row in self.db.query_all(
                "SELECT source_url_key FROM images WHERE page_url = ?", (urls.stored_http_url(page_url),)
            ):
                loose.setdefault(_loose_key(row["source_url_key"]), []).append(row["source_url_key"])
        done: set[str] = set()
        with self.db.transaction():
            for url, meta in meta_by_url.items():
                key = urls.url_key(url)
                targets = [key]
                if loose:
                    same = loose.get(_loose_key(key), [])
                    if key not in same and len(same) == 1:
                        targets = [key, same[0]]
                for target in targets:
                    if target in done:
                        continue
                    cursor = self._apply_dom_meta(target, meta, now)
                    if cursor:
                        done.add(target)
                        touched += cursor
                        break
        return touched

    def _apply_dom_meta(self, key: str, meta: dict[str, Any], now: str) -> int:
        alt = meta.get("alt") or None
        title = meta.get("title") or None
        caption = meta.get("caption") or None
        context = {k: v for k, v in (meta.get("context") or {}).items() if v not in (None, "", [])}
        if not (alt or title or caption or context):
            return 0
        cursor = self.db.execute(
            """
            UPDATE images
               SET alt_text = COALESCE(alt_text, ?),
                   title = COALESCE(title, ?),
                   caption = COALESCE(caption, ?),
                   metadata_json = CASE WHEN ? IS NULL THEN metadata_json
                       ELSE json_patch(COALESCE(metadata_json, '{}'), ?) END,
                   updated_at = ?
             WHERE source_url_key = ?
            """,
            (alt, title, caption, *([json.dumps({"page": context}, ensure_ascii=False)] * 2 if context else [None, None]),
             now, key),
        )
        return cursor.rowcount or 0

    def mark_files_deleted(self, paths: Iterable[str]) -> int:
        """Файлы убраны с диска — записи остаются, статус меняется на deleted."""
        touched = 0
        now = utcnow()
        with self.db.transaction():
            for path in paths:
                cursor = self.db.execute(
                    """
                    UPDATE images
                       SET download_status = ?,
                           updated_at = ?
                     WHERE path = ?
                    """,
                    (DOWNLOAD_DELETED, now, path),
                )
                touched += cursor.rowcount or 0
        return touched

    # --- отчётность ----------------------------------------------------------

    def count(self, where: str = "1=1", params: Sequence[Any] = ()) -> int:
        row = self.db.query_one(f"SELECT COUNT(*) AS n FROM images WHERE {where}", params)
        return int(row["n"]) if row else 0

    def stats(self) -> dict[str, Any]:
        by_status = {
            row["download_status"]: row["n"]
            for row in self.db.query_all(
                "SELECT download_status, COUNT(*) AS n FROM images GROUP BY download_status"
            )
        }
        top_domains = [
            (row["domain"], row["n"])
            for row in self.db.query_all(
                # сайты по собранным фото (скачано и дубли), без удалённых и ошибок — как на главной
                "SELECT domain, COUNT(*) AS n FROM images WHERE download_status IN ('downloaded', 'duplicate') "
                "GROUP BY domain ORDER BY n DESC LIMIT 10"
            )
        ]
        return {
            "total": self.count(),
            "duplicates": self.count("duplicate_of IS NOT NULL"),
            "need_phash": self.count("phash IS NULL AND download_status = 'downloaded'"),
            "by_download_status": by_status,
            "top_domains": top_domains,
        }

    def counts_by_run(self) -> dict[int, dict[str, int]]:
        """Живые счётчики по run_id — для дашборда, пока runs.saved ещё не дописан."""
        rows = self.db.query_all(
            """
            SELECT run_id,
                   SUM(CASE WHEN download_status = 'downloaded' THEN 1 ELSE 0 END) AS saved,
                   SUM(CASE WHEN download_status = 'duplicate' THEN 1 ELSE 0 END) AS duplicates,
                   SUM(CASE WHEN download_status = 'failed' THEN 1 ELSE 0 END) AS failed
              FROM images
             WHERE run_id IS NOT NULL
             GROUP BY run_id
            """
        )
        return {
            int(row["run_id"]): {
                "saved": int(row["saved"] or 0),
                "duplicates": int(row["duplicates"] or 0),
                "failed": int(row["failed"] or 0),
            }
            for row in rows
        }


ORPHAN_REASON = "владелец процесса не найден (kill/сбой)"


def run_orphaned(row: Any, *, current_pid: Optional[int] = None) -> bool:
    """Строка ``running`` без живого владельца: процесс этого компьютера умер или (другой
    компьютер, общий диск) heartbeat старше часа. Только проверка — база не меняется."""
    import os
    import socket

    get = row.get if isinstance(row, dict) else (lambda k: row[k] if k in row.keys() else None)
    if get("status") != "running":
        return False
    pid, row_host, beat = get("pid"), get("host"), get("heartbeat_at")
    if row_host and row_host != socket.gethostname():
        return beat is None or _now() - float(beat) >= 3600
    # свой pid — тоже «без владельца»: этот процесс строку не ведёт (она от прежнего с тем же pid)
    current_pid = os.getpid() if current_pid is None else current_pid
    return not (pid and int(pid) != current_pid and _pid_alive(int(pid)))


def effective_run(row: dict) -> dict:
    """Для показа (дашборд, ``status``): оборванный прогон, ещё записанный как ``running``, —
    ``interrupted`` с причиной. Записывает это в базу ``reconcile_stale`` при следующем сборе."""
    # владелец неизвестен (старая строка без pid/heartbeat) — не гадаем, показываем как есть
    if (row.get("pid") or row.get("heartbeat_at")) and run_orphaned(row):
        row = {**row, "status": "interrupted",
               "stop_reason": row.get("stop_reason") or f"{ORPHAN_REASON}; в базе пока running"}
    return row


def _pid_alive(pid: int) -> bool:
    import os

    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunRepository:
    def __init__(self, db: Database):
        self.db = db

    def ensure(
        self,
        run_id: int,
        *,
        all_dir: Optional[str] = None,
        started_at: Optional[str] = None,
    ) -> int:
        """Создать строку прогона, если её ещё нет.

        images.run_id — внешний ключ, поэтому запись прогона должна существовать
        до первой картинки; повторный вызов ничего не меняет.
        """
        self.db.execute(
            """
            INSERT INTO runs (run_id, status, all_dir, started_at)
            VALUES (?, 'running', ?, ?)
            ON CONFLICT(run_id) DO NOTHING
            """,
            (run_id, all_dir, started_at or utcnow()),
        )
        return run_id

    def start(
        self,
        run_id: int,
        *,
        url: str,
        all_dir: str,
        parser_version: str,
        started_at: Optional[str] = None,
        config_json: Optional[str] = None,
    ) -> int:
        """Прогон начался: владелец (pid/host) и heartbeat — для сверки после kill -9."""
        import os
        import socket

        self.db.execute(
            """
            INSERT INTO runs (run_id, status, url, all_dir, parser_version, started_at,
                              pid, host, heartbeat_at, config_json)
            VALUES (?, 'running', ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status = 'running', url = excluded.url,
                all_dir = excluded.all_dir, parser_version = excluded.parser_version,
                started_at = excluded.started_at, pid = excluded.pid, host = excluded.host,
                heartbeat_at = excluded.heartbeat_at, config_json = excluded.config_json
            """,
            (run_id, url, all_dir, parser_version, started_at or utcnow(),
             os.getpid(), socket.gethostname(), _now(), config_json),
        )
        activity_log("run_start", url, f"run_id={run_id}", level="ok")
        return run_id

    def allocate(self, *, all_dir: Optional[str] = None, started_at: Optional[str] = None) -> int:
        """Новый run_id без гонки: MAX+1 и вставка в одной транзакции BEGIN IMMEDIATE.

        Нужен воркерам, которые стартуют одновременно (MAX+1 «на глаз» дал бы обоим
        один и тот же номер).
        """
        with self.db.transaction():
            row = self.db.query_one("SELECT COALESCE(MAX(run_id), 0) + 1 AS n FROM runs")
            run_id = int(row["n"])
            self.db.execute(
                "INSERT INTO runs (run_id, status, all_dir, started_at) VALUES (?, 'running', ?, ?)",
                (run_id, all_dir, started_at or utcnow()),
            )
        return run_id

    def heartbeat(self, run_id: int, stats_json: Optional[str] = None) -> None:
        self.db.execute(
            "UPDATE runs SET heartbeat_at = ?, stats_json = COALESCE(?, stats_json) "
            "WHERE run_id = ? AND status = 'running'",
            (_now(), stats_json, run_id),
        )

    def reconcile_stale(self, *, current_run: Optional[int] = None) -> list[int]:
        """``running`` без живого владельца → ``interrupted``, счётчики — по images.

        Вызывается под блокировкой сборщика: живой владелец может быть только сам
        текущий процесс. Строки с другого хоста трогаем, только если heartbeat
        старше часа (общий диск между машинами).
        """
        stale: list[int] = []
        for row in self.db.query_all("SELECT * FROM runs WHERE status = 'running'"):
            run_id = int(row["run_id"])
            if current_run is not None and run_id == current_run:
                continue
            if run_orphaned(row):
                stale.append(run_id)
        for run_id in stale:
            counts = self.db.query_one(
                """
                SELECT SUM(download_status = 'downloaded') AS saved,
                       SUM(download_status = 'duplicate') AS dups,
                       SUM(download_status = 'failed') AS failed
                  FROM images WHERE run_id = ?
                """,
                (run_id,),
            )
            self.db.execute(
                """
                UPDATE runs
                   SET status = 'interrupted', finished_at = COALESCE(finished_at, ?),
                       stop_reason = COALESCE(stop_reason, ?),
                       saved = ?, skipped_duplicates = ?, capture_errors = ?
                 WHERE run_id = ?
                """,
                (utcnow(), ORPHAN_REASON, int(counts["saved"] or 0), int(counts["dups"] or 0),
                 int(counts["failed"] or 0), run_id),
            )
            activity_log("run_interrupted", f"run_id={run_id}", "сверка после рестарта", level="warn")
        return stale

    def update_progress(
        self,
        run_id: int,
        *,
        saved: int,
        skipped_duplicates: int,
        skipped_empty: int,
        capture_errors: int,
    ) -> None:
        """Промежуточные счётчики, пока прогон running. finished_at не трогаем."""
        self.db.execute(
            """
            UPDATE runs
               SET saved = ?, skipped_duplicates = ?, skipped_empty = ?,
                   capture_errors = ?, heartbeat_at = ?
             WHERE run_id = ? AND status = 'running'
            """,
            (saved, skipped_duplicates, skipped_empty, capture_errors, _now(), run_id),
        )

    def finish(
        self,
        run_id: int,
        *,
        saved: int,
        skipped_duplicates: int,
        skipped_empty: int,
        capture_errors: int,
        status: str = "finished",
        stop_reason: Optional[str] = None,
        stats_json: Optional[str] = None,
    ) -> None:
        self.db.execute(
            """
            UPDATE runs
               SET status = ?, finished_at = ?, saved = ?, skipped_duplicates = ?,
                   skipped_empty = ?, capture_errors = ?, heartbeat_at = ?,
                   stop_reason = COALESCE(?, stop_reason),
                   stats_json = COALESCE(?, stats_json)
             WHERE run_id = ?
            """,
            (
                status,
                utcnow(),
                saved,
                skipped_duplicates,
                skipped_empty,
                capture_errors,
                _now(),
                stop_reason,
                stats_json,
                run_id,
            ),
        )
        activity_log(
            "run_finish",
            f"run_id={run_id}",
            f"status={status} saved={saved} dups={skipped_duplicates} "
            f"empty={skipped_empty} errors={capture_errors}",
            level="ok" if status == "finished" else "warn",
        )

    def active_batch_ids(self) -> set[int]:
        """Пачки ``--only-given`` сборов, которые идут прямо сейчас (D-102): ``running`` с живым
        владельцем и ``batch_id`` в ``config_json``. Их ссылки досбор чужой пачки не забирает."""
        out: set[int] = set()
        for row in self.db.query_all(
                "SELECT run_id, status, pid, host, heartbeat_at, config_json FROM runs WHERE status = 'running'"):
            if run_orphaned(row):
                continue
            try:
                batch = json.loads(row["config_json"] or "{}").get("batch_id")
            except (ValueError, AttributeError):
                continue
            if batch is not None:
                try:
                    out.add(int(batch))
                except (TypeError, ValueError):
                    pass
        return out

    def max_run_id(self) -> int:
        row = self.db.query_one("SELECT COALESCE(MAX(run_id), 0) AS n FROM runs")
        return int(row["n"]) if row else 0

    def mark_deleted(self, run_id: int) -> None:
        self.db.execute("UPDATE runs SET status = 'deleted' WHERE run_id = ?", (run_id,))

    def get(self, run_id: int) -> Optional[sqlite3.Row]:
        return self.db.query_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))

    def dashboard_rows(self) -> list[sqlite3.Row]:
        return self.db.query_all("SELECT * FROM runs ORDER BY run_id DESC")

    def recent(self, limit: int = 20) -> list[sqlite3.Row]:
        limit = max(1, min(int(limit), 200))
        return self.db.query_all(
            "SELECT * FROM runs ORDER BY run_id DESC LIMIT ?",
            (limit,),
        )


# Что считается «ещё нужно разобрать». Параметр — текущее время (epoch).
# parsing с живой арендой — в работе у другого исполнителя, его не трогаем;
# parsing без аренды (старые строки, kill -9) или с просроченной — снова в очередь.
QUEUE_PREDICATE_SQL = (
    "(status IS NULL"
    " OR (status = 'parsing' AND (lease_expires_at IS NULL OR lease_expires_at < ?))"
    " OR (status IN ('failed', 'captcha') AND (next_retry_at IS NULL OR next_retry_at <= ?)))"
)
# домены на паузе (429/503/капча): их ссылки ждут, пока не истечёт backoff_until
_DOMAIN_READY_SQL = (
    "(domain IS NULL OR domain NOT IN "
    "(SELECT domain FROM sites WHERE backoff_until IS NOT NULL AND backoff_until > ?))"
)
# Досбор сайтов (D-102): какие ссылки ещё ждут разбора и могут перейти в новую пачку --only-given.
# Как QUEUE_PREDICATE_SQL, но failed/captcha — и с ещё не наступившим сроком повтора: в пачке они
# дождутся срока (сам выбор страниц срок по-прежнему соблюдает). Параметр — текущее время (epoch).
ADOPTABLE_SQL = (
    "(status IS NULL"
    " OR (status = 'parsing' AND (lease_expires_at IS NULL OR lease_expires_at < ?))"
    " OR status IN ('failed', 'captcha'))"
)
# столько значений в одном IN (…): предел переменных SQLite старых версий — 999
SQL_CHUNK = 500
MAX_BACKOFF_SECONDS = 6 * 3600
# mark_parsing: на домене уже столько страниц в работе у соседей, сколько разрешено (--per-site)
DOMAIN_FULL = -1
MAX_PER_SITE = 64  # больше 8 — с предупреждением (D-082)


def domain_has_room_sql(column: str = "domain") -> str:
    """Условие «на домене ещё есть место»: страниц в работе у других живых аренд меньше
    разрешённого. Предел — ``--per-site``, но 1, если на домене с начала прогона был 429/503/
    капча (``sites.solo_since``). Параметры: владелец, сейчас, начало прогона, per_site."""
    return (
        f"({column} IS NULL OR {column} NOT IN (SELECT b.domain FROM links b"
        " WHERE b.status = 'parsing' AND b.lease_owner IS NOT ? AND b.lease_expires_at >= ?"
        " AND b.domain IS NOT NULL GROUP BY b.domain HAVING COUNT(*) >= (CASE WHEN EXISTS"
        " (SELECT 1 FROM sites s WHERE s.domain = b.domain AND s.solo_since IS NOT NULL"
        " AND s.solo_since >= ?) THEN 1 ELSE ? END)))"
    )


# Очередь доменов (D-101): домен «отдохнул», если его последняя страница начата не меньше стольких
# секунд назад; кандидатов на один выбор — столько (остальные домены ждут следующего)
ROTATION_REST_SECONDS = 30.0
ROTATION_CANDIDATES = 8


def rotation_order(candidates: Sequence[dict], now: float, *, rng: Any = None) -> list[str]:
    """Домены-кандидаты в порядке выбора: ``domain``, ``busy`` (страниц у соседей), ``min_depth``,
    ``last_at`` (начало последней страницы, 0 — не было).

    Сначала без соседей; среди отдохнувших — с самой неглубокой страницей, при равенстве случайно;
    неотдохнувшие — после них, кого дольше не было — раньше.
    """
    import random

    rng = rng or random

    def key(c: dict) -> tuple:
        last = float(c.get("last_at") or 0.0)
        rested = now - last >= ROTATION_REST_SECONDS
        return (int(c.get("busy") or 0), 0 if rested else 1,
                int(c.get("min_depth") or 0) if rested else 0, 0.0 if rested else last, rng.random())

    return [c["domain"] for c in sorted(candidates, key=key)]


def _url_rules_fingerprint() -> str:
    """Отпечаток правил очистки адресов (модуль ``urls``): поменялись — проверить все ссылки заново."""
    import hashlib

    try:
        with open(urls.__file__, "rb") as fh:
            return hashlib.sha1(fh.read()).hexdigest()[:12]
    except OSError:
        return "unknown"


def owner_alive(owner: Optional[str]) -> bool:
    """Владелец аренды ``host:pid`` жив? Чужой хост считаем живым (не знаем)."""
    import os
    import socket

    if not owner or ":" not in owner:
        return False
    host, _, pid = owner.rpartition(":")
    if host != socket.gethostname():
        return True
    try:
        pid_value = int(pid)
    except ValueError:
        return False
    if pid_value == os.getpid():
        return True
    try:
        os.kill(pid_value, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def backoff_delay(attempts: int, base: float, *, rng: Any = None) -> float:
    """Экспоненциальная задержка с джиттером ±20 %: base · 2^(attempts-1), потолок 6 ч."""
    import random

    rng = rng or random
    delay = base * (2 ** max(0, attempts - 1))
    delay = min(delay, MAX_BACKOFF_SECONDS)
    return delay * rng.uniform(0.8, 1.2)


def _now() -> float:
    import time

    return time.time()


class LinkRepository:
    """Очередь страниц.

    Статусы: NULL (в очереди) / parsing (в работе, с арендой) / parsed /
    failed (повтор в следующем запуске или после next_retry_at) / dead (исчерпаны
    попытки подряд) / gone (404/410) / captcha (антибот, повтор после бэкоффа) /
    robots (запрещено robots.txt) / blocked / popup_closed.
    """

    def __init__(self, db: Database):
        self.db = db

    def max_link_id(self) -> int:
        row = self.db.query_one("SELECT COALESCE(MAX(link_id), 0) AS n FROM links")
        return int(row["n"]) if row else 0

    def next_link_id(self) -> int:
        """Как у фото и прогонов: максимальный существующий + 1, пропуски не заполняются."""
        return self.max_link_id() + 1

    @staticmethod
    def _stored_page(url: str, source_url: Optional[str] = None) -> tuple[str, str, str]:
        """(url без меток, url_key, source_url). source_url чистим, только если это http(s)."""
        stored = urls.stored_http_url(url)
        key = urls.page_url_key(stored)
        source = source_url or stored
        if source.startswith(("http://", "https://", "//")):
            source = urls.stored_http_url(source)
        return stored, key, source

    SANITIZE_META_KEY = "urls_sanitized"

    def sanitize_stored_urls(self) -> int:
        """Убрать tracking из уже лежащих ``url`` / ``source_url``. ``url_key`` не меняется.

        Раньше — на каждом старте вкладки весь проход по таблице внутри записи (0.4 с на 36 тыс.
        ссылок, 6 с на 436 тыс.): 16 вкладок × N сборов ждали друг друга и ловили «database is
        locked». Теперь чтение — без записи; запись — только изменённых строк, коротко; уже
        проверенные ссылки (до ``link_id`` из отметки при тех же правилах) не перечитываются.
        """
        fingerprint = _url_rules_fingerprint()
        top_row = self.db.query_one("SELECT COALESCE(MAX(link_id), 0) AS n FROM links")
        top = int(top_row["n"]) if top_row else 0
        since = 0
        try:
            mark = self.db.query_one("SELECT value FROM collector_meta WHERE key = ?",
                                     (self.SANITIZE_META_KEY,))
        except DatabaseError:
            mark = None  # старая схема без collector_meta — проверяем всё
        if mark is not None:
            rules, _, done = str(mark["value"]).partition(":")
            if rules == fingerprint and done.isdigit():
                since = int(done)
        if since >= top:
            return 0
        rows = self.db.query_all(
            "SELECT link_id, url, source_url FROM links WHERE link_id > ? AND link_id <= ?", (since, top))
        changes = []
        for row in rows:
            stored, _, source = self._stored_page(row["url"], row["source_url"])
            if stored != row["url"] or source != row["source_url"]:
                changes.append((stored, source, row["link_id"], row["url"], row["source_url"]))
        with self.db.transaction():
            for stored, source, link_id, old_url, old_source in changes:
                # строка могла измениться между чтением и записью — только если она та же
                self.db.execute(
                    "UPDATE links SET url = ?, source_url = ? WHERE link_id = ? AND url IS ? "
                    "AND source_url IS ?", (stored, source, link_id, old_url, old_source))
            try:
                self.db.execute(
                    "INSERT OR REPLACE INTO collector_meta (key, value) VALUES (?, ?)",
                    (self.SANITIZE_META_KEY, f"{fingerprint}:{top}"))
            except DatabaseError:
                pass
        return len(changes)

    def add_discovered(
        self,
        urls: Sequence[str],
        *,
        source_url: str,
        depth: int,
        domain: Optional[str] = None,
        batch_id: Optional[int] = None,
    ) -> int:
        """Добавить найденные ссылки. Уже известные не дублируются; статус не сбрасывается.

        ``batch_id`` — пачка «только ваши ссылки» (``run --only-given``): новые строки
        получают её номер, уже известные и ещё не разобранные — тоже («найдено обходом
        от ваших ссылок в этом прогоне»); разобранные не трогаются.

        ``domain`` у каждой строки — домен самого URL (page_domain), не исходного сайта.
        Так очередь может сначала исчерпать свой сайт, потом внешние.
        В ``url`` пишется адрес без tracking-меток: ``?ysclid=`` в любом месте query
        не создаёт вторую строку и не сохраняется.
        """
        from .. import urls as urlmod

        now = utcnow()
        # что пришло: (адрес, ключ, источник, домен); повтор ключа в одном вызове — один раз
        items: list[tuple[str, str, str, str]] = []
        keys_seen: set[str] = set()
        for url in urls:
            stored, key, source = self._stored_page(url, source_url)
            if not key or key in keys_seen:
                continue
            host = urlmod.normalize_domain(stored) or domain or ""
            if not host:
                continue
            keys_seen.add(key)
            items.append((stored, key, source, host))
        if not items:
            return 0
        # Сначала — чтение без записи: на странице вызов идёт 5–10 раз (по ходу прокрутки), и почти все
        # ссылки уже известны и не меняются. Раньше каждая перезаписывалась под замком записи (1.8 МБ
        # в WAL на 300 ссылок), а два COUNT(*) по всей таблице считали добавленные.
        known: dict[str, sqlite3.Row] = {}
        for i in range(0, len(items), 500):
            chunk = [key for _s, key, _src, _h in items[i:i + 500]]
            for row in self.db.query_all(
                    "SELECT url_key, depth, url, status, batch_id FROM links WHERE url_key IN "
                    f"({','.join('?' * len(chunk))})", chunk):
                known[row["url_key"]] = row

        def changes(row: sqlite3.Row, stored: str) -> bool:
            return bool(
                (row["depth"] is not None and row["depth"] > depth)
                or row["url"] != stored
                or row["status"] == LINK_POPUP_CLOSED
                or (batch_id is not None and row["status"] != "parsed" and row["batch_id"] != batch_id)
            )

        todo = [it for it in items if it[1] not in known or changes(known[it[1]], it[0])]
        if not todo:
            return 0
        inserted = 0
        with self.db.transaction():
            next_id = self.next_link_id()
            for stored, key, source, host in todo:
                found = self.db.query_one(
                    "SELECT link_id FROM links WHERE url_key = ?", (key,)
                )
                if found:
                    self.db.execute(
                        """
                        UPDATE links
                           SET depth = MIN(depth, ?), url = ?,
                               status = CASE WHEN status = ? THEN NULL ELSE status END,
                               batch_id = CASE WHEN ? IS NOT NULL AND status IS NOT 'parsed'
                                               THEN ? ELSE batch_id END
                         WHERE url_key = ?
                        """,
                        (depth, stored, LINK_POPUP_CLOSED, batch_id, batch_id, key),
                    )
                    continue
                self.db.execute(
                    """
                    INSERT INTO links
                        (link_id, url, source_url, status, url_key, domain, depth, discovered_at,
                         batch_id)
                    VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?)
                    """,
                    (next_id, stored, source, key, host, depth, now, batch_id),
                )
                next_id += 1
                inserted += 1
        return inserted

    def mark_parsing(self, url: str, *, source_url: Optional[str] = None,
                     depth: int = 0, domain: Optional[str] = None,
                     allow_reparse: bool = False,
                     owner: Optional[str] = None,
                     lease_seconds: Optional[float] = None,
                     run_id: Optional[int] = None,
                     exclusive: bool = False,
                     per_site: Optional[int] = None,
                     solo_since: Optional[float] = None) -> int:
        """Страница сейчас в работе: аренда ``owner`` на ``lease_seconds``, попытка +1.

        Не трогает уже parsed, если не ``allow_reparse``. Возвращает номер попытки
        подряд (0 — строку не тронули). Без аренды (старый вызов) строка считается
        «брошенной» сразу — так ведут себя тесты и однопроцессный режим.

        ``exclusive`` (воркеры): страницу с живой чужой арендой не берём (0).
        ``per_site`` (с ``exclusive``): если на домене у соседей уже столько страниц в
        работе — ``DOMAIN_FULL``, строка не тронута. Предел 1, если ``sites.solo_since``
        не раньше ``solo_since`` (начала прогона). Проверка и захват — одна транзакция
        BEGIN IMMEDIATE: два воркера не превысят предел и не возьмут одну ссылку.
        """
        stored, key, source = self._stored_page(url, source_url)
        now = utcnow()
        ts = _now()
        lease_until = ts + lease_seconds if lease_seconds else None
        domain = domain or urls.normalize_domain(stored)
        with self.db.transaction():
            found = self.db.query_one(
                "SELECT link_id, status, attempts, domain FROM links WHERE url_key = ?", (key,)
            )
            if exclusive and per_site is not None:
                site = (found["domain"] if found is not None else None) or domain
                if site and self._domain_full(site, key, owner, ts, per_site, solo_since):
                    return DOMAIN_FULL
            if found:
                if found["status"] == "parsed" and not allow_reparse:
                    return 0
                if exclusive and found["status"] == "parsing":
                    lease = self.db.query_one(
                        "SELECT lease_owner, lease_expires_at FROM links WHERE url_key = ?", (key,)
                    )
                    held = (
                        lease["lease_owner"] not in (None, owner)
                        and lease["lease_expires_at"] is not None
                        and lease["lease_expires_at"] >= ts
                    )
                    if held:
                        return 0  # страницу уже взял другой воркер
                attempts = int(found["attempts"] or 0) + 1
                self.db.execute(
                    """
                    UPDATE links
                       SET status = 'parsing', parsed_at = NULL, url = ?,
                           attempts = ?, last_attempt_at = ?, lease_owner = ?,
                           lease_expires_at = ?, last_run_id = COALESCE(?, last_run_id)
                     WHERE url_key = ?
                    """,
                    (stored, attempts, ts, owner, lease_until, run_id, key),
                )
                return attempts
            self.db.execute(
                """
                INSERT INTO links
                    (link_id, url, source_url, status, url_key, domain, depth, discovered_at,
                     attempts, last_attempt_at, lease_owner, lease_expires_at, last_run_id)
                VALUES (?, ?, ?, 'parsing', ?, ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (self.next_link_id(), stored, source, key, domain, depth, now,
                 ts, owner, lease_until, run_id),
            )
            return 1

    def _domain_full(self, domain: str, key: str, owner: Optional[str], ts: float,
                     per_site: int, solo_since: Optional[float]) -> bool:
        row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM links WHERE domain = ? AND status = 'parsing' "
            "AND lease_owner IS NOT ? AND lease_expires_at >= ? AND url_key != ?",
            (domain, owner, ts, key),
        )
        busy = int(row["n"]) if row else 0
        if busy == 0:
            return False
        cap = max(1, int(per_site))
        if cap > 1 and solo_since is not None:
            solo = self.db.query_one(
                "SELECT 1 FROM sites WHERE domain = ? AND solo_since IS NOT NULL AND solo_since >= ?",
                (domain, solo_since),
            )
            if solo is not None:
                cap = 1
        return busy >= cap

    def release(self, url: str, *, keep_attempt: bool = False, forget_run: bool = False) -> None:
        """Вернуть страницу в очередь без вердикта (Ctrl+C, лимит времени, падение браузера).

        ``keep_attempt=False`` — попытка не по вине страницы, счётчик откатывается.
        Падение браузера (``keep_attempt=True``) засчитывается: страница-убийца
        браузера после N попыток станет ``dead``.
        ``forget_run`` — страница даже не открывалась (домен встал на паузу, пока ждали
        очереди к нему): в этом же прогоне её можно взять снова.
        """
        key = urls.page_url_key(urls.stored_http_url(url))
        decrement = 0 if keep_attempt else 1
        forget = ", last_run_id = NULL" if forget_run else ""
        self.db.execute(
            f"""
            UPDATE links
               SET status = NULL, lease_owner = NULL, lease_expires_at = NULL,
                   attempts = MAX(attempts - ?, 0){forget}
             WHERE url_key = ? AND status = 'parsing'
            """,
            (decrement, key),
        )

    def reclaim_stale(self, owner: Optional[str] = None) -> int:
        """После kill -9: ``parsing`` мёртвых владельцев и просроченные — снова в очередь.

        Аренды живых соседей (другие воркеры того же прогона) не трогаются.
        Попытка остаётся засчитанной.
        """
        now = _now()
        rows = self.db.query_all(
            "SELECT link_id, lease_owner, lease_expires_at FROM links WHERE status = 'parsing'"
        )
        stale = [
            int(r["link_id"]) for r in rows
            if r["lease_owner"] is None
            or (r["lease_expires_at"] is not None and r["lease_expires_at"] < now)
            or (r["lease_owner"] != owner and not owner_alive(r["lease_owner"]))
        ]
        for start in range(0, len(stale), 500):
            chunk = stale[start:start + 500]
            self.db.execute(
                f"UPDATE links SET status = NULL, lease_owner = NULL, lease_expires_at = NULL "
                f"WHERE link_id IN ({','.join('?' * len(chunk))})",
                chunk,
            )
        return len(stale)

    def mark_failed(
        self,
        url: str,
        *,
        error: Optional[str] = None,
        http_status: Optional[int] = None,
        retry_in: Optional[float] = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> str:
        """Вылет при разборе. Не трогает уже parsed. Возвращает итоговый статус.

        ``retry_in`` — не повторять раньше чем через столько секунд (429/503/5xx,
        Retry-After); без него ссылка вернётся в следующем запуске, как раньше.
        После ``max_attempts`` попыток подряд — ``dead`` (вернуть: retry-failed).
        """
        stored, key, _ = self._stored_page(url)
        row = self.db.query_one("SELECT attempts FROM links WHERE url_key = ?", (key,))
        attempts = int(row["attempts"] or 0) if row else 0
        status = LINK_DEAD if max_attempts and attempts >= max_attempts else "failed"
        retry_at = _now() + retry_in if retry_in and status == "failed" else None
        self.db.execute(
            """
            UPDATE links
               SET status = ?, parsed_at = NULL, url = ?, last_error = COALESCE(?, last_error),
                   http_status = COALESCE(?, http_status), next_retry_at = ?,
                   lease_owner = NULL, lease_expires_at = NULL
             WHERE url_key = ? AND (status IS NULL OR status IN ('parsing', 'failed', 'captcha'))
            """,
            (status, stored, (error or None) and error[:500], http_status, retry_at, key),
        )
        return status

    def mark_outcome(
        self,
        url: str,
        status: str,
        *,
        error: Optional[str] = None,
        http_status: Optional[int] = None,
        retry_in: Optional[float] = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> str:
        """Внешний вердикт страницы: gone (404/410), captcha, robots.

        captcha повторяется после ``retry_in`` (бэкофф домена), пока не кончатся
        попытки; gone и robots — терминальные. Уже parsed не трогаем.
        """
        if status not in (LINK_GONE, LINK_CAPTCHA, LINK_ROBOTS):
            raise ValueError(f"неизвестный исход страницы: {status}")
        stored, key, _ = self._stored_page(url)
        row = self.db.query_one("SELECT attempts FROM links WHERE url_key = ?", (key,))
        attempts = int(row["attempts"] or 0) if row else 0
        if status == LINK_CAPTCHA and max_attempts and attempts >= max_attempts:
            status = LINK_DEAD
        retry_at = _now() + retry_in if retry_in and status == LINK_CAPTCHA else None
        self.db.execute(
            """
            UPDATE links
               SET status = ?, parsed_at = NULL, url = ?, last_error = ?,
                   http_status = COALESCE(?, http_status), next_retry_at = ?,
                   lease_owner = NULL, lease_expires_at = NULL
             WHERE url_key = ? AND (status IS NULL OR status != 'parsed')
            """,
            (status, stored, (error or status)[:500], http_status, retry_at, key),
        )
        return status

    def retry_failed(
        self,
        *,
        statuses: Sequence[str] = ("failed", LINK_DEAD, LINK_CAPTCHA),
        domain: Optional[str] = None,
    ) -> int:
        """Вернуть упавшие страницы в очередь с чистым счётчиком попыток."""
        placeholders = ",".join("?" * len(statuses))
        params: list[Any] = list(statuses)
        where = f"status IN ({placeholders})"
        if domain:
            where += " AND domain = ?"
            params.append(urls.normalize_domain(domain) or domain)
        cursor = self.db.execute(
            f"UPDATE links SET status = NULL, attempts = 0, next_retry_at = NULL, "
            f"lease_owner = NULL, lease_expires_at = NULL WHERE {where}",
            params,
        )
        n = cursor.rowcount or 0
        activity_log("link_retry_failed", domain or "links", f"count={n}", level="ok")
        return n

    def mark_blocked(
        self,
        url: str,
        *,
        source_url: Optional[str] = None,
        depth: int = 0,
        domain: Optional[str] = None,
    ) -> None:
        """Страницу пропустили по блоклисту. Не затирает parsed."""
        stored, key, source = self._stored_page(url, source_url)
        now = utcnow()
        domain = domain or urls.normalize_domain(stored)
        found = self.db.query_one(
            "SELECT link_id, status FROM links WHERE url_key = ?", (key,)
        )
        if found:
            if found["status"] == "parsed":
                return
            self.db.execute(
                """
                UPDATE links
                   SET status = ?, parsed_at = NULL, url = ?
                 WHERE url_key = ?
                """,
                (LINK_BLOCKED, stored, key),
            )
            return
        self.db.execute(
            """
            INSERT INTO links
                (link_id, url, source_url, status, url_key, domain, depth, discovered_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (self.next_link_id(), stored, source, LINK_BLOCKED, key, domain, depth, now),
        )

    def mark_popup_closed(
        self,
        url: str,
        *,
        source_url: Optional[str] = None,
        depth: int = 1,
        domain: Optional[str] = None,
    ) -> bool:
        """Запомнить URL всплывающей вкладки. Не парсим и не затираем уже известные."""
        raw = (url or "").strip()
        if not raw.startswith(("http://", "https://")):
            return False
        stored, key, source = self._stored_page(raw, source_url)
        if not key:
            return False
        now = utcnow()
        domain = domain or urls.normalize_domain(stored)
        if not domain:
            return False
        found = self.db.query_one(
            "SELECT link_id, status FROM links WHERE url_key = ?", (key,)
        )
        if found:
            return False
        self.db.execute(
            """
            INSERT INTO links
                (link_id, url, source_url, status, url_key, domain, depth, discovered_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.next_link_id(),
                stored,
                source,
                LINK_POPUP_CLOSED,
                key,
                domain,
                depth,
                now,
            ),
        )
        return True

    def mark_parsed(self, url: str, *, source_url: Optional[str] = None,
                    depth: int = 0, domain: Optional[str] = None,
                    final_url: Optional[str] = None) -> None:
        """Полный успех: аренда снята, счётчик попыток подряд обнулён."""
        stored, key, source = self._stored_page(url, source_url)
        now = utcnow()
        domain = domain or urls.normalize_domain(stored)
        found = self.db.query_one(
            "SELECT link_id FROM links WHERE url_key = ?", (key,)
        )
        if found:
            self.db.execute(
                """
                UPDATE links
                   SET status = 'parsed', parsed_at = ?, url = ?, attempts = 0,
                       last_error = NULL, next_retry_at = NULL, lease_owner = NULL,
                       lease_expires_at = NULL, final_url = COALESCE(?, final_url)
                 WHERE url_key = ?
                """,
                (now, stored, final_url, key),
            )
            return
        self.db.execute(
            """
            INSERT INTO links
                (link_id, url, source_url, status, url_key, domain, depth, discovered_at, parsed_at)
            VALUES (?, ?, ?, 'parsed', ?, ?, ?, ?, ?)
            """,
            (self.next_link_id(), stored, source, key, domain, depth, now, now),
        )

    def is_parsed(self, url: str) -> bool:
        from .. import urls as urlmod

        row = self.db.query_one(
            "SELECT status FROM links WHERE url_key = ?", (urlmod.page_url_key(url),)
        )
        return bool(row and row["status"] == "parsed")

    def reset_links(
        self,
        *,
        domain: Optional[str] = None,
        url: Optional[str] = None,
    ) -> int:
        """Вернуть в очередь (status NULL). Нужен domain или url."""
        from .. import urls as urlmod
        from ..block.lists import domain_covers_host

        if url:
            cursor = self.db.execute(
                "UPDATE links SET status = NULL, parsed_at = NULL, attempts = 0, "
                "next_retry_at = NULL WHERE url_key = ?",
                (urlmod.page_url_key(url),),
            )
            n = cursor.rowcount or 0
            activity_log("link_reset", url, f"count={n}")
            return n
        if domain:
            host = urlmod.normalize_domain(domain) or domain.strip().lower()
            if not host:
                activity_log("link_reset", domain, "count=0")
                return 0
            rows = self.db.query_all("SELECT link_id, domain FROM links")
            ids = [
                row["link_id"]
                for row in rows
                if domain_covers_host(host, (row["domain"] or ""))
            ]
            if not ids:
                activity_log("link_reset", domain, "count=0")
                return 0
            placeholders = ",".join("?" * len(ids))
            cursor = self.db.execute(
                f"UPDATE links SET status = NULL, parsed_at = NULL, attempts = 0, "
                f"next_retry_at = NULL WHERE link_id IN ({placeholders})",
                ids,
            )
            n = cursor.rowcount or 0
            activity_log("link_reset", domain, f"count={n}")
            return n
        raise ValueError("нужен domain= или url=")

    def drop_new_unparsed(self, keep_ids: Iterable[int]) -> int:
        """Удалить ссылки, появившиеся после снимка и так и не ставшие parsed.

        Уже разобранные (и старая очередь с id из ``keep_ids``) не трогаем.
        """
        keep = {int(i) for i in keep_ids}
        rows = self.db.query_all("SELECT link_id, status FROM links")
        drop = [
            int(row["link_id"])
            for row in rows
            if int(row["link_id"]) not in keep and row["status"] != "parsed"
        ]
        if not drop:
            return 0
        placeholders = ",".join("?" * len(drop))
        self.db.execute(
            f"DELETE FROM links WHERE link_id IN ({placeholders})",
            drop,
        )
        activity_log("link_rollback", "links", f"count={len(drop)}", level="warn")
        return len(drop)

    def reopen_unblocked(self, policy: Any) -> int:
        """blocked, которые больше не в запрете (или allow=true) → снова очередь."""
        rows = self.db.query_all(
            "SELECT link_id, url FROM links WHERE status = ?", (LINK_BLOCKED,)
        )
        opened = 0
        for row in rows:
            hit = policy.evaluate(row["url"])
            if hit.skip:
                continue
            self.db.execute(
                "UPDATE links SET status = NULL, parsed_at = NULL WHERE link_id = ?",
                (row["link_id"],),
            )
            opened += 1
        return opened

    def iter_queue(self) -> list[Any]:
        """Ссылки, которые ещё нужно разобрать: очередь, обрыв, ошибка.

        Не parsed, не blocked и не popup_closed.
        """
        now = _now()
        return self.db.query_all(
            f"SELECT * FROM links WHERE {QUEUE_PREDICATE_SQL} ORDER BY depth, link_id",
            (now, now),
        )

    def next_queued(
        self,
        domain: str,
        include_keys: Iterable[str],
        exclude_keys: Iterable[str] = (),
    ) -> Optional[sqlite3.Row]:
        """Следующая ссылка из снимка очереди: по очереди доменов (D-101), внутри домена — по depth."""
        allowed = set(include_keys)
        skipped = set(exclude_keys)
        if not allowed:
            return None
        now = _now()
        rows = self.db.query_all(
            f"""
            SELECT * FROM links
             WHERE {QUEUE_PREDICATE_SQL} AND {_DOMAIN_READY_SQL}
             ORDER BY depth, link_id
            """,
            (now, now, now),
        )
        first: dict[str, sqlite3.Row] = {}
        for row in rows:
            key = row["url_key"]
            if key in allowed and key not in skipped:
                first.setdefault(row["domain"] or "", row)
        if not first:
            return None
        rested = self._last_page_times(list(first))
        order = rotation_order(
            [{"domain": d, "busy": 0, "min_depth": int(r["depth"]), "last_at": rested.get(d, 0.0)}
             for d, r in first.items()], now)
        return first[order[0]]

    def _last_page_times(self, domains: Sequence[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for i in range(0, len(domains), 500):
            part = [d for d in domains[i:i + 500] if d]
            if not part:
                continue
            for r in self.db.query_all(
                f"SELECT domain, last_page_at FROM sites WHERE domain IN ({','.join('?' * len(part))})",
                part,
            ):
                out[r["domain"]] = float(r["last_page_at"] or 0.0)
        return out

    def next_unparsed(
        self,
        domain: str,
        max_depth: int,
        exclude_keys: Iterable[str] = (),
        *,
        same_domain_only: bool = False,
        start_domain: Optional[str] = None,
        run_id: Optional[int] = None,
        min_depth: int = 1,
        allowed_domains: Optional[Sequence[str]] = None,
        busy_owner: Optional[str] = None,
        per_site: int = 1,
        solo_since: Optional[float] = None,
        batch_id: Optional[int] = None,
    ) -> Optional[sqlite3.Row]:
        """Следующая страница — по очереди доменов (D-101).

        Домен выбирается так, чтобы один сайт не открывали сразу в нескольких вкладках и не
        дёргали без перерыва: сначала домены, где у соседей нет страниц в работе; среди них —
        «отдохнувшие» (последняя страница не меньше ``ROTATION_REST_SECONDS`` назад: случайный из
        тех, у кого в очереди самая неглубокая страница), иначе — кого дольше всех не было. На
        выбранном домене — его самая неглубокая страница (головная первой).
        ``same_domain_only`` — только ``domain`` (обход одного сайта без возобновления).

        ``busy_owner`` (воркеры): домены, где у соседей уже ``per_site`` страниц в работе
        (1 — после 429/капчи с ``solo_since``), пропускаются. ``batch_id`` — только
        ссылки этой пачки (``run --only-given``).

        ``min_depth=0`` — режим возобновления: берутся и стартовые страницы
        (depth 0), которые не дошли до конца из-за обрыва.

        В очередь: ``NULL``, ``parsing`` без живой аренды, ``failed``/``captcha``
        с наступившим сроком повтора; домены на паузе пропускаются.
        ``parsed``, ``gone``, ``dead``, ``robots``, ``blocked``, ``popup_closed`` не берутся.
        ``blocked`` возвращает ``reopen_unblocked``.
        """
        where, params = self._queue_where(
            max_depth, exclude_keys, run_id, min_depth, allowed_domains, busy_owner, per_site,
            solo_since, batch_id,
        )
        if same_domain_only:
            return self._first_row("domain = ?", [domain], where, params)
        now = _now()
        candidates = self.db.query_all(
            f"""
            SELECT c.domain, c.min_depth, COALESCE(s.last_page_at, 0) AS last_at,
                   (SELECT COUNT(*) FROM links b WHERE b.domain = c.domain AND b.status = 'parsing'
                     AND b.lease_owner IS NOT ? AND b.lease_expires_at >= ?) AS busy
              FROM (SELECT domain, MIN(depth) AS min_depth FROM links
                     WHERE domain IS NOT NULL AND {where} GROUP BY domain) c
              LEFT JOIN sites s ON s.domain = c.domain
             ORDER BY busy, CASE WHEN COALESCE(s.last_page_at, 0) <= ? THEN 0 ELSE 1 END,
                      CASE WHEN COALESCE(s.last_page_at, 0) <= ? THEN c.min_depth ELSE 0 END,
                      CASE WHEN COALESCE(s.last_page_at, 0) <= ? THEN 0 ELSE s.last_page_at END,
                      random()
             LIMIT ?
            """,
            [busy_owner, now, *params, *([now - ROTATION_REST_SECONDS] * 3), ROTATION_CANDIDATES],
        )
        for chosen in rotation_order([dict(r) for r in candidates], now):
            row = self._first_row("domain = ?", [chosen], where, params)
            if row is not None:
                return row
        # ссылки без домена (старые строки) и гонка с соседом — как раньше, по depth
        return self._first_row("1", [], where, params)

    def _first_row(self, domain_sql: str, domain_params: Sequence[Any], where: str,
                   params: Sequence[Any]) -> Optional[sqlite3.Row]:
        return self.db.query_one(
            f"SELECT * FROM links WHERE {domain_sql} AND {where} ORDER BY depth, link_id LIMIT 1",
            [*domain_params, *params],
        )

    def _queue_where(
        self,
        max_depth: int,
        exclude_keys: Iterable[str],
        run_id: Optional[int] = None,
        min_depth: int = 1,
        allowed_domains: Optional[Sequence[str]] = None,
        busy_owner: Optional[str] = None,
        per_site: int = 1,
        solo_since: Optional[float] = None,
        batch_id: Optional[int] = None,
    ) -> tuple[str, list[Any]]:
        """Условие «эту ссылку можно взять сейчас» (без выбора домена) и его параметры."""
        now = _now()
        params: list[Any] = [now, now, now, max_depth, min_depth]
        where = f"{QUEUE_PREDICATE_SQL} AND {_DOMAIN_READY_SQL} AND depth <= ? AND depth >= ?"
        if allowed_domains is not None:
            allowed = list(allowed_domains) or [""]
            where += f" AND domain IN ({','.join('?' * len(allowed))})"
            params.extend(allowed)
        if busy_owner is not None:
            # вежливость между воркерами: на домене не больше per_site страниц сразу
            where += " AND " + domain_has_room_sql()
            # без начала прогона «одна страница после 429» не включается: +inf — ни одна отметка
            params.extend([busy_owner, now, solo_since if solo_since is not None else float("inf"),
                           max(1, int(per_site or 1))])
        if batch_id is not None:
            where += " AND batch_id = ?"
            params.append(int(batch_id))
        exclude = list(exclude_keys or ())
        if run_id is not None:
            # «уже пробовали в этом прогоне» — колонкой, а не списком NOT IN на тысячи ключей
            where += " AND (last_run_id IS NULL OR last_run_id != ?)"
            params.append(run_id)
        if exclude:
            where += f" AND url_key NOT IN ({','.join('?' * len(exclude))})"
            params.extend(exclude)
        return where, params

    def others_busy(self, owner: Optional[str], batch_id: Optional[int] = None) -> bool:
        """Есть ли страницы в работе у других живых воркеров (они могут найти ещё ссылки).

        ``batch_id`` — только страницы этой пачки: соседний сбор со своими сайтами ссылок в
        пачку не добавит, и ждать его незачем (иначе «только ваши ссылки» не заканчивался бы,
        пока идёт другой сбор)."""
        sql = ("SELECT DISTINCT lease_owner FROM links WHERE status = 'parsing' "
               "AND lease_owner IS NOT ? AND lease_expires_at >= ?")
        params: list[Any] = [owner, _now()]
        if batch_id is not None:
            sql += " AND batch_id = ?"
            params.append(int(batch_id))
        rows = self.db.query_all(sql, tuple(params))
        return any(owner_alive(r["lease_owner"]) for r in rows)

    def seed_domains(self, batch_id: Optional[int] = None) -> list[str]:
        """Домены стартовых страниц (depth 0) — «свои» сайты для режима «весь сайт».

        ``batch_id`` — только стартовые этой пачки (``run --only-given``)."""
        sql = "SELECT DISTINCT domain FROM links WHERE depth = 0 AND domain IS NOT NULL"
        params: tuple[Any, ...] = ()
        if batch_id is not None:
            sql += " AND batch_id = ?"
            params = (int(batch_id),)
        return [row["domain"] for row in self.db.query_all(sql, params)]

    def adopt_into_batch(
        self,
        batch_id: int,
        domains: Sequence[str],
        *,
        keep_batches: Iterable[int] = (),
    ) -> dict[str, int]:
        """Досбор сайтов (D-102): недоразобранное — в новую пачку ``--only-given``.

        * ``domains`` — домены ваших ссылок: все их ещё ждущие страницы (очередь, ошибка/капча,
          брошенная аренда) переходят в пачку — обход продолжится с них, а разобранные внутренние
          страницы второй раз не открываются;
        * сайты, введённые раньше, но до которых сбор так и не дошёл (ни одной разобранной страницы),
          — их ждущие стартовые ссылки (глубина 0) тоже в пачке: вводить их заново не нужно.

        Ссылки пачек сборов, которые идут прямо сейчас (``keep_batches``), не забираются.
        → {"domain": N, "unreached": M, "unreached_sites": K}.
        """
        batch = int(batch_id)
        keep = {int(b) for b in keep_batches} - {batch}
        now = _now()

        def free(row: Any) -> bool:
            owner = row["batch_id"]
            return owner is None or (int(owner) != batch and int(owner) not in keep)

        own: list[int] = []
        wanted = sorted({d for d in domains if d})
        # выбор и перенос — одной транзакцией: сосед не перехватит ссылку между ними
        with self.db.transaction():
            for i in range(0, len(wanted), SQL_CHUNK):
                part = wanted[i:i + SQL_CHUNK]
                rows = self.db.query_all(
                    f"SELECT link_id, batch_id FROM links WHERE domain IN ({','.join('?' * len(part))}) "
                    f"AND {ADOPTABLE_SQL}",
                    [*part, now],
                )
                own += [int(r["link_id"]) for r in rows if free(r)]
            unreached_rows = self.db.query_all(
                f"""
                SELECT l.link_id, l.batch_id, l.domain FROM links l
                 WHERE l.depth = 0 AND l.domain IS NOT NULL AND {ADOPTABLE_SQL}
                   AND NOT EXISTS (SELECT 1 FROM links p WHERE p.domain = l.domain AND p.status = 'parsed')
                """,
                [now],
            )
            taken = set(wanted)
            unreached = [r for r in unreached_rows if free(r) and r["domain"] not in taken]
            ids = own + [int(r["link_id"]) for r in unreached]
            for i in range(0, len(ids), SQL_CHUNK):
                part = ids[i:i + SQL_CHUNK]
                self.db.execute(
                    f"UPDATE links SET batch_id = ? WHERE link_id IN ({','.join('?' * len(part))})",
                    [batch, *part],
                )
        out = {"domain": len(own), "unreached": len(unreached),
               "unreached_sites": len({r["domain"] for r in unreached})}
        if ids:
            activity_log("batch_adopt", f"batch={batch}",
                         f"domain={out['domain']} unreached={out['unreached']} sites={out['unreached_sites']}",
                         level="ok")
        return out

    def new_batch_id(self) -> int:
        """Номер новой пачки «только ваши ссылки»: больше всех, что уже были."""
        # WHERE — чтобы MAX шёл по частичному индексу idx_links_batch, а не по всей таблице
        row = self.db.query_one(
            "SELECT COALESCE(MAX(batch_id), 0) AS n FROM links WHERE batch_id IS NOT NULL")
        return (int(row["n"]) if row else 0) + 1

    def get(self, url: str) -> Optional[sqlite3.Row]:
        from .. import urls as urlmod

        return self.db.query_one(
            "SELECT * FROM links WHERE url_key = ?", (urlmod.page_url_key(url),)
        )

    def count(self, where: str = "1=1", params: Sequence[Any] = ()) -> int:
        row = self.db.query_one(f"SELECT COUNT(*) AS n FROM links WHERE {where}", params)
        return int(row["n"]) if row else 0

    def stats(self, domain: Optional[str] = None) -> dict[str, int]:
        if domain:
            return {
                "total": self.count("domain = ?", (domain,)),
                "parsed": self.count("domain = ? AND status = 'parsed'", (domain,)),
                "parsing": self.count("domain = ? AND status = 'parsing'", (domain,)),
                "failed": self.count("domain = ? AND status = 'failed'", (domain,)),
                "pending": self.count("domain = ? AND status IS NULL", (domain,)),
                "blocked": self.count("domain = ? AND status = 'blocked'", (domain,)),
                "popup_closed": self.count(
                    "domain = ? AND status = 'popup_closed'", (domain,)
                ),
            }
        by_status = {
            (row["status"] or "pending"): int(row["n"])
            for row in self.db.query_all(
                "SELECT status, COUNT(*) AS n FROM links GROUP BY status"
            )
        }
        out = {
            "total": sum(by_status.values()),
            "parsed": by_status.get("parsed", 0),
            "parsing": by_status.get("parsing", 0),
            "failed": by_status.get("failed", 0),
            "pending": by_status.get("pending", 0),
            "blocked": by_status.get("blocked", 0),
            "popup_closed": by_status.get("popup_closed", 0),
        }
        for extra in (LINK_CAPTCHA, LINK_GONE, LINK_DEAD, LINK_ROBOTS):
            out[extra] = by_status.get(extra, 0)
        return out

    def dashboard_rows(self) -> list[sqlite3.Row]:
        return self.db.query_all(
            """
            SELECT link_id, url, source_url, status, domain, depth,
                   discovered_at, parsed_at
              FROM links
             ORDER BY link_id DESC
            """
        )

    def page(self, *, limit: int = 50, offset: int = 0) -> tuple[list[sqlite3.Row], int]:
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        total = self.count()
        rows = self.db.query_all(
            """
            SELECT link_id, url, source_url, status, domain, depth,
                   discovered_at, parsed_at
              FROM links
             ORDER BY link_id DESC
             LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )
        return rows, total


class BlockedAttemptRepository:
    """URL из списков запретов, которые пытались открыть в прогоне."""

    def __init__(self, db: Database):
        self.db = db

    def record(
        self,
        url: str,
        *,
        run_id: Optional[int] = None,
        by_domain: bool = False,
        by_url: bool = False,
        by_pattern: bool = False,
        matched_pattern: Optional[str] = None,
        matched_lines: Optional[Sequence[str]] = None,
        parsed_anyway: bool = False,
    ) -> int:
        """Каждая попытка — новая строка: повторные заходы тоже нужны в истории."""
        now = utcnow()
        stored = urls.stored_http_url(url)
        key = urls.page_url_key(stored)
        domain = urls.normalize_domain(stored) or None
        lines = [line.strip() for line in (matched_lines or ()) if str(line).strip()]
        if not lines and matched_pattern:
            lines = [matched_pattern]
        cursor = self.db.execute(
            """
            INSERT INTO blocked_attempts
                (run_id, url, url_key, domain, by_domain, by_url,
                 by_pattern, matched_pattern, matched_lines, parsed_anyway, attempted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                stored,
                key,
                domain,
                int(bool(by_domain)),
                int(bool(by_url)),
                int(bool(by_pattern)),
                matched_pattern,
                "\n".join(lines) or None,
                int(bool(parsed_anyway)),
                now,
            ),
        )
        return int(cursor.lastrowid or 0)

    def count(self, where: str = "1=1", params: Sequence[Any] = ()) -> int:
        row = self.db.query_one(
            f"SELECT COUNT(*) AS n FROM blocked_attempts WHERE {where}", params
        )
        return int(row["n"]) if row else 0

    def stats(self) -> dict[str, int]:
        return {
            "total": self.count(),
            "skipped": self.count("parsed_anyway = 0"),
            "parsed_anyway": self.count("parsed_anyway = 1"),
            "by_domain": self.count("by_domain = 1"),
            "by_url": self.count("by_url = 1"),
            "by_pattern": self.count("by_pattern = 1"),
        }

    def dashboard_rows(self) -> list[sqlite3.Row]:
        return self.db.query_all(
            "SELECT * FROM blocked_attempts ORDER BY attempt_id DESC"
        )


class SiteRepository:
    """Домен: пауза после 429/503/капчи, счётчики, robots.txt и темп (AIMD).

    Пауза домена — ``backoff_until`` (epoch): пока она не истекла, очередь берёт
    ссылки других доменов (см. ``_DOMAIN_READY_SQL``).
    """

    def __init__(self, db: Database):
        self.db = db

    def ensure(self, domain: str) -> None:
        if not domain:
            return
        self.db.execute(
            "INSERT OR IGNORE INTO sites (domain, updated_at) VALUES (?, ?)",
            (domain, _now()),
        )

    def get(self, domain: str) -> Optional[sqlite3.Row]:
        return self.db.query_one("SELECT * FROM sites WHERE domain = ?", (domain,))

    def backoff(self, domain: str, seconds: float, *, reason: str, captcha: bool = False) -> float:
        """Пауза домена не меньше ``seconds``; продлевает, но не укорачивает. Возвращает срок."""
        if not domain:
            return 0.0
        self.ensure(domain)
        until = _now() + max(0.0, float(seconds))
        self.db.execute(
            """
            UPDATE sites
               SET backoff_until = MAX(COALESCE(backoff_until, 0), ?),
                   consecutive_errors = consecutive_errors + 1,
                   captcha_hits = captcha_hits + ?,
                   pages_failed = pages_failed + 1,
                   updated_at = ?
             WHERE domain = ?
            """,
            (until, 1 if captcha else 0, _now(), domain),
        )
        activity_log("site_backoff", domain, f"{reason} seconds={int(seconds)}", level="warn")
        row = self.get(domain)
        return float(row["backoff_until"] or 0) if row else until

    def pause_manual(self, domain: str, seconds: float, *, reason: str) -> float:
        """Пауза сайта вручную (D-103, ``scraper tune pause_domains=…``): надолго, до снятия; счётчики
        ошибок не трогает. Метка — ``status='paused'``. Возвращает срок."""
        if not domain:
            return 0.0
        self.ensure(domain)
        until = _now() + max(0.0, float(seconds))
        self.db.execute(
            "UPDATE sites SET backoff_until = MAX(COALESCE(backoff_until, 0), ?), status = 'paused', "
            "updated_at = ? WHERE domain = ?",
            (until, _now(), domain),
        )
        activity_log("site_pause_manual", domain, reason, level="warn")
        return until

    def resume_manual(self, domain: str) -> bool:
        """Снять паузу сайта (ручную и любую другую): ``backoff_until`` — нет. True — сайт был на паузе."""
        if not domain:
            return False
        row = self.get(domain)
        if row is None:
            return False
        was = float(row["backoff_until"] or 0) > _now() or row["status"] == "paused"
        self.db.execute(
            "UPDATE sites SET backoff_until = NULL, status = 'active', updated_at = ? WHERE domain = ?",
            (_now(), domain),
        )
        if was:
            activity_log("site_resume_manual", domain, "пауза снята вручную", level="ok")
        return was

    def manual_paused(self) -> list[str]:
        """Сайты на паузе вручную (ещё действует)."""
        rows = self.db.query_all(
            "SELECT domain FROM sites WHERE status = 'paused' AND backoff_until > ? ORDER BY domain", (_now(),))
        return [r["domain"] for r in rows]

    def paused_for(self, domain: str) -> float:
        """Сколько секунд ещё длится пауза домена (0 — не на паузе)."""
        if not domain:
            return 0.0
        row = self.db.query_one("SELECT backoff_until FROM sites WHERE domain = ?", (domain,))
        until = float(row["backoff_until"] or 0) if row else 0.0
        return max(0.0, until - _now())

    def mark_solo(self, domain: str) -> None:
        """429/503/капча: до конца текущего прогона на домене одна страница за раз (все воркеры)."""
        if not domain:
            return
        self.ensure(domain)
        now = _now()
        self.db.execute("UPDATE sites SET solo_since = ?, updated_at = ? WHERE domain = ?",
                        (now, now, domain))

    def reserve_page_start(self, domain: str, delay: float) -> float:
        """Занять время начала следующей загрузки страницы домена (epoch) — общее на всех воркеров.

        Начало = max(сейчас, прошлое начало + ``delay``): между началами загрузок страниц
        одного домена всеми процессами — не меньше ``delay`` (пауза домена, crawl-delay).
        Атомарно (один UPDATE … RETURNING): двое не займут одно окно.
        """
        now = _now()
        if not domain:
            return now
        self.ensure(domain)
        rows = self.db.execute_returning(
            "UPDATE sites SET last_page_at = MAX(?, COALESCE(last_page_at, 0) + ?) WHERE domain = ? "
            "RETURNING last_page_at",
            (now, max(0.0, float(delay)), domain),
        )
        return float(rows[0]["last_page_at"]) if rows else now

    def record_error(self, domain: str) -> int:
        """Ошибка страницы без паузы домена. Возвращает число ошибок подряд."""
        if not domain:
            return 0
        self.ensure(domain)
        self.db.execute(
            "UPDATE sites SET consecutive_errors = consecutive_errors + 1, "
            "pages_failed = pages_failed + 1, updated_at = ? WHERE domain = ?",
            (_now(), domain),
        )
        return self.counters(domain)[0]

    def record_ok(self, domain: str) -> None:
        if not domain:
            return
        self.ensure(domain)
        self.db.execute(
            "UPDATE sites SET consecutive_errors = 0, pages_ok = pages_ok + 1, updated_at = ? "
            "WHERE domain = ?",
            (_now(), domain),
        )

    def counters(self, domain: str) -> tuple[int, int]:
        """(ошибок подряд, капч всего) — для расчёта следующей паузы."""
        row = self.get(domain)
        if row is None:
            return 0, 0
        return int(row["consecutive_errors"] or 0), int(row["captcha_hits"] or 0)

    def paused(self) -> list[sqlite3.Row]:
        return self.db.query_all(
            "SELECT * FROM sites WHERE backoff_until IS NOT NULL AND backoff_until > ? "
            "ORDER BY backoff_until",
            (_now(),),
        )


class DownloadRepository:
    """Очередь прямых HTTP-загрузок (кандидаты из DOM и hi-res догадки).

    Один URL (по ``url_key``) — одна строка навсегда: успешный, «нет такого» (gone)
    и мёртвый (dead) повторно не качаются — отрицательный кэш между прогонами.
    Захват — атомарный ``UPDATE … RETURNING`` с арендой, как у очереди страниц.
    """

    _CLAIMABLE_SQL = (
        "(status = 'pending'"
        " OR (status = 'failed' AND (next_retry_at IS NULL OR next_retry_at <= ?))"
        " OR (status = 'in_progress' AND (lease_expires_at IS NULL OR lease_expires_at < ?)))"
    )

    def __init__(self, db: Database):
        self.db = db

    def enqueue(
        self,
        candidates: Sequence[tuple[str, str]],
        *,
        page_url: Optional[str],
        run_id: Optional[int],
    ) -> int:
        """Добавить ``[(url, вид)]``. Уже известные (в очереди или скачанные) — пропуск; временный
        прошлый вердикт (см. ``_DOWNLOAD_REVIVE_SQL``) — снова в очередь."""
        now = _now()
        added = 0
        with self.db.transaction():
            for url, kind in candidates:
                stored = urls.stored_http_url(url)
                key = urls.url_key(stored)
                if not key:
                    continue
                known = self.db.query_one(
                    "SELECT 1 AS x FROM images WHERE source_url_key = ? "
                    "AND download_status IN ('downloaded', 'duplicate')",
                    (key,),
                )
                if known is not None:
                    continue
                cursor = self.db.execute(
                    """
                    INSERT INTO downloads
                        (source_url, source_url_key, page_url, domain, kind, status,
                         run_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)
                    ON CONFLICT(source_url_key) DO UPDATE SET
                        status = 'pending', attempts = 0, next_retry_at = NULL, last_error = NULL,
                        lease_owner = NULL, lease_expires_at = NULL, kind = excluded.kind,
                        page_url = COALESCE(excluded.page_url, downloads.page_url),
                        run_id = excluded.run_id, updated_at = excluded.updated_at
                     WHERE """ + _DOWNLOAD_REVIVE_SQL + """
                    """,
                    (stored, key, page_url, urls.normalize_domain(stored) or None, kind,
                     run_id, now, now),
                )
                added += cursor.rowcount or 0
        return added

    def known(self, candidates: Sequence[str]) -> set[str]:
        """Какие из адресов уже не нужно качать: картинка есть/дубль/отбракована
        (мелкая, svg, трекер) или загрузчик закончил с ней окончательно.
        Неудачные (failed) сюда не входят — их стоит попробовать снова."""
        by_key: dict[str, str] = {}
        for url in candidates:
            key = urls.url_key(urls.stored_http_url(url))
            if key:
                by_key[key] = url
        keys = list(by_key)
        found: set[str] = set()
        for start in range(0, len(keys), 500):
            chunk = keys[start:start + 500]
            marks = ",".join("?" * len(chunk))
            for row in self.db.query_all(
                f"SELECT source_url_key AS k FROM images WHERE source_url_key IN ({marks}) "
                "AND download_status IN ('downloaded', 'duplicate', 'skipped', 'deleted') "
                f"UNION SELECT source_url_key FROM downloads WHERE source_url_key IN ({marks}) "
                "AND status IN ('done', 'gone', 'skipped', 'dead') "
                "AND NOT (status = 'skipped' AND last_error LIKE 'guess_off%')",
                (*chunk, *chunk),
            ):
                found.add(by_key[row["k"]])
        return found

    def claim(self, owner: str, *, lease_seconds: float = 300.0,
              exclude_domains: Sequence[str] = ()) -> Optional[sqlite3.Row]:
        """Взять задание. ``exclude_domains`` — домены, к которым сейчас нельзя
        (заняты, пауза темпа, не отвечают): поток берёт работу на других, а не ждёт.

        Хост картинок, у которого во ВСЕХ процессах уже идёт ``download_hosts.concurrency``
        загрузок, на паузе после 429/503 или ещё не прошла пауза между запросами, — тоже мимо
        (общий на все вкладки предел, проверяется в том же UPDATE, что и захват)."""
        now = _now()
        skip = ""
        excluded = [d for d in exclude_domains if d]
        if excluded:
            skip = f" AND (domain IS NULL OR domain NOT IN ({','.join('?' * len(excluded))}))"
        hosts = self._hosts_table()
        host_sql = _HOST_FREE_SQL if hosts else ""
        host_params: list[Any] = [now, HOST_START_CONCURRENCY, now] if hosts else []
        # сначала — чтение без записи: пустая очередь (частый случай: 8 потоков на вкладку опрашивают
        # её 4 раза в секунду) больше не берёт замок записи у всей базы
        candidate = self.db.query_one(
            f"SELECT download_id FROM downloads WHERE {self._CLAIMABLE_SQL}{skip}{host_sql} "
            "ORDER BY (status = 'pending') DESC, download_id LIMIT 1",
            [now, now, *excluded, *host_params],
        )
        if candidate is None:
            return None
        with self.db.transaction():
            rows = self.db.execute_returning(
                f"""
                UPDATE downloads
                   SET status = 'in_progress', lease_owner = ?, lease_expires_at = ?,
                       attempts = attempts + 1, updated_at = ?
                 WHERE download_id = ? AND {self._CLAIMABLE_SQL}{host_sql}
                RETURNING *
                """,
                [owner, now + lease_seconds, now, candidate["download_id"], now, now, *host_params],
            )
            if rows and hosts and rows[0]["domain"]:
                # пауза между началами загрузок с хоста — общая: следующий не раньше next_at
                host = rows[0]["domain"]
                self.db.execute(
                    "INSERT OR IGNORE INTO download_hosts (host, concurrency, delay_s, next_at, updated_at) "
                    "VALUES (?, ?, ?, 0, ?)", (host, HOST_START_CONCURRENCY, HOST_MIN_DELAY_S, now))
                self.db.execute("UPDATE download_hosts SET next_at = MAX(next_at, ?) + delay_s WHERE host = ?",
                                (now, host))
        return rows[0] if rows else None  # успел взять сосед — поток спросит снова

    def remaining(self, *, retry_within: float = 0.0, exclude_domains: Sequence[str] = ()) -> int:
        """Сколько ещё есть работы: в очереди, в работе и повторы в ближайшие ``retry_within`` с."""
        now = _now()
        skip = ""
        params: list[Any] = [now + retry_within]
        excluded = [d for d in exclude_domains if d]
        if excluded:
            skip = f" AND (domain IS NULL OR domain NOT IN ({','.join('?' * len(excluded))}))"
            params.extend(excluded)
        if self._hosts_table():
            # хост на паузе дольше retry_within (429/503) — его задания ждут в очереди, докачку не держат
            skip += (" AND (domain IS NULL OR COALESCE((SELECT h.pause_until FROM download_hosts h"
                     " WHERE h.host = downloads.domain), 0) <= ?)")
            params.append(now + retry_within)
        row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM downloads WHERE (status IN ('pending', 'in_progress')"
            " OR (status = 'failed' AND (next_retry_at IS NULL OR next_retry_at <= ?)))" + skip,
            params,
        )
        return int(row["n"]) if row else 0

    def owned_in_progress(self, owner: str) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM downloads WHERE status = 'in_progress' AND lease_owner = ?",
            (owner,),
        )
        return int(row["n"]) if row else 0

    def release_owned(self, owner: str) -> int:
        """Свои незавершённые аренды — обратно в очередь (остановка, сироты)."""
        cursor = self.db.execute(
            "UPDATE downloads SET status = 'pending', lease_owner = NULL, lease_expires_at = NULL, "
            "attempts = MAX(attempts - 1, 0) WHERE status = 'in_progress' AND lease_owner = ?",
            (owner,),
        )
        return cursor.rowcount or 0

    def release_download(self, download_id: int) -> None:
        """Одно задание — обратно в очередь без вердикта; попытка не засчитывается."""
        self.db.execute(
            "UPDATE downloads SET status = 'pending', lease_owner = NULL, lease_expires_at = NULL, "
            "attempts = MAX(attempts - 1, 0) WHERE download_id = ? AND status = 'in_progress'",
            (download_id,),
        )

    def _finish(self, download_id: int, status: str, **fields: Any) -> None:
        sets = ["status = ?", "lease_owner = NULL", "lease_expires_at = NULL", "updated_at = ?"]
        params: list[Any] = [status, _now()]
        for key, value in fields.items():
            sets.append(f"{key} = ?")
            params.append(value)
        params.append(download_id)
        self.db.execute(f"UPDATE downloads SET {', '.join(sets)} WHERE download_id = ?", params)

    def mark_done(self, download_id: int, *, http_status: int, image_id: Optional[int],
                  sha256: Optional[str]) -> None:
        self._finish(download_id, "done", http_status=http_status, image_id=image_id,
                     sha256=sha256, last_error=None, next_retry_at=None)

    def mark_gone(self, download_id: int, *, http_status: Optional[int], error: str) -> None:
        self._finish(download_id, "gone", http_status=http_status, last_error=error[:500])

    def mark_skipped(self, download_id: int, *, http_status: Optional[int], error: str) -> None:
        self._finish(download_id, "skipped", http_status=http_status, last_error=error[:500])

    def mark_failed(
        self,
        download_id: int,
        *,
        attempts: int,
        http_status: Optional[int],
        error: str,
        retry_in: float,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> str:
        status = LINK_DEAD if attempts >= max_attempts else "failed"
        self._finish(
            download_id, status, http_status=http_status, last_error=error[:500],
            next_retry_at=None if status == LINK_DEAD else _now() + retry_in,
        )
        return status

    def release_stale(self, owner: Optional[str] = None) -> int:
        """После kill -9: брошенные in_progress снова в очередь (попытка засчитана)."""
        now = _now()
        rows = self.db.query_all(
            "SELECT download_id, lease_owner, lease_expires_at FROM downloads "
            "WHERE status = 'in_progress'"
        )
        stale = [
            int(r["download_id"]) for r in rows
            if r["lease_owner"] is None
            or (r["lease_expires_at"] is not None and r["lease_expires_at"] < now)
            or (r["lease_owner"] != owner and not owner_alive(r["lease_owner"]))
        ]
        for start in range(0, len(stale), 500):
            chunk = stale[start:start + 500]
            self.db.execute(
                "UPDATE downloads SET status = 'pending', lease_owner = NULL, "
                f"lease_expires_at = NULL WHERE download_id IN ({','.join('?' * len(chunk))})",
                chunk,
            )
        return len(stale)
    def stats(self) -> dict[str, int]:
        return {
            row["status"]: int(row["n"])
            for row in self.db.query_all("SELECT status, COUNT(*) AS n FROM downloads GROUP BY status")
        }

    # --- хранение и загрузки (4.12.2026): отложить без вердикта, продлить аренду, вернуть ---------

    def defer(self, download_id: int, *, retry_in: float, error: str) -> None:
        """«Не в этом прогоне», но не навсегда: ``failed`` с повтором через ``retry_in`` с.
        Попытка не расходуется (захват её прибавил — вычитаем): запроса не было."""
        now = _now()
        self.db.execute(
            "UPDATE downloads SET status = 'failed', lease_owner = NULL, lease_expires_at = NULL, "
            "attempts = MAX(attempts - 1, 0), next_retry_at = ?, last_error = ?, updated_at = ? "
            "WHERE download_id = ?",
            (now + retry_in, error[:500], now, download_id),
        )

    def extend_lease(self, download_id: int, owner: str, lease_seconds: float) -> bool:
        """Продлить свою аренду (долгая загрузка). False — задание уже не наше."""
        cursor = self.db.execute(
            "UPDATE downloads SET lease_expires_at = ? "
            "WHERE download_id = ? AND status = 'in_progress' AND lease_owner = ?",
            (_now() + lease_seconds, download_id, owner),
        )
        return bool(cursor.rowcount)

    def retry_failed(self, *, domain: Optional[str] = None) -> int:
        """``retry-failed``: неудачные и мёртвые загрузки — в очередь с чистым счётчиком
        (с ``domain`` — только этого домена, как и страницы)."""
        where = "status IN ('failed', 'dead')"
        params: list[Any] = []
        if domain:
            where += " AND domain = ?"
            params.append(urls.normalize_domain(domain) or domain)
        cursor = self.db.execute(
            "UPDATE downloads SET status = 'pending', attempts = 0, next_retry_at = NULL, "
            f"lease_owner = NULL, lease_expires_at = NULL WHERE {where}",
            params,
        )
        return cursor.rowcount or 0


    # --- общий на все процессы темп хоста картинок (download_hosts) --------------------------------

    def _hosts_table(self) -> bool:
        has = getattr(self, "_has_hosts", None)
        if has is None:
            has = self.db.query_one(
                "SELECT 1 AS x FROM sqlite_master WHERE type = 'table' AND name = 'download_hosts'") is not None
            self._has_hosts = has
        return has

    def host_state(self, host: str) -> Optional[sqlite3.Row]:
        if not host or not self._hosts_table():
            return None
        return self.db.query_one("SELECT * FROM download_hosts WHERE host = ?", (host,))

    def host_in_flight(self, host: str) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM downloads WHERE domain = ? AND status = 'in_progress' "
            "AND lease_expires_at >= ?", (host, _now()))
        return int(row["n"]) if row else 0

    def host_grow(self, host: str, *, successes: int, since: float, cap: int,
                  floor_delay: float = 0.0, step: float = 0.05) -> None:
        """Серия ``successes`` успехов этого процесса без замедления хоста (никто не тормозил с
        ``since``): предел +1 (до ``cap``), пауза короче. Иначе — только счётчик успехов."""
        if not host or not self._hosts_table():
            return
        now = _now()
        with self.db.transaction():
            self.db.execute(
                "INSERT OR IGNORE INTO download_hosts (host, concurrency, delay_s, next_at, updated_at) "
                "VALUES (?, ?, ?, 0, ?)", (host, HOST_START_CONCURRENCY, max(HOST_MIN_DELAY_S, floor_delay), now))
            self.db.execute(
                "UPDATE download_hosts SET ok = ok + ?, updated_at = ?, "
                "concurrency = CASE WHEN COALESCE(throttled_at, 0) < ? AND COALESCE(pause_until, 0) <= ? "
                "  THEN MIN(MAX(concurrency, ?), concurrency + 1) ELSE concurrency END, "
                "delay_s = CASE WHEN COALESCE(throttled_at, 0) < ? THEN MAX(?, delay_s - ?) ELSE delay_s END "
                "WHERE host = ?",
                (successes, now, since, now, cap, since, floor_delay, step * successes, host),
            )

    def host_throttle(self, host: str, *, pause_seconds: float, max_delay: float = 30.0) -> None:
        """429/503/таймаут: предел вдвое (не чаще раза в HOST_HALVE_WINDOW_S — сто процессов, получивших
        429 одновременно, не обрушат его до 1 разом), пауза между запросами вдвое, и пауза хоста."""
        if not host or not self._hosts_table():
            return
        now = _now()
        with self.db.transaction():
            self.db.execute(
                "INSERT OR IGNORE INTO download_hosts (host, concurrency, delay_s, next_at, updated_at) "
                "VALUES (?, ?, ?, 0, ?)", (host, HOST_START_CONCURRENCY, HOST_MIN_DELAY_S, now))
            self.db.execute(
                "UPDATE download_hosts SET concurrency = MAX(1, concurrency / 2), "
                "delay_s = MIN(?, MAX(delay_s, 0.5) * 2), throttled_at = ? "
                "WHERE host = ? AND COALESCE(throttled_at, 0) < ?",
                (max_delay, now, host, now - HOST_HALVE_WINDOW_S),
            )
            self.db.execute(
                "UPDATE download_hosts SET pause_until = MAX(COALESCE(pause_until, 0), ?), "
                "throttled = throttled + 1, updated_at = ? WHERE host = ?",
                (now + pause_seconds, now, host),
            )

    def host_page_domains(self, host: str, limit: int = 500) -> int:
        """У скольких сайтов (доменов страниц) встречались картинки этого хоста: общий CDN — ≥ 3."""
        seen = set()
        for row in self.db.query_all(
                "SELECT DISTINCT page_url FROM downloads WHERE domain = ? AND page_url IS NOT NULL LIMIT ?",
                (host, limit)):
            domain = urls.normalize_domain(row["page_url"])
            if domain:
                seen.add(domain)
        return len(seen)


# общий на все процессы предел загрузок с хоста картинок: старт, пауза между началами, окно «вдвое»
HOST_START_CONCURRENCY = 2
HOST_MIN_DELAY_S = 0.1
HOST_HALVE_WINDOW_S = 5.0
# хост свободен: идущих загрузок (живые аренды во всех процессах) меньше его предела и пауза прошла.
# Параметры: now (аренда жива), старт предела (строки хоста ещё нет), now (next_at/pause_until)
_HOST_FREE_SQL = (
    " AND (domain IS NULL OR ("
    "(SELECT COUNT(*) FROM downloads d2 WHERE d2.domain = downloads.domain AND d2.status = 'in_progress'"
    " AND d2.lease_expires_at >= ?)"
    " < COALESCE((SELECT h.concurrency FROM download_hosts h WHERE h.host = downloads.domain), ?)"
    " AND COALESCE((SELECT MAX(h.next_at, COALESCE(h.pause_until, 0)) FROM download_hosts h"
    " WHERE h.host = downloads.domain), 0) <= ?))"
)

# повторная постановка уже известного адреса возвращает его в очередь, только если прошлый
# вердикт был временным: «в этом прогоне не гадаем» (раньше писался навсегда как skipped) или
# браузер снова получил эту картинку (capture-retry), а загрузчик её раньше не дождался (dead/gone)
_DOWNLOAD_REVIVE_SQL = (
    "((downloads.status = 'skipped' AND downloads.last_error LIKE 'guess_off%')"
    " OR (excluded.kind = 'capture-retry' AND downloads.status IN ('failed', 'dead', 'gone')))"
)
