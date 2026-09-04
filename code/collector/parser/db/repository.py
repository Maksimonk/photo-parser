"""Repositories: all SQL for images/runs lives here, nowhere else."""

from __future__ import annotations

import sqlite3
from typing import Any, Iterable, Iterator, Optional, Sequence

from .. import urls
from .connection import SUPPORTS_RETURNING, Database
from .models import (
    DOWNLOAD_DELETED,
    DOWNLOAD_DOWNLOADED,
    DOWNLOAD_FAILED,
    DOWNLOAD_PENDING,
    ImageRecord,
    KEEP_REJECT,
    utcnow,
)

# колонки, которые нельзя перетирать при повторной встрече того же URL:
# первое обнаружение и создание записи — исторические факты
_UPSERT_KEEP_ORIGINAL = frozenset({"image_id", "source_url_key", "discovered_at", "created_at"})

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
        source_url = row["source_url"]
        row["source_url_key"] = urls.url_key(source_url)
        row.setdefault("image_domain", urls.normalize_domain(source_url))
        page_url = row.get("page_url")
        if page_url:
            row.setdefault("page_domain", urls.normalize_domain(page_url))
        # domain = домен страницы, а не CDN: датасет группируется по сайтам-источникам,
        # а картинки одного сайта могут лежать на десятке разных CDN
        row.setdefault("domain", row.get("page_domain") or row["image_domain"])
        now = utcnow()
        row.setdefault("discovered_at", now)
        row["created_at"] = row.get("created_at") or now
        row["updated_at"] = now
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
            cursor = self.db.execute(f"{sql} RETURNING image_id", params)
            fetched = cursor.fetchone()
            if fetched:
                return int(fetched[0])
        self.db.execute(sql, params)
        existing = self.db.query_one(
            "SELECT image_id FROM images WHERE source_url_key = ?", (row["source_url_key"],)
        )
        return int(existing["image_id"]) if existing else 0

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

    def get(self, image_id: int) -> Optional[sqlite3.Row]:
        return self.db.query_one("SELECT * FROM images WHERE image_id = ?", (image_id,))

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

    def find_by_phash(self, phash: str) -> list[sqlite3.Row]:
        if not phash:
            return []
        return self.db.query_all(
            "SELECT * FROM images WHERE phash = ? ORDER BY image_id", (phash,)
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
            keep_status=KEEP_REJECT,
            reject_reason=reason,
            reviewed_at=utcnow(),
            reviewed_by="rule",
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

    # --- классификация -------------------------------------------------------

    def update_classification(
        self,
        image_id: int,
        keep_status: str,
        *,
        reject_reason: Optional[str] = None,
        reviewed_by: str = "manual",
    ) -> None:
        self.update(
            image_id,
            keep_status=keep_status,
            reject_reason=reject_reason,
            reviewed_at=utcnow(),
            reviewed_by=reviewed_by,
        )

    def update_ml(self, image_id: int, **fields: Any) -> None:
        """Обогащение ML-полями: has_person, face_count, quality_score, embedding_path…"""
        if "has_person" in fields and fields["has_person"] is not None:
            fields["has_person"] = int(bool(fields["has_person"]))
        if "has_face" in fields and fields["has_face"] is not None:
            fields["has_face"] = int(bool(fields["has_face"]))
        self.update(image_id, **fields)

    def update_dom_meta(self, meta_by_url: dict[str, dict[str, Any]]) -> int:
        """Дописать alt/title/caption со страницы к уже сохранённым строкам.

        DOM разбирается после скролла, когда картинки давно скачаны, поэтому
        подписи приходят отдельным апдейтом по нормализованному URL.
        """
        if not meta_by_url:
            return 0
        touched = 0
        now = utcnow()
        with self.db.transaction():
            for url, meta in meta_by_url.items():
                alt = meta.get("alt") or None
                title = meta.get("title") or None
                caption = meta.get("caption") or None
                if not (alt or title or caption):
                    continue
                cursor = self.db.execute(
                    """
                    UPDATE images
                       SET alt_text = COALESCE(alt_text, ?),
                           title = COALESCE(title, ?),
                           caption = COALESCE(caption, ?),
                           updated_at = ?
                     WHERE source_url_key = ?
                    """,
                    (alt, title, caption, now, urls.url_key(url)),
                )
                touched += cursor.rowcount or 0
        return touched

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
                           keep_status = CASE keep_status
                               WHEN 'unknown' THEN 'reject' ELSE keep_status END,
                           reject_reason = COALESCE(reject_reason, 'run_deleted'),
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
        by_keep = {
            row["keep_status"]: row["n"]
            for row in self.db.query_all(
                "SELECT keep_status, COUNT(*) AS n FROM images GROUP BY keep_status"
            )
        }
        top_domains = [
            (row["domain"], row["n"])
            for row in self.db.query_all(
                "SELECT domain, COUNT(*) AS n FROM images GROUP BY domain "
                "ORDER BY n DESC LIMIT 10"
            )
        ]
        return {
            "total": self.count(),
            "duplicates": self.count("duplicate_of IS NOT NULL"),
            "need_phash": self.count("phash IS NULL AND download_status = 'downloaded'"),
            "need_person": self.count("has_person IS NULL AND download_status = 'downloaded'"),
            "by_download_status": by_status,
            "by_keep_status": by_keep,
            "top_domains": top_domains,
        }


class RunRepository:
    def __init__(self, db: Database):
        self.db = db

    def ensure(
        self,
        run_id: int,
        *,
        out_dir: Optional[str] = None,
        all_dir: Optional[str] = None,
        started_at: Optional[str] = None,
    ) -> int:
        """Создать строку прогона, если её ещё нет.

        images.run_id — внешний ключ, поэтому запись прогона должна существовать
        до первой картинки; повторный вызов ничего не меняет.
        """
        self.db.execute(
            """
            INSERT INTO runs (run_id, status, out_dir, all_dir, started_at)
            VALUES (?, 'running', ?, ?, ?)
            ON CONFLICT(run_id) DO NOTHING
            """,
            (run_id, out_dir, all_dir, started_at or utcnow()),
        )
        return run_id

    def start(
        self,
        run_id: int,
        *,
        url: str,
        out_dir: str,
        all_dir: str,
        parser_version: str,
        started_at: Optional[str] = None,
    ) -> int:
        self.db.execute(
            """
            INSERT INTO runs (run_id, status, url, out_dir, all_dir, parser_version, started_at)
            VALUES (?, 'running', ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status = 'running', url = excluded.url, out_dir = excluded.out_dir,
                all_dir = excluded.all_dir, parser_version = excluded.parser_version,
                started_at = excluded.started_at
            """,
            (run_id, url, out_dir, all_dir, parser_version, started_at or utcnow()),
        )
        return run_id

    def finish(
        self,
        run_id: int,
        *,
        saved: int,
        skipped_duplicates: int,
        skipped_empty: int,
        capture_errors: int,
        status: str = "finished",
    ) -> None:
        self.db.execute(
            """
            UPDATE runs
               SET status = ?, finished_at = ?, saved = ?, skipped_duplicates = ?,
                   skipped_empty = ?, capture_errors = ?
             WHERE run_id = ?
            """,
            (
                status,
                utcnow(),
                saved,
                skipped_duplicates,
                skipped_empty,
                capture_errors,
                run_id,
            ),
        )

    def max_run_id(self) -> int:
        row = self.db.query_one("SELECT COALESCE(MAX(run_id), 0) AS n FROM runs")
        return int(row["n"]) if row else 0

    def mark_deleted(self, run_id: int) -> None:
        self.db.execute("UPDATE runs SET status = 'deleted' WHERE run_id = ?", (run_id,))

    def get(self, run_id: int) -> Optional[sqlite3.Row]:
        return self.db.query_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))


class LinkRepository:
    """Очередь страниц: NULL / parsing / failed / parsed."""

    def __init__(self, db: Database):
        self.db = db

    def max_link_id(self) -> int:
        row = self.db.query_one("SELECT COALESCE(MAX(link_id), 0) AS n FROM links")
        return int(row["n"]) if row else 0

    def next_link_id(self) -> int:
        """Как у фото и прогонов: максимальный существующий + 1, пропуски не заполняются."""
        return self.max_link_id() + 1

    def add_discovered(
        self,
        urls: Sequence[str],
        *,
        source_url: str,
        depth: int,
        domain: Optional[str] = None,
    ) -> int:
        """Добавить найденные ссылки. Уже известные не дублируются; статус не сбрасывается.

        ``domain`` у каждой строки — домен самого URL (page_domain), не исходного сайта.
        Так очередь может сначала исчерпать свой сайт, потом внешние.
        """
        from .. import urls as urlmod

        now = utcnow()
        before = self.count()
        with self.db.transaction():
            next_id = self.next_link_id()
            for url in urls:
                key = urlmod.page_url_key(url)
                if not key:
                    continue
                host = urlmod.normalize_domain(url) or domain or ""
                if not host:
                    continue
                found = self.db.query_one(
                    "SELECT link_id FROM links WHERE url_key = ?", (key,)
                )
                if found:
                    self.db.execute(
                        "UPDATE links SET depth = MIN(depth, ?) WHERE url_key = ?",
                        (depth, key),
                    )
                    continue
                self.db.execute(
                    """
                    INSERT INTO links
                        (link_id, url, source_url, status, url_key, domain, depth, discovered_at)
                    VALUES (?, ?, ?, NULL, ?, ?, ?, ?)
                    """,
                    (next_id, url, source_url, key, host, depth, now),
                )
                next_id += 1
        return self.count() - before

    def mark_parsing(self, url: str, *, source_url: Optional[str] = None,
                     depth: int = 0, domain: Optional[str] = None,
                     allow_reparse: bool = False) -> None:
        """Страница сейчас в работе. Не трогает уже parsed, если не ``allow_reparse``."""
        from .. import urls as urlmod

        key = urlmod.page_url_key(url)
        now = utcnow()
        domain = domain or urlmod.normalize_domain(url)
        source = source_url or url
        found = self.db.query_one(
            "SELECT link_id, status FROM links WHERE url_key = ?", (key,)
        )
        if found:
            if found["status"] == "parsed" and not allow_reparse:
                return
            self.db.execute(
                "UPDATE links SET status = 'parsing', parsed_at = NULL WHERE url_key = ?",
                (key,),
            )
            return
        self.db.execute(
            """
            INSERT INTO links
                (link_id, url, source_url, status, url_key, domain, depth, discovered_at)
            VALUES (?, ?, ?, 'parsing', ?, ?, ?, ?)
            """,
            (self.next_link_id(), url, source, key, domain, depth, now),
        )

    def mark_failed(self, url: str) -> None:
        """Вылет при разборе. Не трогает уже parsed."""
        from .. import urls as urlmod

        self.db.execute(
            """
            UPDATE links
               SET status = 'failed', parsed_at = NULL
             WHERE url_key = ? AND (status IS NULL OR status IN ('parsing', 'failed'))
            """,
            (urlmod.page_url_key(url),),
        )

    def mark_parsed(self, url: str, *, source_url: Optional[str] = None,
                    depth: int = 0, domain: Optional[str] = None) -> None:
        from .. import urls as urlmod

        key = urlmod.page_url_key(url)
        now = utcnow()
        domain = domain or urlmod.normalize_domain(url)
        source = source_url or url
        found = self.db.query_one(
            "SELECT link_id FROM links WHERE url_key = ?", (key,)
        )
        if found:
            self.db.execute(
                "UPDATE links SET status = 'parsed', parsed_at = ? WHERE url_key = ?",
                (now, key),
            )
            return
        self.db.execute(
            """
            INSERT INTO links
                (link_id, url, source_url, status, url_key, domain, depth, discovered_at, parsed_at)
            VALUES (?, ?, ?, 'parsed', ?, ?, ?, ?, ?)
            """,
            (self.next_link_id(), url, source, key, domain, depth, now, now),
        )

    def is_parsed(self, url: str) -> bool:
        from .. import urls as urlmod

        row = self.db.query_one(
            "SELECT status FROM links WHERE url_key = ?", (urlmod.page_url_key(url),)
        )
        return bool(row and row["status"] == "parsed")

    def next_unparsed(
        self,
        domain: str,
        max_depth: int,
        exclude_keys: Iterable[str] = (),
        *,
        reparse_domain: bool = False,
        reparse_all: bool = False,
        same_domain_only: bool = False,
        start_domain: Optional[str] = None,
    ) -> Optional[sqlite3.Row]:
        """Следующая страница: сначала тот же domain (page_domain), потом внешние.

        В очередь: ``NULL``, ``parsing`` (прерванный), ``failed`` (повтор). ``parsed`` — нет,
        кроме ``reparse_domain`` (стартовый домен) / ``reparse_all``.

        Пока на ``domain`` есть такие ссылки (глубина, не из exclude_keys) — внешние
        не возвращаются. Когда свой сайт исчерпан — ближайшая внешняя ссылка.

        ``exclude_keys`` — url_key, которые уже пробовали в этом запуске:
        в этом прогоне повторять нельзя.
        """
        origin = start_domain or domain
        same = self._next_unparsed_row(
            max_depth,
            exclude_keys,
            "domain = ?",
            (domain,),
            include_parsed=reparse_all or (reparse_domain and domain == origin),
        )
        if same is not None:
            return same
        if same_domain_only:
            return None
        return self._next_unparsed_row(
            max_depth,
            exclude_keys,
            "domain != ?",
            (domain,),
            include_parsed=reparse_all,
        )

    def _next_unparsed_row(
        self,
        max_depth: int,
        exclude_keys: Iterable[str],
        domain_sql: str,
        domain_params: Sequence[Any],
        *,
        include_parsed: bool = False,
    ) -> Optional[sqlite3.Row]:
        params: list[Any] = [*domain_params, max_depth]
        exclude_sql = ""
        if exclude_keys:
            placeholders = ",".join("?" * len(exclude_keys))
            exclude_sql = f" AND url_key NOT IN ({placeholders})"
            params.extend(exclude_keys)
        if include_parsed:
            status_sql = (
                "(status IS NULL OR status IN ('parsing', 'failed', 'parsed'))"
            )
        else:
            status_sql = "(status IS NULL OR status IN ('parsing', 'failed'))"
        return self.db.query_one(
            f"""
            SELECT * FROM links
             WHERE {domain_sql}
               AND {status_sql}
               AND depth <= ? AND depth >= 1
             {exclude_sql}
             ORDER BY depth, link_id
             LIMIT 1
            """,
            params,
        )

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
            }
        return {
            "total": self.count(),
            "parsed": self.count("status = 'parsed'"),
            "parsing": self.count("status = 'parsing'"),
            "failed": self.count("status = 'failed'"),
            "pending": self.count("status IS NULL"),
        }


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
        parsed_anyway: bool = False,
    ) -> int:
        """Каждая попытка — новая строка: повторные заходы тоже нужны в истории."""
        now = utcnow()
        key = urls.page_url_key(url)
        domain = urls.normalize_domain(url) or None
        cursor = self.db.execute(
            """
            INSERT INTO blocked_attempts
                (run_id, url, url_key, domain, by_domain, by_url,
                 by_pattern, matched_pattern, parsed_anyway, attempted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                url,
                key,
                domain,
                int(bool(by_domain)),
                int(bool(by_url)),
                int(bool(by_pattern)),
                matched_pattern,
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
