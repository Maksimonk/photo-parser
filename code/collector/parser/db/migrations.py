"""Schema migrations: forward-only, tracked in ``schema_migrations``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from ..clock import stamp
from .connection import Database


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    statements: tuple[str, ...] = ()
    # для перестройки таблицы: нужен свой контроль над PRAGMA и транзакцией
    run: Optional[Callable[[Database], None]] = field(default=None, compare=False)
    # True: run() и запись в schema_migrations — одна транзакция (kill посередине
    # не оставит применённую, но не записанную миграцию)
    atomic: bool = False


# Индексы вынесены в константы: их придётся создавать заново, если таблицу
# когда-нибудь перестроят (DROP TABLE уносит с собой индексы и триггеры).
_CORE_INDEXES = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_images_source_url_key ON images(source_url_key)",
    "CREATE INDEX IF NOT EXISTS idx_images_domain ON images(domain)",
    "CREATE INDEX IF NOT EXISTS idx_images_page_url ON images(page_url)",
    "CREATE INDEX IF NOT EXISTS idx_images_sha256 ON images(sha256) WHERE sha256 IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_images_download_status "
    "ON images(download_status, download_attempts)",
    "CREATE INDEX IF NOT EXISTS idx_images_keep_status ON images(keep_status)",
    "CREATE INDEX IF NOT EXISTS idx_images_downloaded_at ON images(downloaded_at)",
    "CREATE INDEX IF NOT EXISTS idx_images_created_at ON images(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_images_dimensions ON images(width, height)",
    "CREATE INDEX IF NOT EXISTS idx_images_run ON images(run_id)",
)

_CORE_INDEXES_TECHNICAL = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_images_source_url_key ON images(source_url_key)",
    "CREATE INDEX IF NOT EXISTS idx_images_domain ON images(domain)",
    "CREATE INDEX IF NOT EXISTS idx_images_page_url ON images(page_url)",
    "CREATE INDEX IF NOT EXISTS idx_images_sha256 ON images(sha256) WHERE sha256 IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_images_download_status "
    "ON images(download_status, download_attempts)",
    "CREATE INDEX IF NOT EXISTS idx_images_downloaded_at ON images(downloaded_at)",
    "CREATE INDEX IF NOT EXISTS idx_images_created_at ON images(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_images_dimensions ON images(width, height)",
    "CREATE INDEX IF NOT EXISTS idx_images_run ON images(run_id)",
)

_IMAGES_TECHNICAL_COLUMNS = (
    "image_id, run_id, source_type, domain, page_domain, image_domain, "
    "source_url, source_url_key, page_url, page_title, path, format, file_size, "
    "width, height, color_mode, frame_count, sha256, phash, phash_algo, "
    "duplicate_of, frame_url, discovered_at, downloaded_at, download_status, "
    "download_attempts, http_status, error, etag, last_modified, alt_text, "
    "title, caption, metadata_json, created_at, updated_at"
)

_IMAGES_TECHNICAL_TABLE = """
    CREATE TABLE images_new (
        image_id            INTEGER PRIMARY KEY,
        run_id              INTEGER REFERENCES runs(run_id) ON DELETE SET NULL,
        source_type         TEXT    NOT NULL DEFAULT 'website',
        domain              TEXT,
        page_domain         TEXT,
        image_domain        TEXT,
        source_url          TEXT    NOT NULL,
        source_url_key      TEXT    NOT NULL,
        page_url            TEXT,
        page_title          TEXT,
        path                TEXT,
        format              TEXT,
        file_size           INTEGER,
        width               INTEGER,
        height              INTEGER,
        color_mode          TEXT,
        frame_count         INTEGER,
        sha256              TEXT,
        phash               TEXT,
        phash_algo          TEXT,
        duplicate_of        INTEGER REFERENCES images_new(image_id),
        frame_url           TEXT,
        discovered_at       TEXT    NOT NULL,
        downloaded_at       TEXT,
        download_status     TEXT    NOT NULL DEFAULT 'pending'
                            CHECK (download_status IN
                                ('pending','downloading','downloaded','duplicate',
                                 'failed','skipped','deleted')),
        download_attempts   INTEGER NOT NULL DEFAULT 0,
        http_status         INTEGER,
        error               TEXT,
        etag                TEXT,
        last_modified       TEXT,
        alt_text            TEXT,
        title               TEXT,
        caption             TEXT,
        metadata_json       TEXT,
        created_at          TEXT    NOT NULL,
        updated_at          TEXT    NOT NULL
    )
"""

_LINKS_WITH_BLOCKED = """
    CREATE TABLE links_new (
        link_id        INTEGER PRIMARY KEY,
        url            TEXT    NOT NULL,
        source_url     TEXT    NOT NULL,
        status         TEXT
                       CHECK (status IS NULL OR status IN
                           ('parsing', 'parsed', 'failed', 'blocked')),
        url_key        TEXT    NOT NULL,
        domain         TEXT,
        depth          INTEGER NOT NULL DEFAULT 1,
        discovered_at  TEXT    NOT NULL,
        parsed_at      TEXT
    )
"""

_LINKS_WITH_POPUP = """
    CREATE TABLE links_new (
        link_id        INTEGER PRIMARY KEY,
        url            TEXT    NOT NULL,
        source_url     TEXT    NOT NULL,
        status         TEXT
                       CHECK (status IS NULL OR status IN
                           ('parsing', 'parsed', 'failed', 'blocked', 'popup_closed')),
        url_key        TEXT    NOT NULL,
        domain         TEXT,
        depth          INTEGER NOT NULL DEFAULT 1,
        discovered_at  TEXT    NOT NULL,
        parsed_at      TEXT
    )
"""

_LINKS_COPY = (
    "INSERT INTO links_new "
    "(link_id, url, source_url, status, url_key, domain, "
    "depth, discovered_at, parsed_at) "
    "SELECT link_id, url, source_url, status, url_key, domain, "
    "depth, discovered_at, parsed_at FROM links"
)

_DEDUP_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_images_phash ON images(phash) WHERE phash IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_images_duplicate_of "
    "ON images(duplicate_of) WHERE duplicate_of IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_images_needs_phash ON images(image_id) "
    "WHERE phash IS NULL AND download_status = 'downloaded'",
)

_ML_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_images_needs_person ON images(image_id) "
    "WHERE has_person IS NULL AND download_status = 'downloaded'",
    "CREATE INDEX IF NOT EXISTS idx_images_needs_face ON images(image_id) "
    "WHERE has_face IS NULL AND download_status = 'downloaded'",
)

_LINKS_INDEXES = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_links_url_key ON links(url_key)",
    "CREATE INDEX IF NOT EXISTS idx_links_queue ON links(domain, status, depth)",
)

_BLOCKED_ATTEMPTS = (
    """
    CREATE TABLE IF NOT EXISTS blocked_attempts (
        attempt_id     INTEGER PRIMARY KEY,
        run_id         INTEGER REFERENCES runs(run_id) ON DELETE SET NULL,
        url            TEXT    NOT NULL,
        url_key        TEXT    NOT NULL,
        domain         TEXT,
        by_domain      INTEGER NOT NULL DEFAULT 0,
        by_url         INTEGER NOT NULL DEFAULT 0,
        parsed_anyway  INTEGER NOT NULL DEFAULT 0,
        attempted_at   TEXT    NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_blocked_attempts_url_key ON blocked_attempts(url_key)",
    "CREATE INDEX IF NOT EXISTS idx_blocked_attempts_domain ON blocked_attempts(domain)",
    "CREATE INDEX IF NOT EXISTS idx_blocked_attempts_run ON blocked_attempts(run_id)",
)

_TOUCH_TRIGGER = """
    CREATE TRIGGER IF NOT EXISTS images_touch_updated_at
    AFTER UPDATE ON images FOR EACH ROW
    WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE images
           SET updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
         WHERE image_id = NEW.image_id;
    END
"""

_001_INITIAL = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id              INTEGER PRIMARY KEY,
        status              TEXT    NOT NULL DEFAULT 'running',
        url                 TEXT,
        out_dir             TEXT,
        all_dir             TEXT,
        parser_version      TEXT,
        started_at          TEXT    NOT NULL,
        finished_at         TEXT,
        saved               INTEGER NOT NULL DEFAULT 0,
        skipped_duplicates  INTEGER NOT NULL DEFAULT 0,
        skipped_empty       INTEGER NOT NULL DEFAULT 0,
        capture_errors      INTEGER NOT NULL DEFAULT 0,
        metadata_json       TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS images (
        image_id            INTEGER PRIMARY KEY,
        run_id              INTEGER REFERENCES runs(run_id) ON DELETE SET NULL,
        source_type         TEXT    NOT NULL DEFAULT 'website',
        domain              TEXT,
        page_domain         TEXT,
        image_domain        TEXT,
        source_url          TEXT    NOT NULL,
        source_url_key      TEXT    NOT NULL,
        page_url            TEXT,
        page_title          TEXT,
        path                TEXT,
        format              TEXT,
        file_size           INTEGER,
        width               INTEGER,
        height              INTEGER,
        color_mode          TEXT,
        frame_count         INTEGER,
        sha256              TEXT,
        phash               TEXT,
        phash_algo          TEXT,
        duplicate_of        INTEGER REFERENCES images(image_id),
        frame_url           TEXT,
        discovered_at       TEXT    NOT NULL,
        downloaded_at       TEXT,
        download_status     TEXT    NOT NULL DEFAULT 'pending'
                            CHECK (download_status IN
                                ('pending','downloading','downloaded','duplicate',
                                 'failed','skipped','deleted')),
        download_attempts   INTEGER NOT NULL DEFAULT 0,
        http_status         INTEGER,
        error               TEXT,
        etag                TEXT,
        last_modified       TEXT,
        alt_text            TEXT,
        title               TEXT,
        caption             TEXT,
        keep_status         TEXT    NOT NULL DEFAULT 'unknown'
                            CHECK (keep_status IN ('unknown','keep','review','reject')),
        reject_reason       TEXT,
        reviewed_at         TEXT,
        reviewed_by         TEXT,
        has_person          INTEGER,
        person_count        INTEGER,
        has_face            INTEGER,
        face_count          INTEGER,
        quality_score       REAL,
        blur_score          REAL,
        aesthetic_score     REAL,
        embedding_path      TEXT,
        metadata_json       TEXT,
        created_at          TEXT    NOT NULL,
        updated_at          TEXT    NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS links (
        link_id        INTEGER PRIMARY KEY,
        url            TEXT    NOT NULL,
        source_url     TEXT    NOT NULL,
        status         TEXT
                       CHECK (status IS NULL OR status IN ('parsing', 'parsed', 'failed')),
        url_key        TEXT    NOT NULL,
        domain         TEXT,
        depth          INTEGER NOT NULL DEFAULT 1,
        discovered_at  TEXT    NOT NULL,
        parsed_at      TEXT
    )
    """,
    *_CORE_INDEXES,
    *_DEDUP_INDEXES,
    *_ML_INDEXES,
    *_LINKS_INDEXES,
    _TOUCH_TRIGGER,
)


def _run_007_links_popup_closed(db: Database) -> None:
    """В links.status добавить popup_closed (всплывающая вкладка, не парсим)."""
    db.execute("PRAGMA foreign_keys = OFF")
    try:
        with db.transaction():
            db.execute(_LINKS_WITH_POPUP)
            db.execute(_LINKS_COPY)
            db.execute("DROP TABLE links")
            db.execute("ALTER TABLE links_new RENAME TO links")
            for statement in _LINKS_INDEXES:
                db.execute(statement)
    finally:
        db.execute("PRAGMA foreign_keys = ON")


def _run_006_drop_runs_out_dir(db: Database) -> None:
    """Папки прогона больше нет — колонка out_dir только мешала."""
    cols = {row["name"] for row in db.query_all("PRAGMA table_info(runs)")}
    if "out_dir" not in cols:
        return
    db.execute("ALTER TABLE runs DROP COLUMN out_dir")


def _run_004_split_analysis(db: Database) -> None:
    """Убрать ML/keep из images; в links.status добавить blocked."""
    db.execute("PRAGMA foreign_keys = OFF")
    try:
        with db.transaction():
            db.execute(_IMAGES_TECHNICAL_TABLE)
            db.execute(
                f"INSERT INTO images_new ({_IMAGES_TECHNICAL_COLUMNS}) "
                f"SELECT {_IMAGES_TECHNICAL_COLUMNS} FROM images"
            )
            db.execute("DROP TABLE images")
            db.execute("ALTER TABLE images_new RENAME TO images")
            for statement in (*_CORE_INDEXES_TECHNICAL, *_DEDUP_INDEXES, _TOUCH_TRIGGER):
                db.execute(statement)

            db.execute(_LINKS_WITH_BLOCKED)
            db.execute(_LINKS_COPY)
            db.execute("DROP TABLE links")
            db.execute("ALTER TABLE links_new RENAME TO links")
            for statement in _LINKS_INDEXES:
                db.execute(statement)
    finally:
        db.execute("PRAGMA foreign_keys = ON")


# --- 008+: отказоустойчивая очередь и хранилище по содержимому ---------------
# Новые машинные метки времени (аренды, повторы, heartbeat) — epoch REAL (UTC):
# их сравнивают в SQL (``next_retry_at <= ?``), а строки «12.09.2026 …» не сортируются.

LINK_STATUSES_V8 = (
    "parsing", "parsed", "failed", "blocked", "popup_closed",
    # новые: капча/антибот, 404/410, исчерпаны попытки, запрет robots.txt
    "captcha", "gone", "dead", "robots",
)

_LINKS_V8 = f"""
    CREATE TABLE links_new (
        link_id          INTEGER PRIMARY KEY,
        url              TEXT    NOT NULL,
        source_url       TEXT    NOT NULL,
        status           TEXT
                         CHECK (status IS NULL OR status IN
                             ({", ".join(repr(s) for s in LINK_STATUSES_V8)})),
        url_key          TEXT    NOT NULL,
        domain           TEXT,
        depth            INTEGER NOT NULL DEFAULT 1,
        discovered_at    TEXT    NOT NULL,
        parsed_at        TEXT,
        attempts         INTEGER NOT NULL DEFAULT 0,
        last_error       TEXT,
        http_status      INTEGER,
        final_url        TEXT,
        next_retry_at    REAL,
        lease_owner      TEXT,
        lease_expires_at REAL,
        last_attempt_at  REAL,
        last_run_id      INTEGER
    )
"""

_LINKS_V8_INDEXES = (
    *_LINKS_INDEXES,
    "CREATE INDEX IF NOT EXISTS idx_links_retry ON links(status, next_retry_at)",
    "CREATE INDEX IF NOT EXISTS idx_links_lease ON links(lease_expires_at) "
    "WHERE status = 'parsing'",
)


def _run_008_links_job_queue(db: Database) -> None:
    """links: попытки, last_error, аренда, повтор по времени и новые статусы.

    На links не ссылается ни один внешний ключ, поэтому перестройка идёт без
    отключения foreign_keys — внутри общей транзакции с записью версии.
    """
    db.execute(_LINKS_V8)
    db.execute(_LINKS_COPY)
    db.execute("DROP TABLE links")
    db.execute("ALTER TABLE links_new RENAME TO links")
    for statement in _LINKS_V8_INDEXES:
        db.execute(statement)


_RUNS_OWNER = (
    "ALTER TABLE runs ADD COLUMN pid INTEGER",
    "ALTER TABLE runs ADD COLUMN host TEXT",
    "ALTER TABLE runs ADD COLUMN heartbeat_at REAL",
    "ALTER TABLE runs ADD COLUMN stop_reason TEXT",
    "ALTER TABLE runs ADD COLUMN config_json TEXT",
    "ALTER TABLE runs ADD COLUMN stats_json TEXT",
    "CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status)",
)

_IMAGE_FILES = (
    # реестр содержимого: один sha256 — один файл на диске (как images в ТЗ)
    """
    CREATE TABLE IF NOT EXISTS image_files (
        sha256        TEXT PRIMARY KEY,
        path          TEXT NOT NULL,
        file_size     INTEGER,
        width         INTEGER,
        height        INTEGER,
        format        TEXT,
        phash         TEXT,
        phash_algo    TEXT,
        first_seen_at TEXT NOT NULL,
        verified_at   REAL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_image_files_path ON image_files(path)",
    "CREATE INDEX IF NOT EXISTS idx_image_files_phash ON image_files(phash) "
    "WHERE phash IS NOT NULL",
    # перенос уже скачанного: самая ранняя строка с файлом — владелец содержимого
    """
    INSERT OR IGNORE INTO image_files
        (sha256, path, file_size, width, height, format, phash, phash_algo, first_seen_at)
    SELECT sha256, path, file_size, width, height, format, phash, phash_algo, created_at
      FROM images
     WHERE download_status = 'downloaded' AND sha256 IS NOT NULL AND path IS NOT NULL
     ORDER BY image_id
    """,
)

DOWNLOAD_STATUSES_V11 = ("pending", "in_progress", "done", "failed", "gone", "skipped", "dead")

_DOWNLOADS = (
    # очередь прямых HTTP-загрузок (кандидаты из DOM, hi-res), отдельно от браузера
    f"""
    CREATE TABLE IF NOT EXISTS downloads (
        download_id      INTEGER PRIMARY KEY,
        source_url       TEXT    NOT NULL,
        source_url_key   TEXT    NOT NULL UNIQUE,
        page_url         TEXT,
        domain           TEXT,
        kind             TEXT    NOT NULL DEFAULT 'dom',
        status           TEXT    NOT NULL DEFAULT 'pending'
                         CHECK (status IN ({", ".join(repr(s) for s in DOWNLOAD_STATUSES_V11)})),
        attempts         INTEGER NOT NULL DEFAULT 0,
        http_status      INTEGER,
        last_error       TEXT,
        next_retry_at    REAL,
        lease_owner      TEXT,
        lease_expires_at REAL,
        image_id         INTEGER REFERENCES images(image_id) ON DELETE SET NULL,
        sha256           TEXT,
        run_id           INTEGER,
        created_at       REAL    NOT NULL,
        updated_at       REAL    NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_downloads_queue ON downloads(status, next_retry_at)",
    "CREATE INDEX IF NOT EXISTS idx_downloads_domain ON downloads(domain, status)",
)

_SITES = (
    # домен: robots.txt, вежливость (AIMD), бэкофф после 429/503/капчи
    """
    CREATE TABLE IF NOT EXISTS sites (
        domain             TEXT PRIMARY KEY,
        base_url           TEXT,
        robots_txt         TEXT,
        robots_status      INTEGER,
        robots_fetched_at  REAL,
        crawl_delay        REAL,
        delay_s            REAL,
        max_concurrency    INTEGER,
        backoff_until      REAL,
        consecutive_errors INTEGER NOT NULL DEFAULT 0,
        captcha_hits       INTEGER NOT NULL DEFAULT 0,
        pages_ok           INTEGER NOT NULL DEFAULT 0,
        pages_failed       INTEGER NOT NULL DEFAULT 0,
        status             TEXT    NOT NULL DEFAULT 'active',
        settings_json      TEXT,
        updated_at         REAL
    )
    """,
)

_OCCURRENCES = """
    CREATE TABLE IF NOT EXISTS image_occurrences (
        image_id      INTEGER NOT NULL REFERENCES images(image_id) ON DELETE CASCADE,
        page_key      TEXT    NOT NULL,
        page_url      TEXT,
        run_id        INTEGER,
        first_seen_at REAL    NOT NULL,
        PRIMARY KEY (image_id, page_key)
    ) WITHOUT ROWID
"""


def _run_012_image_occurrences(db: Database) -> None:
    """На каких страницах встречалась картинка; заполняем из images.page_url."""
    import time

    from .. import urls

    db.execute(_OCCURRENCES)
    db.execute("CREATE INDEX IF NOT EXISTS idx_occurrences_page ON image_occurrences(page_key)")
    now = time.time()
    last = 0
    while True:
        rows = db.query_all(
            "SELECT image_id, page_url, run_id FROM images "
            "WHERE image_id > ? AND page_url IS NOT NULL ORDER BY image_id LIMIT 1000",
            (last,),
        )
        if not rows:
            break
        for row in rows:
            key = urls.page_url_key(row["page_url"])
            if key:
                db.execute(
                    "INSERT OR IGNORE INTO image_occurrences "
                    "(image_id, page_key, page_url, run_id, first_seen_at) VALUES (?, ?, ?, ?, ?)",
                    (row["image_id"], key, row["page_url"], row["run_id"], now),
                )
        last = int(rows[-1]["image_id"])


MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, "001_initial_schema", _001_INITIAL),
    Migration(2, "002_blocked_attempts", _BLOCKED_ATTEMPTS),
    Migration(
        3,
        "003_blocked_attempts_pattern",
        (
            "ALTER TABLE blocked_attempts ADD COLUMN by_pattern INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE blocked_attempts ADD COLUMN matched_pattern TEXT",
        ),
    ),
    Migration(4, "004_split_analysis", run=_run_004_split_analysis),
    Migration(
        5,
        "005_blocked_attempts_lines",
        (
            "ALTER TABLE blocked_attempts ADD COLUMN matched_lines TEXT",
            "UPDATE blocked_attempts SET matched_lines = matched_pattern "
            "WHERE matched_lines IS NULL AND matched_pattern IS NOT NULL AND matched_pattern != ''",
        ),
    ),
    Migration(6, "006_drop_runs_out_dir", run=_run_006_drop_runs_out_dir),
    Migration(7, "007_links_popup_closed", run=_run_007_links_popup_closed),
    Migration(8, "008_links_job_queue", run=_run_008_links_job_queue, atomic=True),
    Migration(9, "009_runs_owner", _RUNS_OWNER),
    Migration(10, "010_image_files", _IMAGE_FILES),
    Migration(11, "011_downloads_and_sites", (*_DOWNLOADS, *_SITES)),
    Migration(12, "012_image_occurrences", run=_run_012_image_occurrences, atomic=True),
)

LATEST_VERSION = MIGRATIONS[-1].version


def _ensure_migrations_table(db: Database) -> None:
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version    INTEGER PRIMARY KEY,
            name       TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )


def current_version(db: Database) -> int:
    if getattr(db, "read_only", False):
        # только чтение: таблицу учёта не создаём; нет таблицы — схема 0
        exists = db.query_one(
            "SELECT 1 AS x FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        )
        if exists is None:
            return 0
    else:
        _ensure_migrations_table(db)
    row = db.query_one("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations")
    return int(row["v"]) if row else 0


def apply_migrations(
    db: Database,
    upto: Optional[int] = None,
    *,
    migrations: Optional[tuple[Migration, ...]] = None,
) -> list[str]:
    """Донакатывает недостающие миграции. Возвращает имена применённых.

    ``upto`` останавливает накат на указанной версии — нужно тестам, которые
    проверяют переход между версиями схемы.
    ``migrations`` — другой набор (например analysis.sqlite); по умолчанию коллектор.
    """
    _ensure_migrations_table(db)
    applied: list[str] = []
    version = current_version(db)
    for migration in migrations if migrations is not None else MIGRATIONS:
        if migration.version <= version:
            continue
        if upto is not None and migration.version > upto:
            break
        if migration.run is not None and migration.atomic:
            with db.transaction():
                migration.run(db)
                _record(db, migration)
        elif migration.run is not None:
            migration.run(db)
            _record(db, migration)
        else:
            with db.transaction():
                for statement in migration.statements:
                    db.execute(statement)
                _record(db, migration)
        applied.append(migration.name)
    return applied


def _record(db: Database, migration: Migration) -> None:
    db.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
        (
            migration.version,
            migration.name,
            stamp(),
        ),
    )
