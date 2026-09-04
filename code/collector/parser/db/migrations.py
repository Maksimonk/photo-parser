"""Schema migrations: forward-only, tracked in ``schema_migrations``."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

from .connection import Database


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    statements: tuple[str, ...] = ()
    # для перестройки таблицы: нужен свой контроль над PRAGMA и транзакцией
    run: Optional[Callable[[Database], None]] = field(default=None, compare=False)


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
    _ensure_migrations_table(db)
    row = db.query_one("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations")
    return int(row["v"]) if row else 0


def apply_migrations(db: Database, upto: Optional[int] = None) -> list[str]:
    """Донакатывает недостающие миграции. Возвращает имена применённых.

    ``upto`` останавливает накат на указанной версии — нужно тестам, которые
    проверяют переход между версиями схемы.
    """
    _ensure_migrations_table(db)
    applied: list[str] = []
    version = current_version(db)
    for migration in MIGRATIONS:
        if migration.version <= version:
            continue
        if upto is not None and migration.version > upto:
            break
        if migration.run is not None:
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
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )
