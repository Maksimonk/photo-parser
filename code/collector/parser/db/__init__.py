"""SQLite layer: connection, migrations, models, repositories."""

from __future__ import annotations

from typing import Optional

from .. import config
from .connection import Database, DatabaseError
from .migrations import LATEST_VERSION, apply_migrations, current_version
from .models import (
    DOWNLOAD_DELETED,
    DOWNLOAD_DOWNLOADED,
    DOWNLOAD_DOWNLOADING,
    DOWNLOAD_DUPLICATE,
    DOWNLOAD_FAILED,
    DOWNLOAD_PENDING,
    DOWNLOAD_SKIPPED,
    DOWNLOAD_STATUSES,
    ImageRecord,
    KEEP_KEEP,
    KEEP_REJECT,
    KEEP_REVIEW,
    KEEP_STATUSES,
    KEEP_UNKNOWN,
    REJECT_REASONS,
    utcnow,
)
from .repository import (
    BlockedAttemptRepository,
    ImageRepository,
    LinkRepository,
    RunRepository,
)

__all__ = [
    "Database",
    "DatabaseError",
    "BlockedAttemptRepository",
    "ImageRecord",
    "ImageRepository",
    "LinkRepository",
    "RunRepository",
    "apply_migrations",
    "current_version",
    "initialize_database",
    "LATEST_VERSION",
    "DOWNLOAD_PENDING",
    "DOWNLOAD_DOWNLOADING",
    "DOWNLOAD_DOWNLOADED",
    "DOWNLOAD_DUPLICATE",
    "DOWNLOAD_FAILED",
    "DOWNLOAD_SKIPPED",
    "DOWNLOAD_DELETED",
    "DOWNLOAD_STATUSES",
    "KEEP_UNKNOWN",
    "KEEP_KEEP",
    "KEEP_REVIEW",
    "KEEP_REJECT",
    "KEEP_STATUSES",
    "REJECT_REASONS",
    "utcnow",
]


def initialize_database(path: Optional[str] = None, *, verbose: bool = False) -> Database:
    """Открыть (создав при необходимости) БД и догнать схему до последней версии."""
    db = Database(path or config.db_path())
    try:
        applied = apply_migrations(db)
    except Exception:
        db.close()
        raise
    if verbose and applied:
        for name in applied:
            print(f"[db] миграция применена: {name}")
    return db
