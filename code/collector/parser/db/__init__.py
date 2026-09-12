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
    LINK_BLOCKED,
    LINK_FAILED,
    LINK_PARSED,
    LINK_PARSING,
    LINK_POPUP_CLOSED,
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
    "LINK_BLOCKED",
    "LINK_FAILED",
    "LINK_PARSED",
    "LINK_PARSING",
    "LINK_POPUP_CLOSED",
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
    from ..analysis_db import check_aligned_with_collector, ensure_analysis_database

    ensure_analysis_database()
    check_aligned_with_collector(db.path)
    return db
