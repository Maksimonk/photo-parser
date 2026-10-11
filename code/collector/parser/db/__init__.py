"""SQLite layer: connection, migrations, models, repositories."""

from __future__ import annotations

from typing import Optional

from .. import config
from .connection import Database, DatabaseError
from .migrations import (
    LATEST_VERSION,
    SchemaHistoryMismatch,
    apply_migrations,
    set_aside_empty_foreign,
    check_history,
    current_version,
)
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
    DEFAULT_MAX_ATTEMPTS,
    LINK_BLOCKED,
    LINK_CAPTCHA,
    LINK_DEAD,
    LINK_FAILED,
    LINK_GONE,
    LINK_ROBOTS,
    LINK_PARSED,
    LINK_PARSING,
    LINK_POPUP_CLOSED,
    utcnow,
)
from .repository import (
    BlockedAttemptRepository,
    DownloadRepository,
    ImageRepository,
    LinkRepository,
    RunRepository,
    SiteRepository,
)

__all__ = [
    "Database",
    "DatabaseError",
    "SchemaTooNew",
    "BlockedAttemptRepository",
    "DownloadRepository",
    "ImageRecord",
    "ImageRepository",
    "LinkRepository",
    "RunRepository",
    "SiteRepository",
    "apply_migrations",
    "current_version",
    "initialize_database",
    "LATEST_VERSION",
    "SchemaHistoryMismatch",
    "check_history",
    "DOWNLOAD_PENDING",
    "DOWNLOAD_DOWNLOADING",
    "DOWNLOAD_DOWNLOADED",
    "DOWNLOAD_DUPLICATE",
    "DOWNLOAD_FAILED",
    "DOWNLOAD_SKIPPED",
    "DOWNLOAD_DELETED",
    "DOWNLOAD_STATUSES",
    "DEFAULT_MAX_ATTEMPTS",
    "LINK_BLOCKED",
    "LINK_CAPTCHA",
    "LINK_DEAD",
    "LINK_FAILED",
    "LINK_GONE",
    "LINK_ROBOTS",
    "LINK_PARSED",
    "LINK_PARSING",
    "LINK_POPUP_CLOSED",
    "utcnow",
]


class SchemaTooNew(DatabaseError):
    """База создана более новой версией парсера — старый код её не трогает."""


def initialize_database(
    path: Optional[str] = None, *, verbose: bool = False, backup: bool = True
) -> Database:
    """Открыть (создав при необходимости) БД и догнать схему до последней версии.

    Перед первой новой миграцией непустой базы делается резервная копия в
    ``<каталог БД>/backups/`` (``backup=False`` — только для тестов скорости).
    """
    import os

    from .backup import backup_database, has_user_data

    path = path or config.db_path()
    moved = set_aside_empty_foreign(path)
    if moved:
        print(f"[db] пустая база старой схемы отложена: {moved} — создаю новую")
    if os.path.isfile(path):
        # чужая цепочка миграций — ошибка до любых изменений: обычное открытие уже
        # переключает журнал в WAL (меняет заголовок файла), поэтому сначала mode=ro
        probe = Database(path, read_only=True)
        try:
            check_history(probe)
        finally:
            probe.close()
    db = Database(path)
    try:
        version = current_version(db)
        if version > LATEST_VERSION:
            raise SchemaTooNew(
                f"схема {db.path} версии {version}, а код знает только до {LATEST_VERSION}: "
                "обновите парсер (старый код не трогает новую базу)"
            )
        if backup and 0 < version < LATEST_VERSION and has_user_data(db):
            dest = backup_database(
                db,
                os.path.join(os.path.dirname(os.path.abspath(db.path)), "backups"),
                label=f"v{version}",
            )
            print(f"[db] резервная копия перед миграцией v{version}→v{LATEST_VERSION}: {dest}")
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
