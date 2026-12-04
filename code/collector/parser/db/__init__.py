"""SQLite layer: connection, migrations, models, repositories."""

from __future__ import annotations

from typing import Optional

from .. import config
from .connection import Database, DatabaseError
from .migrations import (
    LATEST_VERSION,
    SchemaHistoryMismatch,
    SchemaTooNew,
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


def initialize_database(
    path: Optional[str] = None, *, verbose: bool = False, backup: bool = True
) -> Database:
    """Открыть (создав при необходимости) БД и догнать схему до последней версии.

    Перед первой новой миграцией непустой базы делается резервная копия в
    ``<каталог БД>/backups/`` (``backup=False`` — только для тестов скорости).
    """
    import os

    from .backup import backup_database, has_user_data
    from .migrations import check_not_newer, pending_migrations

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
        check_not_newer(db)
        if backup and version > 0 and pending_migrations(db) and has_user_data(db):
            from .migrations import fresh_backup

            dest = fresh_backup(db.path) or backup_database(
                db,
                os.path.join(os.path.dirname(os.path.abspath(db.path)), "backups"),
                label=f"v{version}",
            )
            print(f"[db] резервная копия перед миграцией v{version}→v{LATEST_VERSION}: {dest}")
        applied = apply_migrations(db, backup=backup)
    except Exception:
        db.close()
        raise
    if verbose and applied:
        for name in applied:
            print(f"[db] миграция применена: {name}")
    from ..analysis_db import check_aligned_with_collector, ensure_analysis_database

    try:
        ensure_analysis_database()
        check_aligned_with_collector(db.path)
        _check_sha_link(db.path)
    except BaseException:
        db.close()  # соединение со сбором не остаётся открытым, если база анализа не открылась
        raise
    return db


def _check_sha_link(collector_path: str) -> None:
    """Связь баз и по sha256 (п. 5 разбора 04.12.2026): номер фото есть в обеих, а снимок другой —
    значит, номер выдан повторно (база восстановлена из копии) и лица привязаны к чужому фото."""
    from ..db_maintenance import pair_link
    from ..errors import report

    analysis_path = config.analysis_db_path()
    try:
        link = pair_link(collector_path, analysis_path)
    except Exception:  # noqa: BLE001 — проверка не мешает открыть базу
        return
    if link["sha_mismatch"]:
        report("analysis_sha_mismatch", analysis_path,
               f"{link['sha_mismatch']} строк анализа: номер фото есть в базе сбора, а sha256 другой "
               "(номер выдан повторно?) — python -m scraper verify; восстановление — парой копий", quiet=True)
        print(f"[!] базы не совпадают по sha256: {link['sha_mismatch']} лиц/снимков анализа привязаны к другим фото "
              f"с тем же номером (подробно — {config.errors_log_path()})")
