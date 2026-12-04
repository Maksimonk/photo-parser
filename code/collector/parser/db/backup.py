"""Резервная копия SQLite перед миграцией схемы.

Копия делается штатным backup API SQLite: она согласована даже в режиме WAL и при
открытых читателях (дашборд). Пишется во временный файл, проверяется ``integrity_check``,
потом атомарный rename — обрыв не оставит «половинку» под видом бэкапа. Копий перед
миграциями хранится 3 последних на базу (``migrations.prune_pre_migration_backups``).
"""

from __future__ import annotations

import os
import sqlite3
import time

from .connection import Database
from .migrations import (
    clear_stale_tmp,
    prune_pre_migration_backups,
    remember_backup,
    verified_copy_check,
)


def has_user_data(db: Database) -> bool:
    """Есть ли в базе что терять: строки в основных таблицах."""
    for table in ("images", "links", "runs"):
        try:
            row = db.query_one(f"SELECT 1 AS x FROM {table} LIMIT 1")
        except Exception:  # noqa: BLE001 — таблицы может ещё не быть
            continue
        if row is not None:
            return True
    return False


def backup_database(db: Database, dest_dir: str, *, label: str) -> str:
    """Скопировать открытую БД в ``dest_dir``. Возвращает путь копии.

    Копия не прошла ``integrity_check`` — ``RuntimeError`` (временный файл удаляется)."""
    os.makedirs(dest_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = os.path.basename(db.path)
    clear_stale_tmp(dest_dir, name)
    dest = os.path.join(dest_dir, f"{name}.{label}.{stamp}.bak")
    tmp = f"{dest}.tmp"
    try:
        target = sqlite3.connect(tmp)
        try:
            with db._lock:  # noqa: SLF001 — одно соединение на процесс, пишем под его замком
                db.conn.backup(target)
            # копия — обычный файл без журнала WAL: проверка и восстановление не оставят рядом -wal/-shm
            target.execute("PRAGMA journal_mode=DELETE")
        finally:
            target.close()
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        check = verified_copy_check(tmp)
        if check != "ok":
            raise RuntimeError(f"копия {dest} не прошла integrity_check: {check[:200]}")
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    # миграции этого же процесса не копируют базу второй раз; сама копия (например, рабочая копия
    # migrate --dry-run) — тоже «свежая»: её копировать незачем
    remember_backup(db.path, dest)
    remember_backup(dest, dest)
    if os.path.realpath(dest_dir) == os.path.realpath(
            os.path.join(os.path.dirname(os.path.abspath(db.path)), "backups")):
        prune_pre_migration_backups(db.path)
    return dest
