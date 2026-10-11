"""Резервная копия SQLite перед миграцией схемы.

Копия делается штатным backup API SQLite: она согласована даже в режиме WAL и при
открытых читателях (дашборд). Пишется во временный файл, потом атомарный rename —
обрыв не оставит «половинку» под видом бэкапа. Старые копии не удаляются никогда.
"""

from __future__ import annotations

import os
import sqlite3
import time

from .connection import Database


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
    """Скопировать открытую БД в ``dest_dir``. Возвращает путь копии."""
    os.makedirs(dest_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = os.path.basename(db.path)
    dest = os.path.join(dest_dir, f"{name}.{label}.{stamp}.bak")
    tmp = f"{dest}.tmp"
    target = sqlite3.connect(tmp)
    try:
        with db._lock:  # noqa: SLF001 — одно соединение на процесс, пишем под его замком
            db.conn.backup(target)
    finally:
        target.close()
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, dest)
    return dest
