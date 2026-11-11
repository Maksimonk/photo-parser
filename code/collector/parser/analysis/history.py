"""Таблицы истории ручных решений: строки только дописываются, «текущая» — ``superseded_by IS NULL``.

Метки (``manual_labels``), решения по дублям (``face_dup_face_decisions``, ``face_dup_decisions``),
ручные персоны и лучшие кадры. На каждый ключ (лицо + атрибут, лицо, пара, человек) текущая строка
одна — это держит уникальный частичный индекс (миграция 021, D-067). Поэтому новая строка
вставляется после того, как прежняя закрыта: номер новой известен заранее (наибольший + 1 под
транзакцией записи — ровно тот rowid, который SQLite выдал бы сам).
"""

from __future__ import annotations

from typing import Any, Optional

from ..db.connection import Database


def append_current(db: Database, table: str, key: dict[str, Any], values: dict[str, Any]) -> tuple[int, Optional[int]]:
    """Дописать новую текущую строку ``table`` по ключу ``key``; прежнюю текущую закрыть ссылкой на неё.

    Вернуть (номер новой строки, номер закрытой или None). Таблица и колонки — из кода, не ввод."""
    where = " AND ".join(f"{column} = ?" for column in key)
    with db.transaction():
        prev = db.query_one(f"SELECT id FROM {table} WHERE {where} AND superseded_by IS NULL", tuple(key.values()))
        new_id = int(db.query_one(f"SELECT COALESCE(MAX(id), 0) + 1 AS n FROM {table}")["n"])
        if prev is not None:
            db.execute(f"UPDATE {table} SET superseded_by = ? WHERE id = ?", (new_id, int(prev["id"])))
        cols = {"id": new_id, **key, **values}
        db.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                   tuple(cols.values()))
    return new_id, (int(prev["id"]) if prev is not None else None)
