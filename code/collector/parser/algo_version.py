"""Смена алгоритма разбора → уже разобранные страницы ещё раз (владелец: «если заменяем алгоритм
парсинга, прогонять на тех же ссылках, ведь что-то могло быть потеряно»).

``config.CRAWL_ALGO_VERSION`` — версия алгоритма в коде, ``collector_meta.crawl_algo`` — на какой
разобраны страницы этой базы. Код новее — при первом сборе после обновления страницы ``parsed``
возвращаются в очередь (один раз; воркеры, стартующие вместе, — одна транзакция BEGIN IMMEDIATE,
второй уже видит новую версию). Уже скачанные фото второй раз не пишутся (sha256), ссылки — тоже:
повтор стоит только времени загрузки страниц.
"""

from __future__ import annotations

from typing import Any

from . import config
from .activity import log as activity_log

KEY = "crawl_algo"


def stored_version(db: Any) -> int:
    try:
        row = db.query_one("SELECT value FROM collector_meta WHERE key = ?", (KEY,))
    except Exception:  # noqa: BLE001 — схема до 007
        return config.CRAWL_ALGO_VERSION
    try:
        return int(row["value"]) if row is not None else 1
    except (TypeError, ValueError):
        return 1


def requeue_after_algo_change(db: Any) -> int:
    """Вернуть в очередь страницы, разобранные прежним алгоритмом. Возвращает их число (0 — не нужно)."""
    if stored_version(db) >= config.CRAWL_ALGO_VERSION:
        return 0
    with db.transaction():
        row = db.query_one("SELECT value FROM collector_meta WHERE key = ?", (KEY,))
        if row is not None and int(row["value"] or 0) >= config.CRAWL_ALGO_VERSION:
            return 0  # соседний воркер успел
        cursor = db.execute("UPDATE links SET status = NULL, attempts = 0, next_retry_at = NULL "
                            "WHERE status = 'parsed'")
        count = cursor.rowcount or 0
        db.execute("INSERT INTO collector_meta (key, value) VALUES (?, ?) "
                   "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (KEY, str(config.CRAWL_ALGO_VERSION)))
    if count:
        activity_log("algo_requeue", "links", f"count={count} algo={config.CRAWL_ALGO_VERSION}", level="ok")
    return count
