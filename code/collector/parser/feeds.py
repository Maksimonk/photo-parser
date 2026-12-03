"""Ленты новостных сайтов (D-097): докуда крутить и когда открыть снова.

* **Бесконечная лента.** Прокрутка (``browser.adaptive_scroll``) идёт, пока приходят новые фото.
  Если лента растёт, а ``KNOWN_STOP_SCREENS`` экранов подряд приходят только уже собранные фото
  (повторы по sha256 — второй копии файла нет, строка ссылается на оригинал), — дальше она уже
  собрана, стоп. Правило действует, только если прошлый заход этой ленты дошёл до конца: обрезанную
  лимитом (или разобранную прежним алгоритмом, памяти о ней нет) ленту крутим до конца, а не
  останавливаемся на знакомом верхе.
* **Та же страница, другие посты.** Лента запоминается (``feed_pages``) и повторно обходится вместе
  со стартовыми страницами (``watch --recrawl-days``): новые посты появляются на уже разобранном адресе.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from . import urls

KNOWN_STOP_SCREENS = 12
# прокрутка — лента, а не обычная страница: росла, нажимали «Показать ещё» / «Далее»
FEED_REASONS_END = ("end", "known")


def known_stop_for(db: Any, url: str) -> int:
    """Сколько экранов «только известного» до стопа: 0 — правило выключено (прошлый заход обрезан)."""
    row = _row(db, url)
    # памяти нет (страницу разбирал прежний алгоритм, прокрутка могла упереться в лимит) или прошлый
    # заход обрезан — крутим как раньше, до конца ленты; правило — только после полного захода
    if row is None or not int(row["reached_end"] or 0):
        return 0
    return KNOWN_STOP_SCREENS


def record(db: Any, url: str, report: dict[str, Any], *, scrolls: int, new_images: int) -> bool:
    """Запомнить ленту после прокрутки. Не лента (не росла, кнопок не жали) — ничего. True — записано."""
    if db is None or not (report.get("grew") or report.get("clicks")):
        return False
    key = urls.page_url_key(urls.stored_http_url(url))
    if not key:
        return False
    reason = str(report.get("reason") or "end")
    reached = 1 if reason in FEED_REASONS_END else 0
    try:
        with db.transaction():
            db.execute(
                "INSERT INTO feed_pages (url_key, url, reached_end, stop_reason, scrolls, new_images, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(url_key) DO UPDATE SET url = excluded.url, "
                "reached_end = excluded.reached_end, stop_reason = excluded.stop_reason, "
                "scrolls = excluded.scrolls, new_images = excluded.new_images, visits = feed_pages.visits + 1, "
                "updated_at = excluded.updated_at",
                (key, url, reached, reason, int(scrolls), int(new_images), time.time()))
    except Exception:  # noqa: BLE001 — старая схема / база занята: память ленты не обязательна
        return False
    return True


def _row(db: Any, url: str) -> Optional[Any]:
    if db is None:
        return None
    try:
        return db.query_one("SELECT reached_end FROM feed_pages WHERE url_key = ?", (urls.page_url_key(urls.stored_http_url(url)),))
    except Exception:  # noqa: BLE001
        return None
