"""Карантин доменов после капчи (D-086): раздел «Карантин» в «Управлении».

Капчу программа не проходит сама — ни распознаванием, ни сервисами-решателями: капча — прямая
просьба сайта «только люди», обходить её — нарушать правила сайта. Капча на странице:

* человек у компьютера (галка «Я у этого компьютера — ждать, пока пройду капчу») — сбор ждёт его
  ``captcha_timeout`` секунд (по умолчанию 300) в окне браузера; прошёл — страница продолжается;
* не прошёл или его нет — страница получает статус ``captcha``, домен уходит в карантин:
  ``sites.backoff_until`` на ``captcha_quarantine_minutes`` (по умолчанию 60; капча снова подряд —
  вдвое дольше, до суток). Остальные сайты собираются дальше.

Отсюда карантин виден списком (домен, до какого времени, где остановились, сколько ссылок осталось)
и продолжается двумя путями — это одно и то же действие:

* «Продолжить сейчас» — человек снимает карантин, и в новом браузере идёт сбор этого домена
  (``run --whole-site`` с места остановки: сначала страницы с капчей, затем оставшиеся ссылки домена);
* сам (``captcha_auto_resume``, по умолчанию вкл) — дашборд раз в минуту смотрит, у кого карантин
  истёк, и запускает то же самое параллельно с идущими сборами (одну ссылку двое не откроют) —
  в фоне, без единого окна: браузер без окна, капча не ждёт человека и окно вперёд не выводит.
  Дашборд не запущен — продолжит любой следующий сбор, который дойдёт до этих ссылок.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Optional

from .. import config

DEFAULT_QUARANTINE_MINUTES = 60
MAX_QUARANTINE_SECONDS = 24 * 3600
# столько страниц с капчей уходят стартовыми ссылками задачи (остальное домен доберёт обходом)
MAX_START_URLS = 50


def quarantine_seconds(minutes: Optional[float], repeats: int) -> float:
    """Срок карантина: ``minutes`` (по умолчанию 60), капча снова подряд — вдвое дольше, до суток."""
    base = float(minutes if minutes is not None and minutes > 0 else DEFAULT_QUARANTINE_MINUTES) * 60.0
    return min(float(MAX_QUARANTINE_SECONDS), base * (2 ** max(0, min(int(repeats), 10))))


def _ro(db_path: str) -> Optional[sqlite3.Connection]:
    import os

    if not os.path.isfile(db_path):
        return None
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def view(db_path: str, now: Optional[float] = None) -> list[dict[str, Any]]:
    """Домены в карантине: капча была, и либо пауза ещё идёт, либо есть страницы со статусом captcha."""
    now = time.time() if now is None else now
    conn = _ro(db_path)
    if conn is None:
        return []
    try:
        rows = conn.execute(
            """
            SELECT s.domain, s.backoff_until, s.captcha_hits, s.consecutive_errors,
                   (SELECT COUNT(*) FROM links l WHERE l.domain = s.domain AND l.status = 'captcha') AS captcha_pages,
                   (SELECT COUNT(*) FROM links l WHERE l.domain = s.domain
                     AND (l.status IS NULL OR l.status IN ('failed', 'captcha', 'parsing'))) AS left_pages,
                   (SELECT COUNT(*) FROM links l WHERE l.domain = s.domain AND l.status = 'parsed') AS parsed_pages,
                   (SELECT COUNT(*) FROM links l WHERE l.domain = s.domain AND l.status = 'parsing'
                     AND l.lease_expires_at > ?) AS busy
              FROM sites s
             WHERE s.captcha_hits > 0 AND COALESCE(s.status, 'active') != 'ip_blocked'
               AND (COALESCE(s.backoff_until, 0) > ?
                    OR EXISTS (SELECT 1 FROM links l WHERE l.domain = s.domain AND l.status = 'captcha'))
             ORDER BY COALESCE(s.backoff_until, 0)
            """, (now, now)).fetchall()
        out = []
        for r in rows:
            stopped = conn.execute(
                "SELECT url, last_error, last_attempt_at FROM links WHERE domain = ? AND status = 'captcha' "
                "ORDER BY COALESCE(last_attempt_at, 0) DESC LIMIT 1", (r["domain"],)).fetchone()
            until = float(r["backoff_until"] or 0)
            out.append({
                "domain": r["domain"], "until": until or None, "left_seconds": max(0, int(until - now)),
                "captcha_hits": int(r["captcha_hits"] or 0), "captcha_pages": int(r["captcha_pages"]),
                "left_pages": int(r["left_pages"]), "parsed_pages": int(r["parsed_pages"]), "busy": int(r["busy"]),
                "stopped_url": stopped["url"] if stopped else None,
                "stopped_reason": stopped["last_error"] if stopped else None,
            })
        return out
    finally:
        conn.close()


def ip_blocked_view(db_path: str, now: Optional[float] = None) -> list[dict[str, Any]]:
    """Сайты с меткой «запрещено подключение с IP сервера» (D-120): не капча — в карантин не попадают и сами
    не продолжаются; ссылки ждут до срока или кнопки «Попробовать снова»."""
    now = time.time() if now is None else now
    conn = _ro(db_path)
    if conn is None:
        return []
    try:
        try:
            rows = conn.execute(
                """
                SELECT s.domain, s.backoff_until,
                       (SELECT COUNT(*) FROM links l WHERE l.domain = s.domain
                         AND (l.status IS NULL OR l.status IN ('failed', 'captcha', 'parsing'))) AS left_pages,
                       (SELECT COUNT(*) FROM links l WHERE l.domain = s.domain AND l.status = 'parsed') AS parsed_pages,
                       (SELECT last_error FROM links l WHERE l.domain = s.domain AND l.status = 'failed'
                         AND l.last_error LIKE 'запрещено подключение с IP сервера: %'
                         ORDER BY COALESCE(l.last_attempt_at, 0) DESC LIMIT 1) AS note
                  FROM sites s WHERE s.status = 'ip_blocked' ORDER BY s.domain
                """).fetchall()
        except sqlite3.OperationalError:
            return []
        return [{"domain": r["domain"], "until": float(r["backoff_until"] or 0) or None,
                 "left_seconds": max(0, int(float(r["backoff_until"] or 0) - now)),
                 "left_pages": int(r["left_pages"]), "parsed_pages": int(r["parsed_pages"]),
                 "note": r["note"]} for r in rows]
    finally:
        conn.close()


def ip_retry(db: Any, domain: str) -> int:
    """«Попробовать снова»: снять метку и паузу домена, его отложенные ссылки — в очередь. → сколько ссылок."""
    from ..db.repository import LinkRepository, SiteRepository

    with db.transaction():
        SiteRepository(db).resume_manual(domain)
        n = LinkRepository(db).reopen_access_restricted(domain)
    from ..activity import log as activity_log

    activity_log("site_ip_retry", domain, f"снова в очереди ссылок: {n}", level="ok")
    return n


def due(db_path: str, now: Optional[float] = None) -> list[dict[str, Any]]:
    """Кому пора продолжить: карантин истёк, страницы с капчей ждут, и домен сейчас никто не собирает."""
    return [d for d in view(db_path, now) if d["left_seconds"] == 0 and d["captcha_pages"] and not d["busy"]]


def release(db: Any, domain: str) -> list[str]:
    """Снять карантин: пауза домена — нет, страницы с капчей — снова в очередь (с чистыми попытками).

    → адреса этих страниц (с них задача и начнёт: место остановки).
    """
    from ..db.repository import LinkRepository

    rows = db.query_all("SELECT url FROM links WHERE domain = ? AND status = 'captcha' "
                        "ORDER BY COALESCE(last_attempt_at, 0) DESC", (domain,))
    with db.transaction():
        db.execute("UPDATE sites SET backoff_until = NULL, consecutive_errors = 0 WHERE domain = ?", (domain,))
        LinkRepository(db).retry_failed(statuses=("captcha",), domain=domain)
    from ..activity import log as activity_log

    activity_log("captcha_quarantine_release", domain, f"pages={len(rows)}", level="ok")
    return [r["url"] for r in rows]


__all__ = ["DEFAULT_QUARANTINE_MINUTES", "quarantine_seconds", "view", "due", "release"]


# --- «Остановить» держит и автопродолжение (решение владельца 05.12.2026) ---------------------------------
# Остановили сбор (кнопка, «Остановить сбор», scraper stop) — автопродолжение после карантина не запускает
# новые сборы, пока человек сам не запустит сбор снова: иначе «остановленный» сбор через минуту шёл дальше
# отдельной задачей с одной ссылкой.
AUTO_HOLD_FILENAME = "auto_resume_hold.json"


def _hold_path() -> str:
    import os

    return os.path.join(config.run_dir(), AUTO_HOLD_FILENAME)


def hold_auto(reason: str) -> None:
    import json
    import os
    import time

    path = _hold_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"at": time.time(), "reason": reason}, fh, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError:
        pass


def release_auto() -> None:
    import os

    try:
        os.remove(_hold_path())
    except OSError:
        pass


def auto_held() -> Optional[dict[str, Any]]:
    import json

    try:
        with open(_hold_path(), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else {"at": 0}
