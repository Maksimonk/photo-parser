"""Cookies браузера сбора — в базе (таблица ``cookies``), чтобы «браузер» помнил сайты месяцами, как
настоящий Chrome, и капч было меньше. Правила — как у Chrome:

* просроченные не отдаются (ни в браузер, ни загрузчику) и удаляются при записи и на старте;
* срок жизни — не больше 400 дней от последней установки (Chrome 104+);
* сессионные (без срока, ``expires = -1``) переживают перезапуск сбора — как «Продолжить с того же места»;
* не больше 180 на сайт (регистрируемый домен) и 3300 всего; лишние вытесняются: сначала незащищённые
  (не ``secure``), потом давно не нужные (``last_access``);
* удалённую сайтом cookie убираем и из базы: зеркало хранилища контекста (см. ``ContextJar``) — ключи,
  которые этот контекст загрузил или видел, а теперь их в контексте нет, удаляются; чужие ключи
  (другой процесс ``--browsers``) не трогаем.

Значения cookie — сессии и токены: в журнал — только имена и число, никогда значения.

``conn`` — ``parser.db.Database`` (``execute``/``query_all``/``transaction``) или ``sqlite3.Connection``:
запись — короткими транзакциями (WAL); транзакцию, начатую вызывающим, функции не коммитят.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from typing import Any, Iterable, Optional
from urllib.parse import urlparse

# Chrome 104+: срок cookie — не больше 400 дней
MAX_AGE_SECONDS = 400 * 24 * 3600
# пределы Chrome: на сайт (eTLD+1) и всего
MAX_PER_SITE = 180
MAX_TOTAL = 3300
# last_access из for_url — не чаще раза в минуту на хост (загрузчик спрашивает на каждую картинку)
ACCESS_TOUCH_SECONDS = 60.0
# сохранять cookies контекста раз в столько секунд (и при чистом выходе)
SAVE_EVERY_SECONDS = 60.0

SESSION = -1.0
_SAME_SITE = {"strict": "Strict", "lax": "Lax", "none": "None"}

_touched: dict[str, float] = {}
_touched_lock = threading.Lock()


# --- база ---------------------------------------------------------------------------------------


def _rows(conn: Any, sql: str, params: Iterable[Any] = ()) -> list[Any]:
    """Строки с доступом по имени столбца — и у ``Database``, и у сырого соединения без ``row_factory``."""
    if hasattr(conn, "query_all"):
        return list(conn.query_all(sql, tuple(params)))
    cursor = conn.execute(sql, tuple(params))
    names = [d[0] for d in cursor.description or ()]
    return [dict(zip(names, row, strict=False)) for row in cursor.fetchall()]


class _Tx:
    """Короткая транзакция записи (BEGIN IMMEDIATE) на ``Database`` или ``sqlite3.Connection``."""

    def __init__(self, conn: Any):
        self.conn = conn
        self._cm = None
        self._own = False

    def __enter__(self):
        if hasattr(self.conn, "transaction"):
            self._cm = self.conn.transaction()  # вложенные — в одну внешнюю (Database сама)
            self._cm.__enter__()
        elif not self.conn.in_transaction:
            # своя транзакция; чужую (вызывающий уже начал) не коммитим — пишем внутри неё
            self.conn.execute("BEGIN IMMEDIATE")
            self._own = True
        return self

    def execute(self, sql: str, params: Iterable[Any] = ()) -> Any:
        return self.conn.execute(sql, tuple(params))

    def __exit__(self, exc_type, exc, tb):
        if self._cm is not None:
            return self._cm.__exit__(exc_type, exc, tb)
        if self._own:
            self.conn.execute("ROLLBACK" if exc_type else "COMMIT")
        return False


# --- домены и адреса ----------------------------------------------------------------------------


def site_of(domain: str) -> str:
    """Сайт cookie для предела «на сайт»: регистрируемый домен. Списка публичных суффиксов (PSL) в
    проекте нет — как договорено, хост без ведущей точки (и без ``www.``)."""
    host = (domain or "").strip().lower().lstrip(".")
    return host[4:] if host.startswith("www.") else host


def domain_matches(cookie_domain: str, host: str) -> bool:
    """RFC 6265: ``.example.com`` — сам домен и поддомены; без точки — только этот хост."""
    cd = (cookie_domain or "").lower()
    host = (host or "").lower().rstrip(".")
    if cd.startswith("."):
        bare = cd[1:]
        return host == bare or host.endswith("." + bare)
    return host == cd


def path_matches(cookie_path: str, request_path: str) -> bool:
    cp = cookie_path or "/"
    rp = request_path or "/"
    if rp == cp:
        return True
    if rp.startswith(cp):
        return cp.endswith("/") or rp[len(cp)] == "/"
    return False


def _key(cookie: dict) -> tuple[str, str, str]:
    return (str(cookie.get("name") or ""), str(cookie.get("domain") or ""), str(cookie.get("path") or "/"))


def _expires(cookie: dict) -> float:
    raw = cookie.get("expires")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return SESSION
    return SESSION if value <= 0 else value


# --- операции ------------------------------------------------------------------------------------


def purge_expired(conn: Any, *, now: Optional[float] = None) -> int:
    """Удалить просроченные (сессионные — нет). Cookies — не собранные данные: удалять можно."""
    now = time.time() if now is None else now
    with _Tx(conn) as tx:
        cur = tx.execute("DELETE FROM cookies WHERE expires > 0 AND expires <= ?", (now,))
    return int(cur.rowcount or 0)


def save(conn: Any, cookies: list[dict], *, now: Optional[float] = None) -> int:
    """Записать cookies (формат Playwright ``context.cookies()``): новые и изменённые — upsert,
    просроченные — пропустить (и удалить из базы), срок — не дальше 400 дней. Вернуть число записанных."""
    now = time.time() if now is None else now
    limit = now + MAX_AGE_SECONDS
    rows = []
    for c in cookies or []:
        name, domain, path = _key(c)
        if not name or not domain:
            continue
        expires = _expires(c)
        if expires != SESSION:
            if expires <= now:
                continue
            expires = min(expires, limit)
        same_site = _SAME_SITE.get(str(c.get("sameSite") or "").lower(), "Lax")
        rows.append((name, domain, path, str(c.get("value") or ""), expires, int(bool(c.get("httpOnly"))),
                     int(bool(c.get("secure"))), same_site, site_of(domain), now, now, now))
    with _Tx(conn) as tx:
        tx.execute("DELETE FROM cookies WHERE expires > 0 AND expires <= ?", (now,))
        for row in rows:
            tx.execute(
                "INSERT INTO cookies (name, domain, path, value, expires, http_only, secure, same_site, site, "
                "created_at, last_access, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(name, domain, path) DO UPDATE SET value = excluded.value, "
                "expires = excluded.expires, http_only = excluded.http_only, secure = excluded.secure, "
                "same_site = excluded.same_site, site = excluded.site, last_access = excluded.last_access, "
                "updated_at = excluded.updated_at",
                row,
            )
        _enforce_limits(tx, {r[8] for r in rows})
    return len(rows)


def _enforce_limits(tx: _Tx, sites: set[str]) -> None:
    """Пределы Chrome: вытеснять сначала незащищённые (не secure), затем давно не нужные."""
    for site in sites:
        tx.execute(
            "DELETE FROM cookies WHERE rowid IN (SELECT rowid FROM cookies WHERE site = ? "
            "ORDER BY secure ASC, last_access ASC LIMIT max(0, (SELECT COUNT(*) FROM cookies WHERE site = ?) - ?))",
            (site, site, MAX_PER_SITE),
        )
    tx.execute(
        "DELETE FROM cookies WHERE rowid IN (SELECT rowid FROM cookies ORDER BY secure ASC, last_access ASC "
        "LIMIT max(0, (SELECT COUNT(*) FROM cookies) - ?))",
        (MAX_TOTAL,),
    )


def delete_keys(conn: Any, keys: Iterable[tuple[str, str, str]]) -> int:
    keys = list(keys)
    if not keys:
        return 0
    with _Tx(conn) as tx:
        removed = 0
        for key in keys:
            cur = tx.execute("DELETE FROM cookies WHERE name = ? AND domain = ? AND path = ?", key)
            removed += int(cur.rowcount or 0)
    return removed


def _as_playwright(row: Any) -> dict:
    expires = float(row["expires"])
    out = {"name": row["name"], "value": row["value"], "domain": row["domain"], "path": row["path"],
           "expires": -1 if expires <= 0 else expires, "httpOnly": bool(row["http_only"]),
           "secure": bool(row["secure"]), "sameSite": row["same_site"] or "Lax"}
    if out["sameSite"] == "None" and not out["secure"]:
        out["sameSite"] = "Lax"  # Chrome не примет SameSite=None без Secure
    return out


def load_all(conn: Any, *, now: Optional[float] = None) -> list[dict]:
    """Все непросроченные (просроченные заодно удаляются) — в формате ``context.add_cookies``."""
    now = time.time() if now is None else now
    purge_expired(conn, now=now)
    rows = _rows(conn, "SELECT * FROM cookies WHERE expires <= 0 OR expires > ? ORDER BY domain, path, name",
                 (now,))
    return [_as_playwright(r) for r in rows]


def for_url(conn: Any, url: str) -> dict[str, str]:
    """name → value для запроса по ``url`` (фоновый загрузчик): домен, путь, ``secure`` только по https.
    Длинный путь — раньше (как в заголовке Cookie у браузера). ``last_access`` — не чаще раза в минуту на хост."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return {}
    host = (parsed.hostname or "").lower()
    if not host:
        return {}
    secure_ok = parsed.scheme == "https" or host in ("localhost", "127.0.0.1")
    now = time.time()
    labels = host.split(".")
    candidates = {".".join(labels[i:]) for i in range(len(labels))}
    domains = sorted(candidates | {"." + d for d in candidates})
    try:
        rows = _rows(conn, f"SELECT name, domain, path, value, secure, created_at FROM cookies "
                           f"WHERE domain IN ({','.join('?' * len(domains))}) AND (expires <= 0 OR expires > ?)",
                     (*domains, now))
    except (sqlite3.Error, RuntimeError):
        return {}
    picked = [r for r in rows if domain_matches(r["domain"], host) and path_matches(r["path"], parsed.path or "/")
              and (secure_ok or not r["secure"])]
    picked.sort(key=lambda r: (-len(r["path"] or ""), float(r["created_at"] or 0)))
    out: dict[str, str] = {}
    for r in picked:
        out.setdefault(r["name"], r["value"])
    if picked:
        _touch(conn, host, [(r["name"], r["domain"], r["path"]) for r in picked], now)
    return out


def _touch(conn: Any, host: str, keys: list[tuple[str, str, str]], now: float) -> None:
    with _touched_lock:
        if now - _touched.get(host, 0.0) < ACCESS_TOUCH_SECONDS:
            return
        _touched[host] = now
    try:
        with _Tx(conn) as tx:
            for key in keys:
                tx.execute("UPDATE cookies SET last_access = ? WHERE name = ? AND domain = ? AND path = ?",
                           (now, *key))
    except (sqlite3.Error, RuntimeError):
        pass  # база занята — отметка доступа не важна


# --- зеркало контекста браузера --------------------------------------------------------------------


class ContextJar:
    """Cookies одного контекста браузера ↔ база: на старте — ``load``, дальше — ``save`` раз в минуту и при
    чистом выходе. Ключи, которые этот контекст загрузил или видел, а теперь их в контексте нет (сайт удалил,
    «выход», ротация), удаляются из базы; ключи, которых этот контекст не знал (пишет другой процесс), — нет.

    ``connect`` — функция, открывающая соединение с базой (на каждую запись своё и сразу закрывается: так
    несколько браузеров/процессов пишут без долгих блокировок)."""

    def __init__(self, connect, *, log=print, clock=time.monotonic):
        self.connect = connect
        self.log = log
        self.clock = clock
        self.known: set[tuple[str, str, str]] = set()
        self.saved_at = clock()

    def _with_db(self, fn):
        db = self.connect()
        try:
            return fn(db)
        finally:
            try:
                db.close()
            except Exception:  # noqa: BLE001
                pass

    def load(self, context) -> int:
        try:
            cookies = self._with_db(load_all)
        except Exception as exc:  # noqa: BLE001 — без cookies сбор идёт, как раньше
            self.log(f"[!] Cookies из базы не загружены: {type(exc).__name__}")
            return 0
        if not cookies:
            return 0
        try:
            context.add_cookies(cookies)
        except Exception as exc:  # noqa: BLE001 — одна кривая cookie не должна терять остальные
            loaded = 0
            for cookie in cookies:
                try:
                    context.add_cookies([cookie])
                    loaded += 1
                except Exception:  # noqa: BLE001
                    continue
            self.log(f"[*] Cookies из базы: загружено {loaded} из {len(cookies)} ({type(exc).__name__})")
            self.known |= {_key(c) for c in cookies}
            return loaded
        self.known |= {_key(c) for c in cookies}
        self.log(f"[*] Cookies из базы: загружено {len(cookies)} "
                 f"(сайтов {len({site_of(c['domain']) for c in cookies})})")
        return len(cookies)

    def save(self, context) -> int:
        """Записать хранилище контекста; ошибки не мешают сбору. Вернуть число записанных."""
        self.saved_at = self.clock()
        try:
            cookies = list(context.cookies())
        except Exception:  # noqa: BLE001 — браузер закрыт/упал: записать нечего
            return 0
        current = {_key(c) for c in cookies}
        gone = self.known - current

        def write(db) -> int:
            count = save(db, cookies)
            delete_keys(db, gone)
            return count

        try:
            count = self._with_db(write)
        except Exception as exc:  # noqa: BLE001
            self.log(f"[!] Cookies не сохранены: {type(exc).__name__}")
            return 0
        self.known = (self.known - gone) | current
        return count

    def maybe_save(self, context) -> int:
        if self.clock() - self.saved_at < SAVE_EVERY_SECONDS:
            return 0
        return self.save(context)


def open_jar(db_path: Optional[str] = None, *, log=print) -> ContextJar:
    """Зеркало для базы сбора (по умолчанию ``config.db_path()``)."""
    from . import config
    from .db import initialize_database
    from .db.connection import Database

    path = db_path or config.db_path()
    ready = [False]

    def connect():
        if ready[0]:
            return Database(path)
        # первое соединение догоняет схему (хозяин общего браузера открывает базу раньше воркеров)
        db = initialize_database(path)
        ready[0] = True
        return db

    return ContextJar(connect, log=log)


__all__ = ["save", "load_all", "for_url", "purge_expired", "delete_keys", "ContextJar", "open_jar",
           "site_of", "domain_matches", "path_matches", "MAX_AGE_SECONDS", "MAX_PER_SITE", "MAX_TOTAL"]
