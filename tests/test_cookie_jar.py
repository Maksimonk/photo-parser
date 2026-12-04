"""Cookies в базе — как у настоящего Chrome: срок, сессионные, пределы, удалённые сайтом, for_url."""

from __future__ import annotations

import time

import pytest

from parser import cookie_jar
from parser.cookie_jar import ContextJar, for_url, load_all, purge_expired, save
from parser.db import initialize_database
from parser.db.migrations import MIGRATIONS


@pytest.fixture
def db(dataset):
    conn = initialize_database()
    cookie_jar._touched.clear()
    yield conn
    conn.close()


def c(name, domain="example.com", path="/", value="v", expires=None, secure=False, **kw):
    out = {"name": name, "value": value, "domain": domain, "path": path,
           "expires": -1 if expires is None else expires, "httpOnly": False, "secure": secure, "sameSite": "Lax"}
    out.update(kw)
    return out


def test_roundtrip_in_playwright_format(db):
    later = time.time() + 3600
    assert save(db, [c("sid", value="secret", expires=later, httpOnly=True, sameSite="Strict"), c("s2")]) == 2
    got = {x["name"]: x for x in load_all(db)}
    assert got["sid"]["value"] == "secret" and got["sid"]["httpOnly"] and got["sid"]["sameSite"] == "Strict"
    assert abs(got["sid"]["expires"] - later) < 1
    assert got["s2"]["expires"] == -1  # сессионная — так и грузится


def test_expired_never_sent_and_purged(db):
    now = time.time()
    save(db, [c("old", expires=now + 10), c("new", expires=now + 3600)], now=now)
    assert save(db, [c("dead", expires=now - 1)], now=now) == 0
    assert {x["name"] for x in load_all(db, now=now + 20)} == {"new"}
    assert db.query_one("SELECT COUNT(*) AS n FROM cookies WHERE name = 'old'")["n"] == 0  # удалена на старте
    save(db, [c("x", expires=now + 5)], now=now)
    assert purge_expired(db, now=now + 6) == 1


def test_lifetime_clamped_to_400_days(db):
    now = time.time()
    save(db, [c("long", expires=now + 5 * 365 * 86400)], now=now)
    row = db.query_one("SELECT expires FROM cookies WHERE name = 'long'")
    assert abs(row["expires"] - (now + cookie_jar.MAX_AGE_SECONDS)) < 1


def test_session_cookie_survives_reload(db):
    save(db, [c("sess")])
    jar = ContextJar(lambda: _Shared(db))
    ctx = FakeContext()
    assert jar.load(ctx) == 1
    assert ctx.store[("sess", "example.com", "/")]["expires"] == -1


def test_per_site_limit_evicts_non_secure_then_least_recent(db):
    now = time.time()
    cookies = [c(f"n{i}", domain=".big.ru", secure=i % 2 == 0) for i in range(cookie_jar.MAX_PER_SITE)]
    save(db, cookies, now=now)
    save(db, [c("fresh", domain="www.big.ru", secure=True)], now=now + 10)  # тот же сайт
    names = {r["name"] for r in db.query_all("SELECT name FROM cookies WHERE site = 'big.ru'")}
    assert len(names) == cookie_jar.MAX_PER_SITE and "fresh" in names
    assert "n1" not in names  # вытеснена незащищённая
    assert all(f"n{i}" in names for i in range(0, cookie_jar.MAX_PER_SITE, 2))  # secure целы


def test_total_limit(db, monkeypatch):
    monkeypatch.setattr(cookie_jar, "MAX_TOTAL", 5)
    now = time.time()
    save(db, [c("a", domain="a.ru", secure=True)], now=now)
    save(db, [c("b", domain="b.ru")], now=now + 1)
    save(db, [c(f"x{i}", domain=f"x{i}.ru", secure=True) for i in range(4)], now=now + 2)
    names = {r["name"] for r in db.query_all("SELECT name FROM cookies")}
    assert len(names) == 5 and "b" not in names and "a" in names


def test_for_url_matching(db):
    now = time.time()
    save(db, [
        c("dom", domain=".example.com"),
        c("host", domain="example.com"),
        c("sub", domain="img.example.com"),
        c("deep", domain=".example.com", path="/gallery"),
        c("sec", domain=".example.com", secure=True),
        c("gone", domain=".example.com", expires=now + 1),
        c("other", domain=".other.com"),
    ], now=now)
    assert for_url(db, "https://example.com/") == {"dom": "v", "host": "v", "sec": "v", "gone": "v"}
    got = for_url(db, "http://img.example.com/gallery/1.jpg")
    assert set(got) == {"dom", "sub", "deep", "gone"}  # host-only чужого хоста нет, secure — только https
    assert "deep" not in for_url(db, "https://example.com/galleryX")
    later = cookie_jar.time.time
    try:
        cookie_jar.time.time = lambda: now + 5
        assert "gone" not in for_url(db, "https://example.com/")  # просроченная не отдаётся
    finally:
        cookie_jar.time.time = later


def test_for_url_touches_last_access_once_a_minute(db):
    save(db, [c("a", domain=".t.ru")], now=1000.0)
    for_url(db, "https://t.ru/")
    first = db.query_one("SELECT last_access FROM cookies")["last_access"]
    assert first > 1000.0
    db.execute("UPDATE cookies SET last_access = 5")
    for_url(db, "https://t.ru/")  # меньше минуты — не трогаем
    assert db.query_one("SELECT last_access FROM cookies")["last_access"] == 5


def test_migration_idempotent(db):
    cookie_migration = [m for m in MIGRATIONS if m.name.endswith("_cookies")][0]
    save(db, [c("keep")])
    for statement in cookie_migration.statements:
        db.execute(statement)  # повтор безвреден
    assert [x["name"] for x in load_all(db)] == ["keep"]


# --- зеркало контекста ---------------------------------------------------------------------------


class _Shared:
    """Соединение теста: ContextJar закрывает своё — общее не закрываем."""

    def __init__(self, db):
        self.db = db

    def __getattr__(self, name):
        return getattr(self.db, name)

    def close(self):
        pass


class FakeContext:
    def __init__(self):
        self.store: dict = {}

    def add_cookies(self, cookies):
        for cookie in cookies:
            self.store[(cookie["name"], cookie["domain"], cookie["path"])] = dict(cookie)

    def cookies(self):
        return [dict(v) for v in self.store.values()]


def test_site_deleted_cookie_removed_unrelated_kept(db):
    save(db, [c("login", domain="shop.ru"), c("cart", domain="shop.ru"), c("pref", domain="old.ru")])
    jar = ContextJar(lambda: _Shared(db))
    ctx = FakeContext()
    jar.load(ctx)
    del ctx.store[("login", "shop.ru", "/")]  # сайт удалил cookie («выход»)
    del ctx.store[("pref", "old.ru", "/")]  # и сайт, удаливший все свои, тоже
    save(db, [c("foreign", domain="other.ru")])  # пишет другой процесс --browsers — не наша
    jar.save(ctx)
    names = {r["name"] for r in db.query_all("SELECT name FROM cookies")}
    assert names == {"cart", "foreign"}


def test_collect_loads_at_start_and_saves_periodically_and_at_stop(db):
    save(db, [c("a", domain="x.ru")])
    clock = [0.0]
    jar = ContextJar(lambda: _Shared(db), clock=lambda: clock[0])
    ctx = FakeContext()
    jar.load(ctx)
    ctx.add_cookies([c("b", domain="x.ru")])
    assert jar.maybe_save(ctx) == 0  # рано
    clock[0] += cookie_jar.SAVE_EVERY_SECONDS
    assert jar.maybe_save(ctx) == 2
    ctx.add_cookies([c("z", domain="x.ru")])
    jar.save(ctx)  # чистый выход
    assert {r["name"] for r in db.query_all("SELECT name FROM cookies")} == {"a", "b", "z"}


def test_values_never_logged(db, capsys):
    save(db, [c("sid", value="TOPSECRET")])
    logs: list[str] = []
    jar = ContextJar(lambda: _Shared(db), log=logs.append)
    jar.load(FakeContext())
    assert logs and not any("TOPSECRET" in line for line in logs)


def test_raw_sqlite_connection_and_database_both_work(db):
    """Агент C зовёт for_url с сырым sqlite3.Connection, сбор — с Database: обе формы равноправны."""
    import sqlite3

    raw = sqlite3.connect(db.path, isolation_level=None)
    raw.row_factory = sqlite3.Row
    try:
        assert save(raw, [c("r", domain=".raw.ru")]) == 1
        assert for_url(raw, "https://img.raw.ru/a.jpg") == {"r": "v"}
        assert for_url(db, "https://img.raw.ru/a.jpg") == {"r": "v"}
        assert [x["name"] for x in load_all(raw)] == ["r"]
        assert purge_expired(raw) == 0
        raw.execute("BEGIN")  # транзакция вызывающего — не коммитим её за него
        save(raw, [c("inside", domain=".raw.ru")])
        assert raw.in_transaction
        raw.execute("ROLLBACK")
        assert {x["name"] for x in load_all(db)} == {"r"}
    finally:
        raw.close()
    plain = sqlite3.connect(db.path)  # без row_factory и в режиме по умолчанию
    try:
        assert for_url(plain, "https://raw.ru/") == {"r": "v"}
        assert save(plain, [c("p", domain="raw.ru")]) == 1
    finally:
        plain.close()
    assert {x["name"] for x in load_all(db)} == {"r", "p"}
