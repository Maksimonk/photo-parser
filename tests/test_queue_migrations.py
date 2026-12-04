"""Миграции очереди ссылок: punycode ключей, правила «не страница», шаблоны адресов, индекс очереди.

Номера миграций не важны (координатор перенумерует): версия ищется по имени.
"""

from __future__ import annotations

from parser.db import Database, apply_migrations
from parser.db.migrations import MIGRATIONS


def _version_of(name: str) -> int:
    return next(m.version for m in MIGRATIONS if m.name == name)


def _db_before(tmp_path, name: str) -> Database:
    db = Database(str(tmp_path / "database.sqlite"))
    apply_migrations(db, upto=_version_of(name) - 1)
    return db


def _link(db: Database, link_id: int, url: str, key: str, domain: str, status=None, depth=1) -> None:
    db.execute("INSERT INTO links (link_id, url, source_url, status, url_key, domain, depth, discovered_at) "
               "VALUES (?, ?, ?, ?, ?, ?, ?, 'x')", (link_id, url, url, status, key, domain, depth))


def test_punycode_migration_rekeys_cyrillic_domains_and_is_idempotent(tmp_path):
    db = _db_before(tmp_path, "009_punycode_keys")
    try:
        _link(db, 1, "https://сайт.рф/news", "сайт.рф/news", "сайт.рф", status="parsed")
        _link(db, 2, "https://xn--80aswg.xn--p1ai/a", "xn--80aswg.xn--p1ai/a", "xn--80aswg.xn--p1ai")
        # та же страница, записанная двумя способами: дубль в очереди уходит в blocked с причиной
        _link(db, 3, "https://сайт.рф/a", "сайт.рф/a", "сайт.рф")
        _link(db, 4, "https://example.com/x", "example.com/x", "example.com")
        db.execute("INSERT INTO sites (domain, updated_at) VALUES ('сайт.рф', 1)")
        db.execute("INSERT INTO images (image_id, source_url, source_url_key, created_at, updated_at, domain) "
                   "VALUES (7, 'https://сайт.рф/1.jpg', 'сайт.рф/1.jpg', 'x', 'x', 'сайт.рф')")
        db.execute("INSERT INTO image_occurrences (image_id, page_key, page_url, first_seen_at) "
                   "VALUES (7, 'сайт.рф/news', 'https://сайт.рф/news', 1)")
        applied = apply_migrations(db)
        assert "009_punycode_keys" in applied
        rows = {r["link_id"]: r for r in db.query_all("SELECT * FROM links")}
        assert rows[1]["url_key"] == "xn--80aswg.xn--p1ai/news" and rows[1]["status"] == "parsed"
        assert {r["domain"] for r in rows.values()} == {"xn--80aswg.xn--p1ai", "example.com"}
        assert rows[3]["status"] == "blocked" and "punycode" in rows[3]["last_error"]
        assert rows[3]["url_key"] == "сайт.рф/a"  # ключ не сливается: обратимо
        assert rows[4]["url_key"] == "example.com/x"
        assert db.query_one("SELECT domain FROM sites")["domain"] == "xn--80aswg.xn--p1ai"
        assert db.query_one("SELECT page_key FROM image_occurrences")["page_key"] == "xn--80aswg.xn--p1ai/news"
        img = db.query_one("SELECT domain, source_url_key FROM images")
        assert (img["domain"], img["source_url_key"]) == ("xn--80aswg.xn--p1ai", "xn--80aswg.xn--p1ai/1.jpg")
        # повтор шага ничего не меняет
        from parser.db.migrations import _009_punycode_keys

        before = [tuple(r) for r in db.query_all("SELECT * FROM links ORDER BY link_id")]
        _009_punycode_keys(db)
        assert [tuple(r) for r in db.query_all("SELECT * FROM links ORDER BY link_id")] == before
    finally:
        db.close()


def test_queue_order_migration_adds_penalty_index_and_revives_transient_dead(tmp_path):
    db = _db_before(tmp_path, "010_queue_order_patterns")
    try:
        _link(db, 1, "https://a.ru/t", "a.ru/t", "a.ru", status="dead")
        _link(db, 2, "https://a.ru/i", "a.ru/i", "a.ru", status="dead")
        _link(db, 3, "https://a.ru/r", "a.ru/r", "a.ru", status="dead")
        db.execute("UPDATE links SET last_error = 'TimeoutError: Page.goto: Timeout 45000ms exceeded.', attempts = 3 "
                   "WHERE link_id = 1")
        db.execute("UPDATE links SET last_error = 'Error: Protocol error: Cannot navigate to invalid URL' "
                   "WHERE link_id = 2")
        db.execute("UPDATE links SET last_error = 'renderer exploded' WHERE link_id = 3")
        _link(db, 4, "https://a.ru/p?active-tab=2", "a.ru/p?active-tab=2", "a.ru")
        _link(db, 5, "https://a.ru/news/1", "a.ru/news/1", "a.ru")
        apply_migrations(db)
        junk = db.query_one("SELECT status, last_error FROM links WHERE link_id = 4")
        assert junk["status"] == "blocked" and junk["last_error"].startswith("не страница: ")
        assert db.query_one("SELECT status FROM links WHERE link_id = 5")["status"] is None
        cols = {r["name"] for r in db.query_all("PRAGMA table_info(links)")}
        assert "penalty" in cols
        assert db.query_one("SELECT 1 AS x FROM sqlite_master WHERE name = 'idx_links_todo'") is not None
        assert db.query_one("SELECT 1 AS x FROM sqlite_master WHERE name = 'url_patterns'") is not None
        revived = db.query_one("SELECT * FROM links WHERE link_id = 1")
        assert revived["status"] == "failed" and revived["attempts"] == 1
        assert revived["next_retry_at"] is not None and "Timeout" in revived["last_error"]
        # постоянная ошибка и непонятная (исключение в нашем коде) — остаются dead
        assert db.query_one("SELECT status FROM links WHERE link_id = 2")["status"] == "dead"
        assert db.query_one("SELECT status FROM links WHERE link_id = 3")["status"] == "dead"
        plan = " ".join(str(dict(r)) for r in db.query_all(
            "EXPLAIN QUERY PLAN SELECT * FROM links WHERE domain = 'a.ru' AND "
            "(status IS NULL OR status IN ('parsing', 'failed', 'captcha')) ORDER BY penalty, depth, link_id"))
        assert "idx_links_todo" in plan
    finally:
        db.close()
