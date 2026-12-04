"""Обход: временные ошибки, пауза домена, перегрузка сети, robots.txt недоступен, пагинация (F3)."""

from __future__ import annotations

import time

from parser import crawl as crawl_mod
from parser.crawl import crawl_site
from parser.db import LinkRepository, SiteRepository
from parser.robots import RobotsReason

START = "https://example.com/"
TIMEOUT = "Page.goto: Timeout 45000ms exceeded."


class FakeTimeout(Exception):
    pass


FakeTimeout.__name__ = "TimeoutError"


def _crawl(links, visit, run, **kw):
    kw.setdefault("crawl_depth", 1)
    return crawl_site(START, visit=visit, links=links, run_id=run, confirm_reparse=lambda u, r: True,
                      congested=kw.pop("congested", lambda: False), **kw)


def test_timeouts_never_make_a_link_dead(db):
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        if url.endswith("/slow"):
            raise FakeTimeout(TIMEOUT)
        return ["https://example.com/slow"]

    for run in range(1, 7):
        db.execute("UPDATE links SET next_retry_at = NULL")  # срок повтора «наступил»
        db.execute("UPDATE sites SET backoff_until = NULL")
        _crawl(links, visit, run)
    row = links.get("https://example.com/slow")
    assert row["status"] == "failed" and row["attempts"] == 6
    assert row["next_retry_at"] > time.time() + 3600  # пауза растёт
    # пока срок не наступил — ссылка не берётся и прогон её не ждёт
    calls: list[str] = []

    def record(url, depth, is_first, record_hrefs=None):
        calls.append(url)
        return []

    _crawl(links, record, 99)
    assert calls == [START]


def test_network_error_streak_pauses_the_domain(db):
    links = LinkRepository(db)
    links.add_discovered([f"https://slow.org/p{i}" for i in range(5)], source_url=START, depth=1)

    def visit(url, depth, is_first, record_hrefs=None):
        if "slow.org" in url:
            raise RuntimeError("Page.goto: net::ERR_CONNECTION_RESET at " + url)
        return []

    _crawl(links, visit, 1)
    assert SiteRepository(db).paused_for("slow.org") > 0
    failed = db.query_one("SELECT COUNT(*) AS n FROM links WHERE domain = 'slow.org' AND status = 'failed'")["n"]
    assert failed == crawl_mod.NETWORK_ERROR_STREAK  # дальше домен на паузе — его ссылки ждут
    assert db.query_one("SELECT COUNT(*) AS n FROM links WHERE status = 'dead'")["n"] == 0


def test_timeout_under_congestion_returns_link_without_attempt(db, monkeypatch):
    monkeypatch.setattr(crawl_mod, "CONGESTION_PAUSE_SECONDS", 0)
    links = LinkRepository(db)
    state = {"congested": True, "slow_calls": 0}

    def visit(url, depth, is_first, record_hrefs=None):
        if url.endswith("/slow"):
            state["slow_calls"] += 1
            if state["slow_calls"] == 1:
                raise FakeTimeout(TIMEOUT)
            return []
        return ["https://example.com/slow"]

    stats = _crawl(links, visit, 1, congested=lambda: state["congested"])
    assert stats.congestion_released == 1
    row = links.get("https://example.com/slow")
    # возвращена без попытки и в том же прогоне взята снова — успешно
    assert row["status"] == "parsed" and state["slow_calls"] == 2
    assert SiteRepository(db).counters("example.com")[0] == 0  # сайт не наказан


def test_congestion_probe_is_optional(monkeypatch):
    from parser import tabs_pace

    monkeypatch.delattr(tabs_pace, "congestion", raising=False)
    assert crawl_mod.network_congested() is False
    monkeypatch.setattr(tabs_pace, "congestion", lambda path=None: {"congested": True, "timeout_factor": 2.0},
                        raising=False)
    assert crawl_mod.network_congested() is True


def test_unavailable_robots_pauses_domain_without_marking_links(db):
    links = LinkRepository(db)
    links.add_discovered(["https://down.org/a", "https://down.org/b"], source_url=START, depth=1)

    def robots(url):
        if "down.org" in url:
            return RobotsReason("robots.txt недоступен (HTTP нет связи)", temporary=True, retry_in=900)
        return None

    def visit(url, depth, is_first, record_hrefs=None):
        return []

    stats = _crawl(links, visit, 1, robots=robots)
    assert stats.outcomes["robots_wait"] == 1
    assert 800 < SiteRepository(db).paused_for("down.org") <= 900
    for url in ("https://down.org/a", "https://down.org/b"):
        row = links.get(url)
        assert row["status"] is None and row["attempts"] == 0 and row["last_error"] is None


def test_download_instead_of_page_is_not_a_page(db):
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        if url.endswith("/file"):
            raise RuntimeError("Error: Page.goto: Download is starting")
        return ["https://example.com/document/5/file"]

    _crawl(links, visit, 1)
    row = links.get("https://example.com/document/5/file")
    assert row["status"] == "blocked" and row["last_error"] == "не страница: скачивание файла"


def test_junk_links_are_not_opened(db):
    links = LinkRepository(db)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        if url == START:
            return ["https://example.com/a", "https://vk.com/share.php?url=https://example.com/",
                    "https://example.com/wiki/Special:Login", "https://ads.adfox.ru/1/goLink?x=1"]
        return []

    stats = _crawl(links, visit, 1)
    assert visited == [START, "https://example.com/a"]
    assert stats.links_blocked == 3


def _feed_visit(visited):
    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        if url == START:
            return ["https://example.com/news"]
        if url.endswith("/news"):
            return ["https://example.com/news?page=2", "https://example.com/news/1"]
        if url.endswith("page=2"):
            return ["https://example.com/news?page=3", "https://example.com/news/2"]
        return []
    return visit


def test_pagination_keeps_depth(db):
    links = LinkRepository(db)
    visited: list[str] = []
    _crawl(links, _feed_visit(visited), 1, crawl_depth=2, pagination_same_depth=True)
    assert "https://example.com/news?page=3" in visited
    # лента /news — глубина 1, её страницы 2 и 3 — тоже 1
    assert links.get("https://example.com/news?page=3")["depth"] == 1
    assert links.get("https://example.com/news/2")["depth"] == 2  # статья — на шаг глубже


def test_pagination_same_depth_can_be_switched_off(db):
    links = LinkRepository(db)
    visited: list[str] = []
    _crawl(links, _feed_visit(visited), 1, crawl_depth=2, pagination_same_depth=False)
    assert "https://example.com/news?page=3" not in visited
    assert links.get("https://example.com/news?page=2")["depth"] == 2
