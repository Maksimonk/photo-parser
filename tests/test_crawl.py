"""Таблица links и обход сайта: parsed не посещаем, глубина ограничивает рекурсию."""

from __future__ import annotations

import pytest

from parser.crawl import crawl_site, is_followable, resolve_hrefs
from parser.db import LinkRepository
from parser.urls import page_url_key


def test_schema_has_links_table(db):
    names = {row["name"] for row in db.query_all("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "links" in names
    columns = {row["name"] for row in db.query_all("PRAGMA table_info(links)")}
    assert {"url", "source_url", "status", "url_key", "depth", "link_id"} <= columns


def test_discovered_links_are_unique_and_unparsed(db):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/a", "https://www.example.com/a/", "https://example.com/b"],
        source_url="https://example.com/",
        depth=1,
        domain="example.com",
    )
    assert links.count() == 2
    assert links.get("https://example.com/a")["status"] is None
    assert links.get("https://example.com/a")["source_url"] == "https://example.com/"
    assert links.get("https://example.com/a")["link_id"] == 1
    assert links.get("https://example.com/b")["link_id"] == 2


def test_link_id_is_max_plus_one_and_skips_gaps(db):
    """Как у фото: следующий номер = MAX(существующих) + 1, дырки не заполняются."""
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/a", "https://example.com/b", "https://example.com/c"],
        source_url="https://example.com/",
        depth=1,
    )
    assert [links.get(u)["link_id"] for u in (
        "https://example.com/a",
        "https://example.com/b",
        "https://example.com/c",
    )] == [1, 2, 3]

    db.execute("DELETE FROM links WHERE url_key = ?", ("example.com/b",))
    assert links.next_link_id() == 4  # 2 свободен, но берём max(1,3)+1

    links.add_discovered(
        ["https://example.com/d"],
        source_url="https://example.com/",
        depth=1,
    )
    assert links.get("https://example.com/d")["link_id"] == 4

    db.execute("DELETE FROM links WHERE url_key = ?", ("example.com/d",))
    # закрыли последний номер — следующий снова max оставшихся + 1
    assert links.next_link_id() == 4
    links.add_discovered(
        ["https://example.com/e"],
        source_url="https://example.com/",
        depth=1,
    )
    assert links.get("https://example.com/e")["link_id"] == 4


def test_rediscovery_does_not_consume_a_link_id(db):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/a"],
        source_url="https://example.com/",
        depth=1,
    )
    links.add_discovered(
        ["https://example.com/a", "https://example.com/b"],
        source_url="https://example.com/",
        depth=1,
    )
    assert links.get("https://example.com/a")["link_id"] == 1
    assert links.get("https://example.com/b")["link_id"] == 2
    assert links.next_link_id() == 3


def test_parsed_is_never_reset_on_rediscovery(db):
    links = LinkRepository(db)
    links.mark_parsed("https://example.com/a", domain="example.com", depth=1)
    links.add_discovered(
        ["https://example.com/a"],
        source_url="https://example.com/other",
        depth=3,
        domain="example.com",
    )
    row = links.get("https://example.com/a")
    assert row["status"] == "parsed"
    assert row["depth"] == 1  # более короткий путь сохраняется, статус нет


def test_next_unparsed_skips_parsed_and_respects_depth(db):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/deep", "https://example.com/near"],
        source_url="https://example.com/",
        depth=2,
        domain="example.com",
    )
    links.add_discovered(
        ["https://example.com/near"],
        source_url="https://example.com/",
        depth=1,
        domain="example.com",
    )
    links.mark_parsed("https://example.com/near", domain="example.com", depth=1)

    nxt = links.next_unparsed("example.com", max_depth=1)
    assert nxt is None  # deep лежит на глубине 2
    nxt = links.next_unparsed("example.com", max_depth=2)
    assert nxt["url"].endswith("/deep")


def test_is_followable_pages_not_junk():
    assert is_followable("https://example.com/page")
    assert is_followable("https://www.example.com/page")
    assert is_followable("https://other.com/page")  # внешние копятся, ходим после своего сайта
    assert is_followable("https://cdn.example.com/page")
    assert not is_followable("mailto:a@example.com")
    assert not is_followable("https://example.com/photo.jpg")
    assert not is_followable("https://example.com/logo.svg")
    assert not is_followable("https://example.com/logout")


def test_page_url_key_collapses_slash_and_www():
    assert page_url_key("https://example.com") == page_url_key("https://example.com/")
    assert page_url_key("https://www.example.com/a/") == page_url_key("https://example.com/a")


def test_resolve_hrefs_makes_absolute_and_dedups():
    got = resolve_hrefs(["/a", "https://example.com/a/", "/b"], "https://example.com/")
    keys = {page_url_key(u) for u in got}
    assert keys == {"example.com/a", "example.com/b"}


def test_resolve_hrefs_drops_tracking_and_dedups_by_clean_url():
    got = resolve_hrefs(
        [
            "/news?id=5&ysclid=aaa",
            "https://example.com/news?ysclid=bbb&id=5",
            "/news?id=5&utm_source=ya&yclid=1",
            "/other?gclid=x",
        ],
        "https://example.com/",
    )
    assert got == [
        "https://example.com/news?id=5",
        "https://example.com/other",
    ]


def test_discovered_link_is_stored_without_tracking(db):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/news?id=5&ysclid=AAA&utm_source=ya"],
        source_url="https://example.com/?yclid=from-home",
        depth=1,
    )
    row = links.get("https://example.com/news?id=5&ysclid=OTHER")
    assert row is not None
    assert row["url"] == "https://example.com/news?id=5"
    assert row["source_url"] == "https://example.com/"
    assert links.count() == 1
    links.add_discovered(
        ["https://example.com/news?ysclid=zzz&id=5"],
        source_url="https://other.com/",
        depth=2,
    )
    assert links.count() == 1
    assert links.get("https://example.com/news?id=5")["url"] == "https://example.com/news?id=5"


def test_sanitize_rewrites_old_rows_with_click_ids(db):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/a"],
        source_url="https://example.com/",
        depth=1,
    )
    db.execute(
        "UPDATE links SET url = ?, source_url = ? WHERE url_key = ?",
        (
            "https://example.com/a?ysclid=old",
            "https://example.com/?gclid=src",
            "example.com/a",
        ),
    )
    assert links.sanitize_stored_urls() == 1
    row = links.get("https://example.com/a?ysclid=new")
    assert row["url"] == "https://example.com/a"
    assert row["source_url"] == "https://example.com/"


def test_crawl_visits_start_then_unparsed_children(db):
    links = LinkRepository(db)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append((url, depth, is_first))
        if url.rstrip("/") == "https://example.com":
            return ["/keep", "/skip-me", "https://evil.com/x"]
        return []

    links.mark_parsed("https://example.com/skip-me", domain="example.com", depth=1)
    stats = crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=1,
        max_pages=10,
    )
    pages = [u for u, _, _ in visited]
    assert pages[0].rstrip("/") == "https://example.com"
    assert any(u.rstrip("/").endswith("/keep") for u in pages) and any("evil.com" in u for u in pages)
    assert not any("skip-me" in u for u in pages)
    assert stats.pages == 3
    assert links.is_parsed("https://example.com/")
    assert links.is_parsed("https://example.com/keep")
    assert links.get("https://example.com/skip-me")["status"] == "parsed"
    assert links.is_parsed("https://evil.com/x")
    assert links.get("https://evil.com/x")["domain"] == "evil.com"


def test_abort_after_page_keeps_parsed_and_drops_new_unparsed(db):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://old.com/queued"],
        source_url="https://old.com/",
        depth=1,
    )
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/child", "https://other.com/x"]
        return []

    asked: list[int] = []

    def confirm():
        asked.append(1)
        return True

    stats = crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=2,
        max_pages=10,
        abort_requested=lambda: True,
        confirm_abort=confirm,
    )
    assert asked == [1]
    assert stats.aborted
    assert stats.pages == 1
    assert [u.rstrip("/") for u in visited] == ["https://example.com"]
    assert links.is_parsed("https://example.com/")
    assert links.get("https://example.com/child") is None
    assert links.get("https://other.com/x") is None
    assert links.get("https://old.com/queued")["status"] is None
    assert stats.rolled_back >= 2


def test_abort_declined_continues_crawl(db):
    links = LinkRepository(db)
    visited: list[str] = []
    stops = {"n": 1}

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/child"]
        return []

    def requested():
        return stops["n"] == 1

    def confirm():
        stops["n"] = 0
        return False

    stats = crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=1,
        max_pages=10,
        abort_requested=requested,
        confirm_abort=confirm,
    )
    assert not stats.aborted
    assert stats.pages == 2
    assert links.is_parsed("https://example.com/child")


def test_crawl_depth_zero_does_not_follow(db):
    links = LinkRepository(db)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        return ["https://example.com/child"]

    crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=0)
    assert len(visited) == 1
    assert links.get("https://example.com/child")["status"] is None
    assert links.next_unparsed("example.com", max_depth=0) is None


def test_crawl_depth_two_follows_grandchildren(db):
    links = LinkRepository(db)
    tree = {
        "https://example.com": ["https://example.com/a"],
        "https://example.com/a": ["https://example.com/a/b"],
        "https://example.com/a/b": ["https://example.com/a/b/c"],
    }
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        return tree.get(url.rstrip("/"), [])

    crawl_site("https://example.com", visit=visit, links=links, crawl_depth=2)
    assert visited == [
        "https://example.com",
        "https://example.com/a",
        "https://example.com/a/b",
    ]
    assert not links.is_parsed("https://example.com/a/b/c")


def test_failed_child_stays_unparsed_siblings_continue(db):
    links = LinkRepository(db)
    hits: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        hits.append(url)
        if url.endswith("/bad"):
            raise RuntimeError("404")
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/bad", "https://example.com/good"]
        return []

    stats = crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=1)
    assert stats.visit_errors == 1
    assert stats.pages == 2  # start + good
    assert not links.is_parsed("https://example.com/bad")
    assert links.get("https://example.com/bad")["status"] == "failed"
    assert links.is_parsed("https://example.com/good")
    assert sum(1 for u in hits if u.endswith("/bad")) == 1  # не крутим в этом запуске


def test_links_are_kept_if_visit_crashes_mid_page(db):
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        if record_hrefs is not None:
            record_hrefs(["https://example.com/keep"])
        raise RuntimeError("tab crashed")

    with pytest.raises(RuntimeError, match="tab crashed"):
        crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=1)

    row = links.get("https://example.com/keep")
    assert row is not None and row["status"] is None
    assert links.get("https://example.com/")["status"] == "failed"


def test_mark_parsing_during_visit(db):
    links = LinkRepository(db)
    seen: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        seen.append(links.get(url)["status"])
        return []

    crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=0)
    assert seen == ["parsing"]
    assert links.get("https://example.com/")["status"] == "parsed"


def test_stuck_parsing_is_retried_on_next_run(db):
    """Kill посредине оставляет parsing — следующий запуск подхватывает."""
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/stuck"],
        source_url="https://example.com/",
        depth=1,
    )
    links.mark_parsing("https://example.com/stuck", depth=1, domain="example.com")
    assert links.get("https://example.com/stuck")["status"] == "parsing"

    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        return []

    crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=1)
    assert any(u.endswith("/stuck") for u in visited)
    assert links.is_parsed("https://example.com/stuck")


def test_failed_page_is_retried_on_next_run(db):
    links = LinkRepository(db)

    def boom(url, depth, is_first, record_hrefs=None):
        if url.endswith("/bad"):
            raise RuntimeError("boom")
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/bad"]
        return []

    crawl_site("https://example.com/", visit=boom, links=links, crawl_depth=1)
    assert not links.is_parsed("https://example.com/bad")
    assert links.get("https://example.com/bad")["status"] == "failed"

    retried: list[str] = []

    def ok(url, depth, is_first, record_hrefs=None):
        retried.append(url)
        return []

    stats = crawl_site("https://example.com/", visit=ok, links=links, crawl_depth=1)
    assert any(u.endswith("/bad") for u in retried)
    assert links.is_parsed("https://example.com/bad")
    assert stats.visit_errors == 0


def test_failed_start_is_not_marked_parsed(db):
    links = LinkRepository(db)

    def boom(url, depth, is_first, record_hrefs=None):
        raise RuntimeError("crash")

    try:
        crawl_site("https://example.com/", visit=boom, links=links, crawl_depth=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("start failure must propagate")
    assert not links.is_parsed("https://example.com/")
    row = links.get("https://example.com/")
    assert row is not None and row["status"] == "failed"


def test_next_unparsed_goes_to_rested_domain(db):
    """D-101: сайт, где только что была страница, ждёт; сначала тот, которого дольше не было."""
    from parser.db import SiteRepository

    links = LinkRepository(db)
    links.add_discovered(
        ["https://other.com/x", "https://example.com/a"],
        source_url="https://example.com/",
        depth=1,
    )
    SiteRepository(db).reserve_page_start("example.com", 0.0)
    nxt = links.next_unparsed("example.com", max_depth=1)
    assert nxt["domain"] == "other.com"
    # обход одного сайта — только он
    nxt = links.next_unparsed("example.com", max_depth=1, same_domain_only=True)
    assert nxt["url"].rstrip("/").endswith("/a")
    links.mark_parsed("https://other.com/x", domain="other.com", depth=1)
    assert links.next_unparsed("example.com", max_depth=1)["domain"] == "example.com"


def _visit_with_pace(db, tree, visited):
    from parser.db import SiteRepository
    from parser.crawl import page_domain

    sites = SiteRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        sites.reserve_page_start(page_domain(url), 0.0)  # как DomainThrottle(shared_pace=True)
        visited.append(url.rstrip("/"))
        return tree.get(url.rstrip("/"), [])

    return visit


def test_sites_take_turns(db):
    """D-101: страницы разных сайтов чередуются — кого дольше не было, тот следующий."""
    links = LinkRepository(db)
    tree = {
        "https://example.com": [
            "https://other.com/",
            "https://example.com/a",
        ],
        "https://example.com/a": ["https://example.com/a/b"],
        "https://other.com": ["https://other.com/inner"],
    }
    visited: list[str] = []
    crawl_site("https://example.com/", visit=_visit_with_pace(db, tree, visited), links=links, crawl_depth=2)
    assert visited == [
        "https://example.com",
        "https://other.com",
        "https://example.com/a",
        "https://other.com/inner",
        "https://example.com/a/b",
    ]
    assert links.get("https://other.com/")["domain"] == "other.com"


def test_unvisited_sites_head_pages_first(db):
    """Отдохнувшие сайты: сначала самые неглубокие страницы (головные), между сайтами — случайно."""
    links = LinkRepository(db)
    tree = {
        "https://example.com": [
            "https://b.test/",
            "https://c.test/",
        ],
        "https://b.test": ["https://b.test/inner"],
        "https://c.test": ["https://c.test/inner"],
    }
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        return tree.get(url.rstrip("/"), [])

    crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=2)
    assert visited[0] == "https://example.com"
    assert set(visited[1:3]) == {"https://b.test", "https://c.test"}
    assert set(visited[3:]) == {"https://b.test/inner", "https://c.test/inner"}


def test_rotation_order_prefers_free_then_rested_then_oldest():
    from parser.db.repository import ROTATION_REST_SECONDS, rotation_order

    now = 10_000.0
    cands = [
        {"domain": "busy.ru", "busy": 1, "min_depth": 0, "last_at": 0},
        {"domain": "fresh.ru", "busy": 0, "min_depth": 0, "last_at": now - 1},
        {"domain": "older.ru", "busy": 0, "min_depth": 2, "last_at": now - 5},
        {"domain": "deep.ru", "busy": 0, "min_depth": 3, "last_at": now - ROTATION_REST_SECONDS - 1},
        {"domain": "head.ru", "busy": 0, "min_depth": 0, "last_at": 0},
    ]
    assert rotation_order(cands, now) == ["head.ru", "deep.ru", "older.ru", "fresh.ru", "busy.ru"]


def test_external_stored_but_not_followed_at_depth_zero(db):
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        return ["https://other.com/page"]

    crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=0)
    row = links.get("https://other.com/page")
    assert row is not None
    assert row["status"] is None
    assert row["domain"] == "other.com"
    assert links.next_unparsed("example.com", max_depth=0) is None


def test_same_domain_only_does_not_follow_external(db):
    links = LinkRepository(db)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/a", "https://evil.com/x"]
        return []

    crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=2,
        same_domain_only=True,
    )
    assert "https://example.com/a" in visited
    assert not any("evil.com" in u for u in visited)
    assert links.get("https://evil.com/x")["status"] is None


def test_reset_links_then_crawl_visits_again(db):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/a"],
        source_url="https://example.com/",
        depth=1,
        domain="example.com",
    )
    links.mark_parsed("https://example.com/a", domain="example.com", depth=1)
    assert links.reset_links(domain="example.com") >= 1
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/a"]
        return []

    crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=1,
    )
    assert visited.count("https://example.com/a") == 1
    assert links.is_parsed("https://example.com/a")


def test_time_limit_stops_after_start_page(db):
    links = LinkRepository(db)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        return ["https://example.com/a"]

    crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=1,
        time_limit_seconds=0,
    )
    assert visited == ["https://example.com"]


def test_blocked_domain_is_skipped_when_allow_false(db, capsys):
    from parser.block import BlockPolicy, Blocklist
    from parser.db import BlockedAttemptRepository

    links = LinkRepository(db)
    attempts = BlockedAttemptRepository(db)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        if url.rstrip("/") == "https://example.com":
            return ["https://evil.com/ads"]
        return []

    policy = BlockPolicy(
        Blocklist(domains=["evil.com"]),
        allow_blocked_domains=False,
    )
    stats = crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=1,
        block_policy=policy,
        blocked_attempts=attempts,
        run_id=None,
    )
    assert not any("evil.com" in u for u in visited)
    assert stats.blocked_skipped == 1
    assert links.get("https://evil.com/ads")["status"] == "blocked"
    assert attempts.count() == 1
    row = db.query_one("SELECT * FROM blocked_attempts")
    assert row["by_domain"] == 1 and row["parsed_anyway"] == 0
    assert row["matched_lines"] == "evil.com"
    assert "не парсю" in capsys.readouterr().out


def test_blocked_url_is_skipped_when_flag_omitted(db, capsys):
    from parser.block import BlockPolicy, Blocklist
    from parser.db import BlockedAttemptRepository

    links = LinkRepository(db)
    attempts = BlockedAttemptRepository(db)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/secret"]
        return []

    policy = BlockPolicy(Blocklist(urls=["https://example.com/secret"]))
    stats = crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=1,
        block_policy=policy,
        blocked_attempts=attempts,
        run_id=None,
    )
    assert not any(u.rstrip("/").endswith("/secret") for u in visited)
    assert stats.blocked_skipped == 1
    assert links.get("https://example.com/secret")["status"] == "blocked"
    assert attempts.count() == 1
    row = db.query_one("SELECT * FROM blocked_attempts")
    assert row["by_url"] == 1 and row["parsed_anyway"] == 0
    assert row["matched_lines"] == "https://example.com/secret"
    assert "не парсю" in capsys.readouterr().out


def test_unblocked_link_returns_to_queue(db):
    from parser.block import BlockPolicy, Blocklist

    links = LinkRepository(db)
    links.mark_blocked("https://example.com/later", depth=1, domain="example.com")
    empty = BlockPolicy(Blocklist())
    assert links.reopen_unblocked(empty) == 1
    assert links.get("https://example.com/later")["status"] is None


def test_blocked_pattern_is_skipped_when_allow_false(db, capsys):
    from parser.block import BlockPolicy, Blocklist
    from parser.db import BlockedAttemptRepository

    links = LinkRepository(db)
    attempts = BlockedAttemptRepository(db)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/cart", "https://example.com/about"]
        return []

    policy = BlockPolicy(
        Blocklist(patterns=[r"/(login|cart)(/|$)"]),
        allow_blocked_patterns=False,
    )
    stats = crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=1,
        block_policy=policy,
        blocked_attempts=attempts,
        run_id=None,
    )
    assert not any("cart" in u for u in visited)
    assert any(u.rstrip("/").endswith("/about") for u in visited)
    assert stats.blocked_skipped == 1
    row = db.query_one("SELECT * FROM blocked_attempts")
    assert row["by_pattern"] == 1 and row["matched_pattern"] == r"/(login|cart)(/|$)"
    assert row["matched_lines"] == r"/(login|cart)(/|$)"
    assert "шаблон" in capsys.readouterr().out


def test_known_parsed_start_skipped_unless_confirmed(db, capsys):
    links = LinkRepository(db)
    links.mark_parsed("https://example.com/", domain="example.com")
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        return []

    stats = crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=0,
        confirm_reparse=lambda url, row: False,
    )
    assert visited == []
    assert stats.skipped_parsed == 1
    assert links.is_parsed("https://example.com/")
    out = capsys.readouterr().out
    assert "уже в базе" not in out
    assert "оставляю как есть" in out


def test_known_parsed_start_reparses_when_confirmed(db, capsys):
    links = LinkRepository(db)
    links.mark_parsed("https://example.com/", domain="example.com")
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        return []

    stats = crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=0,
        confirm_reparse=lambda url, row: True,
    )
    assert visited == ["https://example.com/"]
    assert stats.pages == 1
    assert "собираю повторно" in capsys.readouterr().out


def test_known_unparsed_start_is_announced_and_visited(db, capsys):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/"],
        source_url="https://other.com/article",
        depth=1,
    )
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        return []

    crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=0)
    assert visited == ["https://example.com/"]
    out = capsys.readouterr().out
    assert "уже в базе" not in out
    assert "other.com/article" not in out


def test_log_known_links_prints_when_enabled(db, capsys):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/"],
        source_url="https://other.com/article",
        depth=1,
    )

    crawl_site(
        "https://example.com/",
        visit=lambda url, depth, is_first, record_hrefs=None: [],
        links=links,
        crawl_depth=0,
        log_known_links=True,
    )
    out = capsys.readouterr().out
    assert "уже в базе" in out
    assert "ещё не спарсена" in out
    assert "other.com/article" in out


def test_same_site_parsed_child_is_not_asked(db):
    links = LinkRepository(db)
    links.mark_parsed("https://example.com/about", domain="example.com", depth=1)
    asked: list[str] = []
    visited: list[str] = []

    def confirm(url, row):
        asked.append(url)
        return True

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/about"]
        return []

    crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=1,
        confirm_reparse=confirm,
    )
    assert asked == []
    assert "https://example.com/about" not in visited
    assert links.is_parsed("https://example.com/about")


def test_other_site_parsed_link_reparses_when_confirmed(db):
    links = LinkRepository(db)
    links.mark_parsed(
        "https://other.com/page",
        source_url="https://old.com/",
        domain="other.com",
        depth=1,
    )
    asked: list[str] = []
    visited: list[str] = []

    def confirm(url, row):
        asked.append(url)
        return True

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        if url.rstrip("/") == "https://example.com":
            return ["https://other.com/page"]
        return []

    crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=1,
        confirm_reparse=confirm,
    )
    assert asked == ["https://other.com/page"]
    assert "https://other.com/page" in visited


def test_other_site_parsed_link_left_alone_when_declined(db):
    links = LinkRepository(db)
    links.mark_parsed(
        "https://other.com/page",
        source_url="https://old.com/",
        domain="other.com",
        depth=1,
    )
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        if url.rstrip("/") == "https://example.com":
            return ["https://other.com/page"]
        return []

    crawl_site(
        "https://example.com/",
        visit=visit,
        links=links,
        crawl_depth=1,
        confirm_reparse=lambda url, row: False,
    )
    assert "https://other.com/page" not in visited
    assert links.is_parsed("https://other.com/page")


def test_queue_only_visits_pending_not_parsed_or_blocked(db):
    links = LinkRepository(db)
    links.add_discovered(
        [
            "https://example.com/a",
            "https://example.com/b",
            "https://other.com/x",
        ],
        source_url="https://example.com/",
        depth=1,
    )
    links.mark_parsed("https://example.com/b", domain="example.com", depth=1)
    links.mark_blocked("https://other.com/x", domain="other.com", depth=1)
    links.add_discovered(
        ["https://example.com/failed"],
        source_url="https://example.com/",
        depth=1,
    )
    links.mark_failed("https://example.com/failed")
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        if url.endswith("/a"):
            return ["https://example.com/new"]
        return []

    stats = crawl_site(
        "",
        visit=visit,
        links=links,
        crawl_depth=0,
        queue_only=True,
    )
    assert "https://example.com/a" in visited
    assert "https://example.com/failed" in visited
    assert "https://example.com/b" not in visited
    assert "https://other.com/x" not in visited
    assert "https://example.com/new" not in visited
    assert links.get("https://example.com/new")["status"] is None
    assert stats.pages == 2


def test_queue_only_empty_prints_and_visits_nothing(db, capsys):
    links = LinkRepository(db)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        return []

    stats = crawl_site(
        "",
        visit=visit,
        links=links,
        crawl_depth=2,
        queue_only=True,
    )
    assert visited == []
    assert stats.pages == 0
    assert "очередь пуста" in capsys.readouterr().out



def test_malformed_href_is_skipped_not_fatal():
    """`http://h:abc/` (битый порт) раньше ронял страницу целиком."""
    out = resolve_hrefs(["http://h:abc/x", "/ok", "https://example.com/next"], "https://example.com/")
    assert out == ["https://example.com/ok", "https://example.com/next"]
    assert not is_followable("http://h:abc/x")


def test_crawl_traps_and_downloads_are_not_followed():
    assert not is_followable("https://example.com/report.pdf")
    assert not is_followable("https://example.com/app.dmg")
    assert not is_followable("https://example.com/a/b/a/b/a/b/a/")
    assert not is_followable("https://example.com/cal?d=" + "x" * 3000)
    assert is_followable("https://example.com/news/2026/10/11/story")


def test_discovered_auth_pages_are_not_followed():
    from parser.crawl import is_auth_page

    assert is_auth_page("https://declarator.org/accounts/login/?next=%2F")
    assert is_auth_page("https://declarator.org/accounts/signup/")
    assert is_auth_page("https://declarator.org/accounts/reset-password/")
    assert not is_auth_page("https://x.ru/news/login-to-success")
    assert not is_auth_page("https://x.ru/registration-of-events/")


def test_captcha_in_auth_form_does_not_block():
    from parser.captcha.detect import captcha_verdict

    reason, blocks = captcha_verdict(url="https://declarator.org/accounts/login/", title="Вход",
                                     iframe_srcs=["https://www.google.com/recaptcha/api2/anchor"],
                                     selector_hits=["iframe[src*='recaptcha']"], visible_text_len=120,
                                     large_images=0, auth_form=True)
    assert reason and not blocks
