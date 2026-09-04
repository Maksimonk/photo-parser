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
    keep_i = next(i for i, u in enumerate(pages) if u.rstrip("/").endswith("/keep"))
    evil_i = next(i for i, u in enumerate(pages) if "evil.com" in u)
    assert keep_i < evil_i  # свой сайт раньше внешнего
    assert not any("skip-me" in u for u in pages)
    assert stats.pages == 3
    assert links.is_parsed("https://example.com/")
    assert links.is_parsed("https://example.com/keep")
    assert links.get("https://example.com/skip-me")["status"] == "parsed"
    assert links.is_parsed("https://evil.com/x")
    assert links.get("https://evil.com/x")["domain"] == "evil.com"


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


def test_next_unparsed_prefers_same_domain(db):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://other.com/x", "https://example.com/a"],
        source_url="https://example.com/",
        depth=1,
    )
    nxt = links.next_unparsed("example.com", max_depth=1)
    assert nxt["url"].rstrip("/").endswith("/a")
    assert nxt["domain"] == "example.com"
    links.mark_parsed("https://example.com/a", domain="example.com", depth=1)
    nxt = links.next_unparsed("example.com", max_depth=1)
    assert "other.com" in nxt["url"]
    assert nxt["domain"] == "other.com"


def test_same_site_finished_before_external(db):
    """Даже более глубокие страницы своего сайта раньше внешних с меньшей глубиной."""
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

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        return tree.get(url.rstrip("/"), [])

    crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=2)
    assert visited == [
        "https://example.com",
        "https://example.com/a",
        "https://example.com/a/b",
        "https://other.com",
        "https://other.com/inner",
    ]
    assert links.get("https://other.com/")["domain"] == "other.com"


def test_exhaust_second_site_before_third(db):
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
    assert visited == [
        "https://example.com",
        "https://b.test",
        "https://b.test/inner",
        "https://c.test",
        "https://c.test/inner",
    ]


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


def test_reparse_domain_visits_parsed_child_again(db):
    links = LinkRepository(db)
    links.add_discovered(
        ["https://example.com/a"],
        source_url="https://example.com/",
        depth=1,
        domain="example.com",
    )
    links.mark_parsed("https://example.com/a", domain="example.com", depth=1)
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
        reparse_domain=True,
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
    assert attempts.count() == 1
    row = db.query_one("SELECT * FROM blocked_attempts")
    assert row["by_domain"] == 1 and row["parsed_anyway"] == 0
    assert "не парсю" in capsys.readouterr().out


def test_blocked_url_parses_with_warning_when_flag_omitted(db, capsys):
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
    assert any(u.rstrip("/").endswith("/secret") for u in visited)
    assert stats.blocked_warned == 1
    assert stats.blocked_skipped == 0
    assert attempts.count() == 1
    row = db.query_one("SELECT * FROM blocked_attempts")
    assert row["by_url"] == 1 and row["parsed_anyway"] == 1
    assert "предупреждение, но парсю" in capsys.readouterr().out


def test_blocked_pattern_is_skipped_when_allow_false(db, capsys):
    from parser.block import BlockPolicy, Blocklist
    from parser.db import BlockedAttemptRepository

    links = LinkRepository(db)
    attempts = BlockedAttemptRepository(db)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/login", "https://example.com/about"]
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
    assert not any("login" in u for u in visited)
    assert any(u.rstrip("/").endswith("/about") for u in visited)
    assert stats.blocked_skipped == 1
    row = db.query_one("SELECT * FROM blocked_attempts")
    assert row["by_pattern"] == 1 and row["matched_pattern"] == r"/(login|cart)(/|$)"
    assert "шаблон" in capsys.readouterr().out

