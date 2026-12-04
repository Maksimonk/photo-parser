"""Повторная вставка списка сайтов (п. 2 владельца): головная — заново, дальше — недоразобранное сайта;
неудачная раньше головная — сразу в очередь; найденная обходом ссылка, вставленная вручную, — головная."""

from __future__ import annotations

import pytest

from parser.cli import main as scraper_main
from parser.db import LinkRepository, initialize_database
from test_site_resume import opened, parse, run_flags, stub_browser


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MIN_DOMAIN_DELAY", "0")


@pytest.mark.parametrize("scope", [["--whole-site"], ["--depth", "1"]])
def test_repasted_parsed_head_then_unfinished_pages_of_its_site(dataset, monkeypatch, scope):
    """Глубина 0 — «только ваши страницы» (так и остаётся); весь сайт / глубина ≥ 1 — досбор сайта."""
    db = initialize_database()
    try:
        links = LinkRepository(db)
        parse(links, "https://site.test/", 0)
        parse(links, "https://site.test/a", 1)
        links.add_discovered(["https://site.test/b", "https://site.test/c"], source_url="https://site.test/",
                             depth=1)
    finally:
        db.close()
    visited = stub_browser(monkeypatch, {})  # головная новых ссылок не дала
    assert scraper_main(["run", "https://site.test/", *scope, *run_flags()]) == 0
    assert visited[0] == "https://site.test/"
    assert sorted(visited[1:]) == ["https://site.test/b", "https://site.test/c"]  # без --force


def test_new_site_starts_from_its_head(dataset, monkeypatch):
    visited = stub_browser(monkeypatch, {"https://fresh.test/": ["https://fresh.test/x"]})
    assert scraper_main(["run", "https://fresh.test/", "--depth", "1", *run_flags()]) == 0
    assert visited == ["https://fresh.test/", "https://fresh.test/x"]


@pytest.mark.parametrize("status", ["failed", "dead", "captcha"])
def test_repasted_failed_head_goes_back_with_zero_attempts(dataset, monkeypatch, status):
    db = initialize_database()
    try:
        links = LinkRepository(db)
        links.add_discovered(["https://bad.test/"], source_url="https://bad.test/", depth=0)
        db.execute("UPDATE links SET status = ?, attempts = 3, next_retry_at = 9e12 WHERE url = ?",
                   (status, "https://bad.test/"))
    finally:
        db.close()
    visited = stub_browser(monkeypatch, {})
    assert scraper_main(["run", "https://bad.test/", *run_flags()]) == 0
    assert visited == ["https://bad.test/"]
    with opened() as links:
        assert links.get("https://bad.test/")["status"] == "parsed"


@pytest.mark.parametrize("status", ["robots", "gone", "blocked"])
def test_repasted_head_with_final_verdict_stays(dataset, monkeypatch, status):
    db = initialize_database()
    try:
        links = LinkRepository(db)
        links.add_discovered(["https://final.test/"], source_url="https://final.test/", depth=0)
        db.execute("UPDATE links SET status = ? WHERE url = ?", (status, "https://final.test/"))
    finally:
        db.close()
    visited = stub_browser(monkeypatch, {})
    scraper_main(["run", "https://final.test/", *run_flags()])
    assert visited == []
    with opened() as links:
        assert links.get("https://final.test/")["status"] == status


def test_link_found_deep_becomes_head_when_pasted(dataset, monkeypatch):
    db = initialize_database()
    try:
        links = LinkRepository(db)
        links.add_discovered(["https://other.test/"], source_url="https://site.test/page", depth=3)
    finally:
        db.close()
    visited = stub_browser(monkeypatch, {})
    assert scraper_main(["run", "https://other.test/", *run_flags()]) == 0
    assert visited == ["https://other.test/"]
    with opened() as links:
        assert links.get("https://other.test/")["depth"] == 0
