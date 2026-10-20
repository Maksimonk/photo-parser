"""Очередь: ссылки, добавленные человеком (queue.txt, ``scraper add``), разбираются всегда."""

from __future__ import annotations

from contextlib import contextmanager

import main as collector_main
from parser import config
from parser.cli import main as scraper_main
from parser.db import Database, LinkRepository, initialize_database


@contextmanager
def fake_browser(**kwargs):
    yield object()


def stub_browser(monkeypatch, graph=None):
    visited: list[str] = []

    def on_page(page, url, store, capture, **kw):
        visited.append(url)
        return page

    monkeypatch.setattr(collector_main, "browser_session", fake_browser)
    monkeypatch.setattr(collector_main, "_run_capture_on_page", on_page)
    monkeypatch.setattr(collector_main, "collect_site_links",
                        lambda page: (graph or {}).get(visited[-1], []))
    return visited


def write_queue(*lines: str) -> None:
    config.ensure_data_layout()
    with open(config.queue_file_path(), "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def link(url):
    db = Database(config.db_path())
    try:
        row = LinkRepository(db).get(url)
        return dict(row) if row is not None else None
    finally:
        db.close()


def test_queue_txt_links_are_processed_by_run_without_url(dataset, monkeypatch):
    """Глубина обхода по умолчанию 0 не отсекает ссылки, которые человек сам поставил в очередь."""
    visited = stub_browser(monkeypatch, {"https://example.com/q": ["https://example.com/found"]})
    write_queue("https://example.com/q")
    assert scraper_main(["import"]) == 0
    assert link("https://example.com/q")["depth"] == 0
    assert scraper_main(["run", "--no-profile", "--headless"]) == 0
    assert visited == ["https://example.com/q"]
    # найденная на ней ссылка — в очереди, но за пределом глубины 0: не открывалась
    assert link("https://example.com/found")["status"] is None


def test_every_queue_entry_point_means_the_same(dataset, monkeypatch):
    """Меню 3, --parse-queue, run без URL, resume: queue.txt подхватывается сам, глубина одна."""
    for argv in (["run"], ["resume"]):
        visited = stub_browser(monkeypatch)
        write_queue(f"https://example.com/{argv[0]}")
        assert scraper_main([*argv, "--no-profile", "--headless"]) == 0
        assert visited == [f"https://example.com/{argv[0]}"], argv
    visited = stub_browser(monkeypatch)
    write_queue("https://example.com/parse-queue")
    monkeypatch.setattr("sys.argv", ["main.py", "--parse-queue", "--no-profile", "--headless"])
    assert collector_main.main() == 0
    assert visited == ["https://example.com/parse-queue"]


def test_old_queue_rows_with_depth_one_are_repaired(dataset, monkeypatch):
    db = initialize_database()
    try:
        LinkRepository(db).add_discovered(["https://example.com/old"], source_url="queue.txt", depth=1)
    finally:
        db.close()
    write_queue("https://example.com/old")
    visited = stub_browser(monkeypatch)
    assert scraper_main(["run", "--no-profile", "--headless"]) == 0
    assert visited == ["https://example.com/old"]


def test_discovered_links_respect_depth_and_explicit_depth_takes_them(dataset, monkeypatch, capsys):
    db = initialize_database()
    try:
        LinkRepository(db).add_discovered(["https://example.com/a"], source_url="https://example.com/",
                                          depth=1)
    finally:
        db.close()
    visited = stub_browser(monkeypatch)
    assert scraper_main(["run", "--no-profile", "--headless"]) == 0
    assert visited == []
    assert "за пределом глубины" in capsys.readouterr().out
    assert scraper_main(["run", "--depth", "1", "--no-profile", "--headless"]) == 0
    assert visited == ["https://example.com/a"]


def test_add_queues_without_crawling(dataset, monkeypatch, capsys):
    visited = stub_browser(monkeypatch)
    assert scraper_main(["add", "example.com/x", "https://example.com/y", "mailto:a@b.c"]) == 0
    out = capsys.readouterr().out
    assert "новых в очереди: 2" in out
    assert visited == []
    assert link("https://example.com/x")["depth"] == 0
    assert scraper_main(["add", "https://example.com/x"]) == 0
    assert "новых в очереди: 0" in capsys.readouterr().out
