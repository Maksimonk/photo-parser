"""CLI: прогон закрывается корректно, даже если браузер упал на старте."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
from conftest import make_png

import main as cli
from parser import config
from parser.db import Database, ImageRepository, LinkRepository, RunRepository


def run_cli(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr("sys.argv", ["main.py", *argv])
    return cli.main()


def open_db():
    return Database(config.db_path())


@contextmanager
def fake_browser(**kwargs):
    yield object()


def stub_browser(monkeypatch, on_page):
    monkeypatch.setattr(cli, "browser_session", fake_browser)
    monkeypatch.setattr(cli, "_run_capture_on_page", on_page)
    monkeypatch.setattr(cli, "collect_site_links", lambda page: [])


def test_errors_flag_prints_journal(dataset, monkeypatch, capsys):
    from parser.errors import report

    report("srcset", "https://example.com/", "ValueError: bad srcset")
    capsys.readouterr()
    assert run_cli(monkeypatch, "--errors") == 0
    out = capsys.readouterr().out
    assert "ошибки:" in out
    assert "[!] srcset: https://example.com/: ValueError: bad srcset" in out


def test_crashed_browser_marks_run_failed_and_keeps_collected_rows(dataset, monkeypatch):
    def boom(page, url, store, capture, **kwargs):
        store.add(
            body=make_png(64, 48),
            url="https://cdn.example.com/a.png",
            page_url="https://example.com/page",
            content_type="image/png",
            status=200,
        )
        raise RuntimeError("Target page, context or browser has been closed")

    stub_browser(monkeypatch, boom)
    with pytest.raises(RuntimeError):
        run_cli(monkeypatch, "--url", "https://example.com/page")

    db = open_db()
    try:
        run = RunRepository(db).get(1)
        assert run["status"] == "failed" and run["finished_at"]
        row = ImageRepository(db).find_by_url("https://cdn.example.com/a.png")
        assert row is not None and row["download_status"] == "downloaded"
    finally:
        db.close()


def test_next_run_gets_a_fresh_number_after_a_failed_one(dataset, monkeypatch):
    def boom(page, url, store, capture, **kwargs):
        raise RuntimeError("browser has been closed")

    stub_browser(monkeypatch, boom)
    with pytest.raises(RuntimeError):
        run_cli(monkeypatch, "--url", "https://example.com/page")

    captured: list[int] = []

    def collect(page, url, store, capture, **kwargs):
        captured.append(store.run_no)

    stub_browser(monkeypatch, collect)
    assert run_cli(monkeypatch, "--url", "https://example.com/page") == 0
    assert captured == [2]

    db = open_db()
    try:
        runs = RunRepository(db)
        assert runs.get(1)["status"] == "failed"
        assert runs.get(2)["status"] == "finished"
    finally:
        db.close()


def test_run_marked_failed_even_if_flush_raises(dataset, monkeypatch):
    def boom(page, url, store, capture, **kwargs):
        raise RuntimeError("browser has been closed")

    def close_fails(self):
        raise RuntimeError("flush failed")

    stub_browser(monkeypatch, boom)
    monkeypatch.setattr(cli.ImageStore, "close", close_fails)
    with pytest.raises(RuntimeError, match="browser"):
        run_cli(monkeypatch, "--url", "https://example.com/page")

    db = open_db()
    try:
        assert RunRepository(db).get(1)["status"] == "failed"
    finally:
        db.close()


def test_parse_queue_uses_settings_and_skips_empty(dataset, monkeypatch, capsys):
    from parser.settings import RunSettings, save_settings

    save_settings(RunSettings(max_images=7, wait_ms=1234))
    captured: list[int] = []

    def collect(page, url, store, capture, **kwargs):
        captured.append(store.run_no)

    stub_browser(monkeypatch, collect)
    assert run_cli(monkeypatch, "--parse-queue") == 0
    assert captured == []
    assert "очередь пуста" in capsys.readouterr().out


def test_parse_queue_visits_collected_links(dataset, monkeypatch):
    from parser.db import initialize_database

    db = initialize_database()
    try:
        LinkRepository(db).add_discovered(
            ["https://example.com/a", "https://example.com/b"],
            source_url="https://example.com/",
            depth=1,
        )
    finally:
        db.close()

    seen: list[str] = []

    def collect(page, url, store, capture, **kwargs):
        seen.append(url)

    stub_browser(monkeypatch, collect)
    monkeypatch.setattr(cli, "collect_site_links", lambda page: [])
    # найденные обходом (глубина 1) — только в пределах --depth, как у scraper run
    assert run_cli(monkeypatch, "--parse-queue") == 0
    assert seen == []
    assert run_cli(monkeypatch, "--parse-queue", "--depth", "1") == 0
    assert seen == ["https://example.com/a", "https://example.com/b"]


def test_import_queue_flag_adds_links(dataset, monkeypatch, capsys):
    seeds = dataset / "seeds.txt"
    seeds.write_text("https://example.com/from-file\n", encoding="utf-8")
    assert run_cli(monkeypatch, "--import-queue", str(seeds)) == 0
    out = capsys.readouterr().out
    assert "добавлено 1" in out
    db = open_db()
    try:
        row = LinkRepository(db).get("https://example.com/from-file")
        assert row is not None and row["status"] is None
    finally:
        db.close()
