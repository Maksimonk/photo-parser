"""CLI: прогон закрывается корректно, даже если браузер упал на старте."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
from conftest import make_png

import main as cli
from parser import config
from parser.db import Database, ImageRepository, RunRepository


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


def test_crashed_browser_marks_run_failed_and_keeps_collected_rows(dataset, monkeypatch):
    def boom(page, url, store, capture, **kwargs):
        store.add(
            body=make_png(),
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
