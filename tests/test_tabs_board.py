"""Первая вкладка общего браузера — живая сводка прогона, а не пустая about:blank."""

from __future__ import annotations

import time

from parser import config
from parser.shared_browser import board_html, board_stats, last_run_id


def _link(db, url: str, status, run_id, *, lease: float = 0.0) -> None:
    db.execute(
        "INSERT INTO links (url, source_url, status, url_key, domain, discovered_at, last_run_id, "
        "lease_expires_at, last_attempt_at) VALUES (?, ?, ?, ?, 'a.test', '01.01.2026 00:00:00 UTC', ?, ?, ?)",
        (url, url, status, url, run_id, lease or None, time.time()),
    )


def test_board_counts_only_runs_of_this_session(db, runs):
    old = runs.allocate()
    db.execute("UPDATE runs SET saved = 100 WHERE run_id = ?", (old,))
    _link(db, "https://a.test/old", "parsed", old)
    first = last_run_id(config.db_path())
    assert first == old

    run = runs.allocate()
    db.execute("UPDATE runs SET saved = 7, skipped_duplicates = 2, capture_errors = 1 WHERE run_id = ?", (run,))
    _link(db, "https://a.test/1", "parsed", run)
    _link(db, "https://a.test/2", "failed", run)
    _link(db, "https://a.test/now", "parsing", run, lease=time.time() + 60)
    _link(db, "https://a.test/stale", "parsing", run, lease=time.time() - 60)
    _link(db, "https://a.test/q1", None, None)
    _link(db, "https://a.test/q2", None, None)

    s = board_stats(config.db_path(), first, time.time() - 65)
    assert s["ok"] and s["saved"] == 7 and s["dups"] == 2 and s["errors"] == 1
    assert s["parsed"] == 1 and s["failed"] == 1 and s["queue"] == 2
    assert s["active"] == ["https://a.test/now"] and s["elapsed"] >= 65


def test_board_without_database_does_not_raise(tmp_path):
    missing = str(tmp_path / "none.sqlite")
    assert last_run_id(missing) == 0
    assert board_stats(missing, 0, time.time())["ok"] is False


def test_board_page_renders_stats_as_text(chromium):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.set_content(board_html(3))
            page.evaluate("s => window.render(s)", {
                "ok": True, "elapsed": 3725, "saved": 12345, "parsed": 4, "queue": 0, "dups": 1,
                "failed": 0, "errors": 0, "tabs_open": 3, "active": ["<b>https://x.test/</b>"]})
            assert page.text_content("#saved").replace(" ", " ") == "12 345"
            assert "1 ч 2 мин 5 с" in page.text_content("#sub")
            assert page.text_content("#active li") == "<b>https://x.test/</b>"  # адрес — текстом, не HTML
            assert page.title() == "photo-parser: сбор"
        finally:
            browser.close()
