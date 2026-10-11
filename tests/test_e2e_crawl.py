"""E2E обхода через настоящий CLI (``main.main``) и headless Chromium.

Проверяет семантику очереди ``links`` на живых страницах: пагинация, петля через
tracking-метку, повторный запуск не открывает уже разобранное, ошибки HTTP.
"""

from __future__ import annotations

import pytest

import main as cli
from e2e_support import use_local_browsers
from parser import config
from parser.db import Database

pytestmark = pytest.mark.browser

FAST_FLAGS = (
    "--headless", "--no-user-data-dir", "--channel", "chromium", "--no-dashboard",
    "--settle-ms", "0", "--wait-ms", "0", "--quiet-ms", "600", "--scroll-passes", "1",
    "--no-humanize", "--idle-rounds", "2", "--max-scrolls", "60", "--no-captcha-assist",
)


def run_cli(monkeypatch, *argv: str) -> int:
    use_local_browsers()
    monkeypatch.setattr("sys.argv", ["main.py", *argv, *FAST_FLAGS])
    monkeypatch.setattr("sys.stdin", None)  # без TTY: ни одного вопроса y/n
    return cli.main()


def link_statuses(site) -> dict[str, object]:
    db = Database(config.db_path())
    try:
        prefix = site.url("")
        return {
            row["url"].replace(prefix.rstrip("/"), ""): row["status"]
            for row in db.query_all("SELECT url, status FROM links")
        }
    finally:
        db.close()


def image_count() -> int:
    db = Database(config.db_path())
    try:
        return int(db.query_one("SELECT COUNT(*) AS n FROM images WHERE download_status='downloaded'")["n"])
    finally:
        db.close()


def test_pagination_crawl_visits_each_page_once(site, chromium, dataset, monkeypatch):
    assert run_cli(monkeypatch, "--url", site.url("/page/1.html"), "--crawl-depth", "2") == 0
    statuses = link_statuses(site)
    for n in (1, 2, 3):
        assert statuses[f"/page/{n}.html"] == "parsed"
    # ссылка «в начало» с utm и #якорем — та же страница, второй строки нет
    assert not [u for u in statuses if "utm_campaign" in u]
    assert image_count() == 12
    hits = site.stats.snapshot()
    assert hits["/page/1.html"] == 1 and hits["/page/2.html"] == 1 and hits["/page/3.html"] == 1


def test_rerun_does_not_reopen_parsed_pages(site, chromium, dataset, monkeypatch):
    assert run_cli(monkeypatch, "--url", site.url("/page/1.html"), "--crawl-depth", "2") == 0
    site.stats.reset()
    # стартовый URL уже parsed, без TTY повторно не открываем — и соседей тоже
    assert run_cli(monkeypatch, "--url", site.url("/page/1.html"), "--crawl-depth", "2") == 0
    hits = site.stats.snapshot()
    assert not any(path.startswith("/page/") for path in hits), hits


def test_http_error_pages_are_not_parsed(site, chromium, dataset, monkeypatch):
    """404 — страницы нет (gone, без повторов); 500 — failed с повтором позже."""
    run_cli(monkeypatch, "--url", site.url("/status/404"))
    run_cli(monkeypatch, "--url", site.url("/status/500"))
    statuses = link_statuses(site)
    assert statuses["/status/404"] == "gone"
    assert statuses["/status/500"] == "failed"


def test_redirect_chain_is_followed_and_final_page_not_reopened(site, chromium, dataset, monkeypatch):
    run_cli(monkeypatch, "--url", site.url("/redirect/3?to=/static_gallery.html"))
    statuses = link_statuses(site)
    assert statuses["/static_gallery.html"] == "parsed"  # алиас конечного адреса
    assert image_count() == 8


def test_robots_disallowed_page_is_not_opened(site, chromium, dataset, monkeypatch):
    run_cli(monkeypatch, "--url", site.url("/index.html"), "--crawl-depth", "1",
            "--max-pages", "40")
    statuses = link_statuses(site)
    assert statuses["/private/secret.html"] == "robots"
    assert "/private/secret.html" not in site.stats.snapshot()
    assert statuses["/status/404"] == "gone"
