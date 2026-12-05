"""Несколько сборов одновременно и «B браузеров × T вкладок» (D-082) — на локальном сайте."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys

import pytest

from e2e_support import ROOT, use_local_browsers

pytestmark = pytest.mark.browser


def _env(tmp_path):
    use_local_browsers()
    return dict(os.environ, PHOTO_PARSER_DATA_DIR=str(tmp_path / "data"), PHOTO_PARSER_DASHBOARD="0",
                PHOTO_PARSER_ENV=str(tmp_path / "absent.env"), PHOTO_PARSER_MIN_DOMAIN_DELAY="0",
                PHOTO_PARSER_ANALYSIS_MODE="manual")


def _pages(site):
    return {k: n for k, n in site.stats.snapshot_hosts().items() if k.endswith(".html")}


def test_two_collects_at_once_each_in_own_browser(site, chromium, tmp_path):
    env = _env(tmp_path)
    site.stats.reset()
    a = site.url("/fan/index.html")
    b = site.url("/fan/index.html").replace("127.0.0.1", "localhost")  # другой «сайт», без редиректов
    procs = [subprocess.Popen([sys.executable, "-m", "scraper", "run", url, "--whole-site", "--workers", "2",
                               "--per-site", "2", "--headless", "--fast"], cwd=ROOT, env=env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for url in (a, b)]
    outs = [p.communicate(timeout=600)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), "\n---\n".join(o[-2500:] for o in outs)
    assert any("параллельно" in o for o in outs)  # второй не отказал, а встал рядом (замок .run2)
    pages = _pages(site)
    assert pages and all(n == 1 for n in pages.values()), pages
    assert any(k.startswith("localhost/fan/") for k in pages) and any(k.startswith("127.0.0.1/fan/") for k in pages)


def test_browsers_times_tabs_share_queue(site, chromium, tmp_path):
    from fixture_site import FAN_PAGES

    env = _env(tmp_path)
    site.stats.reset()
    proc = subprocess.run([sys.executable, "-m", "scraper", "run", site.url("/fan/index.html"), "--whole-site",
                           "--browsers", "2", "--tabs", "2", "--per-site", "4", "--headless", "--fast",
                            "--fixed-tabs"],  # сразу все вкладки (D-123: иначе начинает с одной)
                          cwd=ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    assert "Браузеров 2 × вкладок 2: один сбор до 4 вкладок" in proc.stdout  # D-128: один координатор
    pages = _pages(site)
    fan = {k: n for k, n in pages.items() if "/fan/" in k}
    assert len(fan) == FAN_PAGES + 1 and all(n == 1 for n in fan.values()), fan
    conn = sqlite3.connect(tmp_path / "data" / "database" / "database.sqlite")
    try:
        assert conn.execute("SELECT COUNT(*) FROM links WHERE status = 'parsing'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] >= 4  # 4 вкладки (2 браузера × 2)
    finally:
        conn.close()


def test_many_parallel_warns():
    from parser.cli import _warn_many

    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _warn_many(9, 2)
    assert "зависания" in buf.getvalue()
