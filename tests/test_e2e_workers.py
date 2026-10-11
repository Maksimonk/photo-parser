"""E2E: несколько процессов-воркеров над одной очередью (python -m scraper run --workers 2).

Сайт-фикстура отвечает под двумя именами — 127.0.0.1 и localhost: для парсера это
два домена, поэтому воркеры работают параллельно, но каждая страница открывается
ровно один раз, а на одном домене одновременно — не больше одной страницы.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys

import pytest

from e2e_support import ROOT, use_local_browsers

pytestmark = pytest.mark.browser


def test_two_workers_share_queue_without_double_work(site, chromium, tmp_path):
    use_local_browsers()
    data = tmp_path / "data"
    env = dict(os.environ, PHOTO_PARSER_DATA_DIR=str(data), PHOTO_PARSER_DASHBOARD="0",
               PHOTO_PARSER_ENV=str(tmp_path / "absent.env"), PHOTO_PARSER_MIN_DOMAIN_DELAY="0")
    a = site.url("/page/1.html")
    b = site.url("/static_gallery.html").replace("127.0.0.1", "localhost")
    site.stats.reset()
    proc = subprocess.run(
        [sys.executable, "-m", "scraper", "run", a, b, "--depth", "1", "--workers", "2", "--fast",
         "--headless"],
        cwd=ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    hits = site.stats.snapshot_hosts()
    pages = {key: n for key, n in hits.items() if key.endswith(".html")}
    # каждая страница каждого «домена» — ровно один раз (глубина 1: без ссылок-редиректов,
    # которые законно приводят на уже разобранную страницу)
    assert pages and all(n == 1 for n in pages.values()), pages
    assert pages.get("127.0.0.1/page/1.html") == 1 and pages.get("localhost/static_gallery.html") == 1
    assert any(k.startswith("localhost/") for k in pages) and any(k.startswith("127.0.0.1/") for k in pages)
    conn = sqlite3.connect(data / "database" / "database.sqlite")
    try:
        runs = conn.execute("SELECT status FROM runs").fetchall()
        assert len(runs) == 2 and {r[0] for r in runs} == {"finished"}
        parsing = conn.execute("SELECT COUNT(*) FROM links WHERE status = 'parsing'").fetchone()[0]
        assert parsing == 0
        dup_rows = conn.execute(
            "SELECT COUNT(*) FROM (SELECT sha256 FROM images WHERE download_status='downloaded' "
            "GROUP BY sha256 HAVING COUNT(*) > 1)"
        ).fetchone()[0]
        assert dup_rows == 0  # одно содержимое — один «оригинал», даже из двух процессов
    finally:
        conn.close()
    verify = subprocess.run([sys.executable, "-m", "scraper", "verify"], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=120)
    assert verify.returncode == 0, verify.stdout
