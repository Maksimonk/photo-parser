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
        [sys.executable, "-m", "scraper", "run", a, b, "--depth", "1", "--workers", "2", "--fixed-tabs", "--fast",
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
        # подбор числа вкладок (D-101): уступившая и снова поднятая вкладка — ещё один прогон
        assert len(runs) >= 2 and {r[0] for r in runs} == {"finished"}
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


def test_three_browsers_on_one_site_share_pages_and_crawl_delay(site, chromium, tmp_path):
    """Сценарий «одна ссылка, несколько браузеров, весь сайт» на локальном сайте (D-072).

    Первый браузер открывает стартовую, остальные ждут найденных ссылок и разбирают их в
    своих окнах; каждая страница — ровно один раз; одновременно — не больше --per-site;
    начала загрузок страниц сайта всеми браузерами — не чаще Crawl-delay robots.txt (1 с).
    Сайт, поставленный в очередь раньше и ни разу не разобранный, с --only-given входит в пачку (D-102).
    """
    from fixture_site import FAN_PAGES

    use_local_browsers()
    data = tmp_path / "data"
    env = dict(os.environ, PHOTO_PARSER_DATA_DIR=str(data), PHOTO_PARSER_DASHBOARD="0",
               PHOTO_PARSER_ENV=str(tmp_path / "absent.env"), PHOTO_PARSER_MIN_DOMAIN_DELAY="0")
    old = site.url("/page/1.html").replace("127.0.0.1", "localhost")
    added = subprocess.run([sys.executable, "-m", "scraper", "add", old], cwd=ROOT, env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert added.returncode == 0, added.stdout + added.stderr
    site.stats.reset()
    proc = subprocess.run(
        [sys.executable, "-m", "scraper", "run", site.url("/fan/index.html"), "--whole-site",
         "--only-given", "--workers", "3", "--fixed-tabs", "--per-site", "3", "--fast", "--headless",
         "--analysis", "manual", "--time-limit", "400"],
        cwd=ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    hits = site.stats.snapshot_hosts()
    pages = {key: n for key, n in hits.items() if "/fan/" in key and key.endswith(".html")}
    expected = {"127.0.0.1/fan/index.html", *(f"127.0.0.1/fan/{k}.html" for k in range(1, FAN_PAGES + 1))}
    assert set(pages) == expected, pages
    assert all(n == 1 for n in pages.values()), pages  # ни одной страницы дважды
    stats = site.stats
    assert 2 <= stats.fan_max_inflight <= 3, stats.fan_max_inflight  # параллельно, но в пределе
    starts = sorted(stats.fan_starts)
    gaps = [b - a for a, b in zip(starts, starts[1:], strict=False)]
    # Crawl-delay: 1 — на сайт целиком: окна начала через 1 с (общие в БД); запрос доходит до
    # сервера с разной задержкой браузера, поэтому — в среднем и с запасом на каждый промежуток
    assert starts[-1] - starts[0] >= 0.9 * (len(starts) - 1), gaps
    assert min(gaps) >= 0.25, gaps
    # D-102: сайт, введённый раньше, до которого не дошли (ни одной разобранной страницы), — тоже в
    # пачке: владелец не вводит его заново; открыт один раз
    assert hits.get("localhost/page/1.html") == 1, hits
    conn = sqlite3.connect(data / "database" / "database.sqlite")
    try:
        runs = conn.execute("SELECT status FROM runs").fetchall()
        assert len(runs) == 3 and {r[0] for r in runs} == {"finished"}
        assert conn.execute("SELECT COUNT(*) FROM links WHERE status = 'parsing'").fetchone()[0] == 0
        old_rows = conn.execute("SELECT status, batch_id FROM links WHERE url LIKE 'http://localhost:%'"
                                ).fetchall()
        # прежний не начатый сайт обойдён в той же пачке (D-102)
        assert old_rows and {row for row in old_rows} == {("parsed", 1)}, old_rows
        browsers = conn.execute("SELECT COUNT(DISTINCT last_run_id) FROM links WHERE url LIKE '%/fan/%' "
                                "AND status = 'parsed'").fetchone()[0]
        assert browsers >= 2  # статьи разошлись по разным браузерам
    finally:
        conn.close()
