"""Бесконечный парсинг сайтов (D-080): список, расписание, вкладки, повторный обход, E2E."""

from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time

import pytest

from parser import monitor as M


def test_parse_lines_defaults_per_site_and_dedup_by_domain():
    sites, bad = M.parse_lines("https://a.ru/news 10 30\nb.ru\n# комментарий\n\nэто не адрес и не строка 1 2 3\n"
                               "https://a.ru 5")
    assert bad == ["это не адрес и не строка 1 2 3"]
    by = {s.domain: s for s in sites}
    assert set(by) == {"a.ru", "b.ru"}
    assert by["a.ru"].interval_min == 5 and by["a.ru"].revisit_min == 60  # повтор домена заменил строку
    assert by["b.ru"].url == "https://b.ru" or by["b.ru"].url.startswith("https://b.ru")
    assert by["b.ru"].interval_min == M.DEFAULT_INTERVAL_MIN
    again, _ = M.parse_lines(M.format_lines(sites))
    assert [(s.url, s.interval_min, s.revisit_min) for s in again] == [(s.url, s.interval_min, s.revisit_min)
                                                                        for s in sites]


def test_schedule_and_revisit_window():
    a, b = M.Site("https://a.ru", 15, 60), M.Site("https://b.ru", 1, 60)
    state: dict = {}
    now = 10_000.0
    assert M.pick_next([a, b], state, now).domain == "a.ru"  # никто ещё не опрошен — первый в списке
    state["a.ru"].last_poll = now
    assert M.pick_next([a, b], state, now).domain == "b.ru"
    state["b.ru"].last_poll = now
    assert M.pick_next([a, b], state, now + 30) is None
    assert M.pick_next([a, b], state, now + 61).domain == "b.ru"  # интервал своего сайта
    st = state["a.ru"]
    assert M.start_revisit_if_due(a, st, now)  # первого прохода по старым ещё не было
    assert not M.start_revisit_if_due(a, st, now + 10)  # уже идёт
    assert M.due(a, st, now + 1)  # пока идёт проход по старым — сайт опрашивается каждый круг


class _FakeLinks:
    def __init__(self, conn):
        self.db = self
        self.conn = conn
        self.reset: list[str] = []

    def query_all(self, sql, params=()):
        self.conn.row_factory = sqlite3.Row
        return self.conn.execute(sql, params).fetchall()

    def reset_links(self, *, url=None, domain=None):
        self.reset.append(url)
        self.conn.execute("UPDATE links SET status = NULL WHERE url = ?", (url,))
        return 1


def test_requeue_old_batch_walks_each_parsed_page_once():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE links (link_id INTEGER PRIMARY KEY, url TEXT, domain TEXT, status TEXT)")
    for i in range(1, 8):
        conn.execute("INSERT INTO links (url, domain, status) VALUES (?, 'a.ru', 'parsed')", (f"https://a.ru/{i}",))
    conn.execute("INSERT INTO links (url, domain, status) VALUES ('https://b.ru/1', 'b.ru', 'parsed')")
    conn.execute("INSERT INTO links (url, domain, status) VALUES ('https://a.ru/new', 'a.ru', NULL)")
    links = _FakeLinks(conn)
    st = M.SiteState(revisit_active=True)
    assert M.requeue_old_batch(links, "a.ru", st, batch=3) == 3
    assert M.requeue_old_batch(links, "a.ru", st, batch=3) == 3
    assert M.requeue_old_batch(links, "a.ru", st, batch=3) == 1
    assert M.requeue_old_batch(links, "a.ru", st, batch=3) == 0 and not st.revisit_active
    assert sorted(links.reset) == sorted(f"https://a.ru/{i}" for i in range(1, 8))  # каждая — один раз, чужой домен — нет


class _Page:
    def __init__(self, ctx):
        self.ctx, self.closed, self.url = ctx, False, ""
        ctx.pages.append(self)

    def is_closed(self):
        return self.closed

    def close(self):
        self.closed = True
        self.ctx.pages.remove(self)

    def goto(self, url, **_kw):
        self.url = url


class _Ctx:
    def __init__(self):
        self.pages: list[_Page] = []


def test_reconcile_tabs_reopens_closes_extra_and_removed():
    ctx = _Ctx()
    tabs: dict = {}
    a, b = M.Site("https://a.ru"), M.Site("https://b.ru")
    out = M.reconcile_tabs(ctx, tabs, [a, b], new_page=_Page, log=lambda _m: None)
    assert out["opened"] == 2 and len(ctx.pages) == 2 and tabs["a.ru"].url == "https://a.ru"
    tabs["a.ru"].close()  # человек закрыл вкладку
    _Page(ctx)  # и открыл лишнюю
    out = M.reconcile_tabs(ctx, tabs, [a, b], new_page=_Page, log=lambda _m: None)
    assert out == {"opened": 1, "closed": 1} and len(ctx.pages) == 2
    out = M.reconcile_tabs(ctx, tabs, [b], new_page=_Page, log=lambda _m: None)  # a.ru убрали из списка
    assert out["closed"] == 1 and list(tabs) == ["b.ru"] and len(ctx.pages) == 1


def test_save_and_load_sites(tmp_path):
    path = str(tmp_path / "monitor.json")
    sites, _ = M.parse_lines("https://a.ru 7 30")
    M.save_sites(sites, path)
    assert [(s.url, s.interval_min, s.revisit_min) for s in M.load_sites(path)] == [("https://a.ru", 7.0, 30.0)]


def test_dashboard_kind_saves_list_then_runs():
    from parser.dashboard import control_api as C

    kind = C.KINDS["monitor"]
    values = C.validate(kind, {"sites": "https://a.ru 7\nb.ru", "whole_site": False})
    assert values["whole_site"] is True  # некликабельная галка: всегда «весь сайт»
    steps = C.build_steps(kind, values)
    assert steps == [["monitor", "set", "--lines", "https://a.ru 7 60\nhttps://b.ru 15 60"], ["monitor", "run"]]
    with pytest.raises(ValueError):
        C.validate(kind, {"sites": "не адрес 1 2 3"})
    assert any(p["locked"] for k in C.catalog()["kinds"] if k["id"] == "monitor" for p in k["params"])


@pytest.mark.browser
def test_e2e_monitor_polls_sites_in_tabs_and_stops_cleanly(site, chromium, tmp_path):
    from e2e_support import ROOT, use_local_browsers

    use_local_browsers()
    data = tmp_path / "data"
    env = dict(os.environ, PHOTO_PARSER_DATA_DIR=str(data), PHOTO_PARSER_DASHBOARD="0",
               PHOTO_PARSER_ENV=str(tmp_path / "absent.env"), PHOTO_PARSER_MIN_DOMAIN_DELAY="0",
               PHOTO_PARSER_ANALYSIS_MODE="manual", PHOTO_PARSER_MONITOR_PAGES="2")
    a = site.url("/page/1.html")
    b = site.url("/static_gallery.html").replace("127.0.0.1", "localhost")
    subprocess.run([sys.executable, "-m", "scraper", "monitor", "set", "--lines", f"{a} 15 60\n{b} 15 60"],
                   cwd=ROOT, env=env, check=True, capture_output=True, timeout=120)
    log = tmp_path / "monitor.log"
    with open(log, "w") as out:
        proc = subprocess.Popen([sys.executable, "-m", "scraper", "monitor", "run", "--headless", "--fast"], cwd=ROOT,
                                env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 300
        state = data / "database" / "monitor_state.json"
        while time.time() < deadline:
            try:
                polled = {d for d, st in json.loads(state.read_text()).items() if st.get("polls", 0) >= 1}
            except (OSError, ValueError):
                polled = set()
            if {"127.0.0.1", "localhost"} <= polled:
                break
            assert proc.poll() is None, log.read_text()[-3000:]
            time.sleep(1)
        else:
            pytest.fail("оба сайта не опрошены за 4 минуты:\n" + log.read_text()[-3000:])
        # убрать один сайт на ходу — его вкладка закроется
        subprocess.run([sys.executable, "-m", "scraper", "monitor", "set", "--lines", f"{a} 15 60"],
                       cwd=ROOT, env=env, check=True, capture_output=True, timeout=120)
        deadline = time.time() + 300  # вкладки сверяются между опросами; опрос может идти минуты
        while time.time() < deadline and "убран из списка" not in log.read_text():
            time.sleep(1)
        assert "убран из списка" in log.read_text(), log.read_text()[-3000:]
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise
    assert proc.returncode == 0, log.read_text()[-3000:]
    assert "Бесконечный парсинг остановлен" in log.read_text()
    conn = sqlite3.connect(data / "database" / "database.sqlite")
    try:
        parsed = {r[0] for r in conn.execute("SELECT domain FROM links WHERE status = 'parsed'")}
        assert {"127.0.0.1", "localhost"} <= parsed
        assert conn.execute("SELECT COUNT(*) FROM links WHERE status = 'parsing'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] > 0
    finally:
        conn.close()


def test_head_page_is_reset_at_most_once_per_interval_during_revisit(db, monkeypatch):
    import types

    import main as collector_main
    from parser.db import LinkRepository

    links = LinkRepository(db)
    site = M.Site("https://a.ru/", interval_min=15, revisit_min=60)
    links.add_discovered([site.url], source_url=site.url, depth=0)
    links.mark_parsing(site.url, depth=0)
    links.mark_parsed(site.url)
    seen: list[tuple[str, bool]] = []

    def fake_run(args, images, runs, links_):
        seen.append((links_.get(site.url)["status"], args.unattended))
        links_.mark_parsing(site.url, depth=0)
        links_.mark_parsed(site.url)

    monkeypatch.setattr(collector_main, "_run_capture_locked", fake_run)
    st = M.SiteState(revisit_active=True)
    base = types.SimpleNamespace()
    clock = [1000.0]
    monkeypatch.setattr(M.time, "time", lambda: clock[0])
    for _ in range(3):  # круги повторного обхода — каждые 5 с
        M._poll(site, None, base, None, None, links, stop={"flag": False}, old=0, log=lambda m: None,
                unlimited_depth=99, state=st)
        clock[0] += M.TICK_SECONDS
    # головная сброшена один раз (в первом круге), дальше — без вопроса «парсить повторно?»
    assert seen == [(None, False), ("parsed", True), ("parsed", True)]
    clock[0] += site.interval_min * 60
    M._poll(site, None, base, None, None, links, stop={"flag": False}, old=0, log=lambda m: None,
            unlimited_depth=99, state=st)
    assert seen[-1] == (None, False)
