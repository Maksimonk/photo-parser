"""Подбор числа вкладок по скорости загрузки и подъём упавших вкладок (D-101)."""

from __future__ import annotations

import sqlite3


from parser import tabs_pace
from parser.tabs_pace import PaceReader, TabController
from parser.worker_pool import (EXIT_CRASHED, EXIT_LIMIT, RESPAWN_LIMIT, RESPAWN_WINDOW_SECONDS,
                                WorkerPool)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def page(domain="a.ru", load=1.0, *, loaded=True, timeout=False):
    return {"domain": domain, "load_s": None if timeout or not loaded else load,
            "loaded": loaded and not timeout, "idle": True, "timeout": timeout}


def fill(ctl, clock, n, **kw):
    for i in range(n):
        ctl.feed(page(domain=f"s{i % 4}.ru", **kw))
    clock.t += 30
    return ctl.decide()


# --- контроллер --------------------------------------------------------------------------------


def test_start_is_a_quarter_of_the_maximum_rounded_up_at_most_30():
    from parser.tabs_pace import start_tabs

    assert [start_tabs(n) for n in (1, 2, 4, 5, 8, 40, 100, 120, 121, 500)] == [1, 1, 1, 2, 2, 10, 25, 30, 30, 30]
    assert TabController(40).allowed == 10 and TabController(300).allowed == 30


def test_ramps_up_while_pages_load_fine():
    clock = Clock()
    ctl = TabController(5, clock=clock)
    assert ctl.allowed == 2
    # страниц за окно — пропорционально числу вкладок: пропускная способность растёт с разгоном
    steps = [fill(ctl, clock, 6 * ctl.allowed, load=1.0) for _ in range(6)]
    assert steps[:3] == ["up", "up", "up"] and ctl.allowed == 5
    assert steps[-1] == "hold" and "максимум" in ctl.note


def test_backs_off_when_loads_get_slower_and_on_timeouts():
    clock = Clock()
    ctl = TabController(8, start=6, clock=clock)
    fill(ctl, clock, 12, load=1.0)  # обычная скорость каждого сайта
    assert ctl.allowed == 8  # «медленный старт»: ×1.25 (6 → 8)
    assert fill(ctl, clock, 16, load=3.0) == "hold"  # втрое медленнее: одно окно — ещё не повод
    assert ctl.allowed == 8 and "ещё окно" in ctl.note
    assert fill(ctl, clock, 16, load=3.0) == "down"  # второе окно подряд — сбавить
    assert ctl.allowed == 5 and "медленнее" in ctl.note
    assert ctl.state()["congested"] and ctl.state()["timeout_factor"] > 1  # ждать дольше, не бросать
    assert fill(ctl, clock, 10, timeout=True) == "down"
    assert ctl.allowed == 3 and "тайм-аут" in ctl.note


def test_incomplete_pages_count_as_trouble():
    clock = Clock()
    ctl = TabController(8, start=4, clock=clock)
    assert fill(ctl, clock, 10, loaded=False) == "down"
    assert ctl.allowed == 2 and "не догружаются" in ctl.note
    ctl2 = TabController(8, start=1, clock=clock)
    assert fill(ctl2, clock, 8, loaded=False) == "hold"
    assert ctl2.allowed == 1 and ctl2.note.startswith("одна вкладка")  # меньше одной не бывает


def test_waits_for_enough_pages_and_time():
    clock = Clock()
    ctl = TabController(8, start=4, clock=clock)
    for _ in range(7):
        ctl.feed(page())
    clock.t += 60
    assert ctl.decide() is None  # окно: 2 страницы на вкладку (4 вкладки — 8)
    ctl.feed(page())
    assert ctl.decide() == "up"
    for _ in range(20):
        ctl.feed(page())
    assert ctl.decide() is None  # не чаще раза в 20 с


def test_files_roundtrip(tmp_path):
    lock = str(tmp_path / "collector.lock.run2")
    assert tabs_pace.read_allowed(tabs_pace.tabs_path(lock)) is None
    ctl = TabController(8)  # старт — четверть: 2
    tabs_pace.write_allowed(ctl.state(), tabs_pace.tabs_path(lock))
    assert tabs_pace.read_allowed(tabs_pace.tabs_path(lock)) == 2
    timing = tabs_pace.PageTiming(started=1.0, opened_s=0.4, load_s=1.2, idle_s=2.0)
    tabs_pace.record_page(3, "a.ru", timing, path=tabs_pace.pace_path(lock))
    reader = PaceReader(tabs_pace.pace_path(lock))
    rows = reader.read()
    assert rows[0]["slot"] == 3 and rows[0]["loaded"] and rows[0]["load_s"] == 1.2
    with open(tabs_pace.pace_path(lock), "a", encoding="utf-8") as fh:
        fh.write('{"slot": 1, "load_s"')  # строка ещё дописывается
    assert reader.read() == []
    with open(tabs_pace.pace_path(lock), "a", encoding="utf-8") as fh:
        fh.write(': 2.0}\n')
    assert reader.read()[0]["load_s"] == 2.0
    tabs_pace.remove_files(lock)
    assert tabs_pace.read_allowed(tabs_pace.tabs_path(lock)) is None


def test_extra_tab_gives_way(tmp_path):
    path = str(tmp_path / "x.tabs.json")
    assert tabs_pace.over_limit(5, path) is None  # подбор выключен — работают все
    tabs_pace.write_allowed({"allowed": 2}, path)
    assert tabs_pace.over_limit(1, path) is None
    assert tabs_pace.over_limit(2, path) == 2


def test_crawl_stops_when_tab_must_give_way(db):
    from parser.crawl import crawl_site
    from parser.db import LinkRepository

    links = LinkRepository(db)
    links.add_discovered([f"https://s{i}.ru/" for i in range(4)], source_url="https://x.ru/", depth=0)
    seen = []
    turns = iter([False, False, True])
    stats = crawl_site("https://x.ru/", visit=lambda u, d, f, record_hrefs=None: seen.append(u) or [],
                       links=links, crawl_depth=1, resume=True, yield_turn=lambda: next(turns))
    assert len(seen) == 2 and stats.yielded


def test_is_timeout():
    assert tabs_pace.is_timeout(TimeoutError("Timeout 30000ms exceeded"))
    assert tabs_pace.is_timeout(RuntimeError("net::ERR_TIMED_OUT at https://a.ru"))
    assert not tabs_pace.is_timeout(RuntimeError("net::ERR_NAME_NOT_RESOLVED"))


# --- пул воркеров ------------------------------------------------------------------------------


class Proc:
    def __init__(self, slot):
        self.slot = slot
        self.code = None

    def poll(self):
        return self.code


def make_pool(maximum=3, allowed=None, work=False, **kw):
    clock = Clock()
    spawned: list[Proc] = []

    def spawn(slot):
        proc = Proc(slot)
        spawned.append(proc)
        return proc

    pool = WorkerPool(maximum, spawn, allowed=allowed, has_work=lambda: work, clock=clock,
                      log=lambda _m: None, **kw)
    return pool, spawned, clock


def test_crashed_tab_is_respawned():
    pool, spawned, clock = make_pool(3)
    pool.start()
    assert [p.slot for p in spawned] == [0, 1, 2]
    spawned[1].code = 1  # «database is locked» при старте
    pool.poll()
    assert 1 not in pool.procs and pool.pending()
    clock.t += 6
    pool.poll()
    assert pool.procs[1] is spawned[-1] and pool.respawned == 1
    spawned[-1].code = EXIT_CRASHED  # вкладка падала чаще лимита
    pool.poll()
    clock.t += 20
    pool.poll()
    assert len(spawned) == 5 and pool.respawned == 2


def test_tab_crashing_again_and_again_is_given_up():
    pool, spawned, clock = make_pool(1)
    pool.start()
    for _ in range(RESPAWN_LIMIT + 1):
        spawned[-1].code = 1
        pool.poll()
        clock.t += 61
        pool.poll()
    assert 0 in pool.given_up and not pool.pending()
    assert pool.final_codes() == [1]


def test_stopped_tabs_are_not_respawned():
    pool, spawned, clock = make_pool(3)
    pool.start()
    spawned[0].code = 4  # эта вкладка остановлена (место на диске, база)
    spawned[2].code = EXIT_LIMIT  # дошла до своего --max-pages
    pool.poll()
    spawned[1].code = 1
    pool.poll()
    clock.t += 100
    pool.poll()
    # остановленное и исчерпавшее лимит места не поднимаются, а упавшее соседнее — поднимается
    assert sorted(pool.procs) == [1] and len(spawned) == 4
    assert pool.final_codes() == [4, 1, 0]
    pool2, spawned2, clock2 = make_pool(1)
    pool2.start()
    pool2.stopping = True
    spawned2[0].code = -15
    pool2.poll()
    clock2.t += 100
    pool2.poll()
    assert len(spawned2) == 1


def test_idle_tab_comes_back_when_queue_has_work():
    work = {"yes": False}
    clock = Clock()
    spawned = []
    pool = WorkerPool(2, lambda s: spawned.append(Proc(s)) or spawned[-1], has_work=lambda: work["yes"],
                      clock=clock, log=lambda _m: None)
    pool.start()
    spawned[0].code = 0  # работы не нашлось
    pool.poll()
    assert 0 in pool.idle and len(spawned) == 2
    work["yes"] = True
    clock.t += 25
    pool.poll()
    assert len(spawned) == 3 and pool.procs[0] is spawned[-1]


def test_pool_follows_allowed_tabs():
    allowed = {"n": 2}
    pool, spawned, _clock = make_pool(5, allowed=lambda: allowed["n"])
    pool.start()
    assert len(spawned) == 2
    allowed["n"] = 4
    pool.poll()
    assert sorted(pool.procs) == [0, 1, 2, 3]
    allowed["n"] = 1
    pool.poll()  # лишние сами ждут внутри себя, пул их не убивает
    assert len(pool.procs) == 4


def test_yielded_tab_comes_back_on_ramp_up():
    allowed = {"n": 3}
    pool, spawned, _clock = make_pool(3, allowed=lambda: allowed["n"])
    pool.start()
    allowed["n"] = 2
    spawned[2].code = 6  # уступила место
    pool.poll()
    assert 2 in pool.yielded and len(spawned) == 3
    allowed["n"] = 3
    pool.poll()
    assert pool.procs[2] is spawned[-1] and len(spawned) == 4
    spawned[-1].code = 6
    pool.poll()
    assert pool.final_codes()[-1] == 0


def test_deadline_stops_respawns():
    pool, spawned, clock = make_pool(1, deadline=1010.0)
    pool.start()
    spawned[0].code = 1
    clock.t = 1020
    pool.poll()
    assert not pool.pending() and len(spawned) == 1


# --- вкладка не падает от занятой базы, лимит перезапусков — за окно ------------------------------


def test_crawl_waits_out_locked_database(db, monkeypatch):
    from parser.crawl import crawl_site
    from parser.db import LinkRepository

    links = LinkRepository(db)
    links.add_discovered(["https://a.ru/1"], source_url="https://a.ru/", depth=1)
    real = links.next_unparsed
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:  # первый выбор ссылки в цикле (1-й — проверка «есть ли что разбирать»)
            raise sqlite3.OperationalError("database is locked")
        if calls["n"] == 3:  # так её отдаёт Database.execute: обёрнутой в свою DatabaseError
            from parser.db.connection import DatabaseError

            try:
                raise sqlite3.OperationalError("database is locked")
            except sqlite3.OperationalError as exc:
                raise DatabaseError("SQL error: database is locked") from exc
        return real(*a, **kw)

    monkeypatch.setattr(links, "next_unparsed", flaky)
    seen = []
    crawl_site("https://a.ru/", visit=lambda u, d, f, record_hrefs=None: seen.append(u) or [],
               links=links, crawl_depth=1, resume=True, idle_wait_seconds=0)
    assert seen == ["https://a.ru/1"] and calls["n"] >= 4


def test_browser_restart_limit_is_per_window(monkeypatch):
    import main as collector_main

    monkeypatch.setattr(collector_main, "kill_browser_processes", lambda: None)
    t = {"now": 0.0}
    monkeypatch.setattr(collector_main.time, "monotonic", lambda: t["now"])
    holder = collector_main._BrowserHolder(lambda: _Session(), max_restarts=2)
    assert holder.restart(RuntimeError("1")) and holder.restart(RuntimeError("2"))
    assert not holder.restart(RuntimeError("3"))  # третий подряд — нет
    t["now"] += holder.RESTART_WINDOW_SECONDS + 1
    assert holder.restart(RuntimeError("4"))  # через 15 минут — снова можно
    assert holder.restarts == 3


class _Session:
    def __enter__(self):
        return object()

    def __exit__(self, *exc):
        return False


def test_auto_tabs_setting_reaches_run_args():
    from types import SimpleNamespace

    from parser.settings import RunSettings

    args = RunSettings(auto_tabs=False).apply_to_args(SimpleNamespace())
    assert args.auto_tabs is False
    assert not hasattr(RunSettings().apply_to_args(SimpleNamespace()), "auto_tabs")


# --- исправления после разбора D-101 -------------------------------------------------------------


def test_crashed_slot_above_lowered_limit_does_not_hang_the_pool():
    allowed = {"n": 3}
    pool, spawned, clock = make_pool(3, allowed=lambda: allowed["n"])
    pool.start()
    spawned[2].code = 1  # упала и ждёт подъёма
    spawned[0].code = spawned[1].code = 0
    pool.poll()
    allowed["n"] = 1  # подбор сбавил, пока она ждала
    clock.t += 100
    pool.poll()
    assert not pool.pending() and 2 in pool.yielded  # раньше pending() был True вечно


def test_given_up_slot_tries_again_after_the_window():
    pool, spawned, clock = make_pool(1)
    pool.start()
    for _ in range(RESPAWN_LIMIT + 1):
        spawned[-1].code = 1
        pool.poll()
        clock.t += 61
        pool.poll()
    assert 0 in pool.given_up
    clock.t += RESPAWN_WINDOW_SECONDS
    pool.poll()
    assert 0 not in pool.given_up and 0 in pool.procs


def test_spawn_waits_until_ready():
    ready = {"ok": False}
    pool, spawned, clock = make_pool(2, ready=lambda: ready["ok"])
    pool.start()
    assert spawned == [] and not pool.procs
    ready["ok"] = True
    pool.poll()
    assert sorted(pool.procs) == [0, 1]


def test_no_spawn_after_stop():
    pool, spawned, _clock = make_pool(2)
    pool.stopping = True
    pool.start()
    assert spawned == []


def test_controller_waits_for_extra_tabs_before_deciding_again():
    clock = Clock()
    ctl = TabController(8, start=4, clock=clock)
    for _ in range(3):
        ctl.feed(page(timeout=True))
    for _ in range(9):
        ctl.feed(page())
    clock.t += 30
    assert ctl.decide() == "down" and ctl.allowed == 2
    for _ in range(12):
        ctl.feed(page(timeout=True))  # лишние вкладки ещё на старых страницах
    clock.t += 30
    assert ctl.decide(settling=True) is None and ctl.window == []
    assert ctl.allowed == 2  # без каскада
    for _ in range(12):
        ctl.feed(page(timeout=True))
    clock.t += tabs_pace.SETTLE_MAX_SECONDS + 1
    # зависшая вкладка не морозит подбор навсегда: после SETTLE_MAX_SECONDS — решаем
    assert ctl.decide(settling=True) == "down" and ctl.allowed == 1


def test_pages_started_before_change_are_ignored():
    import time as _time

    clock = Clock()
    ctl = TabController(8, start=4, clock=clock)
    ctl.changed_wall = _time.time()
    ctl.feed(dict(page(), t0=ctl.changed_wall - 30))
    assert ctl.window == []
    ctl.feed(dict(page(), t0=ctl.changed_wall + 1))
    assert len(ctl.window) == 1


def test_noisy_but_steady_loads_do_not_look_slow():
    import random

    rng = random.Random(7)
    clock = Clock()
    ctl = TabController(8, start=2, clock=clock)
    decisions = []
    for _ in range(12):
        for i in range(3 * ctl.allowed):
            ctl.feed(page(domain=f"s{i % 4}.ru", load=rng.lognormvariate(0, 0.5)))
        clock.t += 30
        decisions.append(ctl.decide())
    assert "down" not in decisions and ctl.allowed >= 6


def test_wrapped_locked_database_is_transient():
    from parser.db.connection import DatabaseError, is_transient_db_error

    try:
        try:
            raise sqlite3.OperationalError("database is locked")
        except sqlite3.OperationalError as exc:
            raise DatabaseError("не удалось записать") from exc
    except DatabaseError as wrapped:
        assert is_transient_db_error(wrapped)
    assert not is_transient_db_error(DatabaseError("disk I/O error"))


def test_others_busy_is_scoped_to_the_batch(db):
    from parser.db import LinkRepository

    links = LinkRepository(db)
    links.add_discovered(["https://other.ru/1"], source_url="https://other.ru/", depth=1, batch_id=1)
    import os
    import socket

    owner = f"{socket.gethostname()}:{os.getpid()}"
    db.execute("UPDATE links SET status='parsing', lease_owner=?, lease_expires_at=? WHERE url=?",
               (owner, "2999-01-01T00:00:00", "https://other.ru/1"))
    assert links.others_busy("me") and links.others_busy("me", batch_id=1)
    assert not links.others_busy("me", batch_id=2)  # соседняя пачка ссылок в мою не добавит


def test_analysis_log_is_trimmed(tmp_path, monkeypatch):
    from parser import analysis_background

    path = tmp_path / "analysis.log"
    path.write_bytes(b"x" * 100 + b"\n" + b"line\n" * 100)
    monkeypatch.setattr(analysis_background, "LOG_MAX_BYTES", 200)
    monkeypatch.setattr(analysis_background, "LOG_KEEP_BYTES", 120)
    analysis_background.trim_analysis_log(str(path))
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# … начало журнала обрезано") and "x" not in text.splitlines()[1]
    assert len(text.encode()) < 200


def test_url_cleanup_checks_only_new_links(db):
    from parser.db import LinkRepository

    links = LinkRepository(db)
    links.add_discovered(["https://a.ru/1"], source_url="https://a.ru/", depth=1)
    db.execute("UPDATE links SET url = 'https://a.ru/1?utm_source=x'")
    assert links.sanitize_stored_urls() == 1
    assert links.get("https://a.ru/1")["url"] == "https://a.ru/1"
    calls = {"n": 0}
    real = db.query_all

    def counting(sql, params=()):
        calls["n"] += "FROM links WHERE link_id >" in sql
        return real(sql, params)

    db.query_all = counting
    assert links.sanitize_stored_urls() == 0 and calls["n"] == 0  # уже проверено — не читаем
    links.add_discovered(["https://a.ru/2"], source_url="https://a.ru/", depth=1)
    db.execute("UPDATE links SET url = 'https://a.ru/2?utm_source=y' WHERE url = 'https://a.ru/2'")
    assert links.sanitize_stored_urls() == 1 and calls["n"] == 1


def test_known_links_and_empty_download_queue_take_no_write_lock(db):
    from parser.db import DownloadRepository, LinkRepository

    links = LinkRepository(db)
    assert links.add_discovered(["https://a.ru/1", "https://a.ru/2", "https://a.ru/1"],
                                source_url="https://a.ru/", depth=2) == 2
    writes = {"n": 0}
    real = db.transaction

    def counting():
        writes["n"] += 1
        return real()

    db.transaction = counting
    assert links.add_discovered(["https://a.ru/1", "https://a.ru/2"], source_url="https://a.ru/", depth=3) == 0
    assert writes["n"] == 0  # уже известны, менять нечего — без записи
    assert links.add_discovered(["https://a.ru/1"], source_url="https://a.ru/", depth=1) == 0
    assert writes["n"] == 1 and links.get("https://a.ru/1")["depth"] == 1  # мельче глубина — запись
    db.transaction = real
    before = db.conn.total_changes
    assert DownloadRepository(db).claim("me") is None
    assert db.conn.total_changes == before


# --- D-130: тайм-ауты сайтов, которые не пускают сервер, — не перегрузка ----------------------------


def _mixed_window(ctl, clock, *, size, timeout_share, fresh, start=0):
    """Окно: часть страниц — тайм-ауты (fresh — на сайтах, которые ещё не открывались), остальные открылись."""
    bad = int(size * timeout_share)
    for i in range(size - bad):
        ctl.feed(page(domain=f"ok{i % 6}.com", load=1.0))
    for i in range(bad):
        domain = f"blocked{start + i}.com" if fresh else f"ok{i % 6}.com"
        ctl.feed(page(domain=domain, timeout=True))
    clock.t += 30
    return ctl.decide()


def test_timeouts_on_sites_never_opened_do_not_cut_tabs():
    """6.12: 30 % тайм-аутов — сайты, глухо не пускающие сервер; вкладки резались с 59 до одной."""
    clock = Clock()
    ctl = TabController(100, start=40, clock=clock)
    _mixed_window(ctl, clock, size=40, timeout_share=0.0, fresh=True)  # обычная скорость сайтов
    before = ctl.allowed
    for k in range(4):
        assert _mixed_window(ctl, clock, size=max(40, ctl.allowed), timeout_share=0.3, fresh=True,
                             start=1000 * k) != "down"
    assert ctl.allowed >= before
    assert ctl.last["site_timeouts"] > 0


def test_timeouts_on_working_sites_still_cut_tabs():
    clock = Clock()
    ctl = TabController(100, start=40, clock=clock)
    _mixed_window(ctl, clock, size=40, timeout_share=0.0, fresh=True)
    allowed = ctl.allowed
    assert _mixed_window(ctl, clock, size=allowed, timeout_share=0.4, fresh=False) == "down"
    assert ctl.allowed < allowed and "тайм-ауты" in ctl.note


def test_whole_window_timing_out_counts_even_on_new_sites():
    """Не открылась ни одна страница — сеть могла лечь: считать как раньше."""
    clock = Clock()
    ctl = TabController(100, start=40, clock=clock)
    assert _mixed_window(ctl, clock, size=40, timeout_share=1.0, fresh=True) == "down"


def test_cuts_that_do_not_lower_timeouts_are_undone():
    """Страховка: дважды сбавили из-за тайм-аутов, а их доля та же — это сайты: вернуть прежнее число."""
    clock = Clock()
    ctl = TabController(100, start=40, clock=clock)
    _mixed_window(ctl, clock, size=40, timeout_share=0.0, fresh=True)
    start = ctl.allowed
    assert _mixed_window(ctl, clock, size=start, timeout_share=0.4, fresh=False) == "down"
    assert _mixed_window(ctl, clock, size=max(8, ctl.allowed), timeout_share=0.4, fresh=False) == "down"
    assert _mixed_window(ctl, clock, size=max(8, ctl.allowed), timeout_share=0.4, fresh=False) == "up"
    assert ctl.allowed == start and ctl.reason == "сайты" and "это сайты, а не сеть" in ctl.note
    assert not ctl.congested
    # такая доля тайм-аутов — фон: дальше не сбавляет
    assert _mixed_window(ctl, clock, size=ctl.allowed, timeout_share=0.4, fresh=False) != "down"
