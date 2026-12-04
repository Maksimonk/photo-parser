"""Подбор числа вкладок по скорости загрузки и подъём упавших вкладок (D-101)."""

from __future__ import annotations

import sqlite3


from parser import tabs_pace
from parser.tabs_pace import PaceReader, TabController
from parser.worker_pool import EXIT_CRASHED, RESPAWN_LIMIT, WorkerPool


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


def test_ramps_up_while_pages_load_fine():
    clock = Clock()
    ctl = TabController(5, clock=clock)
    assert ctl.allowed == 2
    steps = [fill(ctl, clock, 12, load=1.0) for _ in range(6)]
    assert steps[:3] == ["up", "up", "up"] and ctl.allowed == 5
    assert steps[-1] == "hold" and "максимум" in ctl.note


def test_backs_off_when_loads_get_slower_and_on_timeouts():
    clock = Clock()
    ctl = TabController(8, start=6, clock=clock)
    fill(ctl, clock, 12, load=1.0)  # обычная скорость каждого сайта
    assert ctl.allowed == 7
    assert fill(ctl, clock, 16, load=3.0) == "down"  # втрое медленнее обычного
    assert ctl.allowed == 4 and "медленнее" in ctl.note
    assert fill(ctl, clock, 8, timeout=True) == "down"
    assert ctl.allowed == 2 and "тайм-аут" in ctl.note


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
    ctl = TabController(4)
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
    pool, spawned, clock = make_pool(2)
    pool.start()
    spawned[0].code = 4  # stop / лимит времени
    pool.poll()
    spawned[1].code = 1
    pool.poll()
    clock.t += 100
    pool.poll()
    assert len(spawned) == 2 and not pool.pending()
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
        return real(*a, **kw)

    monkeypatch.setattr(links, "next_unparsed", flaky)
    seen = []
    crawl_site("https://a.ru/", visit=lambda u, d, f, record_hrefs=None: seen.append(u) or [],
               links=links, crawl_depth=1, resume=True, idle_wait_seconds=0)
    assert seen == ["https://a.ru/1"] and calls["n"] >= 3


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
