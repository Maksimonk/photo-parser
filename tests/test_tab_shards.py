"""Вкладки по нескольким браузерам, подбор вкладок на браузер, журнал метрик, «почему не больше» (D-126)."""

from __future__ import annotations

import json
import os

from parser import proc_stats, tab_metrics, tabs_pace
from parser.tab_shards import (COOLDOWN_SECONDS, DRIVER_PER_TAB_HOT, MOVE_AT_ONCE, PER_BROWSER_MIN, BrowserShards)
from parser.worker_pool import WORK_BURST, WorkerPool


class FakeHost:
    def __init__(self, index):
        self.index = index
        self.path = f"/run/c.b{index + 1}.cdp.json"
        self.page = None
        self.released = False
        self.idle_closed = False
        self._closed = False
        self.opened = 0
        self.user_data_dir_used = f"/tmp/prof{index}"

    def open(self):
        self.page = object()
        self.opened += 1

    def release(self):
        self.released = True
        self.page = None

    def close(self):
        self.page = None


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(per_browser=None, clock=None):
    first = FakeHost(0)
    first.open()
    return BrowserShards(FakeHost, first=first, per_browser=per_browser, clock=clock or Clock(), log=lambda _l: None)


def fill(shards, slots):
    alive = []
    for slot in slots:
        assert shards.place(slot, alive)
        alive.append(slot)
    return alive


def test_tabs_fill_browsers_up_to_per_browser_then_open_more():
    shards = make(per_browser=4)
    alive = fill(shards, range(10))
    assert len(shards.open_hosts()) == 3
    counts = shards.counts(alive)
    assert sorted(counts.values()) == [2, 4, 4] and max(counts.values()) <= 4
    # браузер закрыт за ненадобностью — новая вкладка открывает его снова, а не плодит новый
    shards.hosts[2].release()
    shards.hosts[2].idle_closed = True
    alive = [s for s in alive if shards.slot_host[s] != 2]
    shards.place(20, alive)
    assert shards.slot_host[20] in (0, 1) or shards.hosts[2].opened == 2
    assert len(shards.hosts) == 3


def test_new_tab_goes_to_least_loaded_browser():
    shards = make(per_browser=4)
    alive = fill(shards, range(8))
    gone = [s for s in alive if shards.slot_host[s] == 1][:3]
    alive = [s for s in alive if s not in gone]
    shards.place(30, alive)
    assert shards.slot_host[30] == 1


def sample_of(hosts):
    sample = proc_stats.Sample(seconds=10)
    sample.hosts = hosts
    return sample


def test_hot_drivers_shrink_tabs_per_browser_and_move_extra_tabs():
    clock = Clock()
    shards = make(clock=clock)
    alive = fill(shards, range(8))  # всё в первом браузере: 8 вкладок
    assert len(shards.open_hosts()) == 1
    hot = {"0": {"main_cpu": 0.5, "drivers_cpu": 8 * (DRIVER_PER_TAB_HOT + 0.05), "tabs": 8}}
    assert shards.adapt(sample_of(hot), {}, alive) is None  # один замер — ещё не решение
    message = shards.adapt(sample_of(hot), {}, alive)
    assert message and "драйверы" in message and shards.per_browser == 5
    assert len(shards.move) == min(MOVE_AT_ONCE, 3)
    state = shards.state(alive)
    assert state["move"] == sorted(shards.move) and state["per_browser"] == 5
    # переезд: вкладка вышла и поднята снова — в другом браузере, из «переезжающих» ушла
    moved = max(shards.move)
    alive.remove(moved)
    shards.place(moved, alive)
    alive.append(moved)
    assert shards.slot_host[moved] == 1 and moved not in shards.move
    # пока не прошёл COOLDOWN — второго сбавления нет
    assert shards.adapt(sample_of(hot), {}, alive) is None
    clock.t += COOLDOWN_SECONDS  # горячо уже два замера подряд — сбавить снова
    assert shards.adapt(sample_of(hot), {}, alive) and PER_BROWSER_MIN <= shards.per_browser < 5


def test_fixed_per_browser_never_changes():
    shards = make(per_browser=3)
    alive = fill(shards, range(6))
    hot = {str(i): {"main_cpu": 2.0, "drivers_cpu": 3.0, "tabs": 3} for i in range(2)}
    for _ in range(3):
        assert shards.adapt(sample_of(hot), {}, alive) is None
    assert shards.per_browser == 3 and not shards.move


def test_tidy_keeps_extra_browser_endpoints_and_metrics_of_running_collect(tmp_path, monkeypatch):
    from parser import locks

    assert locks._owner_of("collector.lock.b3.cdp.json") == "collector.lock"  # noqa: SLF001
    assert locks._owner_of("collector.lock.run2.b2.cdp.json") == "collector.lock.run2"  # noqa: SLF001
    assert locks._owner_of("collector.lock.metrics.jsonl.1") == "collector.lock"  # noqa: SLF001


def test_metrics_append_rotate_tail_archive(tmp_path, monkeypatch):
    lock = str(tmp_path / "collector.lock")
    path = tab_metrics.metrics_path(lock)
    monkeypatch.setattr(tab_metrics, "MAX_BYTES", 300)
    for i in range(20):
        tab_metrics.append(path, {"t": 1000.0 + i, "allowed": i})
    assert os.path.exists(path + ".1")
    rows = tab_metrics.tail(path, 5, now=1019.0)
    assert [r["allowed"] for r in rows] == [14, 15, 16, 17, 18, 19]
    target = tab_metrics.archive(lock, 1000.0)
    assert target and os.path.dirname(target).endswith(tab_metrics.ARCHIVE_DIR)
    with open(target, encoding="utf-8") as fh:
        archived = [json.loads(line) for line in fh]
    assert archived[-1]["allowed"] == 19 and len(archived) == 20
    tab_metrics.remove(lock)
    assert not os.path.exists(path) and not os.path.exists(path + ".1")


def test_why_not_more_says_the_first_reason():
    why = tab_metrics.why_not_more
    assert "максимум" in why({"allowed": 100, "max": 100})
    starved = why({"allowed": 19, "max": 100, "alive": 19, "busy": 12, "ready": 0, "starved": True})
    assert "7 из 19 вкладок ждут работы" in starved and "сайтов" in starved
    assert "памяти" in why({"allowed": 19, "max": 100, "reason": "память", "mem_available_mb": 900})
    assert "фонового анализа" in why({"allowed": 19, "max": 100, "reason": "процессор", "cpu": 0.9})
    assert "браузеры перегружены" in why({"allowed": 19, "max": 100, "browsers_reason": "браузер",
                                           "browsers_changed_recently": True, "browsers_note": "8 → 5"})
    assert why({"allowed": 19, "max": 100, "reason": "сеть", "note": "тайм-ауты"}).startswith("сеть")
    assert why({"allowed": 19, "max": 100, "note": "разгон → 24"}).startswith("идёт разгон")
    line = tab_metrics.summary_line({"allowed": 19, "max": 100, "alive": 19, "busy": 14, "ready": 21,
                                     "browsers": 3, "per_browser": 8})
    assert "14 грузят страницу" in line and "5 ждут работы" in line and "браузеров 3" in line


def test_ps_time_and_sampler_groups():
    assert proc_stats._ps_time("01:02.50") == 62.5  # noqa: SLF001
    assert proc_stats._ps_time("1-02:00:00") == 86400 + 7200  # noqa: SLF001
    snaps = []

    def table(cpu):
        P = proc_stats.Proc
        return {
            100: P(100, 1, "python", cpu["coord"], args="python -m scraper run"),
            101: P(101, 100, "node", cpu["drv0"], args="node cli.js run-driver"),
            102: P(102, 101, "chrome", cpu["main"], rss=500 * 2 ** 20,
                   args="chrome --user-data-dir=/tmp/prof0 --remote-debugging-port=0"),
            103: P(103, 102, "chrome", cpu["rend"], rss=200 * 2 ** 20,
                   args="chrome --type=renderer --user-data-dir=/tmp/prof0"),
            200: P(200, 100, "python", cpu["tab"], args="python -m scraper worker --slot 0"),
            201: P(201, 200, "node", cpu["drv1"], args="node cli.js run-driver"),
            300: P(300, 1, "python", cpu["nice"], nice=10, args="python -m scraper analyze --follow"),
        }

    zero = dict(coord=0, drv0=0, main=0, rend=0, tab=0, drv1=0, nice=0)
    later = dict(coord=1, drv0=2, main=5, rend=3, tab=1, drv1=4, nice=10)
    snaps += [table(zero), table(later)]
    clock = iter([0.0, 10.0])
    sampler = proc_stats.ProcessSampler(root=100, clock=lambda: next(clock), snap=lambda: snaps.pop(0))
    assert sampler.sample({200: "0"}, {"0": "/tmp/prof0"}) is None
    sample = sampler.sample({200: "0"}, {"0": "/tmp/prof0"})
    host = sample.hosts["0"]
    assert host["main_cpu"] == 0.5 and host["cpu"] == 0.8 and host["tabs"] == 1 and host["renderers"] == 1
    assert host["drivers_cpu"] == 0.6 and host["rss_mb"] == 700  # драйвер координатора и драйвер вкладки
    assert round(sample.tabs_cpu, 2) == 0.1 and round(sample.nice_cpu, 2) == 1.0


def test_pool_raises_several_tabs_when_work_appears():
    class Proc:
        def __init__(self):
            self.code = None
            self.pid = 1

        def poll(self):
            return self.code

    procs = {}

    def spawn(slot):
        procs[slot] = Proc()
        return procs[slot]

    clock = Clock()
    pool = WorkerPool(12, spawn, has_work=lambda: 30, clock=clock, log=lambda _l: None)
    pool.start()
    for slot in range(12):
        procs[slot].code = 0  # работы нет — все вышли
    pool.poll()
    assert len(pool.alive()) == WORK_BURST  # раньше — одна вкладка за проверку раз в 20 с
    clock.t += 30
    pool.poll()
    assert len(pool.alive()) == 12
    placed = []
    pool2 = WorkerPool(3, spawn, has_work=lambda: True, place=lambda slot: placed.append(slot) or slot != 1,
                       log=lambda _l: None)
    pool2.start()
    assert placed == [0, 1, 2] and sorted(pool2.procs) == [0, 2]  # не нашлось браузера — место ждёт


def test_ready_page_slots_and_leases(tmp_path):
    from parser.db import LinkRepository, initialize_database

    db = initialize_database(str(tmp_path / "db.sqlite"))
    links = LinkRepository(db)
    links.add_discovered(["https://a.example/1", "https://a.example/2", "https://b.example/1", "https://c.example/1"],
                         source_url="queue.txt", depth=0)
    assert links.ready_page_slots(5, min_depth=0, busy_owner="coordinator:probe") == 3
    # «страниц одного сайта сразу» 2: у a.example две готовые ссылки — два места
    assert links.ready_page_slots(5, min_depth=0, busy_owner="coordinator:probe", per_site=2) == 4
    assert links.mark_parsing("https://a.example/1", depth=0, owner="h:1", lease_seconds=300, exclusive=True,
                              per_site=1) == 1
    assert links.leases_by_owner() == {"h:1": 1}
    # на a.example уже страница в работе (одна на сайт сразу) — вкладке взять там нечего
    assert links.ready_page_slots(5, min_depth=0, busy_owner="coordinator:probe") == 2
    # по две сразу: на a.example одна уже грузится — осталось одно место
    assert links.ready_page_slots(5, min_depth=0, busy_owner="coordinator:probe", per_site=2) == 3
    db.close()


def test_congestion_file_still_readable_with_shard_fields(tmp_path):
    path = str(tmp_path / "c.tabs.json")
    tabs_pace.write_allowed({"allowed": 7, "congested": True, "timeout_factor": 2, "browsers": 2, "per_browser": 5,
                             "move": []}, path)
    assert tabs_pace.read_allowed(path) == 7 and tabs_pace.congestion(path)["congested"]
