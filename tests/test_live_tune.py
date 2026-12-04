"""Параметры идущего сбора на ходу (D-103): файл ``<замок>.live.json``, вкладка, координатор, CLI, дашборд."""

from __future__ import annotations

import os
import time
import types

import pytest

from parser import live_tune, tabs_pace
from parser.live_tune import CoordinatorTuner, LiveReader, RunTuner
from parser.tabs_pace import TabController
from parser.worker_pool import WorkerPool


# --- файл и проверка значений --------------------------------------------------------------------


def test_parse_values_and_errors():
    req = live_tune.parse_pairs(["tabs=4", "paused=on", "fast=выкл", "time_limit=1h30m", "video=frames",
                                 "min_domain_delay=1,5", "depth=", "pause_domains=https://www.A.ru/x, b.ru"])
    assert req.values == {"tabs": 4, "paused": True, "fast": False, "time_limit": 5400, "video": "frames",
                          "min_domain_delay": 1.5, "depth": None}
    assert req.pause_domains == ["a.ru", "b.ru"]
    for bad, text in (("nope=1", "неизвестный параметр"), ("tabs=0", "не меньше 1"), ("tabs=101", "не больше 100"),
                      ("tabs=2.5", "целое"), ("paused=maybe", "on или off"), ("video=all", "ignore"),
                      ("tabs", "ключ=значение"), ("time_limit=soon", "30m"), ("pause_domains=", "домен")):
        with pytest.raises(ValueError, match=text):
            live_tune.parse_pairs([bad])


def test_file_roundtrip_merges_and_resets(tmp_path):
    path = str(tmp_path / "collector.lock.live.json")
    assert live_tune.write_values(path, {"tabs": 4, "paused": True}) == {"tabs": 4, "paused": True}
    assert live_tune.write_values(path, {"paused": None, "depth": 2}) == {"tabs": 4, "depth": 2}
    assert live_tune.read_values(path) == {"tabs": 4, "depth": 2}
    # значения прошлого сбора с этим замком (записаны до его начала) не наследуются
    assert live_tune.write_values(path, {"fast": True}, since=time.time() + 5) == {"fast": True}
    assert live_tune.write_values(path, {"scroll": False}, reset=True) == {"scroll": False}
    # чужое и плохое в файле — молча мимо
    with open(path, "w", encoding="utf-8") as fh:
        fh.write('{"updated": 1, "values": {"tabs": 999, "depth": 3, "evil": "rm"}}')
    assert live_tune.read_values(path) == {"depth": 3}
    reader = LiveReader(path)
    assert reader.values() == {"depth": 3}
    live_tune.clear(path[: -len(live_tune.LIVE_SUFFIX)])
    assert reader.values() == {} and not os.path.exists(path)


def test_new_collect_forgets_old_live_values_and_tidy_knows_file(dataset):
    from parser import config
    from parser.locks import _PLAIN_SUFFIXES, acquire_collector

    assert ".live.json" in _PLAIN_SUFFIXES
    base = config.collector_lock_path()
    os.makedirs(os.path.dirname(base), exist_ok=True)
    live_tune.write_values(live_tune.live_path(base), {"paused": True})
    lock = acquire_collector("test")
    try:
        assert not os.path.exists(live_tune.live_path(base))
    finally:
        lock.release()


# --- вкладка / одиночный сбор -----------------------------------------------------------------------


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _run_tuner(tmp_path, **kw):
    from parser.throttle import DomainThrottle

    path = str(tmp_path / "c.live.json")
    kwargs = dict(scroll=True, scroll_passes=2, settle_ms=5000, wait_ms=3000, quiet_ms=2500, timeout_ms=45000,
                  max_seconds=600, max_images=0, captcha_timeout=300, humanize=True, video_mode="ignore")
    throttle = DomainThrottle(min_delay=1.0, human_gap=(2.0, 6.0))
    clock, wall = Clock(), Clock(50_000.0)
    tuner = RunTuner(LiveReader(path), page_kwargs=kwargs, throttle=throttle, per_site=1, max_pages=200,
                     max_images=0, depth=1, whole_site=False, time_limit=kw.pop("time_limit", None),
                     run_started_at=wall.t - 100, started=clock.t, log=kw.pop("log", lambda _m: None),
                     clock=clock, wall=wall,
                     page_defaults={"settle_ms": 5000, "wait_ms": 3000, "quiet_ms": 2500, "scroll_passes": 2})
    return path, kwargs, throttle, tuner, clock


def test_run_tuner_applies_page_settings_and_limits(tmp_path):
    lines = []
    path, kwargs, throttle, tuner, clock = _run_tuner(tmp_path, time_limit=600, log=lines.append)
    base = tuner.refresh()
    assert base == {"per_site": 1, "max_pages": 200, "crawl_depth": 1, "time_left": 600, "paused": False}
    live_tune.write_values(path, {"fast": True, "page_timeout": 90, "scroll": False, "captcha_timeout": 0,
                                  "video": "frames", "max_images": 5, "min_domain_delay": 3.0, "per_site": 3,
                                  "max_pages": 7, "depth": 4, "time_limit": 0, "paused": True})
    got = tuner.refresh()
    assert got == {"per_site": 3, "max_pages": 7, "crawl_depth": 4, "time_left": None, "paused": True}
    assert kwargs["humanize"] is False and kwargs["settle_ms"] == 0 and kwargs["timeout_ms"] == 90_000
    assert kwargs["scroll"] is False and kwargs["captcha_timeout"] == 0 and kwargs["video_mode"] == "frames"
    assert kwargs["max_images"] == 5 and tuner.max_images == 5
    assert throttle.min_delay == 3.0 and throttle.human_gap is None
    assert lines and "Параметры на ходу" in lines[-1] and "глубина обхода: 4" in lines[-1]
    # лимит времени — от начала сбора (координатора): прошло 100 с, лимит 160 → осталось 60
    live_tune.write_values(path, {"time_limit": 160}, reset=True)
    got = tuner.refresh()
    assert got["time_left"] == pytest.approx(60) and not tuner.timed_out()
    clock.t += 61
    assert tuner.timed_out()
    # пусто — всё как при запуске
    live_tune.write_values(path, {}, reset=True)
    assert tuner.refresh()["max_pages"] == 200
    assert kwargs["humanize"] is True and kwargs["timeout_ms"] == 45000 and throttle.min_delay == 1.0
    assert throttle.human_gap == (6.0, 15.0)  # config.HUMAN_GAP_MIN/MAX_SECONDS


def test_throttle_min_delay_changes_on_the_fly():
    from parser.throttle import DomainThrottle

    throttle = DomainThrottle(min_delay=1.0)
    throttle.acquire("https://a.ru/1")
    throttle.release("a.ru", ok=True)
    throttle.set_min_delay(5.0)
    assert throttle.snapshot()["a.ru"]["delay_s"] == 5.0
    throttle.set_min_delay(0.5)
    assert throttle.snapshot()["a.ru"]["delay_s"] <= 1.0


# --- обход: пауза, глубина, страниц за прогон ---------------------------------------------------------


def _queue(db, n=4):
    from parser.db import LinkRepository

    links = LinkRepository(db)
    links.add_discovered([f"https://s{i}.ru/" for i in range(n)], source_url="https://x.ru/", depth=0)
    return links


def test_crawl_waits_while_paused_then_continues(db, capsys):
    from parser.crawl import crawl_site

    links = _queue(db, 2)
    seen = []
    states = iter([True, True, True])
    stats = crawl_site("https://x.ru/", visit=lambda u, d, f, record_hrefs=None: seen.append(u) or [],
                       links=links, crawl_depth=1, resume=True, pause_step_seconds=0,
                       tune=lambda: {"paused": next(states, False)})
    assert len(seen) == 2 and stats.pages == 2
    out = capsys.readouterr().out
    assert "Сбор на паузе" in out and "Пауза снята" in out


def test_crawl_stop_and_time_limit_work_while_paused(db):
    from parser.crawl import crawl_site

    links = _queue(db, 2)
    seen = []
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 3

    stats = crawl_site("https://x.ru/", visit=lambda u, d, f, record_hrefs=None: seen.append(u) or [],
                       links=links, crawl_depth=1, resume=True, pause_step_seconds=0,
                       tune=lambda: {"paused": True}, stop=stop)
    assert seen == [] and stats.pages == 0
    stats = crawl_site("https://x.ru/", visit=lambda u, d, f, record_hrefs=None: seen.append(u) or [],
                       links=links, crawl_depth=1, resume=True, pause_step_seconds=0,
                       tune=lambda: {"paused": True, "time_left": 0})
    assert seen == [] and stats.pages == 0


def test_crawl_takes_new_depth_and_max_pages(db):
    from parser.crawl import crawl_site
    from parser.db import LinkRepository

    links = LinkRepository(db)
    links.add_discovered(["https://a.ru/"], source_url="https://a.ru/", depth=0)
    links.add_discovered(["https://a.ru/1", "https://a.ru/2"], source_url="https://a.ru/", depth=1)
    links.add_discovered(["https://a.ru/1/x", "https://a.ru/1/y"], source_url="https://a.ru/1", depth=2)
    seen = []
    visit = lambda u, d, f, record_hrefs=None: seen.append(u) or []  # noqa: E731
    crawl_site("https://a.ru/", visit=visit, links=links, crawl_depth=1, resume=True,
               tune=lambda: {"max_pages": 2})
    assert len(seen) == 2  # «страниц за прогон» обрезало на двух
    seen.clear()
    crawl_site("https://a.ru/", visit=visit, links=links, crawl_depth=1, resume=True,
               tune=lambda: {"crawl_depth": 2})
    assert any(u.endswith(("/x", "/y")) for u in seen)  # глубина 2 пустила глубже


# --- пауза сайтов — общая база --------------------------------------------------------------------


def test_pause_and_resume_domains_in_db(db):
    from parser.db.repository import SiteRepository

    links = _queue(db, 2)
    live_tune.pause_domains(db, ["s0.ru"])
    sites = SiteRepository(db)
    assert sites.paused_for("s0.ru") > 365 * 24 * 3600
    assert live_tune.paused_domains(db) == ["s0.ru"]
    assert sites.counters("s0.ru") == (0, 0)  # счётчики ошибок не тронуты
    got = {links.next_unparsed("", 0, min_depth=0)["domain"] for _ in range(3)}
    assert got == {"s1.ru"}
    assert live_tune.resume_domains(db, ["s0.ru", "zzz.ru"]) == ["s0.ru"]
    assert sites.paused_for("s0.ru") == 0 and live_tune.paused_domains(db) == []


# --- координатор ---------------------------------------------------------------------------------


class Proc:
    def __init__(self, slot):
        self.slot = slot
        self.code = None

    def poll(self):
        return self.code


def _coordinator(tmp_path, *, workers=4, auto=True, deadline=None):
    clock = Clock()
    spawned: list[Proc] = []
    controller = TabController(workers, start=None if auto else workers, clock=clock)
    pool = WorkerPool(workers, lambda s: spawned.append(Proc(s)) or spawned[-1], allowed=lambda: controller.allowed,
                      clock=clock, log=lambda _m: None, deadline=deadline)
    path = str(tmp_path / "c.live.json")
    tuner = CoordinatorTuner(LiveReader(path), pool=pool, controller=controller, workers=workers, auto=auto,
                             deadline=deadline, started=clock.t, log=lambda _m: None)
    return path, pool, controller, tuner, spawned, clock


def test_coordinator_follows_tabs_and_auto(tmp_path):
    path, pool, controller, tuner, spawned, _clock = _coordinator(tmp_path, workers=4, auto=False)
    pool.start()
    assert len(spawned) == 4 and not tuner.step()
    tabs_file = str(tmp_path / "c.tabs.json")
    # меньше вкладок: разрешено = новый максимум, лишние уступают по файлу разрешения
    live_tune.write_values(path, {"tabs": 2})
    assert tuner.step()
    tabs_pace.write_allowed(controller.state(), tabs_file)
    assert pool.maximum == controller.maximum == controller.allowed == 2
    assert tabs_pace.over_limit(3, tabs_file) == 2 and tabs_pace.over_limit(1, tabs_file) is None
    # больше вкладок без подбора — сразу все
    live_tune.write_values(path, {"tabs": 6})
    assert tuner.step()
    pool.poll()
    assert controller.allowed == 6 and sorted(pool.procs) == [0, 1, 2, 3, 4, 5]
    # подбор включили: дальше решает он, разгон — до нового максимума
    live_tune.write_values(path, {"auto_tabs": True})
    tuner.step()
    assert tuner.auto and controller.allowed == 6
    controller.allowed = 3
    live_tune.write_values(path, {"auto_tabs": False})
    tuner.step()
    assert not tuner.auto and controller.allowed == 6


def test_coordinator_lowers_allowed_with_auto_on(tmp_path):
    path, pool, controller, tuner, _spawned, _clock = _coordinator(tmp_path, workers=8, auto=True)
    controller.allowed = 6
    live_tune.write_values(path, {"tabs": 3})
    assert tuner.step()
    assert controller.allowed == 3 and controller.maximum == 3 and tuner.auto
    live_tune.write_values(path, {"tabs": None})  # к начальному
    tuner.step()
    assert controller.maximum == 8 and controller.allowed == 3  # дальше — разгон


def test_coordinator_time_limit(tmp_path):
    path, pool, _controller, tuner, spawned, clock = _coordinator(tmp_path, workers=1, deadline=1500.0)
    pool.start()
    live_tune.write_values(path, {"time_limit": 60})
    tuner.step()
    assert pool.deadline == 1060.0
    live_tune.write_values(path, {"time_limit": 0})
    tuner.step()
    assert pool.deadline is None
    live_tune.write_values(path, {"time_limit": None})
    tuner.step()
    assert pool.deadline == 1500.0
    live_tune.write_values(path, {"time_limit": 30})
    tuner.step()
    spawned[0].code = 1
    clock.t = 1040
    pool.poll()
    clock.t = 1100
    pool.poll()
    assert len(spawned) == 1 and not pool.pending()  # срок вышел — упавшую не поднимаем


# --- CLI ---------------------------------------------------------------------------------------------


def test_cli_tune_writes_running_collect(dataset, db, capsys):
    from parser import config
    from parser.cli import main as scraper_main
    from parser.locks import acquire_collector

    assert scraper_main(["tune", "tabs=3"]) == 1  # сбор не идёт
    assert "не идёт" in capsys.readouterr().out
    lock = acquire_collector("coordinator x4")
    try:
        path = live_tune.live_path(config.collector_lock_path())
        assert scraper_main(["tune", "tabs=3", "paused=on", "time_limit=2h"]) == 0
        out = capsys.readouterr().out
        assert "Сбор 1" in out and "вкладок (максимум): 3" in out and "со следующей страницы" in out
        assert live_tune.read_values(path) == {"tabs": 3, "paused": True, "time_limit": 7200}
        assert scraper_main(["tune", "paused=off", "--collect", "1"]) == 0
        assert live_tune.read_values(path)["paused"] is False
        assert scraper_main(["tune", "tabs=3", "--collect", "5"]) == 2
        assert "сбора 5 нет" in capsys.readouterr().out
        assert scraper_main(["tune", "wat=1"]) == 2
        assert "неизвестный параметр" in capsys.readouterr().out
        assert scraper_main(["tune", "pause_domains=a.ru,b.ru"]) == 0
        assert scraper_main(["tune", "--show"]) == 0
        out = capsys.readouterr().out
        assert "на ходу:" in out and "пауза всего сбора: нет" in out and "a.ru, b.ru" in out
        assert scraper_main(["tune", "--reset"]) == 0
        assert live_tune.read_values(path) == {}
        assert scraper_main(["tune", "resume_domains=a.ru"]) == 0
        assert "Пауза снята: a.ru" in capsys.readouterr().out
    finally:
        lock.release()


# --- дашборд -----------------------------------------------------------------------------------------


def test_dashboard_tune_task(dataset, db):
    from parser import config
    from parser.dashboard import control_api
    from parser.locks import acquire_collector

    kind = control_api.KINDS["tune"]
    assert kind.group == "collect" and kind.conflict == "free" and not kind.long
    values = control_api.validate(kind, {"collect": "1", "tabs": 2, "paused": "on", "fast": "",
                                         "pause_domains": "A.ru, b.ru", "min_domain_delay": 1.5})
    assert control_api.build_steps(kind, values) == [
        ["tune", "tabs=2", "paused=on", "min_domain_delay=1.5", "pause_domains=a.ru,b.ru", "--collect", "1",
         "--show"]]
    assert control_api.build_steps(kind, control_api.validate(kind, {})) == [["tune", "--show"]]
    with pytest.raises(ValueError):
        control_api.validate(kind, {"paused": "maybe"})
    with pytest.raises(ValueError):
        control_api.validate(kind, {"pause_domains": "not a domain!"})
    headers = {control_api.WRITE_HEADER: "1"}
    ctx = types.SimpleNamespace(db_path=None, analysis_path=None)
    status, body = control_api.handle_post("/api/control/tasks", {"kind": "tune", "params": {"tabs": 2}},
                                           headers, ctx)
    assert status == 409 and "не идёт" in body["error"]
    lock = acquire_collector("coordinator x4")
    try:
        status, body = control_api.handle_post("/api/control/tasks",
                                               {"kind": "tune", "params": {"tabs": 2, "paused": "on"}}, headers, ctx)
        assert status == 200, body
        deadline = time.time() + 60
        state = body
        while time.time() < deadline:
            state = control_api.task_state(body["id"])
            if not state["running"]:
                break
            time.sleep(0.2)
        assert state["status"] == "done", state
        path = live_tune.live_path(config.collector_lock_path())
        assert live_tune.read_values(path) == {"tabs": 2, "paused": True}
    finally:
        lock.release()
