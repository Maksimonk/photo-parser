"""Карточка «Сбор» на вкладке «Сейчас» (D-124): что идёт, параметры на ходу, автопродолжение, «Остановить всё»,
события."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from parser import config, live_tune
from parser.activity import log as activity_log
from parser.captcha import quarantine
from parser.dashboard import collect_view, control_api

H = {"X-Photo-Parser": "1"}


@pytest.fixture
def ctx(dataset):
    from parser.db import initialize_database

    initialize_database().close()
    return SimpleNamespace(db_path=config.db_path(), analysis_path=config.analysis_db_path(),
                           data_dir=config.data_dir())


def test_view_when_nothing_runs(ctx):
    activity_log("page_captcha", "https://a.ru/x", "капча/антибот: заголовок", level="warn")
    activity_log("site_ip_blocked", "b.ru", "запрещено подключение с IP сервера: HTTP 451", level="warn")
    activity_log("page_done", "https://a.ru/y", "")
    activity_log("image_saved", "https://a.ru/1.jpg", "")
    status, d = control_api.handle_get("/api/control/collect", {}, ctx)
    assert status == 200 and d["running"] is False and d["collects"] == [] and d["active"] == []
    assert [e["action"] for e in d["events"]] == ["site_ip_blocked", "page_captcha"]  # новые первыми
    assert d["speed"]["pages_per_min"] == pytest.approx(0.2) and d["speed"]["photos_per_min"] == pytest.approx(0.2)
    assert any(s["key"] == "tabs" for s in d["specs"]) and d["auto_resume"]["held"] is None


def test_tail_reads_only_the_end_of_a_big_log(ctx):
    for i in range(3000):
        activity_log("image_saved", f"https://a.ru/{i}.jpg", "x" * 200)
    activity_log("manual_close", "a.ru", "kind=tab", level="warn")
    entries = collect_view.tail_entries(max_bytes=64 * 1024)
    assert 100 < len(entries) < 3000 and entries[-1]["action"] == "manual_close"
    assert all(len(e) == 5 for e in entries)  # оборванная первая строка отброшена


def test_tune_without_a_running_collect_is_refused(ctx):
    status, out = control_api.handle_post("/api/control/collect/tune", {"values": {"tabs": "4"}}, H, ctx)
    assert status == 409 and "не идёт" in out["error"]


def test_tune_writes_live_values_and_pauses_sites(ctx, monkeypatch, tmp_path):
    lock = str(tmp_path / "collector.lock")
    started = time.time() - 60
    monkeypatch.setattr(live_tune, "running_collects", lambda: [
        {"number": 1, "path": lock, "pid": 123, "purpose": "run", "started_at": started,
         "values": live_tune.read_values(live_tune.live_path(lock))}])
    status, out = control_api.handle_post("/api/control/collect/tune",
                                          {"values": {"tabs": "12", "depth": "1000000", "fast": "on"}}, H, ctx)
    assert status == 200 and out["applied"][0]["number"] == 1
    assert live_tune.read_values(live_tune.live_path(lock)) == {"tabs": 12, "depth": 1_000_000, "fast": True}
    status, out = control_api.handle_post("/api/control/collect/tune", {"values": {"tabs": "500"}}, H, ctx)
    assert status == 400 and "не больше" in out["error"]
    status, out = control_api.handle_post("/api/control/collect/tune", {"values": {"paused": "on"}}, H, ctx)
    assert live_tune.read_values(live_tune.live_path(lock))["paused"] is True
    status, view = control_api.handle_get("/api/control/collect", {}, ctx)
    assert view["running"] and view["collects"][0]["values"]["paused"] is True and "пауза" in view["collects"][0]["changed"]
    status, out = control_api.handle_post("/api/control/collect/tune", {"pause_domains": "site.ru, other.ru"}, H, ctx)
    assert status == 200 and control_api.handle_get("/api/control/collect", {}, ctx)[1]["paused_sites"] == \
        ["other.ru", "site.ru"]
    control_api.handle_post("/api/control/collect/tune", {"resume_domains": "site.ru"}, H, ctx)
    assert control_api.handle_get("/api/control/collect", {}, ctx)[1]["paused_sites"] == ["other.ru"]
    control_api.handle_post("/api/control/collect/tune", {"reset": True}, H, ctx)
    assert live_tune.read_values(live_tune.live_path(lock)) == {}


def test_stop_all_holds_auto_resume_and_stops_collect_tasks(ctx, monkeypatch):
    stopped, started = [], []
    monkeypatch.setattr(control_api, "running_tasks", lambda: [
        {"id": "t1", "conflict": "collector", "title": "Собрать по ссылкам", "status": "running"},
        {"id": "t2", "conflict": "analysis", "title": "Анализ лиц", "status": "running"}])
    monkeypatch.setattr(control_api, "stop_task", lambda tid, mode: stopped.append((tid, mode)) or {})
    monkeypatch.setattr(control_api, "start_task", lambda kind, params, c, **kw: started.append((kind, params)) or {"id": "s"})
    monkeypatch.setattr(collect_view, "_collects", lambda: [{"number": 1}])
    status, out = control_api.handle_post("/api/control/collect/stop-all", {"now": True}, H, ctx)
    assert status == 200 and out["auto_held"] and quarantine.auto_held() is not None
    assert stopped == [("t1", "now")]  # анализ не трогаем
    assert started == [("stop_collector", {"now": True})]  # сборы не отсюда — как scraper stop
    status, out = control_api.handle_post("/api/control/collect/auto", {"hold": False}, H, ctx)
    assert status == 200 and out["held"] is None


def test_auto_resume_tasks_are_one_line_not_separate_processes(ctx, monkeypatch):
    monkeypatch.setattr(control_api, "running_tasks", lambda: [
        {"id": "a1", "conflict": "collector", "title": "Автопродолжение после капчи: x.ru, y.ru", "status": "running",
         "auto": True},
        {"id": "m1", "conflict": "collector", "title": "Собрать по ссылкам", "status": "running"}])
    d = control_api.handle_get("/api/control/collect", {}, ctx)[1]
    assert [t["id"] for t in d["tasks"]] == ["m1"]
    assert d["auto_resume"]["running"] == [{"id": "a1", "sites": "x.ru, y.ru", "status": "running"}]
