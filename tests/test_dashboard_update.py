"""Шапка «Обновить» (мягко остановить всё → шаги update) и «Добавить ссылки» на главной (D-100)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from parser import monitor
from parser import site_categories as sc
from parser.dashboard import control_api


@pytest.fixture
def quiet(monkeypatch):
    """Ни сборов, ни анализа, ни бесконечного парсинга из терминала."""
    import parser.locks as locks

    monkeypatch.setattr(control_api, "_collecting_holder", lambda: None)
    monkeypatch.setattr(locks, "locked_holder_pid", lambda _path: None)
    monkeypatch.setattr(control_api, "stop_background_analysis", lambda: {})
    monkeypatch.setitem(control_api._update, "phase", "idle")


def test_update_stops_softly_then_runs_upgrade(dataset, monkeypatch, quiet):
    tasks = [{"id": "a", "kind": "collect", "title": "Собрать по ссылкам", "running": True, "stoppable": True},
             {"id": "b", "kind": "monitor", "title": "Бесконечный парсинг", "running": True, "stoppable": True}]
    stopped, started = [], []

    def stop_task(task_id, mode):
        stopped.append((task_id, mode))
        tasks[:] = [t for t in tasks if t["id"] != task_id]  # мягко остановилась
        return {}

    def start_task(kind, params, ctx):
        started.append((kind, params))
        return {"id": "up1"}

    monkeypatch.setattr(control_api, "running_tasks", lambda: list(tasks))
    monkeypatch.setattr(control_api, "stop_task", stop_task)
    monkeypatch.setattr(control_api, "start_task", start_task)
    control_api._update_worker(SimpleNamespace(), wait_seconds=5, tick=0)
    assert stopped == [("a", "soft"), ("b", "soft")]
    assert started == [("upgrade", {"_confirm": "обновить"})]
    assert control_api._update["phase"] == "upgrading" and control_api._update["task_id"] == "up1"


def test_update_gives_up_when_something_keeps_running(dataset, monkeypatch, quiet):
    stuck = [{"id": "s", "kind": "analyze", "title": "Анализ лиц — разово", "running": True, "stoppable": True}]
    monkeypatch.setattr(control_api, "running_tasks", lambda: list(stuck))
    monkeypatch.setattr(control_api, "stop_task", lambda *_a: {})
    monkeypatch.setattr(control_api, "start_task", lambda *_a: pytest.fail("обновление не должно начаться"))
    control_api._update_worker(SimpleNamespace(), wait_seconds=0, tick=0)
    assert control_api._update["phase"] == "failed" and "Анализ лиц" in control_api._update["error"]


def test_update_needs_confirmation(dataset, quiet):
    assert control_api.handle_post("/api/control/update", {}, {"X-Photo-Parser": "1"}, SimpleNamespace())[0] == 400
    code, view = control_api.handle_get("/api/control/update", {}, SimpleNamespace())
    assert code == 200 and view["phase"] == "idle"


def test_quick_links_once_starts_collect(dataset, monkeypatch):
    started = []
    monkeypatch.setattr(control_api, "start_task", lambda kind, params, ctx: started.append((kind, params)) or {"id": "t"})
    out = control_api.quick_links({"mode": "once", "lines": "https://a.ru/\n\nhttps://b.ru/ #3", "category": "news"},
                                  SimpleNamespace())
    assert out["count"] == 2
    assert started == [("collect", {"urls": "https://a.ru/\nhttps://b.ru/ #3", "category": "3"})]
    with pytest.raises(control_api.ApiError):
        control_api.quick_links({"mode": "once", "lines": "  "}, SimpleNamespace())
    with pytest.raises(control_api.ApiError):
        control_api.quick_links({"mode": "once", "lines": "https://a.ru", "category": "нет такой"}, SimpleNamespace())


def test_quick_links_forever_merges_list_and_starts_monitor(db, monkeypatch, quiet):
    monitor.save_sites(monitor.parse_lines("https://old.ru 10 60\nhttps://a.ru 30 90")[0])
    started = []
    monkeypatch.setattr(control_api, "running_tasks", lambda: [])
    monkeypatch.setattr(control_api, "start_task", lambda kind, params, ctx: started.append((kind, params)) or {"id": "m"})
    out = control_api.quick_links({"mode": "forever", "lines": "https://a.ru/\nhttps://new.ru #2", "category": "3"},
                                  SimpleNamespace())
    assert out["added"] == 2 and out["total"] == 3 and out["started"]
    sites = {s.domain: s for s in monitor.load_sites()}
    assert set(sites) == {"old.ru", "a.ru", "new.ru"}
    assert sites["a.ru"].category == 3 and sites["new.ru"].category == 2
    assert started and started[0][0] == "monitor"
    # запуск — слиянием (только новые сайты + «_merge»): правка списка в другой вкладке не теряется
    params = dict(started[0][1])
    assert params.pop("_merge") is True
    merged = control_api._merge_monitor_sites({**params, "_merge": True})
    got = {s.domain: s for s in monitor.parse_lines(merged["sites"])[0]}
    assert set(got) == {"old.ru", "a.ru", "new.ru"} and got["new.ru"].category == 2
    row = db.query_one("SELECT category, source FROM site_categories WHERE domain = 'new.ru'")
    assert (row["category"], row["source"]) == (2, "link")
    # бесконечный парсинг уже идёт — только список, второй не запускается
    started.clear()
    monkeypatch.setattr(control_api, "running_tasks", lambda: [{"kind": "monitor", "running": True}])
    out = control_api.quick_links({"mode": "forever", "lines": "https://third.ru"}, SimpleNamespace())
    assert not out["started"] and not started and out["total"] == 4
    assert sc.parse_label("2") == 2
