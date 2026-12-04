"""Перезапуск сборов после обновления (collect_resume, F11): что шло — записать, после update — поднять."""

from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

from parser import collect_resume, config, monitor
from parser.dashboard import control_api


def _ctx():
    return SimpleNamespace(db_path=config.db_path(), analysis_path=config.analysis_db_path(), data_dir=config.data_dir())


def _long_steps(monkeypatch, seconds: float = 30):
    code = f"import time; time.sleep({seconds})"
    monkeypatch.setattr(control_api, "command_steps", lambda kind, values: [[sys.executable, "-c", code]])


def _wait(cond, timeout: float = 15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError("не дождался")


def _running(task_id: str) -> bool:
    state = control_api.task_state(task_id)
    return bool(state and state["status"] == "running")


def _kill_all():
    for t in control_api.running_tasks():
        try:
            control_api.stop_task(t["id"], "kill")
        except control_api.ApiError:
            pass


def test_save_and_resume_dashboard_collects_and_monitor(dataset, monkeypatch):
    _long_steps(monkeypatch)
    monitor.save_sites(monitor.parse_lines("https://a.ru 15 60")[0])
    try:
        queue = control_api.start_task("queue", {"depth": 2, "fast": True}, _ctx())
        mon = control_api.start_task("monitor", {"sites": "https://a.ru 15 60"}, _ctx())
        doctor = control_api.start_task("doctor", {"quick": True}, _ctx())  # не сбор — не записывается
        for t in (queue, mon, doctor):
            _wait(lambda t=t: _running(t["id"]))
        assert collect_resume.save_running(str(dataset)) == 2
        path = collect_resume.resume_path(str(dataset))
        doc = json.load(open(path, encoding="utf-8"))
        kinds = sorted(i["kind"] for i in doc["items"])
        assert kinds == ["monitor", "queue"]
        assert next(i for i in doc["items"] if i["kind"] == "queue")["request"] == {"depth": 2, "fast": True}
        _kill_all()
        _wait(lambda: not control_api.running_tasks())
        # update зовёт save_running ещё раз, когда всё уже остановлено: список не теряется
        assert collect_resume.save_running(str(dataset)) == 2
        monitor.save_sites(monitor.parse_lines("https://a.ru 15 60\nhttps://b.ru 15 60")[0])  # список поменяли
        seen = []
        real = control_api.start_task

        def spy(kind, params, ctx, **kw):
            seen.append((kind, dict(params), kw))
            return real(kind, params, ctx, **kw)

        monkeypatch.setattr(control_api, "start_task", spy)
        lines = collect_resume.resume_saved(str(dataset))
        assert not os.path.exists(path)
        assert len([x for x in lines if x.startswith("[+]")]) == 2, lines
        by_kind = {k: (p, kw) for k, p, kw in seen}
        assert by_kind["queue"] == ({"depth": 2, "fast": True}, {"resuming": True})
        # бесконечный парсинг — с текущим списком, а не с тем, что был при запуске
        assert [s.domain for s in monitor.parse_lines(by_kind["monitor"][0]["sites"])[0]] == ["a.ru", "b.ru"]
        assert collect_resume.resume_saved(str(dataset)) == []  # второй раз — нечего
    finally:
        _kill_all()


def test_nothing_running_writes_nothing(dataset):
    assert collect_resume.save_running(str(dataset)) == 0
    assert not os.path.exists(collect_resume.resume_path(str(dataset)))
    assert collect_resume.resume_saved(str(dataset)) == []


def test_old_file_is_not_resumed(dataset):
    path = collect_resume.resume_path(str(dataset))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"saved_at": time.time() - 3 * 24 * 3600, "items": [{"key": "monitor", "kind": "monitor"}]}, fh)
    lines = collect_resume.resume_saved(str(dataset))
    assert lines and "старше суток" in lines[0]
    assert not os.path.exists(path)
    assert control_api.running_tasks() == []


def test_resume_is_not_blocked_by_running_upgrade_but_form_is(dataset, monkeypatch):
    upgrade = {"id": "20261204-120000-abcdef", "kind": "upgrade", "title": "Обновить программу",
               "conflict": "upgrade", "running": True}
    monkeypatch.setattr(control_api, "running_tasks", lambda: [upgrade])
    launched = []
    monkeypatch.setattr(control_api.subprocess, "Popen", lambda *a, **k: launched.append(a))
    try:
        control_api.start_task("queue", {}, _ctx())
        raise AssertionError("форма во время обновления не должна запускать")
    except control_api.ApiError as exc:
        assert exc.status == 409
    task = control_api.start_task("queue", {}, _ctx(), resuming=True)
    assert task["kind"] == "queue" and len(launched) == 1


def test_resume_with_other_data_dir(tmp_path, dataset, monkeypatch):
    other = tmp_path / "other-data"
    path = collect_resume.resume_path(str(other))
    assert path == os.path.join(str(other), "database", "run", collect_resume.FILENAME)
    assert os.environ["PHOTO_PARSER_DATA_DIR"] == str(dataset)  # окружение вернулось


# --- после перезагрузки сервера (решение владельца 05.12.2026) -----------------------------------------

def _task_file(task_id: str, kind: str, status: str, started: float, finished: float, request=None) -> None:
    os.makedirs(control_api.tasks_dir(), exist_ok=True)
    control_api._write_json(control_api._base(task_id) + ".json", {
        "id": task_id, "kind": kind, "title": kind, "status": status, "started_at": started,
        "running_at": started, "finished_at": finished, "exit_code": -15, "request": request or {}})


def test_after_boot_resumes_only_collects_cut_by_shutdown(dataset, monkeypatch):
    boot = time.time() - 60
    _task_file("20261205-010000-aaaaaa", "queue", "interrupted", boot - 3600, boot - 30, {"depth": 2})
    _task_file("20261205-010001-bbbbbb", "monitor", "interrupted", boot - 3600, boot + 20)  # итог дописан после
    _task_file("20261205-010002-cccccc", "watch", "stopped", boot - 3600, boot - 30)  # кнопкой — не поднимаем
    _task_file("20261205-010003-dddddd", "collect", "interrupted", boot - 9 * 3600, boot - 8 * 3600,
               {"urls": "https://a.ru"})  # оборвался задолго до выключения
    _task_file("20261205-010004-eeeeee", "doctor", "interrupted", boot - 3600, boot - 30)  # не сбор
    monitor.save_sites(monitor.parse_lines("https://a.ru 15 60")[0])
    seen = []
    monkeypatch.setattr(control_api, "start_task",
                        lambda kind, params, ctx, **kw: seen.append((kind, dict(params), kw)) or {"id": "x"})
    monkeypatch.setattr(collect_resume, "_monitor_running", lambda: False)
    lines = collect_resume.resume_after_boot(str(dataset), now=boot + 60, boot=boot)
    assert sorted(k for k, _, _ in seen) == ["monitor", "queue"], lines
    assert ("queue", {"depth": 2}, {"resuming": True}) in seen
    # вторая попытка в ту же загрузку (служба перезапустилась) — ничего
    assert collect_resume.resume_after_boot(str(dataset), now=boot + 120, boot=boot) == []
    assert len(seen) == 2


def test_after_boot_skips_late_service_start(dataset, monkeypatch):
    boot = time.time() - 3 * 3600
    _task_file("20261205-020000-aaaaaa", "queue", "interrupted", boot - 3600, boot - 30)
    monkeypatch.setattr(control_api, "start_task", lambda *a, **k: (_ for _ in ()).throw(AssertionError("start")))
    # служба стартовала через 3 ч после загрузки — это перезапуск, а не загрузка
    assert collect_resume.resume_after_boot(str(dataset), now=time.time(), boot=boot) == []


def test_signal_without_stop_button_is_interrupted(dataset, monkeypatch):
    import signal

    _long_steps(monkeypatch)
    try:
        ext = control_api.start_task("queue", {}, _ctx())
        path = control_api._base(ext["id"]) + ".json"
        _wait(lambda: control_api._read_json(path).get("child_pid"))  # шаг запущен — сигналы перехвачены
        os.kill(int(control_api._read_json(path)["runner_pid"]), signal.SIGTERM)  # как systemd при выключении
        _wait(lambda: control_api.task_state(ext["id"])["status"] not in ("running", "stopping"))
        assert control_api.task_state(ext["id"])["status"] == "interrupted"
        btn = control_api.start_task("queue", {}, _ctx())
        _wait(lambda: control_api._read_json(control_api._base(btn["id"]) + ".json").get("child_pid"))
        control_api.stop_task(btn["id"], "soft")
        _wait(lambda: control_api.task_state(btn["id"])["status"] not in ("running", "stopping"))
        assert control_api.task_state(btn["id"])["status"] == "stopped"
    finally:
        _kill_all()
