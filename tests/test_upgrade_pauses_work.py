"""D-133: обновление из терминала (пункт 12 меню, ``main.py --upgrade``) само мягко останавливает сбор, анализ и
задачи дашборда и после обновления поднимает их (настройка ``upgrade_pauses_work``, по умолчанию включена)."""

from __future__ import annotations

import json
import os
import sys
import types

import pytest

from parser import collect_resume, config, service, upgrade
from parser.dashboard import control_api


@pytest.fixture
def no_service(monkeypatch):
    monkeypatch.delenv("PHOTO_PARSER_SERVICE", raising=False)
    monkeypatch.setattr(service, "installed", lambda: True)


def _fake_resume(monkeypatch, order, *, paused=True, enabled=True):
    fake = types.ModuleType("parser.collect_resume")
    fake.pauses_work = lambda: enabled
    fake.pause_for_upgrade = lambda data_dir, log: order.append("pause") or paused
    fake.save_running = lambda data_dir: order.append("save") or 1
    fake.resume_saved = lambda data_dir: order.append("resume") or ["[+] сбор: перезапущен"]
    monkeypatch.setitem(sys.modules, "parser.collect_resume", fake)
    import parser

    monkeypatch.setattr(parser, "collect_resume", fake, raising=False)
    monkeypatch.setattr(service, "pause_for_upgrade", lambda log: order.append("stop") or True)
    monkeypatch.setattr(service, "resume_after_upgrade", lambda log: order.append("start"))


def test_update_pauses_work_first_and_resumes_it_after(no_service, monkeypatch):
    order: list[str] = []
    _fake_resume(monkeypatch, order)
    monkeypatch.setattr(upgrade, "_stage_one", lambda args, report, root: order.append("upgrade") or upgrade.EXIT_OK)
    assert upgrade.main(["--upgrade"], out=lambda _t: None) == 0
    assert order == ["pause", "stop", "upgrade", "start", "resume"]


def test_work_that_does_not_stop_refuses_the_update_and_is_started_again(no_service, monkeypatch):
    order: list[str] = []
    _fake_resume(monkeypatch, order, paused=False)
    monkeypatch.setattr(upgrade, "_stage_one", lambda *a: order.append("upgrade") or upgrade.EXIT_OK)
    lines: list[str] = []
    assert upgrade.main(["--upgrade"], out=lines.append) == upgrade.EXIT_REFUSED
    assert order == ["pause", "resume"]  # ни службы, ни обновления; остановленное — снова запущено
    assert any("не начато" in x for x in lines)


def test_setting_off_keeps_the_old_way(no_service, monkeypatch):
    order: list[str] = []
    _fake_resume(monkeypatch, order, enabled=False)
    monkeypatch.setattr(upgrade, "_stage_one", lambda *a: order.append("upgrade") or upgrade.EXIT_OK)
    assert upgrade.main(["--upgrade"], out=lambda _t: None) == 0
    assert order == ["save", "stop", "upgrade", "start", "resume"]


def test_failed_update_inside_the_service_resumes_right_away(monkeypatch):
    order: list[str] = []
    _fake_resume(monkeypatch, order)
    monkeypatch.setenv("PHOTO_PARSER_SERVICE", "1")
    monkeypatch.setattr(service, "restart_later", lambda log: order.append("restart"))
    monkeypatch.setattr(upgrade, "_stage_one", lambda *a: upgrade.EXIT_FAILED)
    assert upgrade.main(["--upgrade"], out=lambda _t: None) == upgrade.EXIT_FAILED
    assert order[-1] == "resume" and "restart" not in order


def test_setting_reads_settings_file(dataset):
    assert collect_resume.pauses_work()  # нет файла / нет ключа — включено
    path = config.settings_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"upgrade_pauses_work": False}, fh)
    assert not collect_resume.pauses_work()
    from parser.settings import SETTING_SPECS, RunSettings

    assert any(s.key == "upgrade_pauses_work" for s in SETTING_SPECS)
    assert RunSettings().upgrade_pauses_work is None


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def test_pause_asks_to_stop_until_nothing_runs(dataset, monkeypatch):
    states = [["сбор (pid 5)", "фоновый анализ (pid 6)"], ["сбор (pid 5)", "фоновый анализ (pid 6)"],
              ["фоновый анализ (pid 6)"], []]
    monkeypatch.setattr(collect_resume, "busy_now", lambda: states.pop(0) if len(states) > 1 else states[0])
    asked = []
    monkeypatch.setattr(control_api, "_ask_everything_to_stop", lambda ctx, seen: asked.append(1))
    monkeypatch.setattr(collect_resume, "save_running", lambda data_dir: 2)
    clock, lines = _Clock(), []
    assert collect_resume.pause_for_upgrade(str(dataset), log=lines.append, clock=clock, sleep=clock.sleep)
    assert len(asked) == 3 and "Всё остановлено" in lines[-1]
    assert "Сейчас идёт" in lines[0] and "перезапустить" in lines[1]


def test_pause_gives_up_after_the_wait(dataset, monkeypatch):
    monkeypatch.setattr(collect_resume, "busy_now", lambda: ["анализ лиц (pid 7)"])
    monkeypatch.setattr(control_api, "_ask_everything_to_stop", lambda ctx, seen: None)
    monkeypatch.setattr(collect_resume, "save_running", lambda data_dir: 1)
    clock, lines = _Clock(), []
    assert not collect_resume.pause_for_upgrade(str(dataset), log=lines.append, wait_seconds=60, clock=clock,
                                                sleep=clock.sleep)
    assert "Не остановились" in lines[-1] and any("Жду остановки" in x for x in lines)


def test_pause_with_nothing_running_writes_nothing(dataset, monkeypatch):
    monkeypatch.setattr(collect_resume, "busy_now", lambda: [])
    assert collect_resume.pause_for_upgrade(str(dataset), log=lambda _t: None)
    assert not os.path.exists(collect_resume.resume_path(str(dataset)))


def test_terminal_collect_and_analysis_are_recorded_for_restart(dataset, monkeypatch):
    import parser.locks as locks

    monkeypatch.setattr(control_api, "running_tasks", lambda: [])
    monkeypatch.setattr(collect_resume, "_monitor_running", lambda: False)
    monkeypatch.setattr(locks, "collecting_holders", lambda: [
        {"pid": 11, "argv": ["run", "--browsers", "2", "--workers", "10"]},
        {"pid": 12, "argv": []},  # сбор из меню — аргументов нет
        {"pid": 13, "argv": ["run", "https://a.example/", "--force"]}])
    monkeypatch.setattr(collect_resume, "_analysis_holders", lambda: [
        {"pid": 21, "argv": ["analyze", "--follow", "--idle"], "background": True},
        {"pid": 22, "argv": ["analyze", "--only", "detect"], "background": False}])
    items, terminal = collect_resume._running_items()
    kinds = {i["key"]: i for i in items}
    assert kinds["command:11"]["argv"] == ["run", "--browsers", "2", "--workers", "10"]
    assert kinds["background_analysis"]["argv"] == ["analyze", "--follow", "--idle"]
    assert kinds["command:22"]["kind"] == "command"
    assert sorted(t["pid"] for t in terminal) == [12, 13]


def test_relaunchable():
    assert collect_resume.relaunchable(["watch"])
    assert collect_resume.relaunchable(["analyze", "--limit", "5"])
    assert not collect_resume.relaunchable([])
    assert not collect_resume.relaunchable(["clean-all"])
    assert not collect_resume.relaunchable(["run", "--force"])
    assert not collect_resume.relaunchable(["run", "--slot", "3"])
    assert not collect_resume.relaunchable(["run", *["x"] * 19])  # замок обрезал аргументы


def test_resume_restarts_analysis_tasks_background_and_terminal_commands(dataset, monkeypatch):
    started, popen, background = [], [], []
    monkeypatch.setattr(control_api, "start_task",
                        lambda kind, params, ctx, **kw: started.append((kind, params, kw)) or {"id": "t1"})

    class FakeProc:
        pid = 4242

    monkeypatch.setattr("subprocess.Popen", lambda cmd, **kw: popen.append((cmd, kw)) or FakeProc())
    import parser.analysis_background as ab

    monkeypatch.setattr(ab, "start_background_analysis",
                        lambda mode, extra_args, log: background.append((mode, list(extra_args))) or 77)
    lines = collect_resume._resume({"items": [
        {"key": "task:x", "kind": "dups", "title": "Дубли", "request": {"scope": "new"}},
        {"key": "background_analysis", "kind": "background_analysis", "argv": ["analyze", "--follow", "--idle"]},
        {"key": "command:11", "kind": "command", "title": "сбор из терминала", "argv": ["run", "--workers", "4"]},
    ]})
    assert started == [("dups", {"scope": "new"}, {"resuming": True})]
    assert background == [("idle", [])]
    cmd, kw = popen[0]
    assert cmd[1:] == ["-m", "scraper", "run", "--workers", "4"] and kw["start_new_session"]
    assert all(x.startswith("[+]") for x in lines), lines
    assert os.path.isdir(os.path.join(config.database_dir(), "resumed"))


def test_completeness_does_not_start_analysis_during_update(dataset):
    from parser.analysis import completeness_schedule
    from parser.locks import ProcessLock

    os.makedirs(config.run_dir(), exist_ok=True)
    with ProcessLock(os.path.join(config.run_dir(), "upgrade.lock"), purpose="upgrade"):
        assert completeness_schedule.busy() == "идёт обновление программы"
