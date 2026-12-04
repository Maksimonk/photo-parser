"""Задачи «Управления» без HTTP: повтор, слияние списка бесконечного парсинга, systemd-run, новые задачи (F11, F14, F15)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from parser import config, monitor
from parser.dashboard import control_api


def _ctx():
    return SimpleNamespace(db_path=config.db_path(), analysis_path=config.analysis_db_path(), data_dir=config.data_dir())


def _quick(monkeypatch):
    """Безобидный шаг вместо настоящей команды: остальное (посредник, файлы, проверки) — настоящее."""
    monkeypatch.setattr(control_api, "command_steps",
                        lambda kind, values: [[sys.executable, "-c", "print('ok')"]])


def _wait_done(task_id: str, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = control_api.task_state(task_id)
        if state and not state["running"]:
            return state
        time.sleep(0.05)
    raise AssertionError("задача не закончилась")


def test_retry_starts_same_kind_with_saved_params(dataset, monkeypatch):
    _quick(monkeypatch)
    first = control_api.start_task("retry_failed", {"captcha": True, "domain": "Example.com"}, _ctx())
    assert first["retryable"] is True
    raw = json.loads(open(os.path.join(control_api.tasks_dir(), first["id"] + ".json"), encoding="utf-8").read())
    assert raw["request"] == {"captcha": True, "domain": "Example.com"}
    _wait_done(first["id"])
    seen = {}
    real = control_api.validate

    def spy(kind, params):
        seen.update(kind=kind.id, params=dict(params))
        return real(kind, params)

    monkeypatch.setattr(control_api, "validate", spy)
    again = control_api.retry_task(first["id"], {}, _ctx())
    assert again["id"] != first["id"] and again["kind"] == "retry_failed"
    assert seen == {"kind": "retry_failed", "params": {"captcha": True, "domain": "Example.com"}}
    assert again["params"] == {"captcha": True, "domain": "example.com"}


def test_retry_refuses_running_and_old_tasks(dataset, monkeypatch):
    folder = control_api.tasks_dir()
    os.makedirs(folder, exist_ok=True)
    old = "20261101-120000-abcdef"
    with open(os.path.join(folder, old + ".json"), "w", encoding="utf-8") as fh:
        json.dump({"id": old, "kind": "doctor", "status": "done", "finished_at": 1.0, "started_at": 1.0}, fh)
    assert control_api.task_state(old)["retryable"] is False
    with pytest.raises(control_api.ApiError) as err:
        control_api.retry_task(old, {}, _ctx())
    assert err.value.status == 409 and "не сохранены" in err.value.message
    with pytest.raises(control_api.ApiError) as err:
        control_api.retry_task("../x", {}, _ctx())
    assert err.value.status == 404


def test_retry_of_confirmed_kind_needs_word_again(dataset, monkeypatch):
    _quick(monkeypatch)
    task = control_api.start_task("quarantine_purge", {"_confirm": "удалить", "days": 45}, _ctx())
    assert task["display"]  # шаг подменён; настоящая команда — ниже
    _wait_done(task["id"])
    with pytest.raises(control_api.ApiError) as err:
        control_api.retry_task(task["id"], {}, _ctx())
    assert err.value.status == 400
    again = control_api.retry_task(task["id"], {"confirm": "удалить"}, _ctx())
    assert again["params"] == {"days": 45}


def test_quarantine_purge_steps_and_minimum():
    kind = control_api.KINDS["quarantine_purge"]
    assert kind.confirm
    values = control_api.validate(kind, {})
    assert control_api.build_steps(kind, values) == [["quarantine", "purge", "--older-than", "30d", "--yes"]]
    with pytest.raises(ValueError):
        control_api.validate(kind, {"days": 7})  # моложе 30 дней — никогда


def test_new_terminal_only_kinds_in_catalog(dataset):
    ids = {k["id"] for k in control_api.catalog()["kinds"]}
    assert {"redetect", "dedup_photos", "restore_deleted", "quarantine_list", "quarantine_purge"} <= ids
    assert control_api.build_steps(control_api.KINDS["redetect"], {"profile": None}) == [["analyze", "--redetect"]]
    assert control_api.build_steps(control_api.KINDS["dedup_photos"], {"dry_run": True}) == \
        [["dedup", "photos", "--dry-run"]]


def test_restore_deleted_lists_only_no_face_quarantine(dataset):
    root = os.path.join(config.collector_dir(), "deleted")
    for name, doc in (("20261112-214556-no-face", {"files": [{"path": "a"}, {"path": "b"}]}),
                      ("20261113-100000", {"files": [{"path": "c"}]}),
                      ("20261114-100000", {"groups": []}),  # склеенные копии — не возвращаются
                      ("not-a-stamp", {"files": []})):
        os.makedirs(os.path.join(root, name))
        with open(os.path.join(root, name, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(doc, fh)
    choices = control_api.deleted_choices()
    assert [c[0] for c in choices] == ["20261113-100000", "20261112-214556-no-face"]
    assert "2 фото (автоматически)" in choices[1][1]
    kind = control_api.KINDS["restore_deleted"]
    values = control_api.validate(kind, {"folder": "20261112-214556-no-face"})
    assert control_api.build_steps(kind, values) == [
        ["restore-deleted", os.path.join(os.path.abspath(root), "20261112-214556-no-face")]]
    for bad in ("../../etc", "20261114-100000", "not-a-stamp"):
        with pytest.raises(ValueError):
            control_api.validate(kind, {"folder": bad})


def test_collect_form_has_fixed_tabs_and_max_attempts():
    kind = control_api.KINDS["collect"]
    values = control_api.validate(kind, {"urls": "https://example.com/", "fixed_tabs": True, "max_attempts": 5})
    args = control_api.build_steps(kind, values)[0]
    assert "--fixed-tabs" in args and args[args.index("--max-attempts") + 1] == "5"
    watch = control_api.validate(control_api.KINDS["watch"], {"max_attempts": 2})
    assert "--max-attempts" in control_api.build_steps(control_api.KINDS["watch"], watch)[0]


# --- бесконечный парсинг: слияние, а не замена -------------------------------------------------


def _sites_text() -> str:
    return monitor.format_lines(monitor.load_sites())


def _saved_by_task(monkeypatch) -> list:
    """Список, который задача сохранит (шаг «monitor set --lines …»), — без запуска самой команды."""
    seen: list = []

    def steps(kind, values):
        seen.append([s.domain for s in monitor.parse_lines(values["sites"])[0]])
        return [[sys.executable, "-c", "print('ok')"]]

    monkeypatch.setattr(control_api, "command_steps", steps)
    return seen


def test_monitor_form_merge_keeps_current_sites(dataset, monkeypatch):
    seen = _saved_by_task(monkeypatch)
    monitor.save_sites(monitor.parse_lines("https://a.ru 15 60\nhttps://b.ru 15 60")[0])
    control_api.start_task("monitor_sites", {"sites": "https://c.ru 10 60", "_merge": True}, _ctx())
    assert seen == [["a.ru", "b.ru", "c.ru"]]


def test_monitor_form_base_removes_only_what_user_removed(dataset, monkeypatch):
    seen = _saved_by_task(monkeypatch)
    monitor.save_sites(monitor.parse_lines("https://a.ru 15 60\nhttps://b.ru 15 60")[0])
    base = _sites_text()  # форма открылась с a, b
    # пока форма открыта, с главной добавили d.ru (quick-links «бесконечный»)
    monitor.save_sites(monitor.parse_lines(base + "\nhttps://d.ru 15 60")[0])
    # в форме убрали b.ru и поменяли интервал a.ru
    task = control_api.start_task("monitor_sites", {"sites": "https://a.ru 5 60", "_base": base}, _ctx())
    assert seen == [["a.ru", "d.ru"]]
    raw = json.load(open(os.path.join(control_api.tasks_dir(), task["id"] + ".json"), encoding="utf-8"))
    assert raw["request"]["sites"].startswith("https://a.ru 5 60")


def test_monitor_form_without_hints_still_replaces(dataset, monkeypatch):
    seen = _saved_by_task(monkeypatch)
    monitor.save_sites(monitor.parse_lines("https://a.ru 15 60")[0])
    control_api.start_task("monitor_sites", {"sites": "https://c.ru 15 60"}, _ctx())
    assert seen == [["c.ru"]]


# --- сборы отдельным юнитом systemd (F11) --------------------------------------------------------


def test_systemd_run_off_on_mac_and_by_env(monkeypatch):
    control_api._systemd_probe.clear()
    monkeypatch.setattr(control_api.sys, "platform", "darwin")
    assert control_api.systemd_run_available() is False
    monkeypatch.setattr(control_api.sys, "platform", "linux")
    monkeypatch.setenv("PHOTO_PARSER_SYSTEMD_RUN", "0")
    assert control_api.systemd_run_available() is False


def test_systemd_run_probe(monkeypatch):
    control_api._systemd_probe.clear()
    monkeypatch.delenv("PHOTO_PARSER_SYSTEMD_RUN", raising=False)
    monkeypatch.setattr(control_api.sys, "platform", "linux")
    monkeypatch.setattr(control_api.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(control_api.subprocess, "run", fake_run)
    assert control_api.systemd_run_available() is True
    assert calls == [["systemctl", "--user", "show-environment"]]
    assert control_api.systemd_run_available() is True and len(calls) == 1  # запомнено
    control_api._systemd_probe.clear()


def test_collect_started_as_systemd_unit(dataset, monkeypatch):
    monkeypatch.setattr(control_api, "systemd_run_available", lambda: True)
    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(control_api.subprocess, "run", fake_run)
    popen = []
    monkeypatch.setattr(control_api.subprocess, "Popen", lambda *a, **k: popen.append(a))
    monkeypatch.setenv("PP_SECRET_FOR_TEST", "s3cret")
    task = control_api.start_task("queue", {}, _ctx())
    unit = "photo-parser-collect-" + task["id"]
    assert task["unit"] == unit and not popen
    cmd = calls[0][0]
    assert cmd[:5] == ["systemd-run", "--user", f"--unit={unit}", "--collect", "--quiet"]
    assert f"--working-directory={control_api.PROJECT_ROOT}" in cmd
    assert cmd[-4:] == [sys.executable, control_api.RUNNER, os.path.abspath(control_api.tasks_dir()), task["id"]]
    assert not any("s3cret" in part for part in cmd)  # окружение — файлом, не аргументами
    env_path = os.path.join(control_api.tasks_dir(), task["id"] + ".env.json")
    assert stat.S_IMODE(os.stat(env_path).st_mode) == 0o600
    env = json.load(open(env_path, encoding="utf-8"))
    assert env["PP_SECRET_FOR_TEST"] == "s3cret"
    assert env["PHOTO_PARSER_DATA_DIR"] == os.path.abspath(config.data_root())
    # не сбор — как раньше, дочерним процессом
    control_api.start_task("domains_sync", {}, _ctx())
    assert len(popen) == 1 and len(calls) == 1


def test_systemd_run_failure_falls_back_to_child_process(dataset, monkeypatch):
    monkeypatch.setattr(control_api, "systemd_run_available", lambda: True)
    monkeypatch.setattr(control_api.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "Failed to connect to bus"))
    _quick(monkeypatch)
    task = control_api.start_task("queue", {}, _ctx())
    assert task.get("unit") is None
    assert not os.path.exists(os.path.join(control_api.tasks_dir(), task["id"] + ".env.json"))
    state = _wait_done(task["id"])
    assert state["status"] == "done"
    log = open(os.path.join(control_api.tasks_dir(), task["id"] + ".log"), encoding="utf-8").read()
    assert "Failed to connect to bus" in log


def test_kill_unit_task_kills_its_cgroup(dataset, monkeypatch):
    killed = []
    monkeypatch.setattr(control_api, "_kill_unit", killed.append)
    monkeypatch.setattr(control_api, "_kill_task_tree", lambda pid: None)
    monkeypatch.setattr(control_api, "_finalize_after_kill", lambda task_id: None)
    monkeypatch.setattr(control_api, "_runner_alive", lambda task_id: True)
    folder = control_api.tasks_dir()
    os.makedirs(folder, exist_ok=True)
    tid = "20261204-120000-abcdef"
    with open(os.path.join(folder, tid + ".json"), "w", encoding="utf-8") as fh:
        json.dump({"id": tid, "kind": "queue", "status": "running", "started_at": time.time(), "runner_pid": 999999,
                   "stoppable": True, "unit": "photo-parser-collect-" + tid}, fh)
    with open(os.path.join(folder, tid + ".lock"), "w", encoding="utf-8") as fh:
        json.dump({"pid": 999999}, fh)
    control_api.stop_task(tid, "kill")
    assert killed == ["photo-parser-collect-" + tid]


# --- до 100 вкладок, анализ «когда сбор не идёт», подбор вкладок на карточке ------------------------


def test_up_to_100_tabs_and_idle_analysis():
    kind = control_api.KINDS["collect"]
    values = control_api.validate(kind, {"urls": "https://example.com/", "workers": 100, "confirm_many": True,
                                         "analysis": "idle"})
    args = control_api.build_steps(kind, values)[0]
    assert args[args.index("--workers") + 1] == "100" and args[args.index("--analysis") + 1] == "idle"
    with pytest.raises(ValueError):
        control_api.validate(kind, {"urls": "https://example.com/", "workers": 101, "confirm_many": True})
    tune = control_api.KINDS["tune"]
    assert control_api.build_steps(tune, control_api.validate(tune, {"tabs": 100}))[0][1] == "tabs=100"
    assert "idle" in control_api._COLLECTOR_CHOICES["analysis_mode"]


def test_collect_card_shows_tab_tuning_congestion():
    from parser.dashboard.collects import _tabs_view

    view = _tabs_view({"allowed": 37, "max": 100, "note": "упёрлись в сеть", "congested": True,
                       "timeout_factor": "1.5", "limit_by": "net", "last": [1, 2]}, 37)
    assert view == {"running": 37, "allowed": 37, "max": 100, "note": "упёрлись в сеть", "congested": True,
                    "timeout_factor": 1.5, "extra": {"limit_by": "net"}}
    assert _tabs_view(None, 2)["congested"] is False and _tabs_view(None, 2)["allowed"] is None


def test_systemd_unit_gets_absolute_tasks_dir_with_relative_data_dir(dataset, monkeypatch):
    """Сервер: папка данных по умолчанию относительная («data»), служба — в папке проекта, а юнит
    systemd-run стартует в домашней: путь к задачам ему — абсолютный (иначе ~/data/… и падение)."""
    monkeypatch.chdir(os.path.dirname(str(dataset)))
    monkeypatch.setenv("PHOTO_PARSER_DATA_DIR", os.path.basename(str(dataset)))  # «data» — относительно
    monkeypatch.setattr(control_api, "systemd_run_available", lambda: True)
    calls = []
    monkeypatch.setattr(control_api.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    task = control_api.start_task("queue", {}, _ctx())
    folder = calls[0][-2]
    assert os.path.isabs(folder) and os.path.isfile(os.path.join(folder, task["id"] + ".json"))
