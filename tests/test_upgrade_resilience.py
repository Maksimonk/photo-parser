"""Обновление на сервере (п. 8 и раздел 4 разбора 04.12.2026): сигналы, run/upgrade.json, второе
обновление, запуск не из папки проекта, бесконечный парсинг и задачи дашборда, профиль из дашборда,
шаги после ошибки миграций, отложенная установка пакетов под живым сбором."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import types

import pytest

from parser import config, envsync, install_state, service, upgrade
from parser.locks import ProcessLock


@pytest.fixture
def no_service(monkeypatch):
    calls: list[str] = []
    monkeypatch.delenv("PHOTO_PARSER_SERVICE", raising=False)
    monkeypatch.setattr(service, "pause_for_upgrade", lambda log: calls.append("stop") or True)
    monkeypatch.setattr(service, "resume_after_upgrade", lambda log: calls.append("start"))
    monkeypatch.setattr(service, "installed", lambda: True)
    return calls


def test_sigterm_still_starts_the_service_and_marks_the_update_interrupted(no_service, monkeypatch):
    def killed(args, report, root):
        report.run("1. Проверки", lambda: ("ok", "ok"))
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("SIGTERM должен был прервать шаг")

    monkeypatch.setattr(upgrade, "_stage_one", killed)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit):
        upgrade.main(["--upgrade"], out=lambda _t: None)
    assert no_service == ["stop", "start"]
    assert signal.getsignal(signal.SIGTERM) == before  # обработчики возвращены
    state = upgrade.read_state()
    assert state["interrupted"] and state["step"] == "1. Проверки" and state["service_stopped"]
    assert "прервано" in upgrade.describe_state(state)


def test_sighup_is_ignored(no_service, monkeypatch):
    seen = []

    def survives(args, report, root):
        os.kill(os.getpid(), signal.SIGHUP)  # обрыв SSH
        seen.append("после SIGHUP")
        return upgrade.EXIT_OK

    monkeypatch.setattr(upgrade, "_stage_one", survives)
    assert upgrade.main(["--upgrade"], out=lambda _t: None) == upgrade.EXIT_OK
    assert seen == ["после SIGHUP"] and no_service == ["stop", "start"]
    assert upgrade.read_state() is None  # успех — отметки нет


def test_failed_update_keeps_a_note_and_next_run_restarts_a_stopped_service(no_service, monkeypatch):
    def failing(args, report, root):
        upgrade.write_state(backup="/x/copy")
        report.run("4. Библиотеки", lambda: (_ for _ in ()).throw(RuntimeError("pip")))
        return report.summary()

    monkeypatch.setattr(upgrade, "_stage_one", failing)
    assert upgrade.main(["--upgrade"], out=lambda _t: None) == upgrade.EXIT_FAILED
    state = upgrade.read_state()
    assert state["status"] == "failed" and state["step"] == "4. Библиотеки" and state["backup"] == "/x/copy"
    assert "ошибкой" in upgrade.describe_state(state) and "/x/copy" in upgrade.describe_state(state)
    # прошлое обновление убили (kill -9), пока служба стояла: следующее запускает её в конце
    upgrade.write_state(status="running", service_stopped=True)
    with open(upgrade.state_path(), encoding="utf-8") as fh:
        data = json.load(fh)
    data["pid"] = 2 ** 22 + 12345  # нет такого процесса
    with open(upgrade.state_path(), "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    assert upgrade.read_state()["interrupted"]
    no_service.clear()
    monkeypatch.setattr(service, "pause_for_upgrade", lambda log: no_service.append("stop?") or False)
    monkeypatch.setattr(upgrade, "_stage_one", lambda args, report, root: upgrade.EXIT_OK)
    assert upgrade.main(["--upgrade"], out=lambda _t: None) == upgrade.EXIT_OK
    assert no_service == ["stop?", "start"]


def test_second_update_is_refused(no_service, monkeypatch):
    monkeypatch.setattr(upgrade, "_stage_one", lambda args, report, root: upgrade.EXIT_OK)
    out = []
    with ProcessLock(os.path.join(config.run_dir(), upgrade.LOCK_FILENAME), purpose="other upgrade"):
        assert upgrade.main(["--upgrade"], out=out.append) == upgrade.EXIT_REFUSED
    assert no_service == [] and any("уже идёт" in line for line in out)


def test_env_sync_running_too_long_refuses_instead_of_parallel_pip(no_service, monkeypatch):
    monkeypatch.setattr(upgrade, "_stage_one", lambda args, report, root: upgrade.EXIT_OK)

    class Busy:
        def __init__(self, **_kw):
            pass

        def __enter__(self):
            raise envsync.EnvSyncBusy("фоновая синхронизация окружения идёт дольше 30 мин")

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(envsync, "hold", Busy)
    assert upgrade.main(["--upgrade"], out=lambda _t: None) == upgrade.EXIT_REFUSED
    assert no_service == ["stop", "start"]


def test_update_from_another_folder_uses_the_project_data(tmp_path, monkeypatch, no_service):
    project = tmp_path / "project"
    (project / "data" / "database").mkdir(parents=True)
    (project / "data" / "database" / "database.sqlite").write_bytes(b"")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.delenv("PHOTO_PARSER_DATA_DIR", raising=False)
    monkeypatch.chdir(elsewhere)  # вернётся сам после теста
    seen = {}

    def stage(args, report, root):
        seen["cwd"] = os.getcwd()
        seen["fresh"] = upgrade.is_fresh_install()
        return upgrade.EXIT_OK

    monkeypatch.setattr(upgrade, "_stage_one", stage)
    assert upgrade.main(["--upgrade"], out=lambda _t: None, root=str(project)) == upgrade.EXIT_OK
    assert os.path.realpath(seen["cwd"]) == os.path.realpath(project)
    assert seen["fresh"] is False  # база найдена — копия будет сделана
    assert not (elsewhere / "data").exists()


def test_preflight_sees_monitor_and_dashboard_tasks_but_not_its_own_task(tmp_path, monkeypatch):
    from parser import monitor

    monkeypatch.setattr(upgrade, "in_venv", lambda: True)
    root = str(tmp_path)
    assert upgrade.preflight(root, pull=False, deps=False)[0] == "ok"
    with ProcessLock(monitor.lock_path(), purpose="monitor"):
        with pytest.raises(upgrade.UpgradeRefused, match="бесконечный парсинг"):
            upgrade.preflight(root, pull=False, deps=False)
    tasks = os.path.join(config.database_dir(), "tasks")
    os.makedirs(tasks, exist_ok=True)
    with open(os.path.join(tasks, "t1.json"), "w", encoding="utf-8") as fh:
        json.dump({"title": "Анализ"}, fh)
    task_lock = ProcessLock(os.path.join(tasks, "t1.lock"), purpose="task").acquire()
    try:
        with pytest.raises(upgrade.UpgradeRefused, match="Анализ"):
            upgrade.preflight(root, pull=False, deps=False)
        monkeypatch.setattr(upgrade.os, "getppid", lambda: os.getpid())  # обновление запущено этой задачей
        assert upgrade.preflight(root, pull=False, deps=False)[0] == "ok"
    finally:
        task_lock.release()


def test_preflight_space_counts_torch_when_it_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(upgrade, "in_venv", lambda: True)
    install_state.save_install_state({"profile": "max", "with": [], "without": []})
    real = upgrade.importlib.util.find_spec
    monkeypatch.setattr(upgrade.importlib.util, "find_spec", lambda name: None if name == "torch" else real(name))
    plan = upgrade.space_plan(str(tmp_path), deps=True)
    assert plan["need"] >= upgrade.PIP_FULL_BYTES and "библиотеки" in plan["why"]
    assert upgrade.space_plan(str(tmp_path), deps=False)["need"] < upgrade.PIP_FULL_BYTES


def test_dashboard_analysis_profile_adds_its_libraries():
    install_state.save_install_state({"profile": "fast", "with": [], "without": []})
    assert "analysis-full" not in install_state.resolve_choice()["groups"]
    install_state.set_analysis_profile("max")  # переключили в дашборде
    choice = install_state.resolve_choice()
    assert "analysis-full" in choice["groups"] and choice["analysis_profile"] == "max"
    assert "analysis-full" not in install_state.resolve_choice(profile="fast")["groups"]  # явный --profile
    assert "analysis-full" not in install_state.resolve_choice(without_groups=["analysis-full"])["groups"]


def test_failed_migrations_do_not_move_files(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(upgrade, "migrate", lambda report: (_ for _ in ()).throw(RuntimeError("quick_check")))
    monkeypatch.setattr(upgrade, "renumber_files", lambda report: calls.append("renumber") or ("ok", ""))
    monkeypatch.setattr(upgrade, "site_categories_step", lambda report: calls.append("cat") or ("ok", ""))
    out = []
    report = upgrade.Report(log_path=None, out=out.append)
    args = argparse.Namespace(upgrade_step=None, skip_models=True, skip_doctor=True, skip_datasets=True,
                              upgrade_backup=str(tmp_path / "copy"), upgrade_from="abcdef1234567")
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "database.sqlite").write_bytes(b"")
    assert upgrade.finish(args, report) == upgrade.EXIT_FAILED
    assert calls == []
    steps = {s.name: s for s in report.steps}
    assert steps["6б. Сырые файлы по номерам"].status == "skip"
    text = "\n".join(out)
    assert "db restore" in text and "git checkout abcdef123456" in text


def test_stage_two_reuses_the_update_copy_and_skips_datasets_without_space(tmp_path, monkeypatch, no_service):
    calls = []
    monkeypatch.setattr(upgrade, "in_venv", lambda: True)
    monkeypatch.setattr(upgrade, "is_fresh_install", lambda: False)
    monkeypatch.setattr(upgrade, "preflight", lambda *a, **k: ("ok", "ok"))
    monkeypatch.setattr(upgrade, "backup", lambda root: ("ok", "копия", str(tmp_path / "copy")))
    monkeypatch.setattr(upgrade, "_missing_datasets_bytes", lambda: 10 ** 15)
    monkeypatch.setattr(upgrade.subprocess, "call", lambda cmd, **kw: calls.append((cmd, kw)) or 0)
    assert upgrade.main(["--upgrade", "--skip-pull", "--skip-deps", "--skip-browser"],
                        out=lambda _t: None, root=str(tmp_path)) == 0
    cmd, kw = calls[0]
    assert kw["env"][upgrade.UPGRADE_BACKUP_ENV] == str(tmp_path / "copy")
    assert "--skip-datasets" in cmd
    from parser.db.migrations import UPGRADE_BACKUP_ENV

    assert UPGRADE_BACKUP_ENV == upgrade.UPGRADE_BACKUP_ENV


def test_collect_resume_hooks_wrap_the_service_stop(no_service, monkeypatch):
    order = []
    fake = types.ModuleType("parser.collect_resume")
    fake.save_running = lambda data_dir: order.append(("save", os.path.isabs(data_dir))) or 2
    fake.resume_saved = lambda data_dir: order.append(("resume", os.path.isabs(data_dir))) or ["monitor"]
    monkeypatch.setitem(sys.modules, "parser.collect_resume", fake)
    import parser

    monkeypatch.setattr(parser, "collect_resume", fake, raising=False)
    monkeypatch.setattr(service, "pause_for_upgrade", lambda log: order.append(("stop", True)) or True)
    monkeypatch.setattr(service, "resume_after_upgrade", lambda log: order.append(("start", True)))
    monkeypatch.setattr(upgrade, "_stage_one", lambda args, report, root: upgrade.EXIT_OK)
    assert upgrade.main(["--upgrade"], out=lambda _t: None) == 0
    assert order == [("save", True), ("stop", True), ("start", True), ("resume", True)]


def test_report_survives_a_lost_terminal(tmp_path):
    def gone(_text):
        raise OSError(5, "Input/output error")

    report = upgrade.Report(log_path=str(tmp_path / "u.log"), out=gone)
    report.line("строка")
    assert "строка" in (tmp_path / "u.log").read_text()


def test_restart_from_inside_the_service_goes_through_a_separate_unit(monkeypatch):
    runs = []
    monkeypatch.setattr(service, "supported", lambda: (True, ""))
    monkeypatch.setattr(service, "installed", lambda: True)
    monkeypatch.setattr(service.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(service.subprocess, "run",
                        lambda cmd, **kw: runs.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    service.restart_later(lambda _t: None)
    assert runs and runs[0][:2] == ["systemd-run", "--user"] and runs[0][-2:] == ["restart", service.UNIT]


# --- pip не подменяет пакеты под живым сбором ----------------------------------------------------


@pytest.fixture
def env_sync(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_AUTO_ENV_SYNC", "1")
    root = tmp_path / "project"
    root.mkdir()
    (root / "requirements.txt").write_text("playwright>=1.44\n", encoding="utf-8")
    monkeypatch.setattr(envsync, "in_venv", lambda: True)
    monkeypatch.setattr(envsync, "installed_distributions", lambda: {"playwright": "1.50.0"})
    monkeypatch.setattr(envsync, "chromium_revision", lambda: "1200")
    monkeypatch.setattr(envsync, "chromium_dir", lambda rev: str(tmp_path))
    install_state.save_install_state({"profile": "fast", "with": [], "without": ["analysis"]})
    calls = []
    steps = {"packages": lambda r, rep: calls.append("packages") or ("ok", ""),
             "browser": lambda r, rep: calls.append("browser") or ("ok", ""),
             "models": lambda r, rep, h: calls.append("models") or ("ok", "")}
    return {"root": str(root), "calls": calls, "steps": steps}


def test_packages_wait_while_collecting(env_sync):
    with ProcessLock(config.collector_lock_path(), purpose="collector"):
        assert envsync.run_sync(env_sync["root"], steps=env_sync["steps"], out=lambda _t: None) == 0
        assert "packages" not in env_sync["calls"]
        assert envsync.load_state()["status"] == "deferred"
        assert "packages" in envsync.evaluate(env_sync["root"])["stale"]
        started = []
        result = envsync.ensure(env_sync["root"], force=False,
                                starter=lambda **kw: started.append(kw) or 1)
        assert started == [] and result["state"] in ("deferred", "error")
    env_sync["calls"].clear()
    assert envsync.run_sync(env_sync["root"], steps=env_sync["steps"], out=lambda _t: None, force=True) == 0
    assert "packages" in env_sync["calls"]


def test_short_commands_never_start_pip_under_themselves(env_sync):
    started = []
    envsync.ensure(env_sync["root"], starter=lambda **kw: started.append(kw) or 1, skip_packages=True)
    assert started == [{"force": False, "skip_packages": True}]


def test_doctor_reports_an_interrupted_update(monkeypatch):
    from parser import doctor

    monkeypatch.setattr(service, "installed", lambda: False)
    os.makedirs(os.path.dirname(upgrade.state_path()), exist_ok=True)
    with open(upgrade.state_path(), "w", encoding="utf-8") as fh:
        json.dump({"status": "running", "step": "3. git pull", "pid": 2 ** 22 + 4321,
                   "backup": "/x/backups/upgrade-2"}, fh)
    level, detail, hint = doctor.check_operations({})
    assert level == "fail" and "3. git pull" in detail and "/x/backups/upgrade-2" in detail
    assert "setup.sh" in hint
    upgrade.clear_state()
    level, detail, _hint = doctor.check_operations({})
    assert level != "fail" and "не прерывалось" in detail
