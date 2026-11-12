"""Окружение догоняет код само (D-077): отпечаток, фоновая синхронизация, замок, перезапуск на новый код.

Настоящий pip, Chromium и сеть не вызываются: шаги синхронизации и установленные пакеты подменены.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from parser import config, envsync, upkeep
from parser.install_state import save_install_state
from parser.locks import ProcessLock


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Свой «проект» (requirements, код) и подменённое окружение: пакеты, Chromium, venv."""
    monkeypatch.setenv("PHOTO_PARSER_AUTO_ENV_SYNC", "1")
    monkeypatch.setenv("PHOTO_PARSER_UPKEEP", "1")
    monkeypatch.setenv("PHOTO_PARSER_AUTO_RESTART", "1")
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "models"))
    root = tmp_path / "project"
    (root / "code" / "collector" / "parser").mkdir(parents=True)
    (root / "code" / "collector" / "parser" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (root / "requirements.txt").write_text("playwright>=1.44\n", encoding="utf-8")
    (root / "requirements-analysis.txt").write_text("-r requirements.txt\nnumpy>=1.24\n", encoding="utf-8")
    git = root / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git / "refs" / "heads" / "main").write_text("a" * 40 + "\n", encoding="utf-8")
    browsers = tmp_path / "browsers"
    dists = {"playwright": "1.50.0", "numpy": "1.26.4"}
    monkeypatch.setattr(envsync, "in_venv", lambda: True)
    monkeypatch.setattr(envsync, "installed_distributions", lambda: dict(dists))
    monkeypatch.setattr(envsync, "chromium_revision", lambda: "1200")
    monkeypatch.setattr(envsync, "chromium_dir", lambda rev: str(browsers / f"chromium-{rev}"))
    save_install_state({"profile": "fast", "with": [], "without": []})
    calls: list[str] = []

    def packages(_root, report):
        calls.append("packages")
        dists["opencv-python-headless"] = "4.10.0"
        return "ok", "всё нужное на месте"

    def browser(_root, report):
        calls.append("browser")
        (browsers / "chromium-1200").mkdir(parents=True, exist_ok=True)
        return "ok", "Chromium на месте"

    weight = tmp_path / "models" / "w.onnx"

    def models(_root, report, holder):
        calls.append("models")
        weight.parent.mkdir(parents=True, exist_ok=True)
        if not weight.exists():
            weight.write_bytes(b"0" * 10)
        holder["weights"] = [[str(weight), 10]]
        holder["verified"] = {}
        return "ok", "все на месте"

    steps = {"packages": packages, "browser": browser, "models": models}
    return {"root": str(root), "dists": dists, "calls": calls, "steps": steps, "weight": weight,
            "browsers": browsers}


def _sync(env, **kw):
    return envsync.run_sync(env["root"], steps=env["steps"], out=lambda _t: None, **kw)


def test_first_run_syncs_second_does_nothing(env):
    assert envsync.check(env["root"])["state"] == "needed"  # первый запуск: записи нет
    assert _sync(env) == 0
    assert env["calls"] == ["packages", "browser", "models"]
    state = envsync.load_state()
    assert state["status"] == "ok" and state["synced"]["parts"]
    assert envsync.check(env["root"])["state"] == "ok"
    env["calls"].clear()
    assert _sync(env) == 0
    assert env["calls"] == []  # отпечаток совпал — ни pip, ни браузера, ни моделей


def test_quick_check_is_cheap_and_offline(env, monkeypatch):
    _sync(env)
    import subprocess

    def forbidden(*_a, **_k):
        raise AssertionError("быстрая проверка не запускает процессы")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    started = time.perf_counter()
    for _ in range(20):
        assert envsync.check(env["root"])["state"] == "ok"
    assert (time.perf_counter() - started) / 20 < 0.2


def test_requirements_change_resyncs_only_packages(env):
    _sync(env)
    env["calls"].clear()
    with open(os.path.join(env["root"], "requirements-analysis.txt"), "a", encoding="utf-8") as fh:
        fh.write("transformers==5.21.1\n")
    result = envsync.check(env["root"])
    assert result["state"] == "needed" and result["stale"] == ["packages"]
    assert _sync(env) == 0
    assert env["calls"] == ["packages"]
    assert envsync.check(env["root"])["state"] == "ok"


def test_included_requirements_file_counts(env):
    _sync(env)
    # requirements-analysis.txt подключает requirements.txt через -r: его правка — тоже повод
    with open(os.path.join(env["root"], "requirements.txt"), "a", encoding="utf-8") as fh:
        fh.write("httpx>=0.27\n")
    assert envsync.check(env["root"])["stale"] == ["packages"]


def test_new_playwright_needs_browser(env):
    _sync(env)
    env["calls"].clear()
    env["dists"]["playwright"] = "1.51.0"  # pip поставил новый Playwright руками
    assert envsync.check(env["root"])["stale"] == ["packages", "browser"]
    _sync(env)
    assert env["calls"] == ["packages", "browser"]


def test_deleted_weight_resyncs_models(env):
    _sync(env)
    env["calls"].clear()
    env["weight"].unlink()
    assert envsync.check(env["root"])["stale"] == ["models"]
    _sync(env)
    assert env["calls"] == ["models"]


def test_lock_prevents_two_syncs(env):
    calls = []
    holder = ProcessLock(envsync.lock_path(), purpose="test").acquire()
    try:
        assert envsync.check(env["root"])["state"] == "running"
        result = envsync.ensure(env["root"], starter=lambda **kw: calls.append(kw) or 4242)
        assert result["state"] == "running" and calls == []  # второй процесс не запускается
        assert _sync(env) == 0
        assert env["calls"] == []  # и сама синхронизация уступает замку
    finally:
        holder.release()
    result = envsync.ensure(env["root"], starter=lambda **kw: calls.append(kw) or 4242)
    assert result["state"] == "running" and result["pid"] == 4242 and calls == [{"force": False}]


def test_upgrade_holds_the_same_lock(env):
    with envsync.hold(wait=0, log=lambda _t: None):
        assert envsync.check(env["root"])["state"] == "running"
        assert _sync(env) == 0 and env["calls"] == []
    assert envsync.check(env["root"])["state"] == "needed"


def test_ensure_spawns_only_when_needed(env):
    started = []

    def starter(**kw):
        started.append(kw)
        return 1000 + len(started)

    assert envsync.ensure(env["root"], starter=starter)["state"] == "running"
    _sync(env)
    assert envsync.ensure(env["root"], starter=starter)["state"] == "ok"
    assert len(started) == 1
    assert envsync.ensure(env["root"], starter=starter, force=True)["state"] == "running"  # «Повторить»
    assert started[-1] == {"force": True}


def test_failure_backs_off_then_retry_or_new_requirements(env):
    def broken(_root, report):
        env["calls"].append("packages")
        return "fail", "pip: нет сети"

    env["steps"]["packages"] = broken
    assert _sync(env) == 1
    state = envsync.load_state()
    assert state["status"] == "error" and "нет сети" in state["failed"]["error"]
    result = envsync.check(env["root"])
    assert result["state"] == "error" and result["stale"][0] == "packages"
    started = []
    assert envsync.ensure(env["root"], starter=lambda **kw: started.append(kw) or 1)["state"] == "error"
    assert started == []  # сам — не раньше срока повтора
    assert envsync.check(env["root"], now=time.time() + envsync.RETRY_AFTER_ERROR + 1)["state"] == "needed"
    # изменились требования — повтор сразу
    with open(os.path.join(env["root"], "requirements.txt"), "a", encoding="utf-8") as fh:
        fh.write("Pillow>=10.0\n")
    assert envsync.check(env["root"])["state"] == "needed"


def test_failed_part_stays_stale_others_recorded(env):
    def broken_models(_root, report, holder):
        env["calls"].append("models")
        return "fail", "не скачался детектор"

    env["steps"]["models"] = broken_models
    assert _sync(env) == 1
    assert envsync.check(env["root"], now=time.time() + 10**6)["stale"] == ["models"]


def test_changed_packages_marked_for_restart(env):
    _sync(env)

    def upgrade_numpy(_root, report):
        env["dists"]["numpy"] = "2.1.0"
        return "ok", "обновлено"

    env["steps"]["packages"] = upgrade_numpy
    with open(os.path.join(env["root"], "requirements-analysis.txt"), "a", encoding="utf-8") as fh:
        fh.write("numpy>=2.0\n")
    _sync(env)
    assert envsync.load_state()["changed_packages"] == ["numpy 1.26.4 → 2.1.0"]


def test_fast_profile_only_its_groups(env, tmp_path):
    (tmp_path / "project" / "requirements-analysis-full.txt").write_text("torch>=2.2\n", encoding="utf-8")
    _sync(env)
    # профиль fast: analysis-full (torch) не входит — его правка не повод синхронизироваться
    with open(tmp_path / "project" / "requirements-analysis-full.txt", "a", encoding="utf-8") as fh:
        fh.write("timm>=1.0\n")
    assert envsync.check(env["root"])["state"] == "ok"
    save_install_state({"profile": "max", "with": [], "without": []})
    assert "packages" in envsync.check(env["root"])["stale"]


def test_disabled_by_env_and_setting(env, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_AUTO_ENV_SYNC", "0")
    assert envsync.check(env["root"])["state"] == "disabled"
    assert envsync.ensure(env["root"], starter=lambda **kw: pytest.fail("не должен запускаться"))["state"] == "disabled"
    monkeypatch.setenv("PHOTO_PARSER_AUTO_ENV_SYNC", "1")
    os.makedirs(config.database_dir(), exist_ok=True)
    with open(config.settings_file(), "w", encoding="utf-8") as fh:
        json.dump({"auto_env_sync": False}, fh)
    result = envsync.check(env["root"])
    assert result["state"] == "disabled" and "auto_env_sync" in result["reason"]
    assert envsync.run_sync(env["root"], auto=True, steps=env["steps"], out=lambda _t: None) == 2
    assert env["calls"] == []


def test_never_outside_venv(env, monkeypatch):
    monkeypatch.setattr(envsync, "in_venv", lambda: False)
    assert envsync.check(env["root"])["state"] == "disabled"
    assert envsync.run_sync(env["root"], steps=env["steps"], out=lambda _t: None) == 2
    assert env["calls"] == []


def test_setting_is_editable():
    from parser.settings import SPECS_BY_KEY, RunSettings

    assert SPECS_BY_KEY["auto_env_sync"].kind == "bool"
    assert RunSettings.from_json({"auto_env_sync": False}).auto_env_sync is False


def test_mark_synced_after_upgrade(env, monkeypatch):
    monkeypatch.setattr("parser.install_state.resolve_choice",
                        lambda **kw: {"profile": "fast", "groups": ["base"], "with": [], "without": [],
                                      "analysis": False})
    assert envsync.mark_synced(env["root"]) is True
    assert envsync.check(env["root"])["state"] == "ok"


def test_status_command(env, capsys):
    assert envsync.main(["status"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["state"] == "needed" and "библиотеки" in data["stale"]


def test_requirement_closure(tmp_path):
    (tmp_path / "a.txt").write_text("-r b.txt\nx\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("--requirement a.txt\ny\n", encoding="utf-8")
    names = [os.path.basename(p) for p in envsync.requirement_closure([str(tmp_path / "a.txt")])]
    assert names == ["a.txt", "b.txt"]


def test_dist_info_parsing(tmp_path, monkeypatch):
    for name in ("opencv_python_headless-4.10.0.84.dist-info", "Pillow-10.4.0.dist-info", "pip-24.2.dist-info",
                 "__editable__.x-1.0.dist-info", "numpy"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(envsync, "site_dirs", lambda: [str(tmp_path)])
    assert envsync.installed_distributions() == {"opencv-python-headless": "4.10.0.84", "pillow": "10.4.0",
                                                 "pip": "24.2"}
    assert envsync.changed_packages({"a": "1", "b": "2"}, {"a": "1", "b": "3", "c": "1"}) == ["b 2 → 3"]


# --- перезапуск на новый код ---------------------------------------------------------------------


@pytest.fixture
def keeper(env, monkeypatch):
    checks = []
    monkeypatch.setattr(envsync, "ensure", lambda *a, **k: checks.append(1) or {"state": "ok"})
    restarts: list[str] = []
    told: list[str] = []
    k = upkeep.Upkeep(root=env["root"], restart=lambda reason: restarts.append(reason), notify=told.append,
                      log=lambda _t: None)
    return {"k": k, "restarts": restarts, "checks": checks, "told": told, **env}


def _touch_code(env, text="X = 2\n"):
    path = os.path.join(env["root"], "code", "collector", "parser", "mod.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    stamp = time.time() + 5
    os.utime(path, (stamp, stamp))


def test_dashboard_restarts_on_new_code_when_idle(keeper):
    k = keeper["k"]
    assert k.step() is None and keeper["checks"] == [1]  # при запуске — сверка окружения
    _touch_code(keeper)
    assert k.step() is None  # только что поменялся: ждём, пока git допишет, и сверяем окружение
    assert len(keeper["checks"]) == 2
    assert k.step() == "новая версия кода"
    assert keeper["restarts"] == ["новая версия кода"]


def test_git_commit_counts_as_new_code(keeper):
    k = keeper["k"]
    k.step()
    with open(os.path.join(keeper["root"], ".git", "refs", "heads", "main"), "w", encoding="utf-8") as fh:
        fh.write("b" * 40 + "\n")
    k.step()
    k.step()
    assert keeper["restarts"] == ["новая версия кода"]


def test_restart_waits_for_git_pull(keeper):
    k = keeper["k"]
    k.step()
    _touch_code(keeper)
    k.step()
    lock = os.path.join(keeper["root"], ".git", "index.lock")
    open(lock, "w").close()
    k.step()
    assert keeper["restarts"] == []
    os.remove(lock)
    k.step()
    assert keeper["restarts"] == ["новая версия кода"]


def test_restart_deferred_while_collecting(keeper):
    k = keeper["k"]
    k.step()
    _touch_code(keeper)
    k.step()
    collector = ProcessLock(config.collector_lock_path(), purpose="collector").acquire()
    try:
        assert k.step() == "новая версия кода"
        assert keeper["restarts"] == []  # сбор не прерываем
        assert k.status()["waiting"] == "идёт сбор" and k.status()["pending"] == "новая версия кода"
        k.step()
        assert keeper["restarts"] == []
    finally:
        collector.release()
    k.step()  # сбор кончился — перезапуск
    assert keeper["restarts"] == ["новая версия кода"]


def test_restart_deferred_while_dashboard_task_or_sync_runs(keeper):
    k = keeper["k"]
    k.step()
    _touch_code(keeper)
    k.step()
    folder = os.path.join(config.database_dir(), "tasks")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "20261112-120000-abcdef.json"), "w", encoding="utf-8") as fh:
        json.dump({"title": "Анализ лиц — разово"}, fh)
    task = ProcessLock(os.path.join(folder, "20261112-120000-abcdef.lock"), purpose="task").acquire()
    try:
        k.step()
        assert keeper["restarts"] == [] and k.waiting == "идёт задача «Анализ лиц — разово»"
    finally:
        task.release()
    sync = ProcessLock(envsync.lock_path(), purpose="env-sync").acquire()
    try:
        k.step()
        assert keeper["restarts"] == [] and k.waiting == "идёт синхронизация окружения"
    finally:
        sync.release()
    k.step()
    assert keeper["restarts"] == ["новая версия кода"]


def test_upgraded_loaded_package_needs_restart(keeper):
    k = keeper["k"]
    k.step()
    keeper["dists"]["brand-new"] = "1.0"  # новый пакет — не повод
    assert k.step() is None
    keeper["dists"]["numpy"] = "2.1.0"
    assert k.step().startswith("обновлены библиотеки (numpy 1.26.4 → 2.1.0")
    assert len(keeper["restarts"]) == 1


def test_menu_only_tells(keeper, monkeypatch):
    told = []
    k = upkeep.Upkeep(root=keeper["root"], restart=None, notify=told.append, log=lambda _t: None, label="меню")
    k.step()
    _touch_code(keeper)
    k.step()
    k.step()
    k.step()
    assert len(told) == 1 and "меню" in told[0]
    assert "python main.py" in k.notice()
    assert k.notice() is None  # один раз на причину


def test_auto_restart_switch(keeper, monkeypatch):
    monkeypatch.setenv(upkeep.RESTART_SWITCH, "0")
    k = keeper["k"]
    k.step()
    _touch_code(keeper)
    k.step()
    k.step()
    assert keeper["restarts"] == [] and keeper["told"] and k.status()["mode"] == "message"


def test_failed_restart_falls_back_to_message(keeper):
    attempts = []
    k = upkeep.Upkeep(root=keeper["root"], restart=lambda r: attempts.append(r) or False, log=lambda _t: None)
    k.step()
    _touch_code(keeper)
    k.step()
    k.step()
    k.step()
    assert attempts == ["новая версия кода"]  # не вышло — больше не пытается


def test_restart_in_place_same_args_and_port(monkeypatch):
    import sys

    from parser.dashboard import server

    stopped = []
    monkeypatch.setattr(server, "stop_dashboard", lambda h=None: stopped.append(h))
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "-m", "scraper", "serve", "--with-analysis"],
                        raising=False)
    monkeypatch.delenv("PHOTO_PARSER_SERVICE", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_DASHBOARD_PORT", raising=False)
    handle = type("H", (), {"port": 8790, "db_path": "x", "data_dir": "y"})()
    calls = []
    try:
        assert server.restart_in_place(handle, "новая версия кода", execv=lambda p, a: calls.append((p, a)),
                                       exit_=lambda c: pytest.fail("не служба"))
        assert server.restart_pending()  # цикл serve не выходит, пока идёт exec
    finally:
        server._restarting.clear()
    assert stopped == [handle]
    assert calls == [(sys.executable, [sys.executable, "-m", "scraper", "serve", "--with-analysis"])]
    assert os.environ["PHOTO_PARSER_DASHBOARD_PORT"] == "8790"


def test_service_restarts_through_systemd(monkeypatch):
    from parser.dashboard import server

    monkeypatch.setattr(server, "stop_dashboard", lambda h=None: None)
    monkeypatch.setenv("PHOTO_PARSER_SERVICE", "1")
    codes = []
    handle = type("H", (), {"port": 8790, "db_path": "x", "data_dir": "y"})()
    try:
        server.restart_in_place(handle, "новая версия кода", execv=lambda *a: pytest.fail("служба — через systemd"),
                                exit_=codes.append)
    finally:
        server._restarting.clear()
    assert codes == [75] and upkeep.SERVICE_RESTART_CODE == 75
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy",
                           "photo-parser.service"), encoding="utf-8") as fh:
        unit = fh.read()
    assert "RestartForceExitStatus=75" in unit and "SuccessExitStatus=75" in unit


def test_code_signature_ignores_pycache(env):
    before = upkeep.code_signature(env["root"])
    cache = os.path.join(env["root"], "code", "collector", "parser", "__pycache__")
    os.makedirs(cache)
    with open(os.path.join(cache, "mod.cpython-312.pyc"), "wb") as fh:
        fh.write(b"x")
    assert upkeep.code_signature(env["root"]) == before
    assert upkeep.git_head(env["root"]) == "a" * 40


def test_git_head_in_worktree(tmp_path):
    common = tmp_path / "repo" / ".git"
    wt = common / "worktrees" / "w1"
    wt.mkdir(parents=True)
    (wt / "HEAD").write_text("ref: refs/heads/feature\n", encoding="utf-8")
    (wt / "commondir").write_text("../..\n", encoding="utf-8")
    (common / "packed-refs").write_text(f"{'c' * 40} refs/heads/feature\n", encoding="utf-8")
    root = tmp_path / "w1"
    root.mkdir()
    (root / ".git").write_text(f"gitdir: {wt}\n", encoding="utf-8")
    assert upkeep.git_head(str(root)) == "c" * 40


# --- «Управление» ---------------------------------------------------------------------------------


def test_control_env_status_and_retry(env, monkeypatch):
    from parser.dashboard import control_api

    started = []
    monkeypatch.setattr(envsync, "spawn", lambda **kw: started.append(kw) or 77)
    status, data = control_api.handle_get("/api/control/env", {}, None)
    assert status == 200 and data["state"] == "needed" and data["restart"] is None
    status, data = control_api.handle_post("/api/control/env/sync", {}, {"X-Photo-Parser": "1"}, None)
    assert status == 200 and started == [{"force": True}]
    monkeypatch.setenv("PHOTO_PARSER_AUTO_ENV_SYNC", "0")
    status, data = control_api.handle_post("/api/control/env/sync", {}, {"X-Photo-Parser": "1"}, None)
    assert status == 409
    status, data = control_api.handle_get("/api/control/external-log", {"which": ["env"]}, None)
    assert status == 200
