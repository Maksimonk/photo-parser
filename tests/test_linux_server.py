"""Сервер Ubuntu (D-068): каталог Chromium, системные пакеты, без экрана, дашборд по туннелю, служба."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from parser import browsers, hostenv, service, sysdeps, upgrade

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- каталог браузеров ---------------------------------------------------------------------


def test_browsers_path_ignores_project_cache_on_linux(monkeypatch, tmp_path):
    """Анализ подменяет XDG_CACHE_HOME на ./.cache — Chromium от этого не должен «переезжать»."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(browsers.ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", os.path.join(ROOT, ".cache"))
    assert browsers.default_path() == str(tmp_path / ".cache" / "ms-playwright")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))  # свой XDG человека — уважаем
    assert browsers.default_path() == str(tmp_path / "xdg" / "ms-playwright")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert browsers.default_path() == str(tmp_path / "Library" / "Caches" / "ms-playwright")


def test_pin_keeps_explicit_path_and_apply_cache_env_pins_first(monkeypatch, tmp_path):
    monkeypatch.setenv(browsers.ENV, str(tmp_path / "mine"))
    assert browsers.pin() == str(tmp_path / "mine")
    monkeypatch.delenv(browsers.ENV)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("PHOTO_PARSER_CACHE_DIR", str(tmp_path / "proj-cache"))
    for var in ("HF_HOME", "TORCH_HOME", "INSIGHTFACE_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(var, raising=False)
    from parser.analysis.config import apply_cache_env

    apply_cache_env()
    assert os.environ["XDG_CACHE_HOME"] == str(tmp_path / "proj-cache")
    assert not os.environ[browsers.ENV].startswith(str(tmp_path / "proj-cache"))


def test_install_uses_pinned_path_and_reports_missing_libraries(monkeypatch, tmp_path):
    monkeypatch.setenv(browsers.ENV, str(tmp_path / "b"))
    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd, kw["env"][browsers.ENV]))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(browsers.subprocess, "run", fake_run)
    monkeypatch.setattr(browsers, "missing_system_packages", lambda: ["libnss3", "libgbm1"])
    status, text = browsers.install(only_shell=True, log=lambda _t: None, pause=0)
    assert seen[0][0][-3:] == ["install", "--only-shell", "chromium"] and seen[0][1] == str(tmp_path / "b")
    assert status == "warn" and "libnss3" in text and "install-deps chromium" in text


def test_playwright_package_list_is_parsed(monkeypatch):
    out = ('sudo -- sh -c "apt-get update&& apt-get install -y --no-install-recommends libasound2t64 '
           'libnss3 xvfb fonts-liberation"\n')
    monkeypatch.setattr(browsers.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, out, ""))
    assert browsers.playwright_packages() == ["libasound2t64", "libnss3", "xvfb", "fonts-liberation"]


def test_deps_command_uses_sudo_only_when_not_root(monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    assert browsers.deps_command()[:1] == ["sudo"]
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    assert browsers.deps_command()[0] == sys.executable


# --- системные пакеты ----------------------------------------------------------------------


def test_package_names_follow_the_release():
    assert "libasound2t64" in sysdeps.chromium_packages({"ID": "ubuntu", "VERSION_ID": "24.04"})
    assert "libasound2t64" in sysdeps.chromium_packages({"ID": "ubuntu", "VERSION_ID": "26.04"})
    assert "libasound2" in sysdeps.chromium_packages({"ID": "ubuntu", "VERSION_ID": "22.04"})
    assert "libasound2" in sysdeps.chromium_packages({"ID": "debian", "VERSION_ID": "12"})
    assert sysdeps.uses_t64({"ID": "linuxmint", "ID_LIKE": "ubuntu debian", "VERSION_ID": "21.3"}) is False


def test_missing_packages_and_one_command(monkeypatch):
    status = "libnss3 ii \nlibgbm1 un \ngit ii \n"
    monkeypatch.setattr(sysdeps.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(sysdeps.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, status, ""))
    assert sysdeps.missing(["libnss3", "libgbm1", "git", "libgl1"]) == ["libgbm1", "libgl1"]
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    cmd = sysdeps.apt_command(["libgbm1", "libgl1"])
    assert cmd == ("sudo apt-get update && sudo apt-get install -y --no-install-recommends libgbm1 libgl1")


def test_python_without_venv_module_asks_for_its_venv_package(tmp_path):
    fake = tmp_path / "python3"
    fake.write_text("#!/bin/sh\ncase \"$2\" in *ensurepip*) exit 1;; *) echo 3.12;; esac\n")
    fake.chmod(0o755)
    assert sysdeps.python_packages(str(fake)) == ["python3.12-venv"]
    assert sysdeps.python_packages(sys.executable) == []


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="apt/dpkg — только Linux")
def test_setup_prints_one_apt_command_and_stops_without_python(tmp_path):
    """Чистый Ubuntu без python3-venv: setup.sh печатает одну команду sudo apt-get и выходит с кодом 4."""
    import shutil

    root = tmp_path / "project"
    (root / "code" / "collector" / "parser").mkdir(parents=True)
    shutil.copy2(os.path.join(ROOT, "setup.sh"), root / "setup.sh")
    shutil.copy2(os.path.join(ROOT, "code", "collector", "parser", "sysdeps.py"),
                 root / "code" / "collector" / "parser" / "sysdeps.py")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "dpkg-query").write_text("#!/bin/sh\nexit 1\n")  # ничего не установлено
    (bindir / "apt-get").write_text("#!/bin/sh\necho APT-CALLED >&2; exit 1\n")
    real = sys.executable
    # python3 без ensurepip (как Ubuntu без python3.12-venv): -c с ensurepip падает
    (bindir / "python3").write_text(
        f"#!/bin/sh\nfor a in \"$@\"; do case \"$a\" in *ensurepip*) exit 1;; esac; done\nexec {real} \"$@\"\n")
    for f in bindir.iterdir():
        f.chmod(0o755)
    # системные python3.12 / 3.14 образа нашлись бы раньше — подсовываем «Python без venv» явно
    env = dict(os.environ, PATH=f"{bindir}:/usr/bin:/bin", PHOTO_PARSER_PYTHON=str(bindir / "python3"))
    proc = subprocess.run(["bash", str(root / "setup.sh")], capture_output=True, text=True, env=env,
                          cwd=str(root), timeout=120)
    assert proc.returncode == 4, proc.stdout + proc.stderr
    assert "apt-get install -y --no-install-recommends" in proc.stdout and "libnss3" in proc.stdout
    assert "venv" in proc.stdout and "APT-CALLED" not in proc.stderr  # без --system-deps sudo не делаем
    assert not (root / ".venv").exists()


# --- без экрана, песочница, Google Chrome ----------------------------------------------------


def test_linux_without_display_goes_headless(monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    hostenv._said.clear()
    assert hostenv.effective_headed(True) is False
    assert "Экрана нет" in capsys.readouterr().out
    assert hostenv.effective_headed(False) is False
    monkeypatch.setenv("DISPLAY", ":0")
    assert hostenv.effective_headed(True) is True
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("DISPLAY")
    assert hostenv.effective_headed(True) is True


def test_browser_session_respects_missing_display(monkeypatch):
    """Сам запуск браузера получает headless=True на сервере без экрана (любой путь сбора)."""
    from parser import browser

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    seen = {}

    def body(p, **kw):
        seen.update(kw)
        yield "page"

    class FakeManager:
        def __enter__(self):
            return object()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(browser, "_browser_session_body", body)
    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: FakeManager())
    with browser.browser_session(headed=True) as page:
        assert page == "page"
    assert seen["headed"] is False


def test_sandbox_off_for_root_and_restricted_userns(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    assert hostenv.chromium_sandbox_ok("chromium") is False
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(hostenv, "_read", lambda path: "1" if "apparmor" in path else "")
    assert hostenv.chromium_sandbox_ok("chromium") is False
    monkeypatch.setattr(hostenv, "_read", lambda path: "")
    assert hostenv.chromium_sandbox_ok("chromium") is True
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    assert hostenv.chromium_sandbox_ok("chrome") is True


def test_menu_without_terminal_exits_with_hint(monkeypatch, capsys):
    import io

    import main as collector_main
    monkeypatch.setattr("sys.argv", ["main.py"])
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert collector_main.main() == 2
    assert "Меню нужно терминалу" in capsys.readouterr().err


# --- дашборд: туннель и явный --host ------------------------------------------------------------


@pytest.fixture
def server_hosts():
    from parser.dashboard import server

    yield server
    server._configure_hosts(None)


def test_tunnel_host_passes_foreign_name_does_not(server_hosts):
    server = server_hosts
    server._configure_hosts(None)
    # ssh -L 9000:127.0.0.1:8765 — браузер шлёт Host 127.0.0.1:9000
    assert server._host_allowed("127.0.0.1:9000", required=True)
    assert server._host_allowed("localhost:8765", required=True)
    assert server._origin_allowed("http://127.0.0.1:9000", "127.0.0.1:9000")
    assert not server._host_allowed("192.168.1.10:8765", required=True)
    assert not server._host_allowed("evil.example:8765", required=True)
    assert server._url_host() == "127.0.0.1"


def test_explicit_host_is_allowed_in_host_header(server_hosts):
    server = server_hosts
    server._configure_hosts("192.168.1.10", ["photo.lan"])
    assert server._host_allowed("192.168.1.10:8765", required=True)
    assert server._host_allowed("photo.lan:8765", required=True)
    assert server._origin_allowed("http://photo.lan:8765", "photo.lan:8765")
    assert server._host_allowed("127.0.0.1:8765", required=True)
    assert not server._host_allowed("evil.example:8765", required=True)  # DNS rebinding — по-прежнему нет
    assert server._url_host() == "192.168.1.10"
    server._configure_hosts("0.0.0.0")
    assert server._url_host() == "127.0.0.1"
    import socket

    assert server._host_allowed(f"{socket.gethostname()}:8765", required=True)


def test_serve_refuses_remote_host_without_explicit_flag(capsys):
    from parser.cli import main

    assert main(["serve", "--host", "0.0.0.0", "--port", "8799"]) == 2
    assert "--allow-remote" in capsys.readouterr().err


def test_service_dashboard_is_not_taken_over(monkeypatch, server_hosts, capsys):
    server = server_hosts
    monkeypatch.delenv("PHOTO_PARSER_SERVICE", raising=False)
    monkeypatch.setattr(server, "_read_lock", lambda: None)
    monkeypatch.setattr(server, "_probe_health", lambda port, timeout=0.4: {"pid": 4242, "service": True})
    stopped = []
    monkeypatch.setattr(server, "_stop_pid", stopped.append)
    server._reclaim_previous(8765)
    assert stopped == [] and "Дашборд службы уже работает" in capsys.readouterr().out
    # сама служба (или обычный прошлый запуск) порт забирает, как раньше
    monkeypatch.setattr(server, "_probe_health", lambda port, timeout=0.4: {"pid": 4242})
    server._reclaim_previous(8765)
    assert stopped == [4242]


# --- служба systemd ----------------------------------------------------------------------------


def test_unit_has_project_paths_and_loopback_dashboard(tmp_path):
    text = service.render(port=8765, python="/srv/pp/.venv/bin/python", root="/srv/pp")
    assert "WorkingDirectory=/srv/pp" in text
    assert "ExecStart=/srv/pp/.venv/bin/python -m scraper serve --port 8765 --with-analysis" in text
    assert "PHOTO_PARSER_SERVICE=1" in text and "WantedBy=default.target" in text
    assert "--host" not in text.split("ExecStart=", 1)[1].splitlines()[0]
    remote = service.render(port=9000, host="0.0.0.0", allow_remote=True, python="/p y/python", root="/r")
    line = remote.split("ExecStart=", 1)[1].splitlines()[0]
    assert line.startswith("'/p y/python' -m scraper serve --port 9000") and "--allow-remote" in line


def test_service_cli_refuses_remote_without_flag(capsys):
    with pytest.raises(SystemExit):
        service.main(["show", "--host", "0.0.0.0"])
    assert "--allow-remote" in capsys.readouterr().err


def test_upgrade_stops_running_service_and_starts_it_again(monkeypatch):
    calls = []
    monkeypatch.setattr(service, "pause_for_upgrade", lambda log: calls.append("stop") or True)
    monkeypatch.setattr(service, "resume_after_upgrade", lambda log: calls.append("start"))
    monkeypatch.setattr(upgrade, "_stage_one", lambda args, report, root: calls.append("upgrade") or 0)
    assert upgrade.main(["--upgrade"], out=lambda _t: None) == 0
    assert calls == ["stop", "upgrade", "start"]
    # даже если обновление упало — служба запускается снова
    calls.clear()

    def boom(args, report, root):
        calls.append("upgrade")
        raise RuntimeError("x")

    monkeypatch.setattr(upgrade, "_stage_one", boom)
    with pytest.raises(RuntimeError):
        upgrade.main(["--upgrade"], out=lambda _t: None)
    assert calls == ["stop", "upgrade", "start"]


def test_upgrade_inside_service_restarts_it_later(monkeypatch):
    calls = []
    monkeypatch.setenv("PHOTO_PARSER_SERVICE", "1")
    monkeypatch.setattr(service, "is_active", lambda: True)
    monkeypatch.setattr(service, "restart_later", lambda log: calls.append("restart"))
    monkeypatch.setattr(upgrade, "_stage_one", lambda args, report, root: 0)
    assert upgrade.main(["--upgrade"], out=lambda _t: None) == 0
    assert calls == ["restart"]  # себя не останавливает, в конце — перезапуск новым кодом


def test_pause_skips_when_collection_is_running(monkeypatch, tmp_path):
    from parser import config
    from parser.locks import ProcessLock

    monkeypatch.delenv("PHOTO_PARSER_SERVICE", raising=False)
    monkeypatch.setattr(service, "is_active", lambda: True)
    stops = []
    monkeypatch.setattr(service, "_systemctl", lambda *a, **k: stops.append(a) or subprocess.CompletedProcess(a, 0))
    lock = ProcessLock(config.collector_lock_path(), purpose="collector").acquire()
    try:
        assert service.pause_for_upgrade(lambda _t: None) is False and stops == []
    finally:
        lock.release()
    assert service.pause_for_upgrade(lambda _t: None) is True and stops == [("stop", service.UNIT)]


def test_service_is_a_noop_where_not_installed(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("PHOTO_PARSER_SERVICE", raising=False)
    assert service.unit_path() == str(tmp_path / "systemd" / "user" / "photo-parser.service")
    assert not service.installed() and not service.is_active()
    assert service.pause_for_upgrade(lambda _t: None) is False


# --- torch на Linux — CPU-сборка ------------------------------------------------------------------


def test_torch_cpu_index_on_linux_only(monkeypatch):
    full = [os.path.join(ROOT, "requirements-analysis-full.txt")]
    monkeypatch.delenv("PHOTO_PARSER_TORCH_INDEX", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    assert upgrade.torch_index(full) == upgrade.TORCH_CPU_INDEX
    assert upgrade.torch_index([os.path.join(ROOT, "requirements-analysis.txt")]) is None
    monkeypatch.setenv("PHOTO_PARSER_TORCH_INDEX", "")
    assert upgrade.torch_index(full) is None
    monkeypatch.delenv("PHOTO_PARSER_TORCH_INDEX")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert upgrade.torch_index(full) is None


def test_yaml_is_a_declared_dependency():
    """configs/*.yaml читаются yaml: без него выборы по наборам молча пропадали (CI на Linux)."""
    text = open(os.path.join(ROOT, "requirements-analysis.txt"), encoding="utf-8").read().lower()
    assert "pyyaml" in text
