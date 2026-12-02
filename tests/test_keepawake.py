"""Запрет сна на время сбора (D-087): macOS — caffeinate, Ubuntu — systemd-inhibit, привязка к pid."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import pytest

from parser import keepawake


def test_commands_for_mac_and_ubuntu(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    assert keepawake.command(123, "darwin") == ["/usr/bin/caffeinate", "-i", "-s", "-w", "123"]
    linux = keepawake.command(123, "linux")
    assert linux[0] == "/usr/bin/systemd-inhibit" and "--what=sleep:idle:handle-lid-switch" in linux
    assert "--mode=block" in linux and linux[-4:] == ["/usr/bin/tail", "--pid=123", "-f", "/dev/null"]
    assert "--what=sleep:idle" in keepawake.command(123, "linux", lid=False)
    assert keepawake.command(123, "win32") is None


def test_disabled_by_env_and_setting(monkeypatch, dataset):
    monkeypatch.setenv("PHOTO_PARSER_KEEP_AWAKE", "0")
    assert keepawake.start(log=lambda _m: None) is None
    monkeypatch.setenv("PHOTO_PARSER_KEEP_AWAKE", "1")
    from parser.settings import load_settings, save_settings

    st = load_settings()
    st.prevent_sleep = False
    save_settings(st)
    assert keepawake.enabled()  # блокировку экрана ещё держит
    st.prevent_lock = False
    save_settings(st)
    assert not keepawake.enabled()


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("caffeinate"), reason="только macOS")
def test_caffeinate_lives_with_the_watched_process(monkeypatch, dataset):
    monkeypatch.setenv("PHOTO_PARSER_KEEP_AWAKE", "1")
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        proc = keepawake.start(victim.pid, log=lambda _m: None)
        assert proc is not None and proc.poll() is None
        victim.kill()  # процесс сбора умер — запрет снимается сам
        victim.wait()
        deadline = time.time() + 10
        while proc.poll() is None and time.time() < deadline:
            time.sleep(0.2)
        assert proc.poll() is not None
    finally:
        if victim.poll() is None:
            victim.kill()
        keepawake.stop(locals().get("proc"))
    assert os.getpid()  # сам тест жив


def test_windows_uses_execution_state_and_releases_it(monkeypatch, dataset):
    monkeypatch.setenv("PHOTO_PARSER_KEEP_AWAKE", "1")
    calls = []

    class Kernel32:
        def SetThreadExecutionState(self, flags):  # noqa: N802 — имя функции WinAPI
            calls.append(flags)
            return 0x80000000

    awake = keepawake._start_windows(lambda _m: None, Kernel32())
    assert calls == [keepawake.ES_CONTINUOUS | keepawake.ES_SYSTEM_REQUIRED] and awake.poll() is None
    keepawake.stop(awake)
    assert calls[-1] == keepawake.ES_CONTINUOUS and awake.poll() == 0
    keepawake.stop(awake)  # повторно — ничего
    assert len(calls) == 2
    assert keepawake.command(1, "win32") is None  # отдельной команды нет — запрет из процесса


def test_lock_prevention_is_separate_and_on_by_default(monkeypatch, dataset):
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    assert keepawake.commands(7, "darwin") == [["/usr/bin/caffeinate", "-i", "-s", "-d", "-w", "7"]]
    assert keepawake.commands(7, "darwin", sleep=False) == [["/usr/bin/caffeinate", "-d", "-w", "7"]]
    assert keepawake.commands(7, "darwin", sleep=False, lock=False) == []
    gnome = keepawake.commands(7, "linux", gnome=True)
    assert gnome[0][1] == "--what=sleep:idle:handle-lid-switch"
    assert gnome[1][:3] == ["/usr/bin/gnome-session-inhibit", "--inhibit", "idle"] and gnome[1][-3:] == [
        "--pid=7", "-f", "/dev/null"]
    plain = keepawake.commands(7, "linux", sleep=False, gnome=False)  # не GNOME — блокировку держит logind idle
    assert len(plain) == 1 and plain[0][1] == "--what=idle"
    monkeypatch.setenv("PHOTO_PARSER_KEEP_AWAKE", "1")
    assert keepawake.wanted() == (True, True)  # по умолчанию — оба
    from parser.settings import load_settings, save_settings

    st = load_settings()
    st.prevent_lock = False
    save_settings(st)
    assert keepawake.wanted() == (True, False)


def test_windows_display_required_for_lock(monkeypatch):
    calls = []

    class Kernel32:
        def SetThreadExecutionState(self, flags):  # noqa: N802
            calls.append(flags)
            return 1

    keepawake._start_windows(lambda _m: None, Kernel32(), sleep=True, lock=True)
    assert calls == [keepawake.ES_CONTINUOUS | keepawake.ES_SYSTEM_REQUIRED | keepawake.ES_DISPLAY_REQUIRED]
