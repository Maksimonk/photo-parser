"""Одноразовые профили общего браузера в $TMPDIR: после SIGKILL убираются при следующем старте."""

from __future__ import annotations

import os
import subprocess
import sys
import time

from parser import shared_browser
from parser.shared_browser import TEMP_PROFILE_PREFIX, cleanup_stale_profiles


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _make(tmp_path, name: str, *, lock_pid=None, age: float = 0.0) -> str:
    path = tmp_path / name
    path.mkdir()
    (path / "Default").mkdir()
    if lock_pid is not None:
        os.symlink(f"myhost-{lock_pid}", path / "SingletonLock")
    if age:
        old = time.time() - age
        os.utime(path, (old, old))
    return str(path)


def test_dead_owner_profiles_removed_live_and_foreign_kept(tmp_path):
    dead = _dead_pid()
    gone_new = _make(tmp_path, f"{TEMP_PROFILE_PREFIX}{dead}-abc")
    gone_old = _make(tmp_path, f"{TEMP_PROFILE_PREFIX}xyz123", lock_pid=dead)
    mine = _make(tmp_path, f"{TEMP_PROFILE_PREFIX}{os.getpid()}-def")
    alive_old = _make(tmp_path, f"{TEMP_PROFILE_PREFIX}qwe", lock_pid=os.getpid())
    unknown_young = _make(tmp_path, f"{TEMP_PROFILE_PREFIX}young")
    unknown_old = _make(tmp_path, f"{TEMP_PROFILE_PREFIX}ancient", age=3 * 86400)
    foreign = _make(tmp_path, f"other-tool-{dead}-x")
    assert cleanup_stale_profiles(str(tmp_path)) == 3
    for path in (gone_new, gone_old, unknown_old):
        assert not os.path.exists(path)
    for path in (mine, alive_old, unknown_young, foreign):
        assert os.path.isdir(path)


def test_new_profile_name_carries_pid(tmp_path, monkeypatch):
    monkeypatch.setattr(shared_browser.tempfile, "tempdir", str(tmp_path))
    host = shared_browser.SharedBrowserHost.__new__(shared_browser.SharedBrowserHost)
    host.profile_dir = ""
    host.temp_dir = ""

    def boom(**_kw):
        assert os.path.basename(host.temp_dir).startswith(f"{TEMP_PROFILE_PREFIX}{os.getpid()}-")
        raise RuntimeError("браузер не нужен")

    monkeypatch.setattr("parser.browser.browser_session", boom)
    for attr, value in (("headed", False), ("slow_mo", 0), ("device_scale_factor", 1), ("channel", None),
                        ("profile_directory", None)):
        setattr(host, attr, value)
    try:
        host.open()
    except RuntimeError:
        pass
    assert host.temp_dir == "" and not os.listdir(tmp_path)  # при сбое старта — убран сразу


def test_headless_board_prints_progress_every_few_minutes(monkeypatch, capsys):
    calls: list = []

    class FakePage:
        context = type("C", (), {"pages": []})()

        def evaluate(self, *_a):
            calls.append("evaluate")

    host = shared_browser.SharedBrowserHost.__new__(shared_browser.SharedBrowserHost)
    host.page, host._closed, host.headed = FakePage(), False, False
    host.first_run, host.started, host._board_at = 0, time.time(), 0.0
    clock = [1000.0]
    monkeypatch.setattr(shared_browser.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(shared_browser, "board_stats", lambda *_a: calls.append("stats") or {
        "ok": True, "parsed": 5, "failed": 1, "saved": 40, "queue": 9, "elapsed": 600})
    host.refresh_board(force=True)
    host.refresh_board()
    clock[0] += 10
    host.refresh_board()  # 10 с — рано
    clock[0] += shared_browser.HEADLESS_PROGRESS_SECONDS
    host.refresh_board()
    assert calls == ["stats", "stats"]
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "Прогресс" in ln]
    assert len(lines) == 2 and "фото 40" in lines[0] and "10 мин" in lines[0]
