"""Посредник задач «Управления» (task_runner.py): остановка «сразу», итог после чужого сигнала, обрезка журнала."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from parser.dashboard import task_runner

RUNNER = task_runner.__file__
TASK = "20261204-120000-abcdef"

# шаг считает SIGTERM: первый — «отметка» (как сбор, D-079), выход — только после второго или через 5 с
COUNTER = (
    "import signal, sys, time\n"
    "n = [0]\n"
    "def h(*_):\n"
    "    n[0] += 1\n"
    "    print('SIG' + 'TERM', n[0], flush=True)\n"
    "    if n[0] >= 2: sys.exit(0)\n"
    "signal.signal(signal.SIGTERM, h)\n"
    "print('RE' + 'ADY', flush=True)\n"
    "end = time.time() + 5\n"
    "while time.time() < end: time.sleep(0.05)\n"
)


def _start(tmp_path, step: list[str], **extra) -> subprocess.Popen:
    state = {"id": TASK, "steps": [step], "status": "starting", "started_at": time.time(), **extra}
    (tmp_path / f"{TASK}.json").write_text(json.dumps(state), encoding="utf-8")
    return subprocess.Popen([sys.executable, RUNNER, str(tmp_path), TASK])


def _wait_log(tmp_path, text: str, timeout: float = 10.0) -> str:
    deadline = time.time() + timeout
    log = ""
    while time.time() < deadline:
        try:
            log = (tmp_path / f"{TASK}.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            log = ""
        if text in log:
            return log
        time.sleep(0.05)
    raise AssertionError(f"нет «{text}» в журнале: {log!r}")


def _state(tmp_path) -> dict:
    return json.loads((tmp_path / f"{TASK}.json").read_text(encoding="utf-8"))


@pytest.mark.skipif(sys.platform == "win32", reason="сигналы POSIX")
def test_stop_now_sends_second_sigterm_to_collector_step(tmp_path):
    """«Остановить сразу» у задачи сбора: шаг получает два SIGTERM (как scraper stop --now), а не один."""
    runner = _start(tmp_path, [sys.executable, "-c", COUNTER], soft_stop="collector")
    _wait_log(tmp_path, "READY")
    (tmp_path / f"{TASK}.stop").write_text(json.dumps({"mode": "now", "at": time.time()}), encoding="utf-8")
    runner.send_signal(signal.SIGTERM)
    assert runner.wait(timeout=10) == 0
    log = _wait_log(tmp_path, "SIGTERM 2")
    state = _state(tmp_path)
    assert state["status"] == "stopped" and state["exit_code"] == 0
    assert state["seconds"] < 4, log  # не ждал 5 с конца «страницы»


@pytest.mark.skipif(sys.platform == "win32", reason="сигналы POSIX")
def test_soft_stop_sends_one_sigterm(tmp_path):
    runner = _start(tmp_path, [sys.executable, "-c", COUNTER], soft_stop="collector")
    _wait_log(tmp_path, "READY")
    (tmp_path / f"{TASK}.stop").write_text(json.dumps({"mode": "soft", "at": time.time()}), encoding="utf-8")
    runner.send_signal(signal.SIGTERM)
    assert runner.wait(timeout=15) == 0
    log = _wait_log(tmp_path, "SIGTERM 1")
    assert "SIGTERM 2" not in log
    assert _state(tmp_path)["status"] == "stopped"


@pytest.mark.skipif(sys.platform == "win32", reason="сигналы POSIX")
def test_step_killed_from_outside_is_interrupted_not_failed(tmp_path):
    code = "import os, signal, time; print('RE' + 'ADY', flush=True); time.sleep(0.2); os.kill(os.getpid(), signal.SIGKILL)"
    runner = _start(tmp_path, [sys.executable, "-c", code])
    assert runner.wait(timeout=10) == 0
    state = _state(tmp_path)
    assert state["status"] == "interrupted" and state["exit_code"] == -signal.SIGKILL
    assert "SIGKILL извне" in _wait_log(tmp_path, "извне")


def test_trim_log_keeps_tail_and_appenders_continue(tmp_path):
    path = tmp_path / "x.log"
    writer = open(path, "ab", buffering=0)  # как шаг задачи: O_APPEND
    for i in range(2000):
        writer.write(f"строка {i:05d}\n".encode())
    size = os.path.getsize(path)
    assert task_runner.trim_log(str(path), limit=size - 1, keep=1000)
    writer.write(b"after trim\n")
    writer.close()
    text = path.read_text(encoding="utf-8")
    assert text.startswith("── [журнал обрезан")
    assert "строка 01999" in text and "строка 00000" not in text
    assert text.endswith("строка 01999\nafter trim\n")  # дописанное после обрезки — в новый конец, без дыр
    assert os.path.getsize(path) < 1300
    assert not task_runner.trim_log(str(path), limit=10**9)


def test_env_file_loaded_and_removed(tmp_path, monkeypatch):
    env_path = tmp_path / "t.env.json"
    env_path.write_text(json.dumps({"PP_TEST_ENV": "1", "bad=key": "x", "PP_NUM": 5}), encoding="utf-8")
    monkeypatch.delenv("PP_TEST_ENV", raising=False)
    task_runner._load_env_file(str(env_path))
    assert os.environ.pop("PP_TEST_ENV") == "1"
    assert "PP_NUM" not in os.environ
    assert not env_path.exists()
