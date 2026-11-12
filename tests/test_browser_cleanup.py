"""После любой остановки сбора не остаётся ни одного Chromium (D-079).

Жалоба владельца: «при прерывании парсинга в несколько браузеров через дашборд не происходит закрытия
Chrome for Testing». Причина — Playwright запускает Chromium лидером своей группы процессов, и
«Прервать» (SIGKILL группы задачи) до него не доходит. Проверяются: мягкая остановка (SIGTERM),
«Прервать» (SIGKILL всей группы, как дашборд) и SIGKILL одного координатора.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import pytest

from e2e_support import ROOT, use_local_browsers

pytestmark = pytest.mark.browser


def _browsers() -> set[tuple[int, str]]:
    from parser.browser_guard import is_browser_name, process_table

    return {(p.pid, p.start) for p in process_table() if is_browser_name(p.name)}


def _start(site, tmp_path, mode: str):
    use_local_browsers()
    data = tmp_path / "data"
    env = dict(os.environ, PHOTO_PARSER_DATA_DIR=str(data), PHOTO_PARSER_DASHBOARD="0",
               PHOTO_PARSER_ENV=str(tmp_path / "absent.env"), PHOTO_PARSER_MIN_DOMAIN_DELAY="0",
               PHOTO_PARSER_ANALYSIS_MODE="manual")
    cmd = [sys.executable, "-m", "scraper", "run", site.url("/fan/index.html"), "--whole-site", "--workers", "3",
           "--mode", mode, "--per-site", "3", "--headless"]
    log = open(tmp_path / f"run-{mode}.log", "w")
    # своя сессия — как посредник задачи дашборда: «Прервать» убивает её группу
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)


def _wait_browsers(before: set, timeout: float = 90.0) -> set:
    end = time.time() + timeout
    while time.time() < end:
        new = _browsers() - before
        if new:
            return new
        time.sleep(0.5)
    pytest.fail("браузер так и не запустился")


def _wait_gone(started: set, timeout: float = 30.0) -> set:
    end = time.time() + timeout
    left = started
    while time.time() < end:
        left = started & _browsers()
        if not left:
            return set()
        time.sleep(0.5)
    return left


@pytest.mark.parametrize("mode", ["tabs", "windows"])
@pytest.mark.parametrize("how", ["sigterm", "killpg", "kill_coordinator"])
def test_no_browser_survives_stop(site, chromium, tmp_path, mode, how):
    before = _browsers()
    proc = _start(site, tmp_path, mode)
    try:
        started = _wait_browsers(before)
        time.sleep(3)  # вкладки/окна открыли страницы
        started |= _browsers() - before
        if how == "sigterm":
            proc.send_signal(signal.SIGTERM)
        elif how == "killpg":
            os.killpg(proc.pid, signal.SIGKILL)  # «Прервать» в дашборде
        else:
            proc.kill()  # умер только координатор (kill -9)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            pytest.fail("сбор не остановился за 2 минуты")
        if how == "kill_coordinator":
            # воркеры замечают, что координатора нет, дособирают страницу и выходят
            time.sleep(1)
        left = _wait_gone(started, timeout=60 if how == "kill_coordinator" else 30)
        assert not left, f"после {how} ({mode}) остались браузеры: {sorted(left)}\n" + \
            (tmp_path / f"run-{mode}.log").read_text()[-2000:]
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
