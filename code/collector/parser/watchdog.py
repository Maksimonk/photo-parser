"""Сторож страницы: зависший рендерер не должен вешать ночной прогон.

Вызовы Playwright (``evaluate``, ``count``, ``title``) не имеют таймаута: страница с
бесконечным JS-циклом блокирует процесс навсегда. Сторож — фоновый поток с дедлайном
на страницу. По истечении он убивает процессы Chromium, **запущенные этим же
процессом** (потомки нашего PID), — висящий вызов Playwright тут же падает с
«Target closed», обход превращает это в ``BrowserCrashed`` и перезапускает браузер.

Чужие браузеры не трогаем никогда: только потомки текущего процесса, и только
с именем chrome/chromium/headless_shell. Подключение по CDP к вашему Chrome
(не наш потомок) сторожем не убивается. На время вопросов в терминале
(``stopkey.pause_keys``) сторож приостанавливается.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from typing import Callable, Optional

from .activity import log as activity_log

_BROWSER_NAMES = ("chrome", "chromium", "headless_shell", "msedge")


def _process_table() -> list[tuple[int, int, str]]:
    """(pid, ppid, имя) всех процессов через ``ps`` (macOS и Linux)."""
    try:
        out = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid=,comm="],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except Exception:  # noqa: BLE001
        return []
    rows: list[tuple[int, int, str]] = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
        except ValueError:
            continue
    return rows


def browser_descendants(root_pid: Optional[int] = None) -> list[int]:
    """PID процессов браузера среди потомков ``root_pid`` (по умолчанию — нас)."""
    root = root_pid or os.getpid()
    table = _process_table()
    children: dict[int, list[int]] = {}
    names: dict[int, str] = {}
    for pid, ppid, comm in table:
        children.setdefault(ppid, []).append(pid)
        names[pid] = os.path.basename(comm).lower()
    found: list[int] = []
    stack = list(children.get(root, ()))
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        if any(marker in names.get(pid, "") for marker in _BROWSER_NAMES):
            found.append(pid)
        stack.extend(children.get(pid, ()))
    return found


def browser_rss_mb(root_pid: Optional[int] = None) -> float:
    """Суммарная память (RSS, МБ) наших процессов браузера — для метрик прогона."""
    pids = set(browser_descendants(root_pid))
    if not pids:
        return 0.0
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,rss="], capture_output=True,
                             text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return 0.0
    total_kb = 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
            try:
                total_kb += int(parts[1])
            except ValueError:
                continue
    return round(total_kb / 1024.0, 1)


def kill_browser_processes(root_pid: Optional[int] = None) -> int:
    """SIGKILL всем нашим процессам браузера. Возвращает, скольким отправили."""
    killed = 0
    for pid in browser_descendants(root_pid):
        try:
            os.kill(pid, signal.SIGKILL)
            killed += 1
        except (ProcessLookupError, PermissionError):
            continue
    return killed


def kill_own_driver() -> int:
    """SIGKILL своим драйверам Playwright (node — прямые потомки этого процесса).

    Для вкладки общего браузера (D-079): соединение рвётся, висящий вызов падает, браузер цел.
    """
    killed = 0
    me = os.getpid()
    for pid, ppid, comm in _process_table():
        if ppid == me and os.path.basename(comm).lower().startswith("node"):
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except (ProcessLookupError, PermissionError):
                continue
    return killed


class PageWatchdog:
    """``arm(url)`` перед страницей, ``disarm()`` после; поток проверяет дедлайн раз в секунду."""

    def __init__(
        self,
        deadline_seconds: float,
        *,
        on_fire: Optional[Callable[[str], None]] = None,
        tick: float = 1.0,
    ):
        self.deadline_seconds = max(1.0, float(deadline_seconds))
        self.on_fire = on_fire or self._default_fire
        self.tick = tick
        self.fired = 0
        self._label: Optional[str] = None
        self._deadline: Optional[float] = None
        self._paused_at: Optional[float] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="page-watchdog", daemon=True)

    def start(self) -> "PageWatchdog":
        global _active
        self._thread.start()
        _active = self
        return self

    def stop(self) -> None:
        global _active
        self._stop.set()
        if _active is self:
            _active = None

    def arm(self, label: str, seconds: Optional[float] = None) -> None:
        with self._lock:
            self._label = label
            self._deadline = time.monotonic() + (seconds or self.deadline_seconds)
            self._paused_at = None

    def disarm(self) -> None:
        with self._lock:
            self._label = None
            self._deadline = None
            self._paused_at = None

    def pause(self) -> None:
        with self._lock:
            if self._deadline is not None and self._paused_at is None:
                self._paused_at = time.monotonic()

    def resume(self) -> None:
        with self._lock:
            if self._deadline is not None and self._paused_at is not None:
                # время, пока человек думал над вопросом, не считается
                self._deadline += time.monotonic() - self._paused_at
            self._paused_at = None

    def _loop(self) -> None:
        while not self._stop.wait(self.tick):
            with self._lock:
                expired = (
                    self._deadline is not None
                    and self._paused_at is None
                    and time.monotonic() >= self._deadline
                )
                label = self._label
                if expired:
                    self._deadline = None
            if expired:
                self.fired += 1
                try:
                    self.on_fire(label or "")
                except Exception:  # noqa: BLE001 — сторож не должен падать
                    pass

    @staticmethod
    def _default_fire(label: str) -> None:
        from .manual_close import note_own_close

        note_own_close()  # браузер гасит сам сбор — не ручное закрытие (D-121)
        killed = kill_browser_processes()
        print(f"\n[!] Сторож: страница не уложилась в дедлайн — перезапускаю браузер ({label})")
        activity_log("watchdog_fire", label, f"killed={killed}", level="error")

    def __enter__(self) -> "PageWatchdog":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


_active: Optional[PageWatchdog] = None


def pause_active() -> None:
    """Для ``stopkey.pause_keys``: человек отвечает на вопрос — сторож ждёт."""
    if _active is not None:
        _active.pause()


def resume_active() -> None:
    if _active is not None:
        _active.resume()
