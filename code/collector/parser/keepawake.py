"""Пока идёт сбор — без сна и без блокировки экрана (D-087, D-090): macOS, Ubuntu, Windows.

Владелец: «ноутбук уходил в сон, вкладки зависали»; «на макбуке слетало при блокировке и не возвращалось».
Журнал сбора показал, почему блокировка вредна: после неё macOS перестаёт отрисовывать окно браузера —
«Прокруток: 240, картинок: 1292, высота: 0px», 10 минут прокрутки без единой картинки, затем «Браузер
упал… перезапуск 5/5» и «Прогон остановлен (browser_crashed)». Прокрутка и клики идут внутрь браузера
(Playwright), но ленте нужна отрисовка, а у спящего экрана её нет.

Две настройки сбора «да / нет», обе по умолчанию **да** и действуют **только пока идёт сбор**:

* ``prevent_sleep`` — не засыпать;
* ``prevent_lock`` — экран не гаснет и не блокируется сам по бездействию.

Системные настройки не меняются — рядом с процессом сбора живёт временный «запрет», привязанный к его pid:
сбор кончился или процесс убит (даже ``kill -9``) — запрет снимается, и компьютер снова засыпает и
блокируется по своим прежним настройкам. Восстанавливать нечего: ничего не перезаписывалось.

* macOS — ``caffeinate -w <pid>``: ``-i`` (сон по бездействию) и ``-s`` (сон на питании от сети) —
  без сна; ``-d`` — экран не гаснет, поэтому заставка и автоблокировка не включаются.
* Ubuntu — ``systemd-inhibit --what=sleep:idle:handle-lid-switch`` (без сна, в том числе по крышке);
  блокировка — ``gnome-session-inhibit --inhibit idle`` в сеансе GNOME (иначе ``systemd-inhibit idle``).
  Оба — над ``tail --pid=<pid> -f /dev/null``: умер сбор — умер и запрет.
* Windows — ``SetThreadExecutionState``: ``ES_SYSTEM_REQUIRED`` (без сна), ``ES_DISPLAY_REQUIRED`` (экран
  не гаснет, заставка с блокировкой не включается); снимается с концом процесса.

Не отменяется: блокировка вручную (Ctrl+Cmd+Q, Win+L) и закрытая крышка Mac без внешнего монитора — их
решает система. ``PHOTO_PARSER_KEEP_AWAKE=0`` — выключить всё (тесты).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import Iterator, Optional

WHY = "photo-parser: идёт сбор фото"


def wanted() -> tuple[bool, bool]:
    """(не засыпать, не блокировать экран) — по настройкам сбора; по умолчанию оба да."""
    if os.environ.get("PHOTO_PARSER_KEEP_AWAKE", "1") == "0":
        return False, False
    try:
        from .settings import load_settings

        st = load_settings()
        return st.prevent_sleep is not False, getattr(st, "prevent_lock", None) is not False
    except Exception:  # noqa: BLE001 — настройки не читаются: по умолчанию оба
        return True, True


def enabled() -> bool:
    return any(wanted())


def _tool(name: str) -> Optional[str]:
    path = shutil.which(name)
    if path:
        return path
    fallback = f"/usr/bin/{name}"
    return fallback if os.path.exists(fallback) else None


def commands(pid: int, platform: Optional[str] = None, *, sleep: bool = True, lock: bool = True,
             lid: bool = True, gnome: Optional[bool] = None) -> list[list[str]]:
    """Команды запретов, привязанные к ``pid``; пусто — на этой системе нечем (или ничего не нужно)."""
    platform = platform or sys.platform
    if platform == "darwin":
        tool = _tool("caffeinate")
        flags = (["-i", "-s"] if sleep else []) + (["-d"] if lock else [])
        return [[tool, *flags, "-w", str(pid)]] if tool and flags else []
    if platform.startswith("linux"):
        tail = _tool("tail")
        if not tail:
            return []
        watch = [tail, f"--pid={pid}", "-f", "/dev/null"]
        out: list[list[str]] = []
        inhibit = _tool("systemd-inhibit")
        what = []
        if sleep:
            what += ["sleep", "idle", "handle-lid-switch"] if lid else ["sleep", "idle"]
        gnome_tool = _tool("gnome-session-inhibit")
        in_gnome = gnome if gnome is not None else bool(gnome_tool and os.environ.get("DBUS_SESSION_BUS_ADDRESS"))
        if lock and not (gnome_tool and in_gnome) and "idle" not in what:
            what.append("idle")
        if inhibit and what:
            out.append([inhibit, f"--what={':'.join(what)}", "--who=photo-parser", f"--why={WHY}", "--mode=block",
                        *watch])
        if lock and gnome_tool and in_gnome:
            out.append([gnome_tool, "--inhibit", "idle", "--reason", WHY, *watch])
        return out
    return []


def command(pid: int, platform: Optional[str] = None, *, lid: bool = True) -> Optional[list[str]]:
    """Прежний вид (D-087): одна команда запрета сна; None — нечем."""
    got = commands(pid, platform, sleep=True, lock=False, lid=lid)
    return got[0] if got else None


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


class _WindowsAwake:
    """Запрет Windows для этого процесса (``SetThreadExecutionState``); ``terminate`` — снять."""

    def __init__(self, kernel32):
        self.kernel32 = kernel32
        self._alive = True

    def poll(self) -> Optional[int]:
        return None if self._alive else 0

    def terminate(self) -> None:
        if self._alive:
            self.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
            self._alive = False

    def wait(self, timeout: Optional[float] = None) -> int:
        return 0


def _what_text(sleep: bool, lock: bool) -> str:
    return ("Компьютер не уснёт и экран не заблокируется сам, пока идёт сбор" if sleep and lock
            else "Компьютер не уснёт, пока идёт сбор (экран гаснет и блокируется как обычно)" if sleep
            else "Экран не заблокируется сам, пока идёт сбор")


def _start_windows(log, kernel32=None, *, sleep: bool = True, lock: bool = False) -> Optional[_WindowsAwake]:
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if sleep else 0) | (ES_DISPLAY_REQUIRED if lock else 0)
    try:
        if kernel32 is None:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        ok = kernel32.SetThreadExecutionState(flags)
    except Exception as exc:  # noqa: BLE001
        log(f"[*] Запрет сна и блокировки не запустился ({exc}) — сбор идёт без него")
        return None
    if not ok:
        log("[*] Запрет сна и блокировки система не дала — сбор идёт без него")
        return None
    log(f"[*] {_what_text(sleep, lock)}; после сбора — как в настройках системы")
    return _WindowsAwake(kernel32)


class _Group:
    """Несколько запретов как один (Ubuntu: сон и блокировка — разными программами)."""

    def __init__(self, procs: list[subprocess.Popen]):
        self.procs = procs

    def poll(self) -> Optional[int]:
        return None if any(p.poll() is None for p in self.procs) else 0

    def terminate(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.terminate()

    def wait(self, timeout: Optional[float] = None) -> int:
        for p in self.procs:
            try:
                p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()
        return 0


def _spawn(cmd: list[str]) -> Optional[subprocess.Popen]:
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True, close_fds=True)
    except OSError:
        return None
    time.sleep(0.3)
    return proc if proc.poll() is None else None


def start(pid: Optional[int] = None, *, log=print, platform: Optional[str] = None):
    """Запустить запреты для ``pid`` (по умолчанию — этот процесс). None — не вышло / выключено."""
    sleep, lock = wanted()
    if not (sleep or lock):
        return None
    if (platform or sys.platform) == "win32":
        return _start_windows(log, sleep=sleep, lock=lock)  # только для своего процесса: так устроено в Windows
    pid = pid or os.getpid()
    cmds = commands(pid, platform, sleep=sleep, lock=lock)
    if not cmds:
        log("[*] Запрет сна и блокировки: на этой системе нечем (нет caffeinate / systemd-inhibit) — следите, "
            "чтобы компьютер не уснул во время сбора")
        return None
    procs = []
    for cmd in cmds:
        proc = _spawn(cmd)
        if proc is None and "handle-lid-switch" in " ".join(cmd):
            # logind не разрешил запрет по крышке (служба без сеанса) — без крышки
            proc = _spawn([c.replace(":handle-lid-switch", "") for c in cmd])
        if proc is not None:
            procs.append(proc)
    if not procs:
        log("[*] Запрет сна и блокировки система не дала — сбор идёт без него")
        return None
    log(f"[*] {_what_text(sleep, lock)}; после сбора — как в настройках системы")
    return procs[0] if len(procs) == 1 else _Group(procs)


def stop(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:  # noqa: BLE001 — сам уйдёт вместе с процессом сбора (привязан к pid)
        pass


@contextmanager
def keep_awake(*, log=print) -> Iterator[object]:
    proc = start(log=log)
    try:
        yield proc
    finally:
        stop(proc)


__all__ = ["commands", "command", "wanted", "enabled", "start", "stop", "keep_awake"]
