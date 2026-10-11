"""Два пробела в терминале — закончить после текущей страницы."""

from __future__ import annotations

import os
import select
import sys
import threading
import time
from contextlib import contextmanager
from typing import Iterator, Optional

from .activity import log as activity_log

HINT = "два пробела в этом терминале — закончить после текущей страницы"

_active: Optional["PageStop"] = None


@contextmanager
def pause_keys() -> Iterator[None]:
    """На время input() / капчи вернуть обычный терминал и приостановить сторож страницы."""
    from .watchdog import pause_active, resume_active

    stop = _active
    if stop is not None:
        stop.suspend()
    pause_active()
    try:
        yield
    finally:
        resume_active()
        if stop is not None:
            stop.resume()


class PageStop:
    """Слушает stdin в фоне. Два пробела подряд → ``requested``."""

    def __init__(self) -> None:
        self.requested = False
        self._spaces = 0
        self._alive = False
        self._suspended = False
        self._thread: Optional[threading.Thread] = None
        self._orig = None
        self._fd: Optional[int] = None
        self._enabled = False

    def __enter__(self) -> "PageStop":
        global _active
        _active = self
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return self
        from .interactive import can_ask

        if not can_ask():
            print(f"[*] Стоп после страницы: {HINT} (нет TTY — выключено)")
            return self
        try:
            import termios
            import tty
        except ImportError:
            print(f"[*] Стоп после страницы: {HINT} (терминал не умеет)")
            return self
        self._fd = sys.stdin.fileno()
        try:
            self._orig = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        except Exception:  # noqa: BLE001
            self._orig = None
            print(f"[*] Стоп после страницы: {HINT} (не удалось переключить ввод)")
            return self
        self._enabled = True
        self._alive = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"[*] {HINT[0].upper()}{HINT[1:]}")
        return self

    def __exit__(self, *exc: object) -> None:
        global _active
        self._alive = False
        self._restore()
        if _active is self:
            _active = None

    def feed(self, text: str) -> None:
        """Для тестов: те же правила, что у клавиатуры."""
        for ch in text:
            self._on_char(ch)

    def clear(self) -> None:
        self.requested = False
        self._spaces = 0

    def suspend(self) -> None:
        self._suspended = True
        self._restore()

    def resume(self) -> None:
        if not self._enabled or self._fd is None:
            self._suspended = False
            return
        try:
            import tty

            tty.setcbreak(self._fd)
        except Exception:  # noqa: BLE001
            pass
        self._suspended = False

    def ask(self) -> bool:
        """Спросить, остановить ли прогон. ``n`` — сбросить флаг и продолжить."""
        self.suspend()
        try:
            from .interactive import can_ask

            if not can_ask():
                print("[*] Нет TTY — прогон не останавливаю")
                self.clear()
                return False
            print("прекратить парсинг? y/n")
            try:
                answer = input("> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                self.clear()
                return False
            if answer in ("y", "yes", "д", "да"):
                activity_log("run_abort_yes", "stdin", "стоп после страницы", level="warn")
                return True
            self.clear()
            print("[*] Продолжаю")
            activity_log("run_abort_no", "stdin", "стоп отменён")
            return False
        finally:
            self.resume()

    def _restore(self) -> None:
        if self._orig is None or self._fd is None:
            return
        try:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._orig)
        except Exception:  # noqa: BLE001
            pass

    def _on_char(self, ch: str) -> None:
        if ch == " ":
            self._spaces += 1
            if self._spaces >= 2 and not self.requested:
                self.requested = True
                print(
                    "\n[*] Два пробела: доделываю эту страницу, потом спрошу, "
                    "остановить ли прогон"
                )
                activity_log("stop_after_page", "stdin", "два пробела")
            return
        self._spaces = 0

    def _loop(self) -> None:
        while self._alive:
            if self._suspended or self._fd is None:
                time.sleep(0.1)
                continue
            try:
                ready, _, _ = select.select([self._fd], [], [], 0.2)
            except (OSError, ValueError):
                time.sleep(0.2)
                continue
            if not ready:
                continue
            try:
                data = os.read(self._fd, 16)
            except OSError:
                continue
            for byte in data:
                if byte < 128:
                    self._on_char(chr(byte))
