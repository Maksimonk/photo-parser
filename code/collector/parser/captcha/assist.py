"""Пауза на капче: то же окно (headed) или отдельное окно (headless)."""

from __future__ import annotations

import select
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional

from ..activity import log as activity_log
from ..stopkey import pause_keys
from .detect import page_captcha_reason

DEFAULT_TIMEOUT_SECONDS = 300


@dataclass
class CaptchaSession:
    playwright: Any
    headed: bool
    channel: str = "chromium"
    # режим «вкладки» (D-079): flock-файл «чья капча сейчас впереди» на весь общий браузер
    front_lock: Optional[str] = None


_session: Optional[CaptchaSession] = None
# выводить ли окно браузера вперёд при капче (настройка captcha_bring_to_front, по умолчанию нет):
# владелец — «страница появлялась поверх всего», окна сбора не всплывают никогда; капча ждёт вас
# в окне браузера там, где оно есть, без отдельного окна (в режиме без окна — домен в карантин)
_raise_window = False


def set_raise_window(value: bool) -> None:
    global _raise_window
    _raise_window = bool(value)


def bind_session(*, playwright: Any, headed: bool, channel: str = "chromium",
                 front_lock: Optional[str] = None) -> None:
    global _session
    _session = CaptchaSession(playwright=playwright, headed=headed, channel=channel or "chromium",
                              front_lock=front_lock)


class FrontTurn:
    """Очередь капч в общем браузере: впереди одна вкладка, остальные ждут, не отнимая фокус.

    Без неё две вкладки с капчей перетягивали бы окно друг у друга (каждая — ``bring_to_front``),
    а вкладка, ушедшая назад, ждала бы человека, которого не видно.
    """

    def __init__(self, path: Optional[str]):
        self.path = path
        self._fh = None
        self._said = False

    @property
    def held(self) -> bool:
        return self.path is None or self._fh is not None

    def take(self, page) -> bool:
        """True — вкладка впереди (взяли очередь сейчас или раньше)."""
        if self.held:
            return True
        try:
            import fcntl

            fh = open(self.path, "a+", encoding="utf-8")  # noqa: SIM115 — держим до release
        except (ImportError, OSError):
            self.path = None
            _front(page)
            return True
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            if not self._said:
                self._said = True
                print("[*] Капча и в другой вкладке — эта подождёт, пока вы пройдёте ту")
            return False
        self._fh = fh
        _front(page)
        return True

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is not None:
            try:
                fh.close()  # закрытие снимает flock
            except OSError:
                pass


def _front(page) -> None:
    if not _raise_window:
        return  # вкладка становится первой в очереди капч, но окно поверх других программ не выходит
    try:
        page.bring_to_front()
    except Exception:  # noqa: BLE001
        pass


def unbind_session() -> None:
    global _session
    _session = None


def _stdin_has_line(timeout: float = 0.0) -> bool:
    from ..interactive import can_ask, pipe_input

    if not (can_ask() or pipe_input()):
        return False
    try:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
    except (OSError, ValueError):
        return False
    return bool(ready)


def _consume_enter() -> None:
    try:
        sys.stdin.readline()
    except Exception:  # noqa: BLE001
        pass


def wait_for_captcha_clear(page, *, timeout_seconds: Optional[int],
                           turn: Optional[FrontTurn] = None) -> str:
    """Ждать, пока капча пропадёт, или Enter. Возвращает solved/enter/timeout/stop.

    ``turn`` — режим «вкладки»: время ожидания идёт, только пока вкладка впереди.
    ``stop`` — просили остановить сбор (``stopflag``): дальше не ждём.
    """
    from .. import stopflag

    deadline = None
    print("[!] Похоже на капчу. Пройдите её в окне браузера.")
    print("[!] Enter в терминале — продолжить сразу; иначе жду, пока капча исчезнет.")
    while True:
        if stopflag.requested():
            print("[*] Ожидание капчи прервано: просили остановиться")
            return "stop"
        if not page_captcha_reason(page):
            print("[+] Капча, похоже, пройдена")
            return "solved"
        if turn is not None and not turn.take(page):
            try:
                page.wait_for_timeout(1000)
            except Exception:  # noqa: BLE001
                time.sleep(1)
            continue
        if deadline is None and timeout_seconds is not None and timeout_seconds >= 0:
            deadline = time.monotonic() + timeout_seconds
        if deadline is not None and time.monotonic() >= deadline:
            print("[!] Таймаут ожидания капчи — продолжаю")
            return "timeout"
        if _stdin_has_line(0):
            _consume_enter()
            print("[*] Enter — продолжаю")
            return "enter"
        try:
            page.wait_for_timeout(1000)
        except Exception:  # noqa: BLE001
            time.sleep(1)


def _copy_cookies_back(from_context, to_context) -> int:
    try:
        cookies = from_context.cookies()
    except Exception as e:  # noqa: BLE001
        print(f"[!] Не удалось прочитать cookies после капчи: {e}")
        return 0
    if not cookies:
        return 0
    try:
        to_context.add_cookies(cookies)
    except Exception as e:  # noqa: BLE001
        print(f"[!] Не удалось вернуть cookies в headless: {e}")
        return 0
    return len(cookies)


def _open_headed_solver(page, *, timeout_seconds: Optional[int]) -> None:
    """Второе окно: тот же URL и cookies. Профиль headless не трогаем (он занят)."""
    session = _session
    if session is None or session.playwright is None:
        print("[!] Нет Playwright-сессии — жду Enter в терминале")
        wait_for_captcha_clear(page, timeout_seconds=timeout_seconds)
        return
    from ..hostenv import has_display

    if not has_display():
        print("[!] Капча, а экрана нет (сервер без DISPLAY) — окно открыть негде; страница отложится")
        return
    print("[!] Headless: открываю отдельное окно Chrome, чтобы пройти капчу вручную")
    launch_kwargs: dict[str, Any] = {
        "headless": False,
        "args": ["--start-maximized"],
    }
    if session.channel and session.channel != "chromium":
        launch_kwargs["channel"] = session.channel
    browser = None
    context = None
    solver = None
    try:
        try:
            state = page.context.storage_state()
        except Exception:  # noqa: BLE001
            state = None
        browser = session.playwright.chromium.launch(**launch_kwargs)
        from ..browser_guard import ensure_guard

        ensure_guard()
        ctx_kwargs: dict[str, Any] = {"locale": "ru-RU", "no_viewport": True}
        if state:
            ctx_kwargs["storage_state"] = state
        context = browser.new_context(**ctx_kwargs)
        solver = context.new_page()
        try:
            solver.goto(page.url, wait_until="domcontentloaded", timeout=45000)
        except Exception as e:  # noqa: BLE001
            print(f"[!] Окно капчи не открыло URL: {e}")
        wait_for_captcha_clear(solver, timeout_seconds=timeout_seconds)
        copied = _copy_cookies_back(context, page.context)
        if copied:
            print(f"[*] Вернул в headless cookies: {copied}")
        try:
            page.reload(wait_until="domcontentloaded", timeout=45000)
        except Exception as e:  # noqa: BLE001
            print(f"[!] Не удалось перезагрузить headless-вкладку: {e}")
    except Exception as e:  # noqa: BLE001
        print(f"[!] Не удалось открыть окно для капчи: {type(e).__name__}: {e}")
        print("[!] Пройти капчу в headless нельзя — включите headed или --pause-after-load")
    finally:
        for closer in (solver, context, browser):
            if closer is None:
                continue
            try:
                closer.close()
            except Exception:  # noqa: BLE001
                pass


def handle_if_captcha(
    page,
    *,
    enabled: bool = True,
    timeout_seconds: Optional[int] = DEFAULT_TIMEOUT_SECONDS,
    headed: Optional[bool] = None,
) -> bool:
    """Если на странице капча — пауза. True, если сработал обработчик.

    В автономном режиме человека ждать бессмысленно: сразу выходим, страницу
    отложит вызывающий (CaptchaBlocked).
    """
    from ..interactive import unattended

    if not enabled or unattended():
        return False
    reason = page_captcha_reason(page)
    if not reason:
        return False
    print(f"[!] Капча: {reason}")
    try:
        where = page.url
    except Exception:  # noqa: BLE001
        where = ""
    activity_log("captcha", where, reason, level="warn")
    turn = FrontTurn(_session.front_lock if _session is not None else None)
    turn.take(page)  # обычный режим — сразу вперёд; вкладки — вперёд, если капча в других не ждёт
    if headed is not None:
        is_headed = headed
    elif _session is not None:
        is_headed = _session.headed
    else:
        is_headed = True
    if timeout_seconds is None:
        wait_s: Optional[int] = DEFAULT_TIMEOUT_SECONDS
    elif timeout_seconds <= 0:
        wait_s = None
    else:
        wait_s = timeout_seconds
    from ..humanize.input_guard import user_control

    try:
        with pause_keys(), user_control(page, "капча"):
            if is_headed:
                wait_for_captcha_clear(page, timeout_seconds=wait_s, turn=turn)
            elif _raise_window:
                _open_headed_solver(page, timeout_seconds=wait_s)
            else:
                # без окна отдельное окно Chrome не открывается (оно всплыло бы поверх всего):
                # страница отложится, домен — в карантин; пройти капчу — «Управление → Карантин»
                print("[*] Капча в режиме без окна: окно не открываю — домен уйдёт в карантин; пройти капчу — "
                      "«Управление → Карантин (капча) → Продолжить сейчас» с галкой «я у компьютера»")
    finally:
        turn.release()
    still = page_captcha_reason(page)
    if still:
        print(f"[!] Капча всё ещё видна ({still}) — сбор идёт дальше")
        activity_log("captcha_still", where, still, level="warn")
    return True
