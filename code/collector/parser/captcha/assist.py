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


_session: Optional[CaptchaSession] = None


def bind_session(*, playwright: Any, headed: bool, channel: str = "chromium") -> None:
    global _session
    _session = CaptchaSession(playwright=playwright, headed=headed, channel=channel or "chromium")


def unbind_session() -> None:
    global _session
    _session = None


def _stdin_has_line(timeout: float = 0.0) -> bool:
    from ..interactive import can_ask

    if not can_ask():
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


def wait_for_captcha_clear(page, *, timeout_seconds: Optional[int]) -> str:
    """Ждать, пока капча пропадёт, или Enter. Возвращает solved/enter/timeout."""
    deadline = None
    if timeout_seconds is not None and timeout_seconds >= 0:
        deadline = time.monotonic() + timeout_seconds
    print("[!] Похоже на капчу. Пройдите её в окне браузера.")
    print("[!] Enter в терминале — продолжить сразу; иначе жду, пока капча исчезнет.")
    while True:
        if not page_captcha_reason(page):
            print("[+] Капча, похоже, пройдена")
            return "solved"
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
    try:
        page.bring_to_front()
    except Exception:  # noqa: BLE001
        pass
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

    with pause_keys(), user_control(page, "капча"):
        if is_headed:
            wait_for_captcha_clear(page, timeout_seconds=wait_s)
        else:
            _open_headed_solver(page, timeout_seconds=wait_s)
    still = page_captcha_reason(page)
    if still:
        print(f"[!] Капча всё ещё видна ({still}) — сбор идёт дальше")
        activity_log("captcha_still", where, still, level="warn")
    return True
