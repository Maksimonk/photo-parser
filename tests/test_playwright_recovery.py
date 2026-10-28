"""Сбор переживает прерванный Playwright в том же процессе (меню, перезапуск).

Воспроизведение: Ctrl+C внутри цикла Playwright оставляет поток помеченным
«asyncio-цикл работает». Без восстановления следующий запуск падает с
«Sync API inside the asyncio loop» / «… has no attribute '_playwright'».
"""

from __future__ import annotations

import asyncio

import pytest

from e2e_support import use_local_browsers

pytestmark = pytest.mark.browser


def _leave_stale_running_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    asyncio.events._set_running_loop(loop)  # как после Ctrl+C посреди запуска браузера
    return loop


def test_browser_starts_after_interrupted_playwright(chromium, capsys):
    use_local_browsers()
    from parser.browser import browser_session

    _leave_stale_running_loop()
    with browser_session(headed=False, channel="chromium", user_data_dir="") as page:
        page.set_content("<p id=x>ok</p>")
        assert page.text_content("#x") == "ok"
    assert "состояние сброшено" in capsys.readouterr().out
    # и следующий запуск тоже — состояние чистое
    with browser_session(headed=False, channel="chromium", user_data_dir="") as page:
        page.set_content("<p id=x>again</p>")
        assert page.text_content("#x") == "again"


def test_interrupt_inside_session_leaves_process_usable(chromium):
    use_local_browsers()
    from parser.browser import browser_session

    with pytest.raises(KeyboardInterrupt):
        with browser_session(headed=False, channel="chromium", user_data_dir="") as page:
            page.set_content("<p>1</p>")
            raise KeyboardInterrupt
    with browser_session(headed=False, channel="chromium", user_data_dir="") as page:
        page.set_content("<p id=x>2</p>")
        assert page.text_content("#x") == "2"


def test_recover_is_noop_on_clean_thread():
    from parser.browser import recover_after_interrupted_playwright

    assert recover_after_interrupted_playwright() is False


def test_interrupt_right_after_driver_start_leaves_process_usable(chromium):
    """Ctrl+C сразу после запуска драйвера: задача Playwright остаётся «текущей» в потоке.

    С Python 3.14 следующий запуск падал «Cannot enter into task … while another task
    … is being executed» (журнал пользователя, повторные прогоны из меню).
    """
    use_local_browsers()
    from playwright.sync_api import sync_playwright

    from parser.browser import _playwright_session, browser_session

    def interrupted():
        manager = sync_playwright()

        class Broken:
            def __enter__(self):
                manager.__enter__()
                raise KeyboardInterrupt

            def __exit__(self, *exc):
                return False

            _connection = property(lambda self: manager._connection)

        return Broken()

    with pytest.raises(KeyboardInterrupt):
        with _playwright_session(interrupted):
            pass
    for text in ("1", "2"):
        with browser_session(headed=False, channel="chromium", user_data_dir="") as page:
            page.set_content(f"<p id=x>{text}</p>")
            assert page.text_content("#x") == text


def test_recover_clears_stale_current_task():
    """Пометка «задача выполняется» без цикла — тоже след прерванного запуска."""
    from parser.browser import recover_after_interrupted_playwright

    loop = asyncio.new_event_loop()
    swap = getattr(asyncio.tasks, "_swap_current_task", None)
    if swap is None:
        pytest.skip("до Python 3.12 текущая задача хранится по циклу")
    asyncio.events._set_running_loop(loop)
    swap(loop, object())  # как задача Connection.run_as_sync прерванного запуска
    assert recover_after_interrupted_playwright() is True
    fresh = asyncio.new_event_loop()
    try:
        assert fresh.run_until_complete(asyncio.sleep(0, result="ok")) == "ok"
    finally:
        fresh.close()
        loop.close()
    assert recover_after_interrupted_playwright() is False
