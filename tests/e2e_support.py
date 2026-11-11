"""Общий код E2E-тестов: настоящий headless Chromium против локального сайта-фикстуры.

Браузер берётся из ``.venv/ms-playwright`` (если есть), иначе — из каталога ``parser.browsers``
(туда его ставят ``--upgrade``, ``python -m scraper browser install`` и CI).
Если в среде нельзя открыть порт или запустить Chromium (песочница, CI без браузеров),
тесты пропускаются, а не падают.
"""

from __future__ import annotations

import os
from typing import Any, Optional
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_BROWSERS = os.path.join(ROOT, ".venv", "ms-playwright")

# Быстрые настройки страницы: поведение то же, но без фиксированных пауз.
FAST_PAGE = dict(
    scroll=True,
    scroll_passes=1,
    settle_ms=0,
    wait_ms=0,
    quiet_ms=600,
    timeout_ms=20000,
    pause_after_load=False,
    idle_rounds=2,
    max_scrolls=60,
    max_seconds=60,
    max_images=0,
    reveal_tabs=True,
    captcha_assist=False,
    captcha_timeout=1,
    headed=False,
    humanize=False,
)


def use_local_browsers() -> None:
    """Playwright ищет браузеры в .venv проекта, если путь не задан явно; иначе — там же, куда их
    ставит ``python -m scraper browser install`` (``parser.browsers``)."""
    if not os.environ.get("PLAYWRIGHT_BROWSERS_PATH") and os.path.isdir(LOCAL_BROWSERS):
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = LOCAL_BROWSERS
    from parser.browsers import pin

    pin()


_LAUNCH_OK: Optional[str] = None


def chromium_problem() -> Optional[str]:
    """None — Chromium запускается; иначе текст причины (для pytest.skip)."""
    global _LAUNCH_OK
    if _LAUNCH_OK is not None:
        return _LAUNCH_OK or None
    use_local_browsers()
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            browser.close()
        _LAUNCH_OK = ""
    except Exception as exc:  # noqa: BLE001 — любой отказ среды = пропуск
        _LAUNCH_OK = f"Chromium недоступен: {type(exc).__name__}: {str(exc)[:200]}"
    return _LAUNCH_OK or None


def capture_once(url: str, store, **overrides: Any):
    """Открыть ``url`` настоящим ``browser_session`` и прогнать сбор страницы.

    Возвращает ``(capture, hrefs)``. Используется продовый код целиком:
    ``browser_session`` → ``_run_capture_on_page`` → ``collect_site_links``.
    """
    use_local_browsers()
    from parser.browser import _run_capture_on_page, browser_session, collect_site_links
    from parser.network_capture import NetworkImageCapture

    kwargs = {**FAST_PAGE, **overrides}
    capture = NetworkImageCapture(store, page_url=url)
    with browser_session(headed=False, channel="chromium", user_data_dir="") as page:
        page = _run_capture_on_page(page, url, store, capture, **kwargs)
        hrefs = collect_site_links(page)
    return capture, hrefs


def saved_paths(store) -> set[str]:
    """Путь+query сохранённых файлов (без хоста/порта) — удобно сравнивать."""
    out = set()
    for item in store.saved:
        parsed = urlparse(item.url)
        out.add(parsed.path + (f"?{parsed.query}" if parsed.query else ""))
    return out


def db_rows(images_repo) -> dict[str, dict[str, Any]]:
    """Строки images по пути+query URL."""
    rows = images_repo.db.query_all("SELECT * FROM images ORDER BY image_id")
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        parsed = urlparse(row["source_url"])
        key = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        out[key] = {k: row[k] for k in row.keys()}
    return out
