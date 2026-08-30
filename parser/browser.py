"""Launch Playwright Chromium and drive a simple page visit."""

from __future__ import annotations

from .network_capture import NetworkImageCapture
from .storage import ImageStore


def human_scroll(page, steps: int = 10, pause_ms: int = 450) -> None:
    for _ in range(steps):
        page.evaluate("window.scrollBy(0, Math.max(450, window.innerHeight * 0.9))")
        page.wait_for_timeout(pause_ms)
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    page.wait_for_timeout(pause_ms)
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(250)


def try_accept_cookies(page) -> None:
    """Best-effort click on common cookie-banner buttons."""
    labels = ("Принять", "Accept", "I agree", "Agree", "OK", "Понятно", "Согласен")
    for label in labels:
        try:
            loc = page.get_by_role("button", name=label)
            if loc.count() > 0:
                loc.first.click(timeout=1500)
                page.wait_for_timeout(500)
                return
        except Exception:  # noqa: BLE001
            continue


def capture_page_images(
    url: str,
    store: ImageStore,
    *,
    headed: bool = True,
    scroll: bool = True,
    wait_ms: int = 3000,
    timeout_ms: int = 45000,
    slow_mo: int = 0,
) -> NetworkImageCapture:
    from playwright.sync_api import sync_playwright

    capture = NetworkImageCapture(store, page_url=url)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=not headed,
            slow_mo=slow_mo if headed else 0,
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            locale="ru-RU",
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()
        capture.attach(page)
        print(f"[*] Открываю: {url} (headed={headed})")
        page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        try:
            page.wait_for_load_state("networkidle", timeout=10000)
        except Exception:  # noqa: BLE001
            pass
        try_accept_cookies(page)
        if scroll:
            print("[*] Скроллю страницу …")
            human_scroll(page)
        if wait_ms > 0:
            print(f"[*] Жду догрузку сети {wait_ms} ms …")
            page.wait_for_timeout(wait_ms)
        browser.close()
    return capture
