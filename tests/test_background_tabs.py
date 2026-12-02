"""Свои вкладки — в фоне (D-087): окно сбора не всплывает поверх других программ, и это не тормозит."""

from __future__ import annotations

import time

from parser.tabs import owned_new_page


def test_persistent_profile_opens_own_tabs_in_background(chromium, tmp_path):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(str(tmp_path / "profile"), headless=True)
        ctx._parser_persistent = True  # как в browser_session
        try:
            first = ctx.pages[0] if ctx.pages else ctx.new_page()
            for _ in range(3):  # и после закрытия страницы, из которой открыта сессия
                page = owned_new_page(ctx)
                assert "#photo-parser-bg-" in page.url
                first.close()
                first = page
        finally:
            ctx.close()


def test_plain_context_does_not_wait_for_background_tab(chromium):
    """У browser.new_context() фоновая вкладка ушла бы в чужой набор — обычная вкладка, без ожидания."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            ctx = browser.new_context()
            ctx.new_page()
            started = time.monotonic()
            page = owned_new_page(ctx)
            assert time.monotonic() - started < 3 and page.url == "about:blank"
        finally:
            browser.close()
