"""Щит ввода: мышь человека отдельно от действий парсера (настоящий Chromium).

Для страницы события Playwright и мыши человека одинаковы (``isTrusted``), поэтому
«мышь человека» здесь — это непомеченный ``page.mouse``: ровно так её видит щит.
"""

from __future__ import annotations

import pytest

from e2e_support import use_local_browsers

pytestmark = pytest.mark.browser

PAGE = """
<!doctype html><html><body style="margin:0;height:3000px">
<button id="b" style="position:absolute;left:20px;top:20px;width:200px;height:80px">b</button>
<script>
  window.hits = {click: 0, wheel: 0, key: 0, jsclick: 0};
  b.addEventListener('click', e => e.isTrusted ? hits.click++ : hits.jsclick++);
  window.addEventListener('wheel', () => hits.wheel++);
  window.addEventListener('keydown', () => hits.key++);
</script>
</body></html>
"""


@pytest.fixture
def page(chromium):
    use_local_browsers()
    from playwright.sync_api import sync_playwright

    from parser.browser import _show_parser_cursor

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        pg = browser.new_page()
        pg.set_content(PAGE)
        _show_parser_cursor(pg)  # то же, что в окне с окном: щит + точка
        yield pg
        browser.close()


def hits(pg):
    return pg.evaluate("() => ({...window.hits})")


def test_unmarked_input_is_swallowed_marked_passes(page):
    from parser.humanize.input_guard import own_input

    page.mouse.click(100, 50)               # «мышь человека» во время сбора
    page.mouse.wheel(0, 300)
    page.keyboard.press("a")
    assert hits(page) == {"click": 0, "wheel": 0, "key": 0, "jsclick": 0}
    assert page.evaluate("window.scrollY") == 0  # колесо человека страницу не крутит

    with own_input(page):                   # действие парсера
        page.mouse.click(100, 50)
        page.mouse.wheel(0, 300)
    page.evaluate("document.getElementById('b').click()")  # JS-клик — не мышь
    h = hits(page)
    assert h["click"] == 1 and h["wheel"] == 1 and h["jsclick"] == 1


def test_parser_cursor_dot_ignores_the_human_mouse(page):
    from parser.humanize.input_guard import own_input

    dot = "() => window.__photoParserCursor.style.transform"
    with own_input(page):
        page.mouse.move(150, 60)
    mine = page.evaluate(dot)
    assert "150px" in mine
    page.mouse.move(400, 400)               # человек повёл мышь — точка стоит
    assert page.evaluate(dot) == mine


def test_user_control_hands_the_window_over_and_back(page, capsys):
    from parser.humanize.input_guard import user_control

    with user_control(page, "капча"):
        page.mouse.click(100, 50)
        assert page.evaluate("window.__photoParserCursor.style.display") == "none"
    assert hits(page)["click"] == 1
    out = capsys.readouterr().out
    assert "Управление у вас: капча" in out and "Управление снова у парсера" in out
    page.mouse.click(100, 50)               # щит вернулся
    assert hits(page)["click"] == 1


def test_guarded_click_reaches_the_button(page):
    from parser.humanize.input_guard import click

    click(page.locator("#b"), timeout=2000)
    assert hits(page)["click"] == 1
