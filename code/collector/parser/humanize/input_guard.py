"""Мышь и клавиатура человека отдельно от действий парсера.

Пока идёт сбор, в окне браузера стоит «щит»: настоящие (``isTrusted``) события
мыши, колеса и клавиатуры, которые пришли не от парсера, гасятся в фазе захвата
на ``window`` — ваша мышь не кликает, не крутит страницу и не таскает красную
точку-курсор парсера. События Playwright тоже ``isTrusted``, поэтому каждое
действие парсера оборачивается в :func:`own_input`: на время действия страница
знает «это я» и пропускает события. Клики из JS (``el.click()``) — ``isTrusted=false``,
их щит не трогает.

Когда нужен человек (капча, ``--pause-after-load``), :func:`user_control` снимает
щит и прячет точку. CSS ``:hover`` браузер считает сам — его щит не отменяет.
Щит ставится только в окне с окном (headed) и только в главном фрейме: капча в
iframe доступна всегда.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

INPUT_SHIELD_JS = """
() => {
  if (window !== window.top || window.__photoParserShieldInstalled) return;
  window.__photoParserShieldInstalled = true;
  if (window.__photoParserShield === undefined) window.__photoParserShield = true;
  window.__photoParserOwn = window.__photoParserOwn || 0;
  const types = [
    'mousemove', 'mousedown', 'mouseup', 'click', 'dblclick', 'auxclick', 'contextmenu',
    'mouseover', 'mouseout', 'pointermove', 'pointerdown', 'pointerup', 'pointerover',
    'pointerout', 'wheel', 'touchstart', 'touchmove', 'touchend',
    'keydown', 'keyup', 'keypress',
  ];
  const guard = (e) => {
    if (!e.isTrusted || !window.__photoParserShield || window.__photoParserOwn > 0) return;
    e.stopImmediatePropagation();
    if (e.cancelable) e.preventDefault();
  };
  for (const t of types) window.addEventListener(t, guard, {capture: true, passive: false});
}
"""

_OWN_BEGIN = "() => { window.__photoParserOwn = (window.__photoParserOwn || 0) + 1; }"
_OWN_END = "() => { window.__photoParserOwn = Math.max(0, (window.__photoParserOwn || 0) - 1); }"
_SET_USER = """(on) => {
  window.__photoParserShield = !on;
  const dot = window.__photoParserCursor;
  if (dot) dot.style.display = on ? 'none' : '';
}"""

_ATTR = "_photo_parser_shield"


def mark_shielded(page) -> None:
    """Страница в окне со щитом: действия парсера нужно помечать."""
    try:
        setattr(page, _ATTR, True)
    except Exception:  # noqa: BLE001
        pass


def _shielded(page) -> bool:
    return bool(getattr(page, _ATTR, False))


@contextmanager
def own_input(page) -> Iterator[None]:
    """Действие парсера: щит пропускает его события. Без окна — ничего не делает."""
    if page is None or not _shielded(page):
        yield
        return
    try:
        page.evaluate(_OWN_BEGIN)
    except Exception:  # noqa: BLE001 — страница меняется: новый документ и так с нуля
        pass
    try:
        yield
    finally:
        try:
            page.evaluate(_OWN_END)
        except Exception:  # noqa: BLE001
            pass


def click(locator, **kwargs) -> None:
    """``locator.click`` от имени парсера."""
    try:
        page = locator.page
    except Exception:  # noqa: BLE001
        page = None
    with own_input(page):
        locator.click(**kwargs)


@contextmanager
def user_control(page, reason: str = "") -> Iterator[None]:
    """Отдать окно человеку (капча, вход, cookie вручную); по выходу — щит обратно."""
    shielded = page is not None and _shielded(page)
    if shielded:
        try:
            page.evaluate(_SET_USER, True)
        except Exception:  # noqa: BLE001
            pass
        print(f"[!] Управление у вас{': ' + reason if reason else ''} — мышь и клавиатура "
              "работают в окне браузера")
    try:
        yield
    finally:
        if shielded:
            try:
                page.evaluate(_SET_USER, False)
            except Exception:  # noqa: BLE001
                pass
            print("[*] Управление снова у парсера — ваша мышь окно не трогает")
