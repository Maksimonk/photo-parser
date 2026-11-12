"""Свои вкладки обхода vs чужие popup.

Новую ссылку открываем в новой вкладке и только потом закрываем старую.
Всплывающие окна (window.open, target=_blank) закрываются сразу.
URL пишем в links со статусом popup_closed — не парсим, только помним.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from .activity import log as activity_log

# глушим window.open до отрисовки страницы; target=_blank ловим слушателем вкладок
BLOCK_WINDOW_OPEN_JS = """
(() => {
  try { window.open = function () { return null; }; } catch (e) {}
})();
"""

PopupRecordFn = Callable[[str, str], None]


def install_popup_guard(context) -> None:
    """Закрывать любую вкладку, которую мы сами не заказывали через owned_new_page."""
    if getattr(context, "_parser_popup_guard", False):
        return
    context._parser_popup_guard = True
    context._parser_allow_pages = 0

    def on_page(page) -> None:
        shared = getattr(context, "_parser_shared", None)
        if shared is not None:
            # общий браузер вкладок (D-079): в контексте и вкладки соседей-воркеров — их не трогаем;
            # закрываем только всплывающие окна своих вкладок
            if not shared.opened_by_us(page):
                return
        else:
            allowed = int(getattr(context, "_parser_allow_pages", 0) or 0)
            if allowed > 0:
                context._parser_allow_pages = allowed - 1
                return
        url = _popup_target_url(page)
        source = _opener_url(page)
        try:
            page.close()
        except Exception:  # noqa: BLE001
            return
        shown = url or "about:blank"
        print(f"[*] Закрыл чужую вкладку: {shown}")
        activity_log("popup_closed", shown)
        record = getattr(context, "_parser_popup_record", None)
        if callable(record) and _usable_http_url(url):
            try:
                record(url, source)
            except Exception:  # noqa: BLE001
                pass

    context.on("page", on_page)


def set_popup_recorder(context, record: Optional[PopupRecordFn]) -> None:
    context._parser_popup_record = record


def _popup_target_url(page) -> str:
    url = _page_url(page)
    if _usable_http_url(url):
        return url
    try:
        page.wait_for_function(
            "() => location.href && location.href !== 'about:blank' "
            "&& location.href.indexOf('http') === 0",
            timeout=1500,
        )
    except Exception:  # noqa: BLE001
        pass
    return _page_url(page)


def _page_url(page) -> str:
    try:
        return (page.url or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def _opener_url(page) -> str:
    try:
        opener = page.opener
        if callable(opener):  # sync API: метод
            opener = opener()
        if opener is None:
            return ""
        return (opener.url or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def _usable_http_url(url: str) -> bool:
    return url.startswith(("http://", "https://"))


def allow_owned_page(context) -> None:
    context._parser_allow_pages = int(getattr(context, "_parser_allow_pages", 0) or 0) + 1


def owned_new_page(context):
    shared = getattr(context, "_parser_shared", None)
    if shared is not None:
        return shared.new_tab()  # вкладка в фоне общего браузера
    allow_owned_page(context)
    return context.new_page()


def open_url_in_new_tab(
    old_page,
    url: str,
    *,
    timeout_ms: int,
    on_created: Optional[Callable[[Any], None]] = None,
):
    """Сначала новая вкладка и переход, потом закрытие старой.

    Если новая страница не открылась — старая остаётся.
    """
    context = old_page.context
    nxt = owned_new_page(context)
    if on_created is not None:
        on_created(nxt)
    try:
        response = nxt.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        # ответ документа нужен вызывающему для проверки HTTP-статуса
        nxt._parser_nav_response = response
    except Exception:
        try:
            nxt.close()
        except Exception:  # noqa: BLE001
            pass
        raise
    try:
        old_page.close()
    except Exception:  # noqa: BLE001
        pass
    return nxt
