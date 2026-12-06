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

# D-134: уведомления сайта — «запрещены», как у человека, который их заблокировал. Сервисы push-рассылок
# (CleverPush, OneSignal, Pushwoosh …) при запрете своё окно «Разрешить уведомления?» не показывают, а
# настоящий запрос браузера сразу получает отказ. Только отказ: подписаться за человека нельзя.
DENY_NOTIFICATIONS_JS = """
(() => {
  const denied = () => Promise.resolve('denied');
  try {
    const N = window.Notification;
    if (N) {
      Object.defineProperty(N, 'permission', { get: () => 'denied', configurable: true });
      N.requestPermission = function (cb) {
        try { if (typeof cb === 'function') cb('denied'); } catch (e) {}
        return denied();
      };
    }
  } catch (e) {}
  try {
    const perms = navigator.permissions;
    if (perms && perms.query) {
      const query = perms.query.bind(perms);
      perms.query = function (desc) {
        const name = desc && desc.name;
        if (name === 'notifications' || name === 'push') {
          return Promise.resolve({ name, state: 'denied', status: 'denied', onchange: null,
                                   addEventListener() {}, removeEventListener() {}, dispatchEvent() { return false; } });
        }
        return query(desc);
      };
    }
  } catch (e) {}
  try {
    const P = window.PushManager && window.PushManager.prototype;
    if (P) {
      P.permissionState = function () { return denied(); };
      P.subscribe = function () { return Promise.reject(new DOMException('Registration failed - permission denied', 'NotAllowedError')); };
    }
  } catch (e) {}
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
    page = _background_page(context)
    return page if page is not None else context.new_page()


def _background_page(context):
    """Своя вкладка в фоне (D-087): CDP ``Target.createTarget`` с ``background`` — окно не выходит вперёд
    и не всплывает поверх других программ (``context.new_page()`` открывает вкладку на переднем плане).

    Только постоянный профиль (метка ``_parser_persistent`` из ``browser_session``): там набор вкладок
    браузера и есть наш, и новая вкладка попадает в него. У ``browser.new_context()`` вкладка ушла бы в чужой набор, и ожидание
    её стоило бы секунд на каждой странице. Не вышло хоть раз — до конца сбора обычные вкладки.
    """
    import os

    if getattr(context, "_parser_bg_off", False):
        return None
    try:
        if not getattr(context, "_parser_persistent", False) or not context.pages:
            context._parser_bg_off = True
            return None
    except Exception:  # noqa: BLE001
        return None
    for _attempt in range(2):  # сессия устарела (её страница закрыта) — одна попытка с новой
        try:
            cdp = getattr(context, "_parser_bg_cdp", None)
            if cdp is None:
                browser = context.browser
                cdp = (browser.new_browser_cdp_session() if browser is not None
                       else context.new_cdp_session(context.pages[-1]))
                context._parser_bg_cdp = cdp
            serial = int(getattr(context, "_parser_bg_serial", 0) or 0) + 1
            context._parser_bg_serial = serial
            marker = f"about:blank#photo-parser-bg-{os.getpid()}-{serial}"
            with context.expect_page(lambda pg, marker=marker: pg.url == marker, timeout=5000) as info:
                cdp.send("Target.createTarget", {"url": marker, "background": True})
            return info.value
        except Exception:  # noqa: BLE001 — не вышло (сессия закрыта, старая сборка): ещё раз / обычная вкладка
            context._parser_bg_cdp = None
    context._parser_bg_off = True
    return None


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
