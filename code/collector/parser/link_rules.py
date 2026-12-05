"""Правила «не страница» (D-NEW) и вид ошибки разбора страницы.

Обход находит на страницах много адресов, которые не страницы с контентом: служебные страницы вики
(правка, история, обсуждение), рекламные клики (их открытие засчитывается рекламодателю как переход),
кнопки «поделиться», вкладки той же страницы, языковые копии сайта, вход и регистрация.
Такие ссылки при добавлении сразу получают статус ``blocked`` с причиной в ``last_error``
(``не страница: …``) — обратимо: правило убрали — ``LinkRepository.sync_queue_rules`` вернёт их
в очередь. Ссылки, вписанные человеком (глубина 0), правилами не отсекаются.

Здесь только чистые функции по адресу; языковая копия зависит от основного языка домена —
его определяет ``LinkRepository`` по данным базы (``main_language_prefix``).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Optional
from urllib.parse import parse_qsl, unquote, urlparse

from . import urls

# версия правил: поменялась — уже лежащая очередь пересматривается заново (sync_queue_rules)
RULES_VERSION = "1"
NOT_PAGE_PREFIX = "не страница: "

# --- вики (MediaWiki) ---------------------------------------------------------------------------
# пространства имён без контента: служебные, обсуждения, шаблоны, системные сообщения
_WIKI_NAMESPACES = re.compile(
    r"^(?:special|служебная|talk|обсуждение|[\w ]+[ _]talk|обсуждение[ _][\w ]+|template|шаблон|"
    r"mediawiki|module|модуль)\s*:", re.I)
_WIKI_ACTIONS = frozenset({
    "edit", "submit", "history", "formedit", "raw", "info", "delete", "protect", "unprotect", "watch",
    "unwatch", "purge", "render", "credits", "rollback", "markpatrolled", "revert", "editredlink",
})
_WIKI_PARAMS = frozenset({"oldid", "diff", "redlink", "printable", "returnto", "returntoquery", "veaction",
                          "uselang", "setlang", "useskin", "mobileaction", "curid_diff"})

# --- реклама ------------------------------------------------------------------------------------
_AD_HOST_SUFFIXES = (
    "adfox.ru", "adfox.yandex.ru", "an.yandex.ru", "yabs.yandex.ru", "smi2.net", "doubleclick.net",
    "googleadservices.com", "googlesyndication.com", "adriver.ru", "directadvert.ru", "mgid.com",
    "marketgid.com", "lentainform.com", "tgtrk.ru", "admitad.com", "ad.admitad.com", "adx.com.ru",
    "relap.io", "begun.ru", "trafmag.com", "redtram.com",
)
_AD_PATH = re.compile(r"/(?:adfox|pagead|clickurl|golink|adclick|ad_click|aclk|banner_click)(?:/|$)", re.I)
# smi2.ru/newdata/… — рекламный тизер со счётчиком перехода
_AD_HOST_PATHS = (("smi2.ru", "/newdata/"), ("24smi.org", "/newdata/"), ("mediametrics.ru", "/click"))

# --- «поделиться» --------------------------------------------------------------------------------
_SHARE = (
    ("vk.com", "/share.php"), ("vk.ru", "/share.php"), ("t.me", "/share"), ("telegram.me", "/share"),
    ("facebook.com", "/sharer"), ("facebook.com", "/dialog/share"), ("twitter.com", "/intent/"),
    ("x.com", "/intent/"), ("twitter.com", "/share"), ("connect.ok.ru", "/offer"), ("connect.ok.ru", "/dk"),
    ("ok.ru", "/dk"), ("odnoklassniki.ru", "/dk"), ("connect.mail.ru", "/share"), ("wa.me", "/"),
    ("api.whatsapp.com", "/send"), ("linkedin.com", "/sharearticle"), ("linkedin.com", "/shareArticle"),
    ("pinterest.com", "/pin/create"), ("reddit.com", "/submit"), ("viber.com", "/forward"),
    ("tumblr.com", "/share"), ("pinterest.ru", "/pin/create"), ("livejournal.com", "/update.bml"),
)
# вкладки той же страницы и действия «в избранное», «распечатать» и т. п.
_TAB_PARAMS = frozenset({"active-tab", "active_tab", "activetab"})
_PHOTO_TAB = re.compile(r"phot|foto|фото|gallery|галере|media|image|album|альбом|pic", re.I)
_ACTION_PARAMS = frozenset({"wpfpaction", "replytocom", "add-to-favorites", "add_to_favorites", "print",
                            "clear_cache", "bitrix_include_areas", "show_page_exec_time",
                            "show_include_exec_time", "show_sql_stat"})
_AUTH_ACTIONS = frozenset({"register", "why_register", "login", "logout", "signup", "registration",
                           "lostpassword", "rp", "resetpass", "auth"})
_BITRIX_AUTH = frozenset({"login", "register", "forgot_password", "change_password", "logout"})

# --- языковые копии -------------------------------------------------------------------------------
# двухбуквенные коды, которые почти всегда — язык (без «it», «id», «my», «me», «in», «is», «no», «am», «as» —
# это часто разделы сайта)
LANG_CODES = frozenset({
    "en", "ru", "de", "fr", "es", "pt", "zh", "ja", "ko", "ar", "tr", "uk", "ua", "kk", "kz", "be", "by", "uz",
    "pl", "cs", "cz", "nl", "sv", "fi", "da", "he", "hi", "fa", "az", "hy", "ka", "ky", "tg", "tk", "ro", "bg",
    "sr", "hr", "sl", "sk", "hu", "el", "lt", "lv", "et", "vi", "th", "eng", "rus", "deu", "fra", "esp",
})
_LANG_SEGMENT = re.compile(r"^([a-z]{2,3})(?:[-_][a-z]{2,4})?$", re.I)
# основной язык домена: сколько адресов нужно и какая доля у самого частого префикса
MAIN_LANG_MIN_URLS = 10
MAIN_LANG_MIN_SHARE = 0.5


def _host_matches(host: str, suffix: str) -> bool:
    return host == suffix or host.endswith("." + suffix)


def language_prefix(url: str) -> str:
    """Языковой префикс пути: ``/en/office/1`` → ``en``, ``/en-us/…`` → ``en``; нет — ``""``."""
    try:
        path = urlparse(url).path or ""
    except ValueError:
        return ""
    first = path.lstrip("/").split("/", 1)[0]
    m = _LANG_SEGMENT.match(first)
    if not m:
        return ""
    code = m.group(1).lower()
    return code if code in LANG_CODES else ""


def main_language_prefix(sample: Iterable[str]) -> Optional[str]:
    """Основной язык сайта по его адресам: самый частый префикс (``""`` — без префикса).

    None — не ясно (мало адресов или нет явного большинства): языковые копии тогда не отсекаются."""
    counts = Counter(language_prefix(u) for u in sample)
    total = sum(counts.values())
    if total < MAIN_LANG_MIN_URLS:
        return None
    prefix, n = counts.most_common(1)[0]
    return prefix if n / total >= MAIN_LANG_MIN_SHARE else None


def is_language_copy(url: str, main_prefix: Optional[str]) -> bool:
    """Языковая копия: префикс ``/xx/`` — язык, и он не основной язык сайта."""
    if main_prefix is None:
        return False
    prefix = language_prefix(url)
    return bool(prefix) and prefix != main_prefix


def language_twin(url: str, main_prefix: Optional[str]) -> Optional[str]:
    """Тот же адрес на основном языке сайта (``/en/office/1`` → ``/office/1``) — его ставим в очередь
    вместо копии, чтобы фото страницы не потерялись."""
    if not is_language_copy(url, main_prefix):
        return None
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    rest = (parsed.path or "/").lstrip("/").split("/", 1)
    tail = rest[1] if len(rest) > 1 else ""
    path = f"/{main_prefix}/{tail}" if main_prefix else f"/{tail}"
    return parsed._replace(path=path).geturl()


def not_page_reason(url: str, *, main_prefix: Optional[str] = None) -> Optional[str]:
    """Причина «не страница» (по-русски) или None. ``main_prefix`` — основной язык домена (если знаем)."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    host = urls.host_of(url)
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path or ""
    low_path = path.lower()
    params = parse_qsl(parsed.query, keep_blank_values=True)
    names = {k.lower() for k, _v in params}
    values = {k.lower(): v for k, v in params}

    # реклама
    if any(_host_matches(host, s) for s in _AD_HOST_SUFFIXES) or _AD_PATH.search(path):
        return "рекламный клик"
    if any(_host_matches(host, h) and low_path.startswith(p) for h, p in _AD_HOST_PATHS):
        return "рекламный клик"
    # «поделиться»
    for share_host, share_path in _SHARE:
        if _host_matches(host, share_host) and low_path.startswith(share_path.lower()):
            if share_host == "wa.me" and "text" not in names:
                continue  # wa.me/<номер> — не кнопка «поделиться», но и не страница с фото: оставим как есть
            if share_host in ("ok.ru", "odnoklassniki.ru", "connect.ok.ru") and share_path == "/dk" and \
                    "addshare" not in (values.get("st.cmd", "") + values.get("st._surl", "")).lower() \
                    and "st.shareurl" not in names:
                continue
            return "кнопка «поделиться»"
    if re.search(r"/share(?:\.php)?/?$", low_path) and names & {"url", "u", "link"}:
        return "кнопка «поделиться»"
    # вики
    decoded_path = unquote(path)
    last = decoded_path.rsplit("/", 1)[-1]
    title = unquote(values.get("title", "")).replace("+", " ")
    if _WIKI_NAMESPACES.match(last) or _WIKI_NAMESPACES.match(title):
        return "служебная страница вики"
    if values.get("action", "").lower() in _WIKI_ACTIONS:
        return "служебная страница вики"
    if names & _WIKI_PARAMS:
        return "служебная страница вики" if names & {"oldid", "diff", "redlink", "printable", "returnto",
                                                      "returntoquery", "veaction", "mobileaction",
                                                      "curid_diff"} else "языковая копия"
    # вход и регистрация (?action=register, Bitrix ?register=yes)
    if values.get("action", "").lower() in _AUTH_ACTIONS:
        return "вход или регистрация"
    if any(values.get(k, "").lower() == "yes" for k in _BITRIX_AUTH):
        return "вход или регистрация"
    from .crawl import is_auth_page  # тот же фильтр, что при находке (/accounts/signup/, /login)

    if is_auth_page(url):
        return "вход или регистрация"
    # вкладки и служебные действия
    if names & _TAB_PARAMS:
        return "вкладка той же страницы"
    if "tab" in names and not _PHOTO_TAB.search(values.get("tab", "")):
        return "вкладка той же страницы"  # ?tab=photos / gallery — может быть другая лента фото: не трогаем
    if names & _ACTION_PARAMS:
        return "служебное действие"
    # адреса /api/… не отсекаем: у ru.uefa.com /api/v1/linkrules/… — переходы на страницы с фото
    if is_language_copy(url, main_prefix):
        return "языковая копия"
    return None


def note(reason: str) -> str:
    """Текст для ``links.last_error``: по нему такие ссылки отличаются от запретов владельца."""
    return f"{NOT_PAGE_PREFIX}{reason}"


# --- вид ошибки разбора ---------------------------------------------------------------------------
# Решение владельца: временные сбои (сеть, тайм-аут, 5xx, 429, капча, падение браузера, недоступный
# robots.txt) никогда не делают ссылку «мёртвой» — она повторяется с растущей паузой (до суток).
# Окончательно — только постоянные причины (404/410 — статус gone, кривой адрес). Прочие ошибки
# (исключение в нашем коде на этой странице) — как раньше: после MAX_ATTEMPTS попыток dead.
TRANSIENT, PERMANENT, NOT_PAGE, OTHER = "transient", "permanent", "not_page", "other"
PERMANENT_HTTP = frozenset({400, 401, 404, 405, 410, 414, 451})
_PERMANENT_TEXT = re.compile(r"invalid url|err_invalid_url|err_unsafe_port|err_unknown_url_scheme", re.I)
_NOT_PAGE_TEXT = re.compile(r"download is starting", re.I)
# сеть и сайт: в серии ошибок домена (пауза домена), если виновата не наша перегрузка
_NETWORK_TEXT = re.compile(
    r"timeout|timed[ _]out|err_connection|err_name_not_resolved|err_name_resolution|err_address_unreachable|"
    r"err_internet_disconnected|err_network|err_ssl|err_cert|err_empty_response|err_http2|err_quic|"
    r"err_tunnel|err_proxy|err_socket|err_too_many_redirects|err_aborted|connection (?:reset|refused|closed)|"
    r"ns_error_net|econnreset|econnrefused", re.I)
# не сеть, но тоже временно: падение браузера, капча/антибот, недоступный robots.txt, «HTTP 5xx/429/403»
_TRANSIENT_TEXT = re.compile(
    r"browser crashed|target (?:page, context or browser|closed)|has been closed|browser has disconnected|"
    r"капча|антибот|captcha|robots\.txt недоступен|\bHTTP (?:5\d\d|429|403|408)\b|"
    # Chrome: ответ 4xx/5xx без тела (код неизвестен — не «мёртвая» ссылка; сервер, 05.12.2026)
    r"err_http_response_code_failure", re.I)


def is_transient_status(http_status: Optional[int]) -> bool:
    """Ответ сайта, который со временем пройдёт: 5xx, 429 (слишком часто), 408, 403 (антибот)."""
    if http_status is None:
        return False
    code = int(http_status)
    return code >= 500 or code in (403, 408, 425, 429)


def error_kind(error: Optional[str], http_status: Optional[int] = None) -> str:
    """``transient`` (повторять с растущей паузой, никогда не dead), ``permanent`` (сразу итог),
    ``not_page`` (ответ — скачивание файла: ссылку в blocked) или ``other`` (как раньше: попытки → dead)."""
    text = error or ""
    if _NOT_PAGE_TEXT.search(text):
        return NOT_PAGE
    if http_status is not None and int(http_status) in PERMANENT_HTTP:
        return PERMANENT
    if _PERMANENT_TEXT.search(text):
        return PERMANENT
    if is_transient_status(http_status) or _NETWORK_TEXT.search(text) or _TRANSIENT_TEXT.search(text):
        return TRANSIENT
    return OTHER


def is_network_error(error: Optional[str]) -> bool:
    """Ошибка связи с сайтом (тайм-аут, сброс, DNS, TLS) — не ошибка кода."""
    return bool(_NETWORK_TEXT.search(error or ""))


def is_timeout(error: Optional[str]) -> bool:
    """Страница не загрузилась вовремя — при перегрузке нашей сети это не вина сайта."""
    return bool(re.search(r"timeout|timed[ _]out|err_timed_out", error or "", re.I))


# пауза повтора временной ошибки: 10 мин, ×2, потолок — сутки
TRANSIENT_RETRY_BASE_SECONDS = 600.0
TRANSIENT_RETRY_MAX_SECONDS = 24 * 3600.0


def transient_retry_seconds(attempts: int, *, rng=None) -> float:
    """Пауза до следующей попытки после ``attempts`` неудач подряд (±20 %), не больше суток."""
    import random

    rng = rng or random
    delay = TRANSIENT_RETRY_BASE_SECONDS * (2 ** max(0, int(attempts) - 1))
    delay = min(delay, TRANSIENT_RETRY_MAX_SECONDS)
    return min(TRANSIENT_RETRY_MAX_SECONDS * 1.2, delay * rng.uniform(0.8, 1.2))


# --- шаблон адреса (F2): «выход» фото по шаблону ---------------------------------------------------
_DIGITS = re.compile(r"\d+")


def url_pattern(url: str) -> str:
    """Шаблон адреса на домене: путь, где числа → ``N``, и имена параметров без значений (по алфавиту).

    ``/office/453?active-tab=year-2021`` → ``/office/N?active-tab``; ``/en/person/368632/`` →
    ``/en/person/N``. По шаблону копится, сколько страниц разобрано и сколько новых фото они дали."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return ""
    path = _DIGITS.sub("N", unquote(parsed.path or "/")).rstrip("/") or "/"
    names = sorted({k for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                    if not urls.is_tracking_param(k, v)})
    return path + ("?" + "&".join(names) if names else "")


# --- пагинация (F3): страница 2, 3, … ленты — на той же глубине -----------------------------------
PAGINATION_KEYS = frozenset({"page", "p", "pg", "paged", "pagenum", "page_num", "pagenumber", "pn", "start",
                             "offset", "from", "skip", "list_page", "pageindex", "page_no", "страница"})
_PAGEN = re.compile(r"^pagen_\d+$", re.I)  # Bitrix: ?PAGEN_1=2
_PATH_PAGE = re.compile(r"/(?:page|p|pg|strana|stranica|list)[/_-]?\d+/?$", re.I)
_ROUTE_PAGE = re.compile(r"^(?:page|paged|p|pg|offset|start|from)[=/_-]?\d+$", re.I)


def _is_page_key(name: str) -> bool:
    low = name.lower()
    return low in PAGINATION_KEYS or bool(_PAGEN.match(low))


def _base_path(path: str) -> str:
    """Путь без хвоста пагинации ``/page/3``."""
    return _PATH_PAGE.sub("", (path or "/").rstrip("/") + "/").rstrip("/")


def is_pagination_link(candidate: str, source: str) -> bool:
    """``candidate`` — другая страница той же ленты, что и ``source``: отличается только номером страницы
    (``?page=3``, ``?PAGEN_1=3``, ``?from=40``, ``/page/3/``, ``#page=3``). Такая ссылка не уводит
    глубже — архив ленты доступен целиком при любой глубине обхода."""
    try:
        a, b = urlparse(candidate), urlparse(source)
    except ValueError:
        return False
    if urls.normalize_domain(candidate) != urls.normalize_domain(source):
        return False
    if _base_path(a.path) != _base_path(b.path):
        return False
    qa = {k: v for k, v in parse_qsl(a.query, keep_blank_values=True) if not urls.is_tracking_param(k, v)}
    qb = {k: v for k, v in parse_qsl(b.query, keep_blank_values=True) if not urls.is_tracking_param(k, v)}
    if {k: v for k, v in qa.items() if not _is_page_key(k)} != {k: v for k, v in qb.items() if not _is_page_key(k)}:
        return False
    page_a = {k: v for k, v in qa.items() if _is_page_key(k)}
    page_b = {k: v for k, v in qb.items() if _is_page_key(k)}
    if any(not str(v).strip().isdigit() for v in (*page_a.values(), *page_b.values())):
        return False
    if page_a != page_b:
        return True
    if (a.path or "").rstrip("/") != (b.path or "").rstrip("/"):
        return True  # /news/ ↔ /news/page/2/
    frag_a, frag_b = a.fragment or "", b.fragment or ""
    return frag_a != frag_b and bool(_ROUTE_PAGE.match(frag_a) or _ROUTE_PAGE.match(frag_b))
