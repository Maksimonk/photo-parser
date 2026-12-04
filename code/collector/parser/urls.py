"""URL/domain normalisation used for dedup keys and reporting."""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

# Рекламные и аналитические query-метки не меняют страницу/файл, но плодят
# «разные» URL: одна статья с ?ysclid= в начале, середине или в конце query
# — та же страница. Список по семействам; регистр не важен.
# Не трогаем значимые параметры (?id=, ?w=, ?page=, ?q=): они меняют ответ.
TRACKING_PREFIXES = (
    "utm_",   # Google Analytics / произвольная разметка кампаний
    "pk_",    # Matomo / Piwik
    "mtm_",   # Matomo
    "at_",    # Adobe Analytics
    "hsa_",   # HubSpot ads
    "gad_",   # Google Ads (gad_source, gad_campaignid, …)
    "oly_",   # Omeda
    "vero_",  # Vero
)

TRACKING_KEYS = {
    # Google Ads / Search
    "gclid",
    "gclsrc",
    "dclid",
    "wbraid",
    "gbraid",
    "srsltid",
    "_ga",
    "_gl",
    # Яндекс: Директ, Поиск, Метрика. ysclid часто не в конце строки.
    "yclid",
    "ysclid",
    "ymclid",
    "yadclid",
    "etext",
    "_openstat",
    "erid",
    # Meta / Instagram (шаринг: ?utm_source=ig_web_copy_link)
    "fbclid",
    "fb_action_ids",
    "fb_action_types",
    "fb_source",
    "igshid",
    "igsh",
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "utm_referrer",
    # прочие click-id рекламных сетей
    "msclkid",
    "ttclid",
    "twclid",
    "li_fat_id",
    "epik",
    "sccid",
    "rdt_cid",
    "tblci",
    "irclickid",
    "mc_cid",
    "mc_eid",
    "_hsenc",
    "_hsmi",
    "mkt_tok",
    "wickedid",
    # общие referrer-метки (уже снимались раньше); from/source/ref с числом — не метка, а номер
    # (``?from=20`` — пагинация ленты): см. VALUE_SENSITIVE_KEYS
    "ref",
    "ref_src",
    "referrer",
    "share_id",
    "spm",
    "from",
    "source",
}

# Эти метки снимаются, только если значение не число: ``?from=vk`` — откуда пришли, ``?from=20`` —
# с какой записи показывать ленту (пагинация, страницы 2, 3, … — разные страницы).
VALUE_SENSITIVE_KEYS = frozenset({"from", "source", "ref"})
_NUMBER = re.compile(r"^\d+$")

DEFAULT_PORTS = {"http": "80", "https": "443"}


def is_tracking_param(name: str, value: Optional[str] = None) -> bool:
    """Query-ключ — рекламная/аналитическая метка, а не содержимое страницы.

    ``value`` — значение параметра: ``from``/``source``/``ref`` с числом — не метка (пагинация)."""
    key = (name or "").lower()
    if not key:
        return False
    if key in TRACKING_KEYS:
        if key in VALUE_SENSITIVE_KEYS and value is not None and _NUMBER.match(value.strip()):
            return False
        return True
    return any(key.startswith(prefix) for prefix in TRACKING_PREFIXES)


def ascii_host(host: str) -> str:
    """Хост в ASCII: кириллический домен — в punycode (``сайт.рф`` → ``xn--80aswg.xn--p1ai``).

    Один сайт — один ключ: браузер отдаёт ссылки страницы в punycode, а человек вписывает домен
    по-русски. Не переводится (битая метка) — как есть."""
    host = (host or "").lower().rstrip(".")
    if not host or host.isascii():
        return host
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError:
        return host


def host_of(url: str) -> str:
    """Хост без протокола, порта и завершающей точки, в нижнем регистре, в ASCII (punycode)."""
    try:
        netloc = urlparse(url).hostname or ""
    except ValueError:
        return ""
    return ascii_host(netloc)


def normalize_domain(url: str) -> str:
    """Хост без ведущего `www.`.

    `www` снимаем: `example.com` и `www.example.com` — один и тот же сайт,
    иначе статистика по доменам расползается на два ряда.
    Остальные поддомены сохраняем: `cdn.example.com` и `blog.example.com`
    ведут себя по-разному, и склеивать их до registrable domain нельзя
    без списка публичных суффиксов (лишняя зависимость).
    """
    host = host_of(url)
    return host[4:] if host.startswith("www.") else host


def _kept_query_pairs(query: str, *, sort: bool) -> list[tuple[str, str]]:
    """Оставить значимые параметры. Порядок в строке не важен — метка может быть где угодно."""
    kept = [
        (key, value)
        for key, value in parse_qsl(query, keep_blank_values=True)
        if not is_tracking_param(key, value)
    ]
    if sort:
        kept.sort()
    return kept


def _clean_query(query: str) -> str:
    return urlencode(_kept_query_pairs(query, sort=True))


# `#…`, который меняет содержимое страницы (D-097): маршрут одностраничного сайта (`#!/news/2`,
# `#/page/2`) и номер страницы ленты (`#page=2`, `#p2`). Обычный якорь (`#comments`) — та же страница.
_ROUTE_FRAGMENT = re.compile(r"^(?:!?/.+|(?:page|paged|p|pg|offset|start|from)[=/_-]?\d+)$", re.I)


def route_fragment(url: str) -> str:
    """Значимый `#…` адреса (без `#`) или пустая строка."""
    try:
        fragment = urlparse(url).fragment
    except ValueError:
        return ""
    return fragment if fragment and _ROUTE_FRAGMENT.match(fragment) else ""


def strip_tracking_url(url: str) -> str:
    """Тот же http(s) URL, но без tracking-меток и `#якоря` (маршрут `#!/…`, `#page=2` — остаётся).

    Схему, хост и путь не трогаем: это адрес для записи в БД и для открытия.
    Query разбирается целиком (`parse_qsl`), поэтому `ysclid=` в начале,
    середине или в конце даёт один результат. Оставшиеся параметры
    сохраняют исходный порядок. Не http(s) (data:, mailto:) — как есть.
    """
    if not url:
        return ""
    try:
        parsed = urlparse(url)
    except ValueError:
        return url
    scheme = (parsed.scheme or "").lower()
    if scheme and scheme not in ("http", "https"):
        return url
    query = urlencode(_kept_query_pairs(parsed.query, sort=False))
    fragment = parsed.fragment if parsed.fragment and _ROUTE_FRAGMENT.match(parsed.fragment) else ""
    return urlunparse(parsed._replace(query=query, fragment=fragment))


def stored_http_url(url: str) -> str:
    """URL для колонок `links.url` / `images.source_url`: без меток, либо исходная строка."""
    cleaned = strip_tracking_url(url)
    return cleaned or url


def url_key(url: str) -> str:
    """Ключ уникальности URL изображения.

    Схема отбрасывается (http/https отдают один и тот же файл), `www` снимается,
    fragment выбрасывается (сервер его не видит), tracking-параметры вычищаются,
    остальные параметры сортируются. Значимые для картинки параметры
    (`?w=1200`, подписи CDN) сохраняются — они меняют отдаваемый файл.
    """
    if not url:
        return ""
    try:
        parsed = urlparse(url)
    except ValueError:
        return url
    host = normalize_domain(url)
    try:
        port = parsed.port
    except ValueError:
        # http://host:abc/ — битый порт: у такого URL нет ключа, вызывающий его пропустит
        return ""
    if port and str(port) != DEFAULT_PORTS.get(parsed.scheme or "", ""):
        host = f"{host}:{port}"
    query = _clean_query(parsed.query)
    key = f"{host}{quote_non_ascii(parsed.path)}"
    if query:
        key = f"{key}?{query}"
    return key or url


_NON_ASCII = re.compile(r"[^\x00-\x7f]+")


def quote_non_ascii(text: str) -> str:
    """Не-ASCII символы — в %XX (UTF-8), остальное как есть: ``/Новости`` и ``/%D0%9D…`` — один ключ."""
    if not text or text.isascii():
        return text
    return _NON_ASCII.sub(lambda m: quote(m.group(0), safe=""), text)


def rekey(key: str) -> str:
    """Старый ключ (``url_key``/``page_url_key``) → нынешний: хост в punycode, не-ASCII пути в %XX.

    Для пересчёта уже записанных ключей без исходного адреса (миграция). ASCII-ключ не меняется."""
    if not key or key.isascii():
        return key
    cut = len(key)
    for sep in ("/", "?", "#"):
        pos = key.find(sep)
        if pos != -1:
            cut = min(cut, pos)
    host, rest = key[:cut], key[cut:]
    port = ""
    if ":" in host:
        host, _, port = host.rpartition(":")
        port = ":" + port
    return f"{ascii_host(host)}{port}{quote_non_ascii(rest)}"


def page_url_key(url: str) -> str:
    """Ключ страницы для очереди обхода: как ``url_key``, плюс схлопывание ``/`` и маршрут ``#…``.

    ``https://example.com``, ``https://example.com/`` и ``https://www.example.com/``
    — одна и та же страница; для картинок конечный слэш в пути значим, здесь нет.
    """
    key = url_key(url)
    if not key:
        return key
    route = route_fragment(url)  # `#!/news/2`, `#page=2` — другая страница (D-097)
    if "?" in key:
        path, _, query = key.partition("?")
        path = path.rstrip("/") or path
        key = f"{path}?{query}"
    else:
        key = key.rstrip("/") or key
    return f"{key}#{route}" if route else key


def same_page_url(left: str, right: str) -> bool:
    """Одна страница: без www, без конечного ``/``, без tracking (``utm_source``, ``ysclid``, …)."""
    a = page_url_key(left)
    b = page_url_key(right)
    return bool(a) and a == b


def rules_fingerprint() -> str:
    """Отпечаток правил этого модуля: поменялись — ключи, записанные по старым правилам, пересмотреть
    (очистка ``links``, индекс внешних баз)."""
    import hashlib

    try:
        with open(__file__, "rb") as fh:
            return hashlib.sha1(fh.read()).hexdigest()[:12]
    except OSError:
        return "unknown"
