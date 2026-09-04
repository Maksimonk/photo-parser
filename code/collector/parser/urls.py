"""URL/domain normalisation used for dedup keys and reporting."""

from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlparse

# tracking-параметры не влияют на содержимое файла, но плодят «разные» URL
TRACKING_PREFIXES = ("utm_", "pk_", "mtm_", "at_")
TRACKING_KEYS = {
    "fbclid", "gclid", "dclid", "yclid", "ysclid", "igshid", "igsh", "mc_cid",
    "mc_eid", "_ga", "_gl", "ref", "ref_src", "referrer", "share_id", "spm",
    "from", "source",
}

DEFAULT_PORTS = {"http": "80", "https": "443"}


def host_of(url: str) -> str:
    """Хост без протокола, порта и завершающей точки, в нижнем регистре."""
    try:
        netloc = urlparse(url).hostname or ""
    except ValueError:
        return ""
    return netloc.lower().rstrip(".")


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


def _clean_query(query: str) -> str:
    kept = [
        (k, v)
        for k, v in parse_qsl(query, keep_blank_values=True)
        if k.lower() not in TRACKING_KEYS
        and not any(k.lower().startswith(p) for p in TRACKING_PREFIXES)
    ]
    # порядок параметров не меняет ресурс — сортируем, чтобы ключ был стабилен
    kept.sort()
    return urlencode(kept)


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
    port = parsed.port
    if port and str(port) != DEFAULT_PORTS.get(parsed.scheme or "", ""):
        host = f"{host}:{port}"
    query = _clean_query(parsed.query)
    key = f"{host}{parsed.path}"
    if query:
        key = f"{key}?{query}"
    return key or url


def page_url_key(url: str) -> str:
    """Ключ страницы для очереди обхода: как ``url_key``, плюс схлопывание ``/``.

    ``https://example.com``, ``https://example.com/`` и ``https://www.example.com/``
    — одна и та же страница; для картинок конечный слэш в пути значим, здесь нет.
    """
    key = url_key(url)
    if not key:
        return key
    if "?" in key:
        path, _, query = key.partition("?")
        path = path.rstrip("/") or path
        return f"{path}?{query}"
    return key.rstrip("/") or key
