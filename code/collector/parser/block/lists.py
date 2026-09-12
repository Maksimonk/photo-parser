"""Списки доменов, ссылок и regexp: совпадение и правки из меню."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlparse

from .. import urls


@dataclass
class Blocklist:
    domains: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    patterns: list[str] = field(default_factory=list)
    _compiled: Optional[list[tuple[str, re.Pattern[str]]]] = field(
        default=None, repr=False, compare=False
    )

    def domain_set(self) -> set[str]:
        return {normalize_listed_domain(d) for d in self.domains if d}

    def url_keys(self) -> set[str]:
        return {urls.page_url_key(u) for u in self.urls if u and urls.page_url_key(u)}

    def compiled_patterns(self) -> list[tuple[str, re.Pattern[str]]]:
        if self._compiled is None:
            compiled: list[tuple[str, re.Pattern[str]]] = []
            for raw in self.patterns:
                try:
                    compiled.append((raw, re.compile(raw, re.IGNORECASE)))
                except re.error:
                    continue
            self._compiled = compiled
        return self._compiled

    def invalidate(self) -> None:
        self._compiled = None

    def matches_domain(self, url: str) -> bool:
        host = urls.normalize_domain(url)
        return bool(host) and any(domain_covers_host(listed, host) for listed in self.domain_set())

    def matches_url(self, url: str) -> bool:
        key = urls.page_url_key(url)
        return bool(key) and key in self.url_keys()

    def matching_domains(self, url: str) -> list[str]:
        """Строки из domains.txt, которые накрыли хост (включая родителя)."""
        host = urls.normalize_domain(url)
        if not host:
            return []
        found: list[str] = []
        seen: set[str] = set()
        for raw in self.domains:
            listed = normalize_listed_domain(raw)
            if not listed or listed in seen or not domain_covers_host(listed, host):
                continue
            seen.add(listed)
            found.append(raw)
        return found

    def matching_urls(self, url: str) -> list[str]:
        """Строки из urls.txt с тем же ключом страницы."""
        key = urls.page_url_key(url)
        if not key:
            return []
        found: list[str] = []
        seen: set[str] = set()
        for raw in self.urls:
            listed = urls.page_url_key(raw)
            if not listed or listed in seen or listed != key:
                continue
            seen.add(listed)
            found.append(raw)
        return found

    def matching_patterns(self, url: str) -> list[str]:
        """Все шаблоны, которые накрыли URL / ключ страницы / домен."""
        candidates = [url, urls.page_url_key(url), urls.normalize_domain(url)]
        found: list[str] = []
        for raw, compiled in self.compiled_patterns():
            if any(text and compiled.search(text) for text in candidates):
                found.append(raw)
        return found

    def matching_pattern(self, url: str) -> Optional[str]:
        """Первый шаблон, который накрыл URL / ключ страницы / домен."""
        found = self.matching_patterns(url)
        return found[0] if found else None

    def matching_lines(self, url: str) -> list[str]:
        """Конкретные строки запрета: домены, ссылки и шаблоны, все сразу."""
        return [
            *self.matching_domains(url),
            *self.matching_urls(url),
            *self.matching_patterns(url),
        ]


def domain_covers_host(listed: str, host: str) -> bool:
    """``youtube.com`` накрывает ``music.youtube.com``, но не ``notyoutube.com``."""
    if not listed or not host:
        return False
    return host == listed or host.endswith("." + listed)


def normalize_listed_domain(raw: str) -> str:
    """`example.com`, `www.example.com`, `https://ads.com/x` → один домен."""
    text = (raw or "").strip()
    if not text:
        return ""
    if "://" in text or text.startswith("//") or "/" in text or ":" in text:
        if text.startswith("//"):
            text = "https:" + text
        elif "://" not in text:
            text = "https://" + text
        return urls.normalize_domain(text)
    return urls.normalize_domain("https://" + text)


def normalize_listed_url(raw: str) -> str:
    """Полный URL для списка ссылок. Без схемы считаем https."""
    text = (raw or "").strip()
    if not text:
        return ""
    if text.startswith("//"):
        text = "https:" + text
    elif "://" not in text:
        text = "https://" + text.lstrip("/")
    try:
        parsed = urlparse(text)
    except ValueError:
        return ""
    if (parsed.scheme or "").lower() not in ("http", "https"):
        return ""
    if not urls.normalize_domain(text):
        return ""
    return urls.stored_http_url(text)


def normalize_listed_pattern(raw: str) -> str:
    """Проверить, что это компилируемое regexp. Иначе ValueError."""
    text = (raw or "").strip()
    if not text:
        return ""
    try:
        re.compile(text, re.IGNORECASE)
    except re.error as e:
        raise ValueError(f"некорректное регулярное выражение: {e}") from e
    return text


def _split_items(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def apply_blocklist_assignment(blocklist: Blocklist, kind: str, op: str, raw: str) -> Blocklist:
    """Применить ``+=`` / ``-=`` / ``=`` к domains, urls или patterns."""
    if kind == "domain_list":
        current = blocklist.domains
        hint = "blocked_domains+=example.com"

        def canon(item: str) -> str:
            return normalize_listed_domain(item)

        def key_of(item: str) -> str:
            return normalize_listed_domain(item)

        pieces = _split_items(raw)
    elif kind == "url_list":
        current = blocklist.urls
        hint = "blocked_urls+=https://example.com/page"

        def canon(item: str) -> str:
            return normalize_listed_url(item)

        def key_of(item: str) -> str:
            return urls.page_url_key(item)

        pieces = _split_items(raw)
    elif kind == "pattern_list":
        current = blocklist.patterns
        hint = "blocked_patterns+=/(login|cart)(/|$)"

        def canon(item: str) -> str:
            return normalize_listed_pattern(item)

        def key_of(item: str) -> str:
            return item

        # запятая в regexp значима — один шаблон на присваивание
        pieces = [raw.strip()] if raw.strip() else []
    else:
        raise ValueError(f"неизвестный список запретов: {kind}")

    if op == "=" and raw.strip().lower() in ("none", "null", "-"):
        current.clear()
        blocklist.invalidate()
        return blocklist

    items = [canon(part) for part in pieces]
    items = [item for item in items if item]
    if not items:
        raise ValueError(hint)

    if op == "=":
        seen: set[str] = set()
        replaced: list[str] = []
        for item in items:
            k = key_of(item)
            if not k or k in seen:
                continue
            seen.add(k)
            replaced.append(item)
        current[:] = replaced
        _sort_items(current)
        blocklist.invalidate()
        return blocklist

    if op == "+=":
        have = {key_of(item) for item in current}
        for item in items:
            k = key_of(item)
            if k and k not in have:
                current.append(item)
                have.add(k)
        _sort_items(current)
        blocklist.invalidate()
        return blocklist

    if op == "-=":
        drop = {key_of(item) for item in items}
        current[:] = [item for item in current if key_of(item) not in drop]
        _sort_items(current)
        blocklist.invalidate()
        return blocklist

    raise ValueError("список запретов: используйте =, += или -=")


def _sort_items(items: list[str]) -> None:
    items.sort(key=str.casefold)


def sorted_blocklist_items(items: list[str]) -> list[str]:
    return sorted(items, key=str.casefold)


def format_blocklist_lines(items: list[str]) -> list[str]:
    """Пункты для таблицы настроек: по строке, по алфавиту. Пусто — None."""
    if not items:
        return ["None"]
    return sorted_blocklist_items(items)


def format_blocklist_value(items: list[str], *, limit: int = 48) -> str:
    if not items:
        return "None"
    lines = format_blocklist_lines(items)
    if len(lines) == 1 and len(lines[0]) <= limit:
        return lines[0]
    return "\n".join(lines)
