"""robots.txt: что можно открывать и с какой паузой (RFC 9309).

* 200 — разбираем правила (``urllib.robotparser``), токен агента ``photo-parser``,
  иначе правила для ``*``;
* 4xx (нет файла, 401/403) — ограничений нет (так велит RFC);
* 5xx, таймаут, обрыв — «недоступен»: считаем всё запрещённым и спрашиваем снова
  через час (RFC: при недоступности — полный запрет);
* больше 500 КиБ читаем только начало.

Кэш — в памяти на прогон и в таблице ``sites`` (текст, код, время), чтобы новый
прогон не перекачивал robots.txt каждые пять минут. Свежесть — сутки.

Запрет применяется к найденным обходом ссылкам. Явно заданный человеком URL
(стартовая страница) открывается, но с предупреждением — решение в DECISIONS.md.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

from . import urls
from .activity import log as activity_log

AGENT_TOKEN = "photo-parser"
FETCH_USER_AGENT = "Mozilla/5.0 (compatible; photo-parser; +robots.txt)"
FRESH_SECONDS = 24 * 3600
UNREACHABLE_RETRY_SECONDS = 3600
MAX_ROBOTS_BYTES = 500 * 1024
FETCH_TIMEOUT = 10.0


@dataclass
class RobotsRules:
    status: int  # HTTP-код; 0 — не достучались
    parser: Optional[RobotFileParser]
    fetched_at: float

    @property
    def unreachable(self) -> bool:
        return self.status == 0 or self.status >= 500

    def allows(self, url: str) -> bool:
        if self.unreachable:
            return False
        if self.parser is None:  # 4xx: правил нет
            return True
        return self.parser.can_fetch(AGENT_TOKEN, url)

    def crawl_delay(self) -> Optional[float]:
        if self.parser is None:
            return None
        delay = self.parser.crawl_delay(AGENT_TOKEN)
        if delay is None:
            rate = self.parser.request_rate(AGENT_TOKEN)
            if rate is not None and rate.requests:
                return float(rate.seconds) / float(rate.requests)
            return None
        return float(delay)


Fetcher = Callable[[str], tuple[int, str]]


def http_fetch(url: str) -> tuple[int, str]:
    """(код, текст). Сеть недоступна — (0, '')."""
    request = urllib.request.Request(url, headers={"User-Agent": FETCH_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT) as resp:
            body = resp.read(MAX_ROBOTS_BYTES)
            return int(resp.status), body.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), ""
    except Exception:  # noqa: BLE001 — DNS, TLS, таймаут, обрыв
        return 0, ""


def _parse(text: str) -> RobotFileParser:
    parser = RobotFileParser()
    parser.parse(text.splitlines())
    return parser


class RobotsReason(str):
    """Причина запрета; ``temporary`` — robots.txt не скачался (повторить позже), а не запрет."""

    def __new__(cls, text: str, *, temporary: bool = False, retry_in: Optional[float] = None):
        obj = super().__new__(cls, text)
        obj.temporary = temporary
        obj.retry_in = retry_in
        return obj


class RobotsPolicy:
    """Решение «можно ли» по URL; кэш в памяти и в ``sites``."""

    def __init__(self, sites=None, *, enabled: bool = True, fetch: Optional[Fetcher] = None):
        self.sites = sites
        self.enabled = enabled
        self._fetch = fetch
        self._cache: dict[str, RobotsRules] = {}

    @staticmethod
    def _origin(url: str) -> Optional[str]:
        try:
            parsed = urlparse(url)
        except ValueError:
            return None
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return None
        return f"{parsed.scheme}://{parsed.netloc}"

    def rules_for(self, url: str) -> Optional[RobotsRules]:
        origin = self._origin(url)
        if origin is None:
            return None
        now = time.time()
        cached = self._cache.get(origin)
        if cached is not None and not self._stale(cached, now):
            return cached
        domain = urls.normalize_domain(url)
        stored = self._load_stored(domain, now)
        if stored is not None:
            self._cache[origin] = stored
            return stored
        fetch = self._fetch or globals()["http_fetch"]
        status, text = fetch(f"{origin}/robots.txt")
        if status == 0:
            from . import netguard

            if netguard.enabled() and not netguard.guard().online([url], force=True):
                # нет интернета — не «robots.txt недоступен»: ничего не кэшируем, ждём связь
                raise netguard.NetworkDown("robots.txt: нет связи")
        if 200 <= status < 300:
            rules = RobotsRules(status, _parse(text), now)
        elif 400 <= status < 500:
            rules = RobotsRules(status, None, now)
        else:
            rules = RobotsRules(status, None, now)
            activity_log("robots_unreachable", origin, f"status={status}", level="warn")
        self._cache[origin] = rules
        self._store(domain, origin, status, text, now)
        return rules

    @staticmethod
    def _stale(rules: RobotsRules, now: float) -> bool:
        ttl = UNREACHABLE_RETRY_SECONDS if rules.unreachable else FRESH_SECONDS
        return now - rules.fetched_at > ttl

    def _load_stored(self, domain: str, now: float) -> Optional[RobotsRules]:
        if self.sites is None or not domain:
            return None
        row = self.sites.get(domain)
        if row is None or row["robots_fetched_at"] is None:
            return None
        status = int(row["robots_status"] or 0)
        text = row["robots_txt"] or ""
        parser = _parse(text) if 200 <= status < 300 else None
        rules = RobotsRules(status, parser, float(row["robots_fetched_at"]))
        return None if self._stale(rules, now) else rules

    def _store(self, domain: str, origin: str, status: int, text: str, now: float) -> None:
        if self.sites is None or not domain:
            return
        self.sites.ensure(domain)
        rules = self._cache.get(origin)
        delay = rules.crawl_delay() if rules is not None else None
        self.sites.db.execute(
            "UPDATE sites SET robots_txt = ?, robots_status = ?, robots_fetched_at = ?, "
            "crawl_delay = ?, base_url = COALESCE(base_url, ?), updated_at = ? WHERE domain = ?",
            (text[:MAX_ROBOTS_BYTES], status, now, delay, origin, now, domain),
        )

    def disallow_reason(self, url: str) -> Optional[str]:
        """Причина запрета или None (можно)."""
        if not self.enabled:
            return None
        rules = self.rules_for(url)
        if rules is None or rules.allows(url):
            return None
        if rules.unreachable:
            return RobotsReason(
                f"robots.txt недоступен (HTTP {rules.status or 'нет связи'}) — по RFC 9309 пока не открываем",
                temporary=True, retry_in=UNREACHABLE_RETRY_SECONDS)
        return "запрещено robots.txt"

    def crawl_delay(self, url: str) -> Optional[float]:
        if not self.enabled:
            return None
        rules = self.rules_for(url)
        return rules.crawl_delay() if rules is not None else None
