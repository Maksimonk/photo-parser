"""Site crawl: photos, then same-domain unparsed, then external sites."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence
from urllib.parse import urljoin, urlparse

from . import urls
from .block import BlockPolicy, notify_blocked
from .db import BlockedAttemptRepository, LinkRepository
from .filters import IMAGE_EXT

# не уводить залогиненную сессию
_SKIP_PATH_MARKERS = (
    "/logout", "/log-out", "/signout", "/sign-out", "/sign_out",
)
_SKIP_SCHEMES = ("mailto", "tel", "javascript", "data", "blob", "file")


VisitFn = Callable[..., Sequence[str]]


@dataclass
class CrawlStats:
    pages: int = 0
    skipped_parsed: int = 0
    links_stored: int = 0
    visit_errors: int = 0
    blocked_skipped: int = 0
    blocked_warned: int = 0
    visited: list[str] = field(default_factory=list)


def page_domain(url: str) -> str:
    """Домен страницы без www: свой сайт vs внешние ссылки."""
    return urls.normalize_domain(url)


def is_followable(url: str) -> bool:
    """Страница в очередь: http(s), не mailto/картинка/logout. Свой сайт и внешние."""
    if not url:
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    scheme = (parsed.scheme or "").lower()
    if scheme in _SKIP_SCHEMES:
        return False
    if scheme not in ("http", "https"):
        return False
    if not page_domain(url):
        return False
    path = (parsed.path or "").lower()
    if any(marker in path for marker in _SKIP_PATH_MARKERS):
        return False
    if path.endswith(IMAGE_EXT):
        return False
    return True


def resolve_hrefs(raw: Sequence[str], page_url: str) -> list[str]:
    """Абсолютные http(s) URL из href, без дублей по page_url_key."""
    seen: set[str] = set()
    out: list[str] = []
    for href in raw:
        if not href:
            continue
        try:
            absolute = urljoin(page_url, href.strip())
        except ValueError:
            continue
        key = urls.page_url_key(absolute)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(absolute)
    return out


def crawl_site(
    start_url: str,
    *,
    visit: VisitFn,
    links: LinkRepository,
    crawl_depth: int,
    max_pages: int = 200,
    site_domain: Optional[str] = None,
    stop: Optional[Callable[[], bool]] = None,
    same_domain_only: bool = False,
    reparse_domain: bool = False,
    reparse_all: bool = False,
    time_limit_seconds: Optional[float] = None,
    block_policy: Optional[BlockPolicy] = None,
    blocked_attempts: Optional[BlockedAttemptRepository] = None,
    run_id: Optional[int] = None,
) -> CrawlStats:
    """Сначала стартовая страница (фото + сбор ссылок), потом unparsed.

    Пока на текущем ``page_domain`` есть хотя бы одна ссылка со ``status IS NULL``,
    ходим только по ним. На внешние домены — только когда свой сайт (доступный
    в пределах ``crawl_depth``) исчерпан. Новый сайт сам становится page_domain.

    ``visit(url, depth, is_first)`` возвращает сырые href со страницы.
    ``crawl_depth=0`` — только старт; ``1`` — старт и ссылки с него, и т.д.
    Страницы со ``status='parsed'`` не открываются, кроме явного start_url
    (и кроме ``reparse_domain`` / ``reparse_all``).
    ``same_domain_only`` — не уходить на внешние домены (режим «весь сайт»).
    ``time_limit_seconds`` — потолок времени прогона; None = без лимита.
    ``block_policy`` — списки запретов: уведомление всегда, визит только если
    соответствующий allow-флаг не ``false``.
    """
    start_domain = site_domain or page_domain(start_url)
    current_domain = start_domain
    stats = CrawlStats()
    if crawl_depth < 0:
        crawl_depth = 0
    max_pages = max(1, max_pages)
    deadline = (
        time.monotonic() + time_limit_seconds
        if time_limit_seconds is not None and time_limit_seconds >= 0
        else None
    )

    # url_key страниц, которые уже трогали в этом запуске (успех или вылет).
    # Нужен, чтобы сломанный URL со status NULL не крутился в цикле до max_pages.
    attempted: set[str] = set()

    def timed_out() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def should_reparse(url: str) -> bool:
        if reparse_all:
            return True
        if reparse_domain and page_domain(url) == start_domain:
            return True
        return False

    def process(url: str, depth: int, is_first: bool) -> None:
        attempted.add(urls.page_url_key(url))
        if block_policy is not None:
            hit = block_policy.evaluate(url)
            notify_blocked(
                url, hit, attempts=blocked_attempts, run_id=run_id
            )
            if hit.skip:
                stats.blocked_skipped += 1
                return
            if hit.matched:
                stats.blocked_warned += 1
        links.mark_parsing(
            url, source_url=url, depth=depth, allow_reparse=should_reparse(url) or is_first
        )

        def record_hrefs(raw_hrefs: Sequence[str]) -> None:
            followable = [
                u for u in resolve_hrefs(raw_hrefs, url) if is_followable(u)
            ]
            if not followable:
                return
            stored = links.add_discovered(
                followable, source_url=url, depth=depth + 1
            )
            stats.links_stored += stored

        try:
            raw_hrefs = visit(url, depth, is_first, record_hrefs=record_hrefs)
            record_hrefs(raw_hrefs)
            # parsed — только после полного успеха (фото + ссылки).
            links.mark_parsed(url, source_url=url, depth=depth)
        except Exception:
            stats.visit_errors += 1
            links.mark_failed(url)
            raise
        stats.pages += 1
        stats.visited.append(url)

    process(start_url, 0, True)

    while stats.pages < max_pages and crawl_depth >= 1:
        if timed_out():
            print("[*] Лимит времени прогона исчерпан")
            break
        if stop and stop():
            break
        nxt = links.next_unparsed(
            current_domain,
            max_depth=crawl_depth,
            exclude_keys=attempted,
            reparse_domain=reparse_domain,
            reparse_all=reparse_all,
            same_domain_only=same_domain_only,
            start_domain=start_domain,
        )
        if nxt is None:
            break
        url = nxt["url"]
        depth = int(nxt["depth"])
        nxt_domain = nxt["domain"] or page_domain(url)
        if nxt_domain and nxt_domain != current_domain:
            if same_domain_only:
                break
            print(
                f"[*] Домен {current_domain} исчерпан, переход на {nxt_domain}"
            )
            current_domain = nxt_domain
        if links.is_parsed(url) and not should_reparse(url):
            stats.skipped_parsed += 1
            continue
        try:
            process(url, depth, False)
        except Exception as e:  # noqa: BLE001 — страница сломалась, идём дальше
            print(
                f"[!] Страница не разобрана ({url}): {type(e).__name__}: {e} "
                f"— status=failed, повторю в следующем запуске"
            )
            continue

    return stats