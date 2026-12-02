"""Решение: уведомление, пропуск или парсинг вопреки списку."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .. import urls
from ..activity import log as activity_log
from .lists import Blocklist


@dataclass(frozen=True)
class BlockHit:
    by_domain: bool
    by_url: bool
    by_pattern: bool
    skip: bool
    messages: tuple[str, ...]
    matched_pattern: Optional[str] = None
    matched_lines: tuple[str, ...] = ()
    external: Optional[str] = None  # имя внешней базы ссылок, где есть эта страница / домен (D-089)

    @property
    def matched(self) -> bool:
        return self.by_domain or self.by_url or self.by_pattern or bool(self.external)


@dataclass(frozen=True)
class BlockPolicy:
    blocklist: Blocklist
    allow_blocked_domains: Optional[bool] = None
    allow_blocked_urls: Optional[bool] = None
    allow_blocked_patterns: Optional[bool] = None
    external: Any = None  # external_links.ExternalIndex: ссылки, которые есть в других базах (D-089)

    def evaluate(self, url: str) -> BlockHit:
        hit = self._evaluate_lists(url)
        if hit.skip or self.external is None:
            return hit
        name = self.external.match(url)
        if not name:
            return hit
        message = f"[*] {url}: есть во внешней базе «{name}» — не беру"
        return BlockHit(by_domain=hit.by_domain, by_url=hit.by_url, by_pattern=hit.by_pattern, skip=True,
                        messages=(*hit.messages, message), matched_pattern=hit.matched_pattern,
                        matched_lines=(*hit.matched_lines, f"внешняя база: {name}"), external=name)

    def _evaluate_lists(self, url: str) -> BlockHit:
        domain_lines = self.blocklist.matching_domains(url)
        url_lines = self.blocklist.matching_urls(url)
        pattern_lines = self.blocklist.matching_patterns(url)
        by_domain = bool(domain_lines)
        by_url = bool(url_lines)
        by_pattern = bool(pattern_lines)
        pattern = pattern_lines[0] if pattern_lines else None
        matched_lines = tuple([*domain_lines, *url_lines, *pattern_lines])
        skip_domain = by_domain and self.allow_blocked_domains is not True
        skip_url = by_url and self.allow_blocked_urls is not True
        skip_pattern = by_pattern and self.allow_blocked_patterns is not True
        messages: list[str] = []
        if by_domain:
            messages.append(
                _restriction_message(
                    kind="domain",
                    target=urls.normalize_domain(url),
                    allow=self.allow_blocked_domains,
                    skip=skip_domain,
                )
            )
        if by_url:
            messages.append(
                _restriction_message(
                    kind="url",
                    target=url,
                    allow=self.allow_blocked_urls,
                    skip=skip_url,
                )
            )
        if by_pattern:
            messages.append(
                _restriction_message(
                    kind="pattern",
                    target=pattern or "",
                    allow=self.allow_blocked_patterns,
                    skip=skip_pattern,
                )
            )
        return BlockHit(
            by_domain=by_domain,
            by_url=by_url,
            by_pattern=by_pattern,
            skip=skip_domain or skip_url or skip_pattern,
            messages=tuple(messages),
            matched_pattern=pattern,
            matched_lines=matched_lines,
        )


def _restriction_message(*, kind: str, target: str, allow: Optional[bool], skip: bool) -> str:
    if kind == "domain":
        listed = f"Домен {target} в списке запрещённых"
        flag = "allow_blocked_domains"
    elif kind == "url":
        listed = f"Сайт {target} в списке запрещённых ссылок"
        flag = "allow_blocked_urls"
    else:
        listed = f"URL подходит под запрещённый шаблон {target}"
        flag = "allow_blocked_patterns"
    if skip:
        return f"[!] {listed} — не парсю"
    return f"[!] {listed} ({flag}=true) — парсю"


def load_policy() -> BlockPolicy:
    from ..settings import load_settings
    from .store import load_blocklist

    settings = load_settings()
    from ..external_links import load_index

    return BlockPolicy(
        load_blocklist(),
        settings.allow_blocked_domains,
        settings.allow_blocked_urls,
        settings.allow_blocked_patterns,
        external=load_index(),  # внешние базы ссылок (D-089): изменившиеся — перечитать сейчас
    )


EXTERNAL_PRINT_LIMIT = 20
_external_said = 0


def notify_blocked(
    url: str,
    hit: BlockHit,
    *,
    attempts: Any = None,
    run_id: Optional[int] = None,
) -> None:
    """Печать уведомлений и запись попытки в БД, если репозиторий передан."""
    global _external_said
    lists_hit = hit.by_domain or hit.by_url or hit.by_pattern
    for message in hit.messages:
        if hit.external and not lists_hit and message == hit.messages[-1]:
            # внешних совпадений бывают тысячи: первые 20 строкой, дальше — только в журнал действий
            _external_said += 1
            if _external_said > EXTERNAL_PRINT_LIMIT:
                continue
            if _external_said == EXTERNAL_PRINT_LIMIT:
                message += " (дальше такие не пишу — «Обзор сбора → Журнал», external_skip)"
        print(message)
    if hit.external:
        activity_log("external_skip", url, f"внешняя база: {hit.external}")
    elif hit.matched:
        activity_log(
            "block_skip" if hit.skip else "block_parse_anyway",
            url,
            "; ".join(hit.messages),
            level="warn",
        )
    if attempts is None or not hit.matched or (hit.external and not lists_hit):
        return
    attempts.record(
        url,
        run_id=run_id,
        by_domain=hit.by_domain,
        by_url=hit.by_url,
        by_pattern=hit.by_pattern,
        matched_pattern=hit.matched_pattern,
        matched_lines=hit.matched_lines,
        parsed_anyway=not hit.skip,
    )
