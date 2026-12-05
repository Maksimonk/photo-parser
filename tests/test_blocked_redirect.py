"""Адрес не в запретах, но переводит на запрещённый домен (owner 05.12.2026: ссылка → YouTube)."""

from __future__ import annotations

import pytest

from parser import browser
from parser.block import Blocklist, apply_blocklist_assignment, save_blocklist
from parser.db import LinkRepository
from parser.outcomes import BlockedRedirect


def _block(domains: str) -> None:
    bl = Blocklist()
    if domains:
        apply_blocklist_assignment(bl, "domain_list", "+=", domains)
    save_blocklist(bl)
    browser._POLICY_CACHE.clear()


def test_redirect_to_blocked_domain_is_refused(dataset):
    _block("youtube.com")
    with pytest.raises(BlockedRedirect) as err:
        browser.check_redirect_target("https://short.example/v/1", "https://www.youtube.com/watch?v=x")
    assert "youtube.com" in err.value.detail and err.value.link_status == "blocked"
    browser.check_redirect_target("https://short.example/v/1", "https://other.example/page")  # можно
    browser.check_redirect_target("https://short.example/v/1", "https://short.example/v/1#top")  # тот же адрес


def test_blocked_redirect_link_stays_blocked_and_reopens_when_target_allowed(db):
    from parser.block.policy import load_policy

    _block("youtube.com")
    links = LinkRepository(db)
    url = "https://short.example/v/1"
    links.add_discovered([url], source_url="https://short.example/", depth=1)
    out = BlockedRedirect("https://www.youtube.com/watch?v=x", "youtube.com")
    links.mark_redirect_blocked(url, out.detail)
    assert links.get(url)["status"] == "blocked"
    links.apply_queue_rules(load_policy())  # правила очереди такую ссылку не открывают
    assert links.get(url)["status"] == "blocked"
    _block("")  # YouTube из запретов убрали
    links.apply_queue_rules(load_policy())
    assert links.get(url)["status"] is None
