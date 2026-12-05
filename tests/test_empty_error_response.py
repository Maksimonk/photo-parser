"""Ответ 4xx/5xx без тела: Chrome бросает «net::ERR_HTTP_RESPONSE_CODE_FAILURE» (сервер, 05.12.2026 — 1034 ошибки
на 326 сайтах, ссылки уходили в dead как «прочая ошибка»)."""

from __future__ import annotations

import pytest

from parser import link_rules
from parser.browser import _raise_empty_error_response
from parser.crawl import crawl_site
from parser.db import LinkRepository
from parser.outcomes import AccessRestricted, HttpErrorPage

ERR = "Error: Page.goto: net::ERR_HTTP_RESPONSE_CODE_FAILURE at https://www.annistonstar.com/"


def test_error_is_transient_not_dead():
    assert link_rules.error_kind(ERR) == link_rules.TRANSIENT
    assert not link_rules.is_network_error(ERR)  # не сеть: серию сетевых ошибок домена не копит


def test_status_of_the_document_is_recovered():
    exc = RuntimeError(ERR)
    with pytest.raises(HttpErrorPage) as err:
        _raise_empty_error_response(exc, {"status": 403, "url": "https://x.ru/"})
    assert err.value.http_status == 403
    with pytest.raises(AccessRestricted):
        _raise_empty_error_response(exc, {"status": 451, "url": "https://x.ru/"})
    _raise_empty_error_response(exc, {})  # код не узнали — обычная (теперь временная) ошибка
    _raise_empty_error_response(RuntimeError("Timeout 45000ms exceeded"), {"status": 403})


def test_links_that_died_on_it_come_back_at_crawl_start(db):
    links = LinkRepository(db)
    links.add_discovered(["https://www.annistonstar.com/", "https://dead.example/x"], source_url="queue.txt",
                         depth=0)
    db.execute("UPDATE links SET status = 'dead', attempts = 3, last_error = ? WHERE url LIKE '%annistonstar%'",
               (ERR,))
    db.execute("UPDATE links SET status = 'dead', attempts = 3, last_error = 'ValueError: bug' "
               "WHERE url LIKE '%dead.example%'")
    crawl_site("https://www.annistonstar.com/", visit=lambda *a, **k: [], links=links, crawl_depth=0,
               run_id=1, resume=True, idle_wait_seconds=0)
    row = links.get("https://www.annistonstar.com/")
    assert row["status"] == "failed" and row["attempts"] == 1 and row["next_retry_at"] is not None
    assert links.get("https://dead.example/x")["status"] == "dead"  # ошибка в коде — как раньше
