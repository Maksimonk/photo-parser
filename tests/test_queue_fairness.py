"""Вежливость при 100 вкладках: очередь доменов на много воркеров (D-101).

100 воркеров-заглушек над общей очередью из 300 доменов: на домене не больше ``per_site`` страниц
сразу, страницы распределяются по доменам ровно; если доменов с готовыми ссылками меньше, чем вкладок,
лишние вкладки ждут (ничего не получают), а не открывают второй раз тот же сайт.
"""

from __future__ import annotations

import random
from collections import Counter

from parser.db import LinkRepository, SiteRepository
from parser.db.repository import DOMAIN_FULL

LEASE = 600.0


def _seed(links: LinkRepository, domains: int, per_domain: int) -> None:
    for d in range(domains):
        host = f"https://site{d}.ru"
        links.add_discovered([f"{host}/p{i}" for i in range(per_domain)], source_url=host + "/", depth=1)


def _take(links: LinkRepository, sites: SiteRepository, owner: str, per_site: int = 1):
    """Как воркер в crawl_site: выбрать ссылку и захватить её эксклюзивно; None — ждать."""
    for _ in range(5):  # гонка с соседом — взять следующую
        row = links.next_unparsed("", max_depth=5, busy_owner=owner, per_site=per_site, run_id=1)
        if row is None:
            return None
        got = links.mark_parsing(row["url"], depth=int(row["depth"]), owner=owner, lease_seconds=LEASE,
                                 run_id=1, exclusive=True, per_site=per_site)
        if got and got != DOMAIN_FULL:
            sites.reserve_page_start(row["domain"], 0.0)
            return row
    return None


def _busy_per_domain(db) -> Counter:
    rows = db.query_all("SELECT domain, COUNT(*) AS n FROM links WHERE status = 'parsing' GROUP BY domain")
    return Counter({r["domain"]: int(r["n"]) for r in rows})


def test_hundred_workers_spread_over_domains_one_page_per_site(db):
    random.seed(7)
    links, sites = LinkRepository(db), SiteRepository(db)
    _seed(links, domains=300, per_domain=4)
    holding: dict[str, str] = {}
    for w in range(100):
        row = _take(links, sites, f"w{w}")
        assert row is not None
        holding[f"w{w}"] = row["url"]
    busy = _busy_per_domain(db)
    assert len(busy) == 100 and max(busy.values()) == 1  # 100 вкладок — 100 разных сайтов

    # несколько кругов: каждый воркер дописывает страницу и берёт следующую
    pages = Counter()
    for _round in range(6):
        for owner in list(holding):
            url = holding.pop(owner)
            links.mark_parsed(url)
            pages[url.split("/")[2]] += 1
            row = _take(links, sites, owner)
            if row is not None:
                holding[owner] = row["url"]
            assert max(_busy_per_domain(db).values() or [0]) <= 1
    # 600 страниц на 300 сайтов: ни один сайт не получил больше трёх, тронуты почти все
    assert sum(pages.values()) == 600
    assert max(pages.values()) <= 3
    assert len(pages) >= 250


def test_fewer_ready_domains_than_tabs_extra_tabs_wait(db):
    links, sites = LinkRepository(db), SiteRepository(db)
    _seed(links, domains=30, per_domain=10)
    got = [_take(links, sites, f"w{w}") for w in range(100)]
    taken = [r for r in got if r is not None]
    assert len(taken) == 30  # остальные 70 вкладок ждут
    assert max(_busy_per_domain(db).values()) == 1


def test_per_site_two_allows_two_pages_per_domain(db):
    links, sites = LinkRepository(db), SiteRepository(db)
    _seed(links, domains=10, per_domain=10)
    taken = [r for r in (_take(links, sites, f"w{w}", per_site=2) for w in range(100)) if r is not None]
    assert len(taken) == 20
    assert set(_busy_per_domain(db).values()) == {2}
