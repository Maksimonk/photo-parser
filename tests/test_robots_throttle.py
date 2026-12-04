"""robots.txt (RFC 9309) и вежливость по домену (AIMD)."""

from __future__ import annotations

import pytest

from parser.crawl import crawl_site
from parser.db import LinkRepository, SiteRepository
from parser.robots import RobotsPolicy
from parser.throttle import DomainThrottle

ROBOTS = "User-agent: *\nDisallow: /private/\nCrawl-delay: 3\n"


class FakeFetch:
    def __init__(self, status=200, text=ROBOTS):
        self.status, self.text, self.calls = status, text, []

    def __call__(self, url):
        self.calls.append(url)
        return self.status, self.text


def test_disallow_and_crawl_delay(db):
    fetch = FakeFetch()
    policy = RobotsPolicy(SiteRepository(db), fetch=fetch)
    assert policy.disallow_reason("https://example.com/private/x") == "запрещено robots.txt"
    assert policy.disallow_reason("https://example.com/public") is None
    assert policy.crawl_delay("https://example.com/a") == 3.0
    assert fetch.calls == ["https://example.com/robots.txt"]  # один раз на источник


def test_4xx_means_no_rules_5xx_means_disallow(db):
    assert RobotsPolicy(fetch=FakeFetch(404, "")).disallow_reason("https://a.example/x") is None
    reason = RobotsPolicy(fetch=FakeFetch(503, "")).disallow_reason("https://b.example/x")
    assert reason and "недоступен" in reason
    assert RobotsPolicy(fetch=FakeFetch(0, "")).disallow_reason("https://c.example/x")


def test_rules_are_cached_in_sites_between_runs(db):
    sites = SiteRepository(db)
    RobotsPolicy(sites, fetch=FakeFetch()).disallow_reason("https://example.com/")
    second = FakeFetch()
    assert RobotsPolicy(sites, fetch=second).disallow_reason("https://example.com/private/a")
    assert second.calls == []  # новый прогон взял правила из БД
    assert sites.get("example.com")["crawl_delay"] == 3.0


def test_disabled_policy_allows_everything(db):
    assert RobotsPolicy(fetch=FakeFetch(), enabled=False).disallow_reason("https://e.com/private/") is None


def test_crawl_marks_disallowed_links_but_opens_explicit_start(db):
    links = LinkRepository(db)
    policy = RobotsPolicy(fetch=FakeFetch())
    visited = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url)
        return ["https://example.com/private/secret", "https://example.com/ok"] if is_first else []

    stats = crawl_site("https://example.com/private/start", visit=visit, links=links,
                       crawl_depth=1, run_id=1, robots=policy.disallow_reason)
    assert visited == ["https://example.com/private/start", "https://example.com/ok"]
    assert links.get("https://example.com/private/secret")["status"] == "robots"
    assert stats.outcomes["robots"] == 1


# --- AIMD -------------------------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(round(seconds, 3))
        self.now += seconds


def test_min_delay_between_requests_to_same_domain():
    clock = FakeClock()
    t = DomainThrottle(min_delay=2.0, start_concurrency=1, clock=clock, sleep=clock.sleep)
    d = t.acquire("https://example.com/a")
    t.release(d, ok=True)
    t.acquire("https://example.com/b")
    assert sum(clock.slept) == pytest.approx(2.0, abs=0.01)


def test_other_domains_do_not_wait():
    clock = FakeClock()
    t = DomainThrottle(min_delay=5.0, clock=clock, sleep=clock.sleep)
    t.release(t.acquire("https://a.example/x"), ok=True)
    t.acquire("https://b.example/x")
    assert clock.slept == []


def test_aimd_backs_off_multiplicatively_and_recovers_additively():
    clock = FakeClock()
    t = DomainThrottle(min_delay=1.0, step=0.5, start_concurrency=4, clock=clock, sleep=clock.sleep)
    d = t.acquire("https://example.com/a")
    t.release(d, ok=False, throttled=True)
    snap = t.snapshot()["example.com"]
    assert snap["delay_s"] == 2.0 and snap["concurrency"] == 2
    d = t.acquire("https://example.com/b")
    t.release(d, ok=False, throttled=True)
    assert t.snapshot()["example.com"]["delay_s"] == 4.0
    for _ in range(3):
        t.release(t.acquire("https://example.com/c"), ok=True)
    assert t.snapshot()["example.com"]["delay_s"] == 2.5


def test_crawl_delay_is_a_floor_and_state_persists(db):
    sites = SiteRepository(db)
    clock = FakeClock()
    t = DomainThrottle(min_delay=1.0, sites=sites, crawl_delay=lambda url: 7.0,
                       clock=clock, sleep=clock.sleep)
    t.release(t.acquire("https://example.com/a"), ok=True)
    assert t.snapshot()["example.com"]["delay_s"] == 7.0  # не быстрее Crawl-delay
    assert sites.get("example.com")["delay_s"] == 7.0


def test_address_without_host_is_throttled_but_not_written_to_sites(db):
    """Текст вместо URL в очереди (D-067): темп в памяти есть, строки sites.domain='?' — нет."""
    sites = SiteRepository(db)
    clock = FakeClock()
    t = DomainThrottle(min_delay=1.0, sites=sites, clock=clock, sleep=clock.sleep)
    domain = t.acquire("[*] объём: depth=0, pages=1")
    t.release(domain, ok=False, throttled=True)
    assert domain == "?" and "?" in t.snapshot()
    assert db.query_one("SELECT COUNT(*) AS n FROM sites")["n"] == 0


def test_human_gap_makes_page_starts_irregular_and_slower():
    """Человеческий темп (D-083): один сайт подряд — после его страницы случайная пауза (не меньше паузы
    домена; добавка считается от конца прошлой страницы, а не прибавляется к паузе)."""
    import random

    from parser import config

    clock = FakeClock()
    t = DomainThrottle(min_delay=1.0, human_gap=(2.0, 6.0), rng=random.Random(7),
                       clock=clock, sleep=clock.sleep)
    starts = []
    for _ in range(8):
        d = t.acquire("https://a.ru/p")
        starts.append(clock.now)
        t.release(d, ok=True)
    gaps = [b - a for a, b in zip(starts, starts[1:], strict=False)]
    assert all(1.99 <= g <= 6.01 for g in gaps), gaps
    assert len({round(g, 2) for g in gaps}) > 3  # не ровный шаг
    assert config.human_page_gap(1.0) == (config.HUMAN_GAP_MIN_SECONDS, config.HUMAN_GAP_MAX_SECONDS) == (6.0, 15.0)
    assert config.human_page_gap(0.0) is None and config.human_page_gap(1.0, fast=True) is None
