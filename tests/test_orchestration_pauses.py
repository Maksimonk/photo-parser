"""Паузы между страницами (владелец): «человеческая» добавка и пауза домена — от конца прошлой страницы
этого же домена; при чередовании многих доменов к следующей странице сайта они уже прошли — сна нет."""

from __future__ import annotations

import random

from parser import config
from parser.throttle import DomainThrottle


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def _throttle(clock):
    return DomainThrottle(min_delay=1.0, human_gap=config.human_page_gap(1.0), rng=random.Random(3),
                          clock=clock, sleep=clock.sleep)


def test_rotating_domains_never_sleep():
    clock = Clock()
    t = _throttle(clock)
    domains = [f"https://site{i}.ru/p" for i in range(10)]
    for _round in range(5):
        for url in domains:
            d = t.acquire(url)
            clock.now += 2.0  # страница грузится 2 с; от конца страницы сайта до его следующей — 18 с > 15 с
            t.release(d, ok=True)
    assert clock.slept == []


def test_single_domain_honours_gap_after_page_end():
    clock = Clock()
    t = _throttle(clock)
    ends = []
    starts = []
    for _ in range(5):
        d = t.acquire("https://one.ru/p")
        starts.append(clock.now)
        clock.now += 20.0  # длинная страница: добавка не «съедается» её временем
        t.release(d, ok=True)
        ends.append(clock.now)
    idle = [s - e for e, s in zip(ends, starts[1:], strict=False)]
    assert all(5.99 <= g <= 15.01 for g in idle), idle
    assert len({round(g, 2) for g in idle}) > 2  # не ровный шаг
    assert clock.slept  # один сайт — пауза соблюдается


def test_gap_partly_passed_waits_only_the_rest():
    clock = Clock()
    t = DomainThrottle(min_delay=1.0, human_gap=(4.0, 4.0), clock=clock, sleep=clock.sleep)
    d = t.acquire("https://a.ru/1")
    t.release(d, ok=True)
    t.acquire("https://b.ru/1")  # другой сайт — сразу
    assert clock.slept == []
    clock.now += 3.0
    t.acquire("https://a.ru/2")
    assert abs(sum(clock.slept) - 1.0) < 1e-6  # из 4 с прошло 3 — ждать 1


def test_throttled_domain_still_slows_down():
    clock = Clock()
    t = DomainThrottle(min_delay=1.0, clock=clock, sleep=clock.sleep)
    d = t.acquire("https://a.ru/1")
    t.release(d, ok=False, throttled=True)  # 429: пауза домена удваивается — вежливость прежняя
    t.acquire("https://a.ru/2")
    assert abs(sum(clock.slept) - 2.0) < 1e-6


def test_shared_pace_counts_from_page_end(dataset):
    """Воркеры одного сайта: конец страницы — в sites.last_page_at, пауза соседа считается от него."""
    import time

    from parser.db import SiteRepository, initialize_database

    db = initialize_database()
    try:
        sites = SiteRepository(db)
        t = DomainThrottle(min_delay=0.0, sites=sites, shared_pace=True)
        d = t.acquire("https://a.ru/1")
        before = time.time()
        t.release(d, ok=True)
        last = db.query_one("SELECT last_page_at FROM sites WHERE domain = 'a.ru'")["last_page_at"]
        assert float(last) >= before
        t.release(d, ok=False, opened=False)  # не открывали — время не двигаем
        again = db.query_one("SELECT last_page_at FROM sites WHERE domain = 'a.ru'")["last_page_at"]
        assert again == last
    finally:
        db.close()


def test_no_fixed_wait_after_load_by_default():
    """Постоянной паузы после загрузки нет: ждём только событий (тишина сети), networkidle — до ~5 с."""
    import main as collector_main
    from parser import browser
    from parser.settings import SPECS_BY_KEY

    assert collector_main.build_parser().parse_args([]).wait_ms == 0
    assert SPECS_BY_KEY["wait_ms"].default in ("0", 0)
    assert browser.NETWORKIDLE_MS <= 5000
