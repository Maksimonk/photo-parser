"""Несколько браузеров на одном сайте (--per-site) и «только ваши ссылки» (--only-given), D-072.

Воркеры имитируются потоками: у каждого своё соединение SQLite с общей базой и свой
владелец аренды — ровно как у процессов ``scraper worker``. Захват ссылок идёт через
настоящие ``mark_parsing(exclusive=True)`` / ``next_unparsed(busy_owner=…)``.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from contextlib import contextmanager

import pytest

import main as collector_main
from parser import config
from parser.cli import build_parser, main as scraper_main, worker_flags
from parser.crawl import HrefList, crawl_site
from parser.db import Database, LinkRepository, SiteRepository, initialize_database
from parser.db.repository import DOMAIN_FULL
from parser.settings import UNLIMITED_DEPTH
from parser.throttle import DomainThrottle

SITE = "https://wiki.example.org"


def wiki_graph(pages: int = 24) -> dict[str, list[str]]:
    """Стартовая ссылается на все статьи; статьи — друг на друга и назад (дубли ссылок нарочно)."""
    graph = {f"{SITE}/": [f"{SITE}/wiki/{i}" for i in range(pages)]}
    for i in range(pages):
        graph[f"{SITE}/wiki/{i}"] = [f"{SITE}/", f"{SITE}/wiki/{(i + 1) % pages}",
                                     f"{SITE}/wiki/{(i + 7) % pages}", "https://other.example.net/x"]
    return graph


class FakeSite:
    """Сайт в памяти: считает открытия страниц и одновременные загрузки."""

    def __init__(self, graph: dict[str, list[str]], *, seconds: float = 0.05):
        self.graph = graph
        self.seconds = seconds
        self.opened: Counter[str] = Counter()
        self.by_worker: Counter[str] = Counter()
        self.inflight = 0
        self.max_inflight = 0
        self._lock = threading.Lock()

    def visitor(self, name: str):
        def visit(url, depth, is_first, record_hrefs=None):
            with self._lock:
                self.opened[url] += 1
                self.by_worker[name] += 1
                self.inflight += 1
                self.max_inflight = max(self.max_inflight, self.inflight)
            try:
                time.sleep(self.seconds)  # «страница грузится»
                return HrefList(self.graph.get(url, []))
            finally:
                with self._lock:
                    self.inflight -= 1
        return visit


def run_workers(path: str, site: FakeSite, *, workers: int, per_site: int, batch_id=None,
                whole_site: bool = True, depth: int = UNLIMITED_DEPTH) -> list:
    """N «процессов»-воркеров над общей очередью; у каждого своё соединение и владелец."""
    errors: list[BaseException] = []
    since = time.time()

    def work(slot: int) -> None:
        db = Database(path)
        try:
            # чужой хост: owner_alive считает соседа живым (как воркер на этой машине)
            crawl_site("воркер", visit=site.visitor(f"w{slot}"), links=LinkRepository(db),
                       crawl_depth=depth, max_pages=1000, same_domain_only=whole_site,
                       owner=f"test-worker-{slot}:{slot + 1}", lease_seconds=600, resume=True,
                       worker_mode=True, idle_wait_seconds=0.02, per_site=per_site,
                       solo_since=since, batch_id=batch_id, run_id=100 + slot,
                       log_known_links=False)
        except BaseException as exc:  # noqa: BLE001 — поднять в главном потоке
            errors.append(exc)
        finally:
            db.close()

    threads = [threading.Thread(target=work, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not any(t.is_alive() for t in threads), "воркеры не закончили"
    if errors:
        raise errors[0]
    return threads


# --- сценарий владельца: одна ссылка, 8 браузеров, весь сайт ---------------------------------


def test_eight_workers_one_site_never_open_a_page_twice_and_work_in_parallel(db):
    links = LinkRepository(db)
    links.add_discovered([f"{SITE}/"], source_url=f"{SITE}/", depth=0)
    graph = wiki_graph()
    site = FakeSite(graph)
    run_workers(db.path, site, workers=8, per_site=8)

    pages = set(graph)
    assert set(site.opened) == pages  # весь сайт, чужой домен не трогали
    assert all(n == 1 for n in site.opened.values()), site.opened  # ни одной страницы дважды
    assert site.max_inflight > 1, "воркеры не работали параллельно"
    assert site.max_inflight <= 8
    assert len(site.by_worker) > 1  # статьи разошлись по разным окнам
    assert links.count("status = 'parsed'") == len(pages)
    assert links.count("status = 'parsing'") == 0
    assert links.get("https://other.example.net/x")["status"] is None  # «весь сайт»: чужой ждёт


def test_per_site_limit_is_never_exceeded(db):
    links = LinkRepository(db)
    links.add_discovered([f"{SITE}/"], source_url=f"{SITE}/", depth=0)
    site = FakeSite(wiki_graph(30), seconds=0.03)
    run_workers(db.path, site, workers=6, per_site=2)
    assert all(n == 1 for n in site.opened.values())
    assert 1 < site.max_inflight <= 2


def test_default_per_site_is_one_page_at_a_time(db):
    links = LinkRepository(db)
    links.add_discovered([f"{SITE}/"], source_url=f"{SITE}/", depth=0)
    site = FakeSite(wiki_graph(10), seconds=0.02)
    run_workers(db.path, site, workers=4, per_site=1)
    assert all(n == 1 for n in site.opened.values())
    assert site.max_inflight == 1  # прежнее вежливое поведение


def test_concurrent_claims_from_many_connections_take_each_link_once(db):
    """Голая гонка захвата: 8 соединений одновременно хватают ссылки одного домена."""
    links = LinkRepository(db)
    urls_ = [f"{SITE}/wiki/{i}" for i in range(40)]
    links.add_discovered(urls_, source_url=f"{SITE}/", depth=1)
    got: dict[str, list[str]] = {}
    barrier = threading.Barrier(8)
    lock = threading.Lock()

    def grab(slot: int) -> None:
        conn = Database(db.path)
        repo = LinkRepository(conn)
        owner = f"race-{slot}:1"
        mine: list[str] = []
        barrier.wait()
        try:
            for url in urls_:
                if repo.mark_parsing(url, depth=1, owner=owner, lease_seconds=600, exclusive=True,
                                     per_site=40) > 0:
                    mine.append(url)
        finally:
            conn.close()
        with lock:
            got[owner] = mine

    threads = [threading.Thread(target=grab, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    taken = [u for mine in got.values() for u in mine]
    assert sorted(taken) == sorted(urls_)  # каждая ссылка — ровно одному
    assert len(taken) == len(set(taken))


# --- предел на домен и «одна страница после 429» --------------------------------------------


def test_mark_parsing_reports_full_domain_and_solo_after_throttle(db):
    links = LinkRepository(db)
    sites = SiteRepository(db)
    links.add_discovered([f"{SITE}/a", f"{SITE}/b", f"{SITE}/c", "https://else.org/d"],
                         source_url=f"{SITE}/", depth=1)
    since = time.time() - 1
    kw = dict(depth=1, lease_seconds=600, exclusive=True, per_site=2, solo_since=since)
    assert links.mark_parsing(f"{SITE}/a", owner="w1:1", **kw) == 1
    assert links.mark_parsing(f"{SITE}/b", owner="w2:1", **kw) == 1
    # на домене уже две страницы у соседей — третьему нельзя, строка не тронута
    assert links.mark_parsing(f"{SITE}/c", owner="w3:1", **kw) == DOMAIN_FULL
    assert links.get(f"{SITE}/c")["status"] is None
    nxt = links.next_unparsed("wiki.example.org", max_depth=1, busy_owner="w3:1", per_site=2,
                              solo_since=since)
    assert nxt["url"] == "https://else.org/d"
    # третий разрешён — домен не полон (свободный от соседей сайт всё равно раньше, D-101)
    assert links.next_unparsed("wiki.example.org", max_depth=1, busy_owner="w3:1", per_site=3,
                               solo_since=since)["url"] == "https://else.org/d"
    assert links.next_unparsed("wiki.example.org", max_depth=1, busy_owner="w3:1", per_site=3, solo_since=since,
                               allowed_domains=["wiki.example.org"])["url"] == f"{SITE}/c"
    # 429 на домене в этом прогоне: до конца прогона одна страница за раз
    sites.mark_solo("wiki.example.org")
    links.mark_parsed(f"{SITE}/b")
    assert links.mark_parsing(f"{SITE}/c", owner="w3:1", depth=1, lease_seconds=600, exclusive=True,
                              per_site=8, solo_since=since) == DOMAIN_FULL
    assert links.next_unparsed("wiki.example.org", max_depth=1, busy_owner="w3:1", per_site=8,
                               solo_since=since)["url"] == "https://else.org/d"
    # отметка из прошлого прогона (раньше его начала) не мешает новому
    assert links.mark_parsing(f"{SITE}/c", owner="w3:1", depth=1, lease_seconds=600, exclusive=True,
                              per_site=8, solo_since=time.time() + 1) == 1


def test_throttled_page_switches_domain_to_one_page_for_all_workers(db):
    """429 у одного воркера: соседи видят паузу домена и «один за раз» сразу (через БД)."""
    links = LinkRepository(db)
    sites = SiteRepository(db)
    links.add_discovered([f"{SITE}/a", f"{SITE}/b"], source_url=f"{SITE}/", depth=1)
    sites.backoff("wiki.example.org", 300, reason="HTTP 429")
    sites.mark_solo("wiki.example.org")
    assert sites.paused_for("wiki.example.org") > 290
    # пауза домена: ни один воркер не возьмёт его ссылки
    assert links.next_unparsed("wiki.example.org", max_depth=1, busy_owner="w9:1", per_site=8) is None


# --- crawl-delay на домен в целом -------------------------------------------------------------


def test_page_starts_are_spaced_by_delay_across_processes(db):
    """Окна начала загрузок общие: 6 соединений, пауза 2 с — окна через 2 с, без совпадений."""
    starts: list[float] = []
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def reserve() -> None:
        conn = Database(db.path)
        try:
            barrier.wait()
            start = SiteRepository(conn).reserve_page_start("wiki.example.org", 2.0)
        finally:
            conn.close()
        with lock:
            starts.append(start)

    threads = [threading.Thread(target=reserve) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    starts.sort()
    gaps = [b - a for a, b in zip(starts, starts[1:], strict=False)]
    assert len(starts) == 6 and all(g >= 2.0 - 1e-6 for g in gaps), gaps


def test_shared_pace_throttles_second_worker_by_crawl_delay(db):
    """Два «процесса» (два DomainThrottle) на одном домене: второй ждёт crawl-delay первого."""
    waits: list[float] = []
    first = DomainThrottle(min_delay=0.0, sites=SiteRepository(db), crawl_delay=lambda url: 5.0,
                           shared_pace=True, sleep=waits.append)
    other = Database(db.path)
    try:
        second = DomainThrottle(min_delay=0.0, sites=SiteRepository(other), crawl_delay=lambda url: 5.0,
                                shared_pace=True, sleep=waits.append)
        first.acquire(f"{SITE}/a")
        second.acquire(f"{SITE}/b")
    finally:
        other.close()
    assert len(waits) == 1 and 4.0 < waits[0] <= 5.0  # не чаще раза в 5 с на всех
    without = DomainThrottle(min_delay=0.0, sites=SiteRepository(db), crawl_delay=lambda url: 5.0,
                             sleep=waits.append)
    without.acquire(f"{SITE}/c")  # без shared_pace (загрузчик картинок) — общих окон нет
    assert len(waits) == 1


# --- «только ваши ссылки» ----------------------------------------------------------------------


def seed_old_queue(links: LinkRepository) -> None:
    """Хвост прошлых прогонов: свой сайт (в т.ч. то, что найдётся снова) и чужие сайты."""
    links.add_discovered(["https://old.example.com/", "https://old.example.com/p"],
                         source_url="queue.txt", depth=0)
    links.add_discovered([f"{SITE}/wiki/old-tail", f"{SITE}/wiki/3"], source_url=f"{SITE}/x", depth=1)


def test_only_given_batch_leaves_old_queue_untouched(db):
    links = LinkRepository(db)
    seed_old_queue(links)
    batch = links.new_batch_id()
    links.add_discovered([f"{SITE}/"], source_url=f"{SITE}/", depth=0, batch_id=batch)
    graph = wiki_graph(6)
    site = FakeSite(graph, seconds=0.01)
    run_workers(db.path, site, workers=3, per_site=3, batch_id=batch)
    assert set(site.opened) == set(graph) and all(n == 1 for n in site.opened.values())
    # прежний хвост очереди не трогали: и чужие сайты, и не найденная заново страница своего
    for url in ("https://old.example.com/", "https://old.example.com/p", f"{SITE}/wiki/old-tail"):
        row = links.get(url)
        assert row["status"] is None and row["batch_id"] is None, url
    # старая ссылка, которую обход нашёл снова от ваших, — часть пачки и разобрана
    assert links.get(f"{SITE}/wiki/3")["status"] == "parsed"
    assert links.get(f"{SITE}/wiki/3")["batch_id"] == batch
    assert links.new_batch_id() == batch + 1


def test_without_only_given_old_queue_is_parsed_too(db):
    links = LinkRepository(db)
    seed_old_queue(links)
    links.add_discovered([f"{SITE}/"], source_url=f"{SITE}/", depth=0)
    site = FakeSite(wiki_graph(6), seconds=0.01)
    run_workers(db.path, site, workers=2, per_site=2, whole_site=False, depth=1)
    assert "https://old.example.com/" in site.opened and f"{SITE}/wiki/old-tail" in site.opened
    assert all(n == 1 for n in site.opened.values())


@contextmanager
def _fake_browser(**kwargs):
    yield object()


def stub_browser(monkeypatch, graph):
    visited: list[str] = []

    def on_page(page, url, store, capture, **kw):
        visited.append(url)
        return page

    monkeypatch.setattr(collector_main, "browser_session", _fake_browser)
    monkeypatch.setattr(collector_main, "_run_capture_on_page", on_page)
    monkeypatch.setattr(collector_main, "collect_site_links", lambda page: graph.get(visited[-1], []))
    return visited


def test_cli_run_only_given_single_process(dataset, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MIN_DOMAIN_DELAY", "0")
    db = initialize_database()
    try:
        seed_old_queue(LinkRepository(db))
    finally:
        db.close()
    graph = {"https://site.test/": ["https://site.test/a", "https://site.test/b"],
             "https://site.test/a": ["https://site.test/b", "https://old.example.com/p"]}
    visited = stub_browser(monkeypatch, graph)
    code = scraper_main(["run", "https://site.test/", "--only-given", "--depth", "2", "--no-profile",
                         "--headless", "--analysis", "manual"])
    assert code == 0
    # ваша ссылка и найденное от неё; old.example.com — введённый раньше сайт, до которого не дошли
    # (D-102): его стартовые ссылки тоже в пачке; недоразобранный хвост начатого сайта ждёт
    assert sorted(visited) == ["https://old.example.com/", "https://old.example.com/p", "https://site.test/",
                               "https://site.test/a", "https://site.test/b"]
    db = Database(config.db_path())
    try:
        links = LinkRepository(db)
        assert links.get("https://old.example.com/")["status"] == "parsed"
        assert links.get(f"{SITE}/wiki/old-tail")["status"] is None
        assert links.get(f"{SITE}/wiki/3")["status"] is None
    finally:
        db.close()


def test_cli_only_given_needs_links(dataset, capsys):
    assert scraper_main(["run", "--only-given", "--no-profile", "--headless"]) != 0
    assert "нужны ссылки" in capsys.readouterr().out


def test_worker_flags_carry_batch_per_site_and_parse_back():
    ns = build_parser().parse_args(["run", "https://a.test/", "--only-given", "--workers", "8",
                                    "--per-site", "8", "--whole-site", "--headless"])
    assert ns.only_given and ns.per_site == 8
    args = collector_main.build_parser().parse_args([])
    args.crawl_depth, args.max_pages, args.headed, args.time_limit_seconds = 0, 10, False, None
    args.per_site, args.batch_id = 8, 5
    flags = worker_flags(ns, args)
    worker = build_parser().parse_args(["worker", "--slot", "3", *flags, "--since", "123.5"])
    assert worker.per_site == 8 and worker.batch == 5 and worker.since == 123.5 and worker.whole_site
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "x", "--per-site", "65"])  # до 64 (D-082)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "x", "--per-site", "0"])


# --- дашборд ---------------------------------------------------------------------------------


def test_dashboard_collect_queue_checkbox_and_per_site():
    from parser.dashboard.control_api import KINDS, build_steps, catalog, validate

    kind = KINDS["collect"]
    names = [p.name for p in kind.params]
    assert names.index("browsers") < names.index("workers") < names.index("per_site")
    shown = {p["name"]: p for k in catalog()["kinds"] if k["id"] == "collect" for p in k["params"]}
    assert shown["old_queue"]["default"] is True  # по умолчанию — как раньше
    assert "нагрузка на сайт выше" in shown["per_site"]["help"]
    assert "crawl-delay" in shown["per_site"]["help"]

    base = {"urls": "https://ru.wikipedia.org/wiki/X", "workers": 8, "per_site": 8, "whole_site": True}
    on = build_steps(kind, validate(kind, base))
    assert "--only-given" not in on[0] and on[0][on[0].index("--per-site") + 1] == "8"
    off = build_steps(kind, validate(kind, {**base, "old_queue": False}))
    assert "--only-given" in off[0] and "--workers" in off[0] and "--whole-site" in off[0]
    assert off[0][-1] == "https://ru.wikipedia.org/wiki/X"
    with pytest.raises(ValueError):
        validate(kind, {**base, "per_site": 65})
    # больше 8 вкладок или браузеров — только с галкой «понимаю, может подвисать» (D-082)
    with pytest.raises(ValueError, match="зависания"):
        validate(kind, {**base, "workers": 12})
    many = build_steps(kind, validate(kind, {**base, "workers": 12, "browsers": 3, "confirm_many": True}))
    assert "--browsers" in many[0] and "3" in many[0] and "12" in many[0]
    # выбора «вкладки или окна» в форме нет: браузеров × вкладок — всегда вкладки (окна — N браузеров по 1)
    assert "mode" not in shown and many[0][many[0].index("--mode") + 1] == "tabs"
    assert many[0].index("--mode") < many[0].index("--")  # флаги — до ссылок
    # много ссылок без прежней очереди — один run по файлу (та же пачка), не import + run
    values = validate(kind, {**base, "old_queue": False})
    values["urls"] = [f"https://ru.wikipedia.org/wiki/{i}" for i in range(400)]
    values["_urls_file"] = "/tmp/x.urls.txt"
    steps = build_steps(kind, values)
    assert len(steps) == 1 and steps[0][-2:] == ["--urls-file", "/tmp/x.urls.txt"]
    assert "--only-given" in steps[0]
    # «Разобрать очередь» — тоже с браузерами на одном сайте, но без галки (там и так очередь)
    queue_names = [p.name for p in KINDS["queue"].params]
    assert "per_site" in queue_names and "old_queue" not in queue_names
