"""Обрыв интернета во время сбора: пауза до связи, попытки не тратятся, вердиктов нет."""

from __future__ import annotations

import threading

import pytest

from parser import netguard
from parser.crawl import crawl_site
from parser.db import DownloadRepository, LinkRepository


class FakeNet:
    """Сеть: сколько проверок подряд её «нет», потом — есть."""

    def __init__(self, down_checks: int):
        self.down_checks = down_checks
        self.probes = 0

    def probe(self, host_port):
        self.probes += 1
        return False

    def online(self):
        return self.down_checks <= 0


@pytest.fixture
def net(monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_NETGUARD", "1")
    state = {"down": 0}
    logs = []

    def probe(_hp):
        return state["down"] <= 0

    def sleep(_s):
        state["down"] -= 1  # каждая пауза ожидания — одна «минута» без сети

    guard = netguard.Guard(probe=probe, sleep=sleep, log=logs.append)
    netguard.set_guard(guard)
    monkeypatch.setattr(netguard, "CACHE_SECONDS", 0.0)
    yield state, logs
    netguard.set_guard(None)


def test_network_error_markers():
    assert netguard.is_network_error(Exception("net::ERR_INTERNET_DISCONNECTED at https://x"))
    assert netguard.is_network_error(OSError("[Errno 8] nodename nor servname provided, or not known"))
    assert not netguard.is_network_error(RuntimeError("HTTP 404"))


def test_page_failing_while_offline_is_retried_without_spending_attempts(db, net):
    state, logs = net
    links = LinkRepository(db)
    calls = []

    def visit(url, depth, is_first, record_hrefs=None):
        calls.append(url)
        if url.endswith("/a") and len(calls) == 2:
            state["down"] = 3  # интернет пропал на этой странице
            raise RuntimeError("Page.goto: net::ERR_INTERNET_DISCONNECTED at https://example.com/a")
        if url.rstrip("/") == "https://example.com":
            return ["https://example.com/a", "https://example.com/b"]
        return []

    stats = crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=1)
    a = links.get("https://example.com/a")
    assert a["status"] == "parsed" and a["last_error"] is None  # обрыв — не ошибка страницы
    assert stats.visit_errors == 0 and stats.pages == 3
    assert sum(1 for u in calls if u.endswith("/a")) == 2  # та же страница — после связи
    assert any("Нет интернета" in m for m in logs) and any("Связь вернулась" in m for m in logs)


def test_site_down_but_internet_up_is_a_normal_failure(db, net):
    state, _ = net
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        if url.endswith("/a"):
            raise RuntimeError("net::ERR_CONNECTION_REFUSED at https://example.com/a")
        return ["https://example.com/a"] if url.rstrip("/") == "https://example.com" else []

    crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=1)
    assert links.get("https://example.com/a")["status"] == "failed"  # сеть есть — виноват сайт


def test_connection_lost_mid_page_reopens_page(db, net):
    state, _ = net
    links = LinkRepository(db)
    seen = []

    def visit(url, depth, is_first, record_hrefs=None):
        seen.append(url)
        if len(seen) == 1:
            state["down"] = 2
            netguard.note_network_failure()  # картинки страницы перестали грузиться
        return []

    crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=0)
    row = links.get("https://example.com/")
    assert len(seen) == 2 and row["status"] == "parsed"


def test_stop_during_wait_leaves_page_queued(db, net):
    state, _ = net
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        state["down"] = 100
        raise RuntimeError("net::ERR_NAME_NOT_RESOLVED")

    with pytest.raises(netguard.NetworkDown):
        crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=0, stop=lambda: True)
    row = links.get("https://example.com/")
    assert row["status"] is None and int(row["attempts"] or 0) == 0


def test_robots_unreachable_offline_waits_and_online_retries_later(db, net, tmp_path):
    from parser.robots import RobotsPolicy

    state, _ = net
    fetched = []

    def fetch(url):
        fetched.append(url)
        if len(fetched) == 1:
            state["down"] = 1
            return 0, ""  # нет связи
        return 200, "User-agent: *\nDisallow: /private\n"

    policy = RobotsPolicy(fetch=fetch)
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        return ["https://example.com/ok"] if url.rstrip("/") == "https://example.com" else []

    # стартовая страница (depth 0) robots не спрашивает — проверка на найденной ссылке
    crawl_site("https://example.com/", visit=visit, links=links, crawl_depth=1, robots=policy.disallow_reason)
    assert links.get("https://example.com/ok")["status"] == "parsed" and len(fetched) == 2

    # связь есть, но robots.txt сайт не отдаёт — не вечный «robots», а повтор позже
    state["down"] = 0
    policy2 = RobotsPolicy(fetch=lambda url: (503, ""))
    reason = policy2.disallow_reason("https://other.example/x")
    assert reason and reason.temporary


def test_downloader_waits_offline_without_failing_jobs(db, net, monkeypatch):
    import httpx

    from parser.db import ImageRepository
    from parser.downloader import HttpDownloader
    from parser.storage import ImageStore
    from parser.throttle import DomainThrottle

    state, logs = net
    repo = DownloadRepository(db)
    dl = HttpDownloader(ImageStore(run_no=1, images=ImageRepository(db), min_side=32), repo,
                        DomainThrottle(min_delay=0.0), owner="t:1", workers=1)
    dl.enqueue([("https://cdn.example.com/p.jpg", "img")], page_url="https://example.com/", run_id=None)
    row = repo.claim("t:1")

    class Down:
        def stream(self, *a, **k):
            state["down"] = 2
            raise httpx.ConnectError("[Errno 8] nodename nor servname provided, or not known")

    dl._client = Down()
    dl._process(row)
    after = db.query_one("SELECT status, attempts, last_error FROM downloads")
    assert after["status"] == "pending" and int(after["attempts"]) == 0 and after["last_error"] is None
    assert dl._offline.is_set() and not dl.dead_domains
    # поток в цикле ждёт связь, потом продолжает
    dl._stop.clear()
    waited = netguard.guard().wait_until_online()
    assert waited is not None and any("Связь вернулась" in m for m in logs)


def test_threads_share_one_wait(net):
    state, logs = net
    guard = netguard.guard()
    gate = threading.Event()
    guard.sleep = lambda s: (gate.wait(1), state.__setitem__("down", 0))
    state["down"] = 5
    results = []
    leader = threading.Thread(target=lambda: results.append(guard.wait_until_online()))
    leader.start()
    while not guard.down:
        pass
    follower = threading.Thread(target=lambda: results.append(guard.wait_until_online()))
    follower.start()
    gate.set()
    leader.join(5)
    follower.join(5)
    assert len(results) == 2 and sum("Нет интернета" in m for m in logs) == 1
