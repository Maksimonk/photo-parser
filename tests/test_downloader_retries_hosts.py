"""Загрузки при 100 вкладках: 10 попыток за ~сутки (разовая миграция старых dead и failed), повторы
между проходами (drain_due), общий на все процессы адаптивный предел на хост, порог размера на всех
путях сохранения. Сеть подменена."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

from test_downloader_prefilter import FakeClient, _jpeg, _make, _row

from parser import downloader as D
from parser.db import Database, DownloadRepository, ImageRepository
from parser.db import repository as R
from parser.db.migrations import _download_retries
from parser.storage import ImageStore
from parser.throttle import DomainThrottle


# --- 1. десять попыток по расписанию ------------------------------------------------------------


def test_retry_schedule_covers_a_day():
    import random

    rng = random.Random(1)
    delays = [D.retry_delay(k, rng=rng) for k in range(1, 11)]
    assert 54 <= delays[0] <= 66 and 0.9 * 25200 <= delays[-1] <= 1.1 * 25200
    assert 0.9 * 24 * 3600 * 0.95 < sum(D.RETRY_SCHEDULE_SECONDS) < 25 * 3600
    assert D.DOWNLOAD_MAX_ATTEMPTS == 10


def test_dead_only_after_tenth_failure(db):
    dl, repo, _store, _client = _make(db, {})
    assert dl.max_attempts == 10
    repo.enqueue([("https://h.example/a.jpg", "img")], page_url=None, run_id=1)
    for attempt in range(1, 11):
        db.execute("UPDATE downloads SET next_retry_at = NULL")
        db.execute("UPDATE download_hosts SET next_at = 0")  # пауза хоста между запросами — не о попытках
        row = repo.claim(dl.owner)
        assert row["attempts"] == attempt
        dl._failed(row, 500, "HTTP 500", throttled=False)
        after = _row(repo, "https://h.example/a.jpg")
        if attempt < 10:
            assert after["status"] == "failed"
            expected = D.RETRY_SCHEDULE_SECONDS[attempt - 1]
            assert 0.89 * expected <= after["next_retry_at"] - time.time() <= 1.11 * expected
        else:
            assert after["status"] == "dead"


def test_migration_revives_dead_and_queues_failed_captures(db):
    repo = DownloadRepository(db)
    repo.enqueue([("https://h.example/dead3.jpg", "img"), ("https://h.example/dead10.jpg", "img")],
                 page_url="https://site.example/p", run_id=1)
    db.execute("UPDATE downloads SET status = 'dead', attempts = 3 WHERE source_url LIKE '%dead3%'")
    db.execute("UPDATE downloads SET status = 'dead', attempts = 10 WHERE source_url LIKE '%dead10%'")
    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images)
    for url, http in (("https://foto.example/api/download/1.jpg", 200),
                      ("https://mc.yandex.ru/watch/1", 200),          # счётчик — не ставим
                      ("https://site.example/pixel.gif", 204),        # 204 — не картинка
                      ("https://site.example/gone.jpg", 404)):
        store.record_failure(url=url, page_url="https://site.example/p", http_status=http,
                             error="TargetClosedError: Response.body: Target closed")
    store.flush()
    _download_retries(db)
    _download_retries(db)  # повтор безвреден
    assert _row(repo, "https://h.example/dead3.jpg")["status"] == "failed"
    assert _row(repo, "https://h.example/dead10.jpg")["status"] == "dead"
    queued = _row(repo, "https://foto.example/api/download/1.jpg")
    assert queued["status"] == "pending" and queued["kind"] == D.CAPTURE_RETRY_KIND
    assert queued["page_url"] == "https://site.example/p"
    for url in ("https://mc.yandex.ru/watch/1", "https://site.example/pixel.gif", "https://site.example/gone.jpg"):
        assert _row(repo, url) is None


# --- 2. повторы между проходами ------------------------------------------------------------------


def test_drain_due_downloads_only_due_jobs(db, monkeypatch):
    client = FakeClient({"/a.jpg": (200, "image/jpeg", _jpeg())})
    monkeypatch.setattr(D.HttpDownloader, "_make_client", lambda self: client)
    repo = DownloadRepository(db)
    assert D.drain_due(db, log=lambda _m: None) == {"due": 0, "done": 0, "left": 0}
    repo.enqueue([("https://h.example/a.jpg", "img"), ("https://h.example/later.jpg", "img")],
                 page_url=None, run_id=1)
    db.execute("UPDATE downloads SET status = 'failed', attempts = 1, next_retry_at = ? "
               "WHERE source_url LIKE '%later%'", (time.time() + 3600,))
    res = D.drain_due(db, seconds=20, log=lambda _m: None)
    assert res["done"] == 1
    assert _row(repo, "https://h.example/a.jpg")["status"] == "done"
    assert _row(repo, "https://h.example/later.jpg")["status"] == "failed"  # срок не настал — не трогаем
    assert client.paths() == ["h.example/a.jpg"]


def test_watch_housekeeping_drains_due_downloads(dataset, monkeypatch):
    from parser import cli

    calls = []
    monkeypatch.setattr(D, "drain_due", lambda db, **kw: calls.append(kw) or {})
    cli._drain_due_downloads(object(), time.time())
    assert calls and calls[0]["seconds"] > 0


# --- 3. общий на все процессы предел на хост --------------------------------------------------


class _HostMeter:
    """Сколько загрузок с хоста идёт одновременно (во всех «процессах»), максимум и предел в тот момент."""

    def __init__(self, path):
        self.lock = threading.Lock()
        self.now = 0
        self.violations: list[tuple[int, int]] = []
        self.max_seen = 0
        self.path = path

    def client(self, body):
        meter = self

        class _C(FakeClient):
            @contextmanager
            def stream(self, method, url, headers=None, cookies=None):
                with meter.lock:
                    meter.now += 1
                    current = meter.now
                    meter.max_seen = max(meter.max_seen, current)
                check = Database(meter.path)
                try:
                    limit = int(check.query_one("SELECT concurrency FROM download_hosts WHERE host = 'cdn.example'")
                                ["concurrency"])
                finally:
                    check.close()
                if current > limit:
                    meter.violations.append((current, limit))
                try:
                    time.sleep(0.03)
                    with super().stream(method, url, headers, cookies) as resp:
                        yield resp
                finally:
                    with meter.lock:
                        meter.now -= 1

        return _C({f"/p/{i}.jpg": (200, "image/jpeg", _jpeg((i % 250, i // 250, 7))) for i in range(400)})


def test_hundred_workers_share_one_host_limit_and_it_grows(db, monkeypatch):
    monkeypatch.setattr(R, "HOST_MIN_DELAY_S", 0.0)
    total = 240
    repo = DownloadRepository(db)
    repo.enqueue([(f"https://cdn.example/p/{i}.jpg", "img") for i in range(total)],
                 page_url="https://site.example/page", run_id=1)
    meter = _HostMeter(db.path)
    pool = []
    for n in range(100):  # 100 «процессов»: у каждого своё соединение с базой и свой загрузчик
        conn = Database(db.path)
        store = ImageStore(run_no=1, images=ImageRepository(conn))
        client = meter.client(None)
        dl = D.HttpDownloader(store, DownloadRepository(conn), DomainThrottle(min_delay=0.0),
                              owner=f"stub{n}:1", workers=1, client_factory=lambda c=client: c)
        pool.append((dl, conn))
    for dl, _conn in pool:
        dl.start()
    try:
        deadline = time.time() + 90
        while time.time() < deadline:
            left = repo.remaining()
            if left == 0:
                break
            for dl, _c in pool[:5]:
                dl.wake()
            time.sleep(0.2)
    finally:
        for dl, conn in pool:
            dl.stop()
            conn.close()
    assert repo.stats().get("done") == total
    assert not meter.violations, meter.violations[:5]
    final = repo.host_state("cdn.example")
    assert 2 < final["concurrency"] <= D.HOST_CAP  # вырос после успехов, но не выше потолка
    assert meter.max_seen <= final["concurrency"]


def test_throttle_halves_pauses_and_learned_value_persists(db):
    repo = DownloadRepository(db)
    repo.enqueue([(f"https://cdn2.example/{i}.jpg", "img") for i in range(3)], page_url=None, run_id=1)
    db.execute("INSERT INTO download_hosts (host, concurrency, delay_s, next_at) VALUES ('cdn2.example', 8, 0.1, 0)")
    repo.host_throttle("cdn2.example", pause_seconds=30)
    repo.host_throttle("cdn2.example", pause_seconds=30)  # второй 429 в том же окне — не вдвое ещё раз
    state = repo.host_state("cdn2.example")
    assert state["concurrency"] == 4 and state["delay_s"] >= 0.5 and state["pause_until"] > time.time() + 25
    assert repo.claim("x:1") is None  # хост на паузе — задание не берём (страница не ждёт: очередь та же)
    db.execute("UPDATE download_hosts SET pause_until = 0, next_at = 0, throttled_at = 0")
    # серия успехов без замедления — +1; потолок общего CDN (≥ 3 сайтов) — 16
    repo.host_grow("cdn2.example", successes=10, since=time.time() - 5, cap=16)
    assert repo.host_state("cdn2.example")["concurrency"] == 5
    # следующий «прогон» (новое соединение) начинает с выученного значения
    other = DownloadRepository(Database(db.path))
    assert other.host_state("cdn2.example")["concurrency"] == 5
    other.db.close()


def test_shared_cdn_gets_higher_cap(db):
    repo = DownloadRepository(db)
    for i, site in enumerate(("a.example", "b.example", "c.example")):
        repo.enqueue([(f"https://cdn3.example/{i}.jpg", "img")], page_url=f"https://{site}/p", run_id=1)
    assert repo.host_page_domains("cdn3.example") == 3


# --- 4. порог размера на всех путях сохранения ---------------------------------------------------


def test_store_without_explicit_threshold_uses_settings(dataset, images, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MIN_IMAGE_SIZE", "300x300")
    store = ImageStore(run_no=1, images=images)  # как в drain_due и любом новом пути сохранения
    assert (store.min_width, store.min_height) == (300, 300)

    def add(w, h, name):
        return store.add(body=_jpeg(size=(w, h)), url=f"https://c.example/{name}.jpg",
                         page_url="https://c.example/", content_type="image/jpeg", status=200)

    assert add(320, 200, "low") is None and store.last_reject == "too_small"   # высота < порога
    assert add(200, 320, "narrow") is None and store.last_reject == "too_small"  # ширина < порога
    assert add(320, 320, "ok") is not None


def test_settings_json_threshold_is_used(dataset, images, monkeypatch):
    from parser.settings import RunSettings, save_settings

    monkeypatch.setenv("PHOTO_PARSER_MIN_IMAGE_SIZE", "300x300")
    save_settings(RunSettings(min_image_width=100, min_image_height=120))
    store = ImageStore(run_no=1, images=images)
    assert (store.min_width, store.min_height) == (100, 120)
    explicit = ImageStore(run_no=1, images=images, min_width=0, min_height=0)  # явный порог — сильнее
    assert (explicit.min_width, explicit.min_height) == (0, 0)
