"""Быстрый HTTP-загрузчик (очередь downloads) против локального сайта-фикстуры."""

from __future__ import annotations

import time

import pytest

from parser.db import DownloadRepository, ImageRepository
from parser.downloader import HttpDownloader
from parser.storage import ImageStore
from parser.throttle import DomainThrottle


@pytest.fixture
def setup(site, db):
    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images, min_side=32)
    repo = DownloadRepository(db)
    downloader = HttpDownloader(store, repo, DomainThrottle(min_delay=0.0), owner="test:1",
                                workers=3, read_timeout=5.0, max_attempts=2)
    downloader.start()
    yield site, store, repo, images, downloader
    downloader.stop()


def _status(repo, url):
    """Строка очереди по нормализованному ключу (в БД URL хранится без меток и перекодирован)."""
    from parser import urls

    key = urls.url_key(urls.stored_http_url(url))
    return repo.db.query_one("SELECT * FROM downloads WHERE source_url_key = ?", (key,))


def test_statuses_and_validation(setup):
    site, store, repo, images, dl = setup
    u = site.url
    page = u("/page.html")
    dl.enqueue([
        (u("/img/dl-ok.jpg"), "img"),
        (u("/status/404"), "img"),
        (u("/status/429"), "img"),
        (u("/special/html.jpg"), "img"),
        (u("/status/404?guess=1"), "speculative"),
        (u("/special/truncated.jpg"), "img"),
        (u("/redirect/2?to=/img/dl-redirected.jpg"), "img"),
        (u("/redirect-loop/a"), "img"),
        (u("/special/logo.svg"), "meta"),
        (u("/special/icon.png"), "img"),
    ], page_url=page, run_id=1)
    t0 = time.monotonic()
    # обрыв (truncated) повторяется через минуту по расписанию — его здесь не ждём
    assert dl.drain(timeout=60, retry_within=30)
    elapsed = time.monotonic() - t0
    assert _status(repo, u("/img/dl-ok.jpg"))["status"] == "done"
    assert images.find_by_url(u("/img/dl-ok.jpg"))["download_status"] == "downloaded"
    assert _status(repo, u("/status/404"))["status"] == "gone"
    # 429 с Retry-After: 2 → повтор не раньше чем через 2 с; после max_attempts=2 — dead
    r429 = _status(repo, u("/status/429"))
    assert r429["status"] == "dead" and r429["attempts"] == 2 and r429["http_status"] == 429
    assert site.stats.snapshot()["/status/429"] == 2 and elapsed >= 2.0
    assert _status(repo, u("/special/html.jpg"))["status"] == "skipped"
    assert images.find_by_url(u("/special/html.jpg"))["download_status"] == "skipped"
    # догадка «оригинала» не подтвердилась — в images ничего
    assert _status(repo, u("/status/404?guess=1"))["status"] == "gone"
    assert images.find_by_url(u("/status/404?guess=1")) is None
    assert _status(repo, u("/special/truncated.jpg"))["status"] in ("failed", "dead")
    assert _status(repo, u("/redirect/2?to=/img/dl-redirected.jpg"))["status"] == "done"
    assert _status(repo, u("/redirect-loop/a"))["status"] == "gone"
    assert _status(repo, u("/special/logo.svg"))["status"] == "skipped"
    assert _status(repo, u("/special/icon.png"))["last_error"].startswith("too_small")


def test_each_url_is_fetched_once_forever(setup):
    site, store, repo, images, dl = setup
    url = site.url("/img/dl-once.jpg")
    dl.enqueue([(url, "img")], page_url=site.url("/a"), run_id=1)
    dl.drain(timeout=30)
    site.stats.reset()
    # тот же URL с другой страницы и в следующем «прогоне» — не качается снова
    assert dl.enqueue([(url, "img")], page_url=site.url("/b"), run_id=2) == 0
    dl.drain(timeout=10)
    assert "/img/dl-once.jpg" not in site.stats.snapshot()


def test_size_cap(site, db):
    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images, max_bytes=50_000)
    repo = DownloadRepository(db)
    dl = HttpDownloader(store, repo, DomainThrottle(min_delay=0.0), owner="t:2", workers=1).start()
    try:
        dl.enqueue([(site.url("/special/huge.jpg"), "img")], page_url=site.url("/p"), run_id=1)
        dl.drain(timeout=60)
        row = _status(repo, site.url("/special/huge.jpg"))
        assert row["status"] == "skipped" and "too_large" in row["last_error"]
    finally:
        dl.stop()


def test_abandoned_in_progress_returns_to_queue(db):
    repo = DownloadRepository(db)
    repo.enqueue([("https://cdn.example.com/a.jpg", "img")], page_url=None, run_id=1)
    import socket

    dead_owner = f"{socket.gethostname()}:999999999"  # этот хост, процесса уже нет
    claimed = repo.claim(dead_owner, lease_seconds=3600)
    assert claimed is not None and repo.claim("me:2") is None  # живая аренда
    assert repo.release_stale("me:2") == 1
    db.execute("UPDATE download_hosts SET next_at = 0")  # общая пауза хоста между запросами — не о том
    again = repo.claim("me:2")
    assert again is not None and again["attempts"] == 1  # загрузчик убит вместе со сбором — не в счёт (D-127)


def test_downloader_path_in_real_page_capture(site, chromium, db):
    """Страница целиком: DOM-кандидаты сначала докачивает сам браузер в этой же
    вкладке; фоновому пулу достаётся только то, что браузер не смог."""
    from e2e_support import capture_once, saved_paths

    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images, min_side=32)
    repo = DownloadRepository(db)
    dl = HttpDownloader(store, repo, DomainThrottle(min_delay=0.0), owner="t:3", workers=4).start()
    try:
        capture_once(site.url("/meta_noscript.html"), store, downloader=dl)
        dl.drain(timeout=60)
    finally:
        dl.stop()
    got = saved_paths(store)
    for path in ("/img/og-image.jpg", "/img/noscript-01.jpg", "/img/orig-01.jpg?w=1600&h=1200"):
        assert path in got, path
    stats = repo.stats()
    # браузер всё забрал сам: в фоне ничего не висит
    assert stats.get("pending", 0) == 0 and stats.get("in_progress", 0) == 0


def test_orphaned_own_lease_is_processed_by_drain(site, db):
    """Захват прошёл, а обработка — нет (сбой между UPDATE и выборкой): drain вернёт
    такую строку в очередь и докачает, а не завершится с недокачанным."""
    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images)
    repo = DownloadRepository(db)
    owner = "me:42"
    url = site.url("/img/orphan-lease.jpg")
    repo.enqueue([(url, "img")], page_url=site.url("/p"), run_id=1)
    assert repo.claim(owner) is not None  # «потерянный» захват
    dl = HttpDownloader(store, repo, DomainThrottle(min_delay=0.0), owner=owner, workers=2).start()
    try:
        assert dl.drain(timeout=30)
    finally:
        dl.stop()
    assert _status(repo, url)["status"] == "done"
    assert repo.owned_in_progress(owner) == 0


def _one_worker(store, repo):
    return HttpDownloader(store, repo, DomainThrottle(min_delay=0.0), owner="test:guess",
                          workers=1, read_timeout=5.0, max_attempts=2).start()


def test_guessing_stops_on_a_host_where_no_guess_ever_hits(site, db):
    """Догадки об «оригинале» на хосте, где ни одна не подтвердилась, после
    GUESS_MISS_LIMIT промахов больше не запрашиваются; обычные картинки — качаются."""
    from parser.downloader import GUESS_MISS_LIMIT

    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images, min_side=32)
    repo = DownloadRepository(db)
    dl = _one_worker(store, repo)
    try:
        page = site.url("/page.html")
        guesses = [(site.url(f"/status/404?guess={i}"), "speculative") for i in range(4)]
        # <a href="….jpg"> на HTML-страницу (как File: на MediaWiki) и «картинка»-обманка
        guesses += [(site.url(f"/special/html-ct.jpg?file={i}"), "href-original") for i in range(2)]
        guesses += [(site.url(f"/special/html.jpg?file={i}"), "href-original") for i in range(2)]
        site.stats.reset()
        dl.enqueue(guesses, page_url=page, run_id=1)
        assert dl.drain(timeout=60)
        hits = site.stats.snapshot()
        fetched = sum(hits.get(p, 0) for p in ("/status/404", "/special/html-ct.jpg", "/special/html.jpg"))
        assert fetched == GUESS_MISS_LIMIT
        off = [_status(repo, url) for url, _ in guesses[GUESS_MISS_LIMIT:]]
        # «не гадаем» — только в этом прогоне: отложено на сутки, попытка не потрачена, и следующая
        # встреча адреса (known) его не отсеивает
        assert all(r["status"] == "failed" and r["last_error"].startswith("guess_off") for r in off)
        assert all(r["attempts"] == 0 and r["next_retry_at"] > time.time() + 23 * 3600 for r in off)
        assert repo.known([url for url, _ in guesses[GUESS_MISS_LIMIT:]]) == set()
        # обычная картинка того же хоста не страдает
        dl.enqueue([(site.url("/img/after-guess-off.jpg"), "img")], page_url=page, run_id=1)
        assert dl.drain(timeout=30)
        assert _status(repo, site.url("/img/after-guess-off.jpg"))["status"] == "done"
    finally:
        dl.stop()


def test_one_confirmed_guess_keeps_guessing_on(site, db):
    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images, min_side=32)
    repo = DownloadRepository(db)
    dl = _one_worker(store, repo)
    try:
        page = site.url("/page.html")
        guesses = [(site.url("/img/guess-ok.jpg"), "speculative")]
        guesses += [(site.url(f"/status/404?miss={i}"), "speculative") for i in range(7)]
        site.stats.reset()
        dl.enqueue(guesses, page_url=page, run_id=1)
        assert dl.drain(timeout=60)
        assert _status(repo, site.url("/img/guess-ok.jpg"))["status"] == "done"
        assert site.stats.snapshot().get("/status/404", 0) == 7
    finally:
        dl.stop()


def test_dead_domain_does_not_block_other_domains(site, db):
    """Домен, который «вешает» загрузчик, не держит потоки: после 3 сетевых отказов
    без единого фото он выключается, а картинки других доменов качаются."""
    from parser import downloader as D

    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images, min_side=32)
    repo = DownloadRepository(db)
    dl = HttpDownloader(store, repo, DomainThrottle(min_delay=0.0), owner="t:dead",
                        workers=3, read_timeout=1.0, max_attempts=5)
    dl.per_item_seconds = 2.0
    dl.start()
    try:
        slow = [(site.url(f"/slow/3000/img/slow-{i}.jpg"), "img") for i in range(6)]
        fast = [(site.url(f"/img/fast-{i}.jpg").replace("127.0.0.1", "localhost"), "img") for i in range(6)]
        dl.enqueue(slow + fast, page_url=site.url("/p"), run_id=1)
        assert dl.drain(timeout=60, stall_seconds=20) is True
    finally:
        dl.stop()
    assert "127.0.0.1" in dl.dead_domains
    for url, _ in fast:
        assert _status(repo, url)["status"] == "done"
    assert D.DEAD_DOMAIN_FAILURES == 3


def test_known_urls_are_not_fetched_again(site, db):
    """Значки оформления сайта повторяются на каждой странице: второй раз не качаем."""
    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images, min_side=32)
    repo = DownloadRepository(db)
    dl = HttpDownloader(store, repo, DomainThrottle(min_delay=0.0), owner="t:known", workers=2).start()
    try:
        ok, tiny = site.url("/img/known-ok.jpg"), site.url("/special/icon.png")
        dl.enqueue([(ok, "img"), (tiny, "img")], page_url=site.url("/p"), run_id=1)
        assert dl.drain(timeout=30)
    finally:
        dl.stop()
    fresh = site.url("/img/never-seen.jpg")
    assert repo.known([ok, tiny, fresh]) == {ok, tiny}


@pytest.mark.parametrize("mode", ["ignore", "frames"])
def test_video_mode_on_a_real_page(site, chromium, db, mode):
    """video_mode=ignore (по умолчанию) — видео не трогаем; frames — прямой файл
    скачан фоновым загрузчиком и лежит по содержимому с записью в videos."""
    import os

    from e2e_support import capture_once
    from parser import config

    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images, min_side=32)
    repo = DownloadRepository(db)
    dl = HttpDownloader(store, repo, DomainThrottle(min_delay=0.0), owner="t:video", workers=2).start()
    try:
        capture_once(site.url("/video_page.html"), store, downloader=dl, video_mode=mode)
        assert dl.drain(timeout=60)
    finally:
        dl.stop()
    rows = db.query_all("SELECT * FROM videos")
    if mode == "ignore":
        assert rows == []
        return
    assert len(rows) == 1 and rows[0]["source_url"].endswith("/video/clip.mp4")
    path = os.path.join(config.data_dir(), rows[0]["path"])
    assert os.path.getsize(path) == rows[0]["file_size"] > 10_000
    assert rows[0]["path"] == os.path.join("collector", "videos", f"{rows[0]['video_id']}.mp4")  # по номеру (D-096)


def test_job_taken_after_stop_goes_back_to_queue(site, db):
    """Поток взял задание, а загрузчик тем временем остановили (клиент закрыт):
    задание возвращается в очередь, а не падает «'NoneType' has no attribute 'stream'»."""
    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images, min_side=32)
    repo = DownloadRepository(db)
    dl = HttpDownloader(store, repo, DomainThrottle(min_delay=0.0), owner="test:stop", workers=1)
    dl.enqueue([(site.url("/img/dl-ok.jpg"), "img")], page_url=site.url("/page.html"), run_id=None)
    row = repo.claim("test:stop")
    assert row is not None
    dl._stop.set()  # поток уже держит задание, клиента нет (stop() его закрыл)
    dl._process(row)
    after = _status(repo, site.url("/img/dl-ok.jpg"))
    assert after["status"] == "pending" and after["last_error"] is None
