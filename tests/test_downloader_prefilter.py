"""Загрузчик без сети: отсев трекеров и SVG до запроса, «не в этом прогоне» вместо «никогда»,
докачка картинок, которые браузер не дочитал (capture-retry), аренда на время долгой загрузки,
отказ диска/базы — не вина файла. Клиент HTTP подменён: видно каждый запрос."""

from __future__ import annotations

import io
import threading
import time
from contextlib import contextmanager

import pytest

from parser import urls
from parser.db import DownloadRepository, ImageRepository
from parser.downloader import (
    CAPTURE_RETRY_KIND,
    NONIMAGE_PREFIX_LIMIT,
    HttpDownloader,
    folder_of,
    looks_like_svg,
    looks_like_tracker,
)
from parser.storage import ImageStore, StorageFatal
from parser.throttle import DomainThrottle


def _jpeg(color=(200, 30, 30), size=(64, 48)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


class _Resp:
    def __init__(self, url, status, ctype, body, chunk_delay=0.0, chunks=1):
        self.url = url
        self.status_code = status
        self.headers = {"content-type": ctype}
        self._body = body
        self._delay = chunk_delay
        self._chunks = chunks

    def iter_bytes(self):
        step = max(1, len(self._body) // self._chunks + 1)
        for i in range(0, len(self._body), step):
            if self._delay:
                time.sleep(self._delay)
            yield self._body[i:i + step]


class FakeClient:
    """``routes``: путь (без хоста) → (статус, content-type, тело[, пауза на кусок, кусков])."""

    def __init__(self, routes):
        self.routes = routes
        self.requests: list[tuple[str, dict, dict]] = []
        self.lock = threading.Lock()

    @contextmanager
    def stream(self, method, url, headers=None, cookies=None):
        with self.lock:
            self.requests.append((url, dict(headers or {}), dict(cookies or {})))
        path = url.split("://", 1)[-1].split("/", 1)[-1]
        status, ctype, body, *rest = self.routes.get("/" + path, (404, "text/html", b"nope"))
        yield _Resp(url, status, ctype, body, *rest)

    def close(self):
        pass

    def paths(self):
        return [u.split("://", 1)[-1] for u, _h, _c in self.requests]


def _make(db, routes, **kw):
    store = ImageStore(run_no=1, images=ImageRepository(db))
    repo = DownloadRepository(db)
    client = FakeClient(routes)
    dl = HttpDownloader(store, repo, DomainThrottle(min_delay=0.0), owner=kw.pop("owner", "t:fake"),
                        workers=kw.pop("workers", 1), client_factory=lambda: client, **kw)
    return dl, repo, store, client


def _row(repo, url):
    key = urls.url_key(urls.stored_http_url(url))
    return repo.db.query_one("SELECT * FROM downloads WHERE source_url_key = ?", (key,))


def test_url_heuristics():
    assert looks_like_tracker("https://mc.yandex.ru/watch/123?page-url=x")
    assert looks_like_tracker("https://pixel.adlooxtracking.ru/ads/p.gif")
    assert looks_like_tracker("https://cm.pxltag.com/rsync?platform_id=1&sync_url=https%3A%2F%2Fx")
    assert looks_like_tracker("https://x.example/match?sync_url=https%3A%2F%2Fy")
    assert not looks_like_tracker("https://cdn.example.com/photos/a.jpg")
    # по данным базы (failed на 4.12.2026): синхронизация кук, счётчики показов
    assert looks_like_tracker("https://yandex.ru/an/count/WOuejI_zOoVX2Laz0GKC")
    assert looks_like_tracker("https://t.rtbwave.com/sync?vendor=60009&uid=3C14")
    assert looks_like_tracker("https://match.example.bid/cm?dsp_id=113&uid=AGw")
    assert looks_like_tracker("https://px1.telecid.ru/s.gif?ad_id=888")
    assert not looks_like_tracker("https://img.uefa.com/match/2024/123/photo.jpg")
    assert not looks_like_tracker("https://foto.mos.ru/api/download/abc.jpg")
    assert looks_like_svg("https://api.dicebear.com/7.x/avataaars/svg?seed=Bob")
    assert looks_like_svg("https://foto.mos.ru/storage/Status-Error%20_3_.svg")
    assert looks_like_svg("https://img.example/x?format=svg")
    assert not looks_like_svg("https://cdn.example.com/svgs-gallery/photo.jpg")
    assert folder_of("https://cdn.example.com/a/b/c/d.jpg") == "cdn.example.com/a/b"
    assert folder_of("https://cdn.example.com/d.jpg") == "cdn.example.com"


def test_trackers_and_svg_are_not_requested(db):
    """Счётчики (с куками сайта!) и SVG-аватарки — без единого запроса; фото — качается."""
    dl, repo, _store, client = _make(db, {"/p/ok.jpg": (200, "image/jpeg", _jpeg())})
    junk = [
        "https://mc.yandex.ru/watch/12345",
        "https://api.dicebear.com/7.x/avataaars/svg?seed=a",
        "https://api.dicebear.com/7.x/avataaars/svg?seed=b",
        "https://foto.example/storage/icon.svg",
        "https://pagead2.googlesyndication.com/pagead/show.gif",
    ]
    dl.set_cookies([{"domain": ".yandex.ru", "name": "yandexuid", "value": "secret"}])
    dl.start()
    try:
        dl.enqueue([(u, "img") for u in junk] + [("https://site.example/p/ok.jpg", "img")],
                   page_url="https://site.example/page", run_id=1)
        assert dl.drain(timeout=20)
    finally:
        dl.stop()
    assert client.paths() == ["site.example/p/ok.jpg"]
    for url in junk:
        row = _row(repo, url)
        assert row["status"] == "skipped" and "без запроса" in row["last_error"], url
    assert _row(repo, "https://site.example/p/ok.jpg")["status"] == "done"


def test_folder_without_images_is_deferred_for_this_run_only(db):
    """Папка сайта, где подряд одни «не картинки», дальше в этом прогоне не запрашивается — но и не
    закрыта навсегда: отложена на сутки, попытка не потрачена."""
    routes = {f"/widgets/x/{i}.png": (200, "text/html", b"<html>") for i in range(NONIMAGE_PREFIX_LIMIT + 3)}
    routes["/widgets/y/ok.jpg"] = (200, "image/jpeg", _jpeg())
    dl, repo, _store, client = _make(db, routes)
    dl.start()
    try:
        cands = [(f"https://s.example/widgets/x/{i}.png", "img") for i in range(NONIMAGE_PREFIX_LIMIT + 3)]
        dl.enqueue(cands + [("https://s.example/widgets/y/ok.jpg", "img")],
                   page_url="https://s.example/", run_id=1)
        assert dl.drain(timeout=20)
    finally:
        dl.stop()
    fetched = [p for p in client.paths() if "/widgets/x/" in p]
    assert len(fetched) == NONIMAGE_PREFIX_LIMIT
    deferred = [_row(repo, u) for u, _ in cands if _row(repo, u)["status"] == "failed"]
    assert len(deferred) == 3
    assert all(r["last_error"].startswith("nonimage_off") and r["attempts"] == 0
               and r["next_retry_at"] > time.time() + 23 * 3600 for r in deferred)
    assert _row(repo, "https://s.example/widgets/y/ok.jpg")["status"] == "done"


def test_legacy_guess_off_skip_is_revived(db):
    """Старые базы: «guess_off» был записан навсегда как skipped — новая встреча адреса его оживляет."""
    repo = DownloadRepository(db)
    url = "https://cdn.example.com/orig/a.jpg"
    repo.enqueue([(url, "speculative")], page_url="https://cdn.example.com/p", run_id=1)
    db.execute("UPDATE downloads SET status = 'skipped', last_error = 'guess_off: 5 misses on x'")
    assert repo.known([url]) == set()
    assert repo.enqueue([(url, "speculative")], page_url="https://cdn.example.com/p", run_id=2) == 1
    assert _row(repo, url)["status"] == "pending"
    # обычный окончательный вердикт — по-прежнему навсегда
    db.execute("UPDATE downloads SET status = 'skipped', last_error = 'not an image: text/html'")
    assert repo.enqueue([(url, "speculative")], page_url="https://cdn.example.com/p", run_id=3) == 0
    assert repo.known([url]) == {url}


def test_capture_retry_downloads_octet_stream_with_referer_and_cookies(db):
    body = _jpeg((10, 200, 10))
    dl, repo, store, client = _make(db, {"/bucket/abc123": (200, "application/octet-stream", body)})
    dl.start()
    try:
        dl.enqueue([("https://s3.example/bucket/abc123", CAPTURE_RETRY_KIND)],
                   page_url="https://news.example/article", run_id=1,
                   cookies=[{"domain": "s3.example", "name": "sess", "value": "v1"}])
        assert dl.drain(timeout=20)
    finally:
        dl.stop()
    row = _row(repo, "https://s3.example/bucket/abc123")
    assert row["status"] == "done" and row["sha256"]
    (_url, headers, cookies), = client.requests
    assert headers.get("Referer") == "https://news.example/article" and cookies == {"sess": "v1"}
    img = ImageRepository(db).find_by_url("https://s3.example/bucket/abc123")
    assert img["download_status"] == "downloaded" and img["sha256"] == row["sha256"]


def test_capture_retry_html_answer_is_retried_later_not_skipped(db):
    dl, repo, _store, _client = _make(db, {"/img/a.jpg": (200, "text/html", b"<html>bot check</html>")},
                                      max_attempts=3)
    dl.start()
    try:
        dl.enqueue([("https://c.example/img/a.jpg", CAPTURE_RETRY_KIND)], page_url="https://c.example/", run_id=1)
        dl.drain(timeout=10, retry_within=0)
    finally:
        dl.stop()
    row = _row(repo, "https://c.example/img/a.jpg")
    assert row["status"] == "failed" and row["next_retry_at"] > time.time()


def test_capture_retry_revives_dead_and_gone(db):
    repo = DownloadRepository(db)
    url = "https://c.example/img/b.jpg"
    repo.enqueue([(url, "img")], page_url="https://c.example/", run_id=1)
    db.execute("UPDATE downloads SET status = 'dead', attempts = 3")
    # обычная повторная встреча — нет (отрицательный кэш), браузер снова получил картинку — да
    assert repo.enqueue([(url, "img")], page_url="https://c.example/", run_id=2) == 0
    assert repo.enqueue([(url, CAPTURE_RETRY_KIND)], page_url="https://c.example/2", run_id=2) == 1
    row = _row(repo, url)
    assert row["status"] == "pending" and row["attempts"] == 0 and row["kind"] == CAPTURE_RETRY_KIND
    # уже скачанное — не трогаем
    db.execute("UPDATE downloads SET status = 'done'")
    assert repo.enqueue([(url, CAPTURE_RETRY_KIND)], page_url="https://c.example/", run_id=3) == 0


def test_long_download_keeps_its_lease(db):
    """Видео/медленный файл дольше аренды: аренда продлевается, второй поток ту же строку не берёт."""
    body = _jpeg((1, 2, 3), size=(400, 300))
    dl, repo, _store, _client = _make(db, {"/slow/big.jpg": (200, "image/jpeg", body, 0.25, 8)})
    dl.lease_seconds = 0.8
    dl.lease_renew_seconds = 0.2
    dl.start()
    try:
        dl.enqueue([("https://slow.example/slow/big.jpg", "img")], page_url="https://slow.example/", run_id=1)
        time.sleep(1.2)  # дольше аренды: без продления строку забрал бы сосед
        assert repo.claim("other:1") is None
        assert dl.drain(timeout=20)
    finally:
        dl.stop()
    assert _row(repo, "https://slow.example/slow/big.jpg")["status"] == "done"


def test_lost_lease_writes_nothing(db):
    body = _jpeg((9, 9, 9), size=(400, 300))
    dl, repo, store, _client = _make(db, {"/slow/x.jpg": (200, "image/jpeg", body, 0.2, 6)})
    dl.lease_renew_seconds = 0.1
    repo.enqueue([("https://slow.example/slow/x.jpg", "img")], page_url="https://slow.example/", run_id=1)
    row = repo.claim(dl.owner)
    dl._client = _client
    # аренду, пока качаем, перехватил другой процесс
    threading.Timer(0.3, lambda: db.execute("UPDATE downloads SET lease_owner = 'other:2'")).start()
    with pytest.raises(Exception) as exc:
        dl._process(row)
    assert type(exc.value).__name__ == "_LeaseLost"
    assert _row(repo, "https://slow.example/slow/x.jpg")["lease_owner"] == "other:2"
    assert ImageRepository(db).find_by_url("https://slow.example/slow/x.jpg") is None


def test_storage_failure_is_not_the_files_fault(db, monkeypatch):
    """Диск полон / база занята — задание обратно в очередь без расхода попытки, а не dead."""
    dl, repo, store, _client = _make(db, {"/a.jpg": (200, "image/jpeg", _jpeg())}, max_attempts=1)

    def boom(**_kw):
        fatal = StorageFatal("OSError: [Errno 28] No space left on device")
        store.fatal_error = fatal  # как настоящий ImageStore: поток после этого выходит
        raise fatal

    monkeypatch.setattr(store, "add", boom)
    dl.start()
    try:
        dl.enqueue([("https://d.example/a.jpg", "img")], page_url="https://d.example/", run_id=1)
        dl.drain(timeout=3)
    finally:
        dl.stop()
    after = _row(repo, "https://d.example/a.jpg")
    assert after["status"] == "pending" and after["attempts"] == 0


def test_retry_failed_respects_domain(db):
    repo = DownloadRepository(db)
    repo.enqueue([("https://a.example/1.jpg", "img"), ("https://b.example/2.jpg", "img")],
                 page_url=None, run_id=1)
    db.execute("UPDATE downloads SET status = 'dead', attempts = 3")
    assert repo.retry_failed(domain="a.example") == 1
    assert _row(repo, "https://a.example/1.jpg")["status"] == "pending"
    assert _row(repo, "https://b.example/2.jpg")["status"] == "dead"
