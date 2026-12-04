"""Перехват ответов вкладки: 204/пиксели, непрочитанные тела, octet-stream, адрес по вкладке, поток записи."""

from __future__ import annotations

from conftest import make_png

from parser.network_capture import NetworkImageCapture
from parser.storage import ImageStore


class Req:
    def __init__(self, resource_type: str = "image"):
        self.resource_type = resource_type


class Resp:
    def __init__(self, url, *, status=200, content_type="image/png", body=b"", headers=None,
                 resource_type="image"):
        self.url = url
        self.status = status
        self.headers = {"content-type": content_type, **(headers or {})}
        self._body = body
        self.frame = None
        self.request = Req(resource_type)

    def body(self) -> bytes:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class TabPage:
    """Вкладка-подделка: хранит обработчики ``page.on``."""

    def __init__(self):
        self.handlers: dict[str, list] = {}

    def on(self, event, handler):
        self.handlers.setdefault(event, []).append(handler)

    def fire(self, event, arg):
        for handler in self.handlers.get(event, []):
            handler(arg)


def _capture(images, page_url="https://example.com/page"):
    store = ImageStore(run_no=1, images=images)
    return NetworkImageCapture(store, page_url=page_url), store


def test_204_and_pixels_leave_no_row(dataset, images):
    capture, store = _capture(images)
    capture._on_response(Resp("https://ads.example.net/pixel.gif", status=204, content_type="image/gif"))
    capture._on_response(Resp("https://ads.example.net/pixel.gif", status=204, content_type="image/gif"))
    # тело не прочиталось, но заявлено 43 байта — пиксель, загрузчику не отдаём
    capture._on_response(Resp("https://cdn.example.com/p.gif", content_type="image/gif",
                              headers={"content-length": "43"}, body=RuntimeError("No data found")))
    store.flush()
    assert images.count() == 0
    assert store.recorded_failures == 0
    assert capture.take_body_lost() == {}


def test_body_lost_real_image_is_handed_over_with_its_page(dataset, images):
    capture, store = _capture(images)
    capture._on_response(Resp("https://foto.example.ru/api/download/storage/1.jpg",
                              content_type="image/jpeg", headers={"content-length": "2400000"},
                              body=RuntimeError("Target page, context or browser has been closed")))
    store.flush()
    assert images.count() == 0
    lost = capture.take_body_lost()
    assert lost == {"https://foto.example.ru/api/download/storage/1.jpg": "https://example.com/page"}
    assert capture.take_body_lost() == {}  # забрали — второй раз не отдаём


def test_octet_stream_accepted_only_for_image_requests(dataset, images):
    capture, store = _capture(images)
    png = make_png(40, 30)
    # S3/CDN: тип «неизвестные байты», адрес без расширения, браузер просил картинку — берём
    capture._on_response(Resp("https://bucket.s3.example.com/abc123", content_type="application/octet-stream",
                              body=png, resource_type="image"))
    # то же, но запрос не картинки (fetch/xhr) — не трогаем
    capture._on_response(Resp("https://bucket.s3.example.com/blob777", content_type="application/octet-stream",
                              body=png, resource_type="fetch"))
    # запрос картинки, а пришёл HTML — строки не будет (признаков картинки не было)
    capture._on_response(Resp("https://bucket.s3.example.com/html999", content_type="",
                              body=b"<html><body>nope</body></html>", resource_type="image"))
    store.flush()
    assert images.find_by_url("https://bucket.s3.example.com/abc123")["download_status"] == "downloaded"
    assert images.find_by_url("https://bucket.s3.example.com/blob777") is None
    assert images.find_by_url("https://bucket.s3.example.com/html999") is None
    assert capture.ignored_untyped == 1


def test_late_responses_keep_their_own_page_url(dataset, images):
    """Старая вкладка закрывается после загрузки новой: её поздние картинки — своей странице."""
    capture, store = _capture(images, page_url="https://example.com/first")
    old_tab, new_tab = TabPage(), TabPage()
    capture.attach(old_tab)
    capture.begin_page("https://example.com/second")
    capture.attach(new_tab)
    old_tab.fire("response", Resp("https://cdn.example.com/late.png", body=make_png(20, 20, (1, 2, 3))))
    new_tab.fire("response", Resp("https://cdn.example.com/new.png", body=make_png(20, 20, (9, 8, 7))))
    assert capture.drain(10)
    store.flush()
    assert images.find_by_url("https://cdn.example.com/late.png")["page_url"] == "https://example.com/first"
    assert images.find_by_url("https://cdn.example.com/new.png")["page_url"] == "https://example.com/second"
    capture.close()


def test_attach_same_tab_twice_does_not_double_handlers(dataset, images):
    capture, _ = _capture(images)
    tab = TabPage()
    capture.attach(tab)
    capture.begin_page("https://example.com/other")
    capture.attach(tab)
    assert len(tab.handlers["response"]) == 1
    capture.close()


def test_pause_does_not_leak_to_next_page(dataset, images):
    capture, _ = _capture(images)
    capture.paused = True  # stay.py: прошлая страница ушла на чужую
    capture.begin_page("https://example.com/next")
    assert capture.paused is False


def test_writes_happen_off_the_handler_and_drain_waits(dataset, images, monkeypatch):
    """Обработчик ответа только ставит тело в очередь; запись — в потоке; drain её дожидается."""
    import threading

    capture, store = _capture(images)
    tab = TabPage()
    capture.attach(tab)
    gate = threading.Event()
    real_add = store.add
    threads: list[str] = []

    def slow_add(**kw):
        threads.append(threading.current_thread().name)
        gate.wait(5)
        return real_add(**kw)

    monkeypatch.setattr(store, "add", slow_add)
    for i in range(5):
        tab.fire("response", Resp(f"https://cdn.example.com/{i}.png", body=make_png(20, 20, (i, 50, 90))))
    # обработчик вернулся, хотя запись стоит на «воротах»
    assert capture.pending_writes() >= 1
    # тот же адрес, пока запись в очереди, второй раз не ставится
    tab.fire("response", Resp("https://cdn.example.com/0.png", body=make_png(20, 20, (0, 50, 90))))
    gate.set()
    assert capture.drain(10)
    store.flush()
    assert {f"https://cdn.example.com/{i}.png" for i in range(5)} <= capture.seen_urls
    assert capture.page_saved == 5
    assert set(threads) == {"capture-writer"}
    assert len(threads) == 5
    capture.close()


def test_duplicates_counted_per_capture(dataset, images):
    capture, store = _capture(images)
    body = make_png(20, 20, (5, 5, 5))
    capture._on_response(Resp("https://cdn.example.com/a.png", body=body))
    capture._on_response(Resp("https://cdn.example.com/a-copy.png", body=body))
    assert capture.page_saved == 1 and capture.page_duplicates == 1
    # фоновый загрузчик пишет в тот же store — счётчики перехвата не меняются
    store.add(body=make_png(21, 21), url="https://cdn.example.com/bg.png", page_url="https://example.com/page",
              content_type="image/png", status=200)
    assert capture.page_saved == 1


def test_beacons_are_not_photos():
    from parser.network_capture import looks_like_photo_url

    assert looks_like_photo_url("https://foto.mos.ru/api/download/storage/ab/12.jpg")
    assert looks_like_photo_url("https://cdn.example.com/photo/123", "image/jpeg")
    for url in ("https://ad.mail.ru/cm.gif?p=171&id=2a6b",
                "https://traffaret.com/c/e.gif?eid=94&bid=40567&pid=1351",
                "https://px31697473de006c7f9.telecid.ru/s.gif?ad_id=888&track=impression",
                "https://p.ssp.bidvol.com/event/2e2d98d8.png?event=view",
                "https://1xtvhvx-m.ns1pcdn.net/a/t128.jpg?r=899969681",
                "https://benchmarks.cdn-c.compute-pipe.com/r20-100KB.png?r=952162440"):
        assert not looks_like_photo_url(url), url


def test_body_lost_ad_pixel_without_length_is_dropped(dataset, images):
    capture, _ = _capture(images)
    capture._on_response(Resp("https://p.ssp.bidvol.com/s.jpg?ad_id=1&impression=1", content_type="image/jpeg",
                              body=RuntimeError("Target page, context or browser has been closed")))
    assert capture.take_body_lost() == {}


def test_old_body_lost_rows_are_requeued_once(dataset, db, images):
    """Разовый пересмотр: прежние failed «тело не прочиталось» — в очередь загрузок; пиксели,
    204, HTTP-ошибки и отбраковка байтов — нет. Повтор ничего не добавляет."""
    from parser.db import DownloadRepository
    from parser.network_capture import requeue_lost_bodies

    store = ImageStore(run_no=1, images=images)
    page = "https://foto.example.ru/album/1"
    rows = [
        ("https://foto.example.ru/api/download/storage/1.jpg", 200,
         "Error: Protocol error (Network.getResponseBody): No data found for resource with given identifier"),
        ("https://foto.example.ru/2.jpg", 200, "TargetClosedError: Target page, context or browser has been closed"),
        ("https://ads.example.net/px.gif", 204, "Error: No data found"),
        ("https://foto.example.ru/3.jpg", 403, "HTTP 403"),
        ("https://foto.example.ru/4.jpg", 200, "truncated: OSError: image file is truncated"),
        ("https://mc.yandex.ru/watch/123", 200, "Error: No data found"),
    ]
    for url, status, error in rows:
        store.record_failure(url=url, page_url=page, http_status=status, error=error)
    store.flush()
    repo = DownloadRepository(db)
    assert requeue_lost_bodies(repo) == 2
    queued = db.query_all("SELECT source_url, page_url, kind FROM downloads ORDER BY source_url")
    assert [r["source_url"] for r in queued] == ["https://foto.example.ru/2.jpg",
                                                 "https://foto.example.ru/api/download/storage/1.jpg"]
    assert {r["page_url"] for r in queued} == {page} and {r["kind"] for r in queued} == {"capture-retry"}
    assert requeue_lost_bodies(repo) == 0
