"""NetworkImageCapture: сбои перехвата не теряются, редиректы не шумят."""

from __future__ import annotations

from conftest import make_png

from parser.network_capture import NetworkImageCapture
from parser.storage import ImageStore


class FakeResponse:
    def __init__(self, url, status=200, content_type="image/png", body=b"", frame_url=None):
        self.url = url
        self.status = status
        self.headers = {"content-type": content_type}
        self._body = body
        self.frame = None

    def body(self) -> bytes:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def capture_for(images):
    store = ImageStore(run_no=1, images=images)
    return NetworkImageCapture(store, page_url="https://example.com/page"), store


def test_successful_image_response_is_saved(dataset, images):
    capture, store = capture_for(images)
    capture._on_response(FakeResponse("https://cdn.example.com/a.png", body=make_png()))
    store.flush()
    row = images.find_by_url("https://cdn.example.com/a.png")
    assert row["download_status"] == "downloaded"
    assert capture.errors == 0


def test_body_failure_goes_to_background_not_failed(dataset, images):
    """Тело не прочиталось (вкладка закрылась) — фото не помечается failed навсегда,
    а ждёт фонового загрузчика (``take_body_lost``)."""
    capture, store = capture_for(images)
    capture._on_response(
        FakeResponse(
            "https://cdn.example.com/gone.png",
            body=RuntimeError("Protocol error: No resource with given identifier"),
        )
    )
    store.flush()
    assert images.find_by_url("https://cdn.example.com/gone.png") is None
    assert capture.body_lost == {"https://cdn.example.com/gone.png": "https://example.com/page"}
    assert capture.errors == 1
    # URL не занесён в seen: следующий успешный ответ того же URL сохранится
    capture._on_response(FakeResponse("https://cdn.example.com/gone.png", body=make_png()))
    store.flush()
    row = images.find_by_url("https://cdn.example.com/gone.png")
    assert row["download_status"] == "downloaded"
    assert capture.take_body_lost() == {}  # уже сохранено — загрузчику не нужно


def test_http_error_for_image_url_is_recorded(dataset, images):
    capture, store = capture_for(images)
    capture._on_response(FakeResponse("https://cdn.example.com/denied.jpg", status=403))
    capture._on_response(FakeResponse("https://cdn.example.com/denied.jpg", status=403))
    store.flush()
    row = images.find_by_url("https://cdn.example.com/denied.jpg")
    assert row["download_status"] == "failed" and row["http_status"] == 403
    # повтор того же 403 не плодит вторую попытку
    assert row["download_attempts"] == 1
    assert "https://cdn.example.com/denied.jpg" in capture.seen_urls


def test_redirects_and_non_images_are_silently_ignored(dataset, images):
    capture, store = capture_for(images)
    capture._on_response(FakeResponse("https://cdn.example.com/moved.jpg", status=301))
    capture._on_response(FakeResponse("https://example.com/page", content_type="text/html"))
    capture._on_response(
        FakeResponse(
            "https://securemetrics.apple.com/b/ss/rsid/1/JS-2.23.0/s1",
            content_type="image/gif",
            body=b"GIF89a",
        )
    )
    store.flush()
    assert images.count() == 0 and capture.errors == 0


def test_svg_never_creates_a_database_row(dataset, images):
    capture, store = capture_for(images)
    svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="8"></svg>'
    capture._on_response(
        FakeResponse("https://cdn.example.com/logo.svg", status=403, content_type="image/svg+xml")
    )
    capture._on_response(
        FakeResponse("https://cdn.example.com/icon", content_type="image/svg+xml", body=svg)
    )
    capture._on_response(
        FakeResponse("https://cdn.example.com/icon.png", content_type="image/png", body=svg)
    )
    store.flush()
    assert images.count() == 0
    assert store.recorded_failures == 0


def test_blob_and_data_responses_are_ignored(dataset, images):
    from parser.network_capture import NetworkImageCapture
    from parser.storage import ImageStore

    store = ImageStore(run_no=1, images=images)
    capture = NetworkImageCapture(store, page_url="https://example.com/")

    class Resp:
        url = "blob:https://example.com/0f1e2d3c-uuid"
        status = 200
        headers = {"content-type": "image/png"}

        def body(self):
            raise AssertionError("тело blob читать не нужно")

    capture._on_response(Resp())
    assert images.count() == 0 and capture.errors == 0


class FakeRequest:
    def __init__(self, url, resource_type="image"):
        self.url = url
        self.resource_type = resource_type


class FakePage:
    """Страница с виртуальными часами: wait_for_timeout двигает время и
    по расписанию «доставляет» сетевые события."""

    def __init__(self, events=None):
        self.now = 0
        self.events = sorted(events or [], key=lambda e: e[0])

    def wait_for_timeout(self, ms):
        self.now += ms
        while self.events and self.events[0][0] <= self.now:
            self.events.pop(0)[1]()


def test_inflight_counts_only_image_requests_and_expires(dataset, images, monkeypatch):
    import parser.network_capture as nc

    capture, _ = capture_for(images)
    img, script = FakeRequest("https://cdn.example.com/a.jpg"), FakeRequest("https://x/app.js", "script")
    capture._on_request(img)
    capture._on_request(script)
    assert capture.inflight() == 1
    capture._on_request_done(img)
    assert capture.inflight() == 0
    # запрос, на который не пришло ни finished, ни failed (вкладку закрыли), — забывается
    clock = [1000.0]
    monkeypatch.setattr(nc.time, "monotonic", lambda: clock[0])
    # ссылки держим: иначе id() освобождённой подделки достаётся следующей и тест проверяет не то
    stuck = [FakeRequest("https://cdn.example.com/b.jpg"), FakeRequest("https://cdn.example.com/c.jpg")]
    for request in stuck:
        capture._on_request(request)
    assert capture.inflight() == 2
    clock[0] += nc.STALE_INFLIGHT_SECONDS + 1
    assert capture.inflight() == 0


def test_background_downloads_do_not_keep_page_busy(dataset, images):
    """Фоновый загрузчик пишет в тот же store; ожидание тишины страницы не должно
    из-за этого затягиваться до max_ms."""
    from parser.browser import wait_until_quiet

    capture, store = capture_for(images)

    def background_save():
        store.saved.append(object())  # то, что делает HttpDownloader через store

    page = FakePage([(t, background_save) for t in range(100, 20000, 300)])
    wait_until_quiet(page, capture, quiet_ms=800, max_ms=20000)
    assert page.now <= 900


def test_quiet_waits_for_slow_image_in_flight(dataset, images):
    from parser.browser import wait_until_quiet

    capture, _ = capture_for(images)
    slow = FakeRequest("https://cdn.example.com/slow.jpg")
    page = FakePage([(300, lambda: capture._on_request(slow)),
                     (3000, lambda: capture._on_request_done(slow))])
    wait_until_quiet(page, capture, quiet_ms=800, max_ms=20000)
    # без учёта «в полёте» вернулись бы на 800 мс; теперь — тишина после окончания загрузки
    assert 3700 <= page.now <= 3900


def test_new_page_images_reset_quiet_window(dataset, images):
    from parser.browser import wait_until_quiet

    capture, _ = capture_for(images)
    responses = [(t, lambda i=t: capture._on_response(
        FakeResponse(f"https://cdn.example.com/{i}.png", status=404))) for t in (500, 1000, 1500)]
    page = FakePage(responses)
    wait_until_quiet(page, capture, quiet_ms=800, max_ms=20000)
    assert capture.responses == 3
    assert 2300 <= page.now <= 2400
