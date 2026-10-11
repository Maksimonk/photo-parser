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


def test_body_failure_is_recorded_not_lost(dataset, images):
    capture, store = capture_for(images)
    capture._on_response(
        FakeResponse(
            "https://cdn.example.com/gone.png",
            body=RuntimeError("Protocol error: No resource with given identifier"),
        )
    )
    store.flush()
    row = images.find_by_url("https://cdn.example.com/gone.png")
    assert row["download_status"] == "failed"
    assert "RuntimeError" in row["error"]
    assert capture.errors == 1
    # URL не занесён в seen: следующий успешный ответ того же URL сохранится
    capture._on_response(FakeResponse("https://cdn.example.com/gone.png", body=make_png()))
    store.flush()
    row = images.find_by_url("https://cdn.example.com/gone.png")
    assert row["download_status"] == "downloaded"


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
