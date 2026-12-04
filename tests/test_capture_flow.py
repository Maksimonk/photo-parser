"""``_capture_page`` целиком на вкладке-подделке (Chromium в песочнице не запускается):
кандидаты из DOM → браузер в пределах бюджета → остаток в очереди загрузок; мягкая остановка."""

from __future__ import annotations

import pytest
from conftest import make_png

import parser.browser as browser
from parser import stopflag
from parser.db import DownloadRepository
from parser.downloader import HttpDownloader
from parser.network_capture import NetworkImageCapture
from parser.outcomes import StopRequested
from parser.storage import ImageStore
from parser.throttle import DomainThrottle

PAGE = "https://example.com/gallery"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    stopflag.reset()
    monkeypatch.setenv("PHOTO_PARSER_UNATTENDED", "1")
    yield
    stopflag.reset()


class Anything:
    """Ответ на любой вызов Playwright, который тесту не важен."""

    def __getattr__(self, name):
        return lambda *a, **k: Anything()

    def count(self):
        return 0

    def __bool__(self):
        return False


class FakeTab:
    def __init__(self, capture, candidates, *, per_chunk=4):
        self.url = PAGE
        self.capture = capture
        self.candidates = candidates
        self.per_chunk = per_chunk
        self.handlers: dict[str, list] = {}
        self.loaded: list[str] = []
        self.main_frame = object()
        self.frames: list = []
        self.context = self

    # --- Playwright ---------------------------------------------------------------------------
    def on(self, event, handler):
        self.handlers.setdefault(event, []).append(handler)

    def goto(self, url, **_kw):
        return None

    def cookies(self):
        return [{"domain": ".example.com", "name": "sid", "value": "s"}]

    def title(self):
        return "Галерея"

    def wait_for_load_state(self, *_a, **_k):
        return None

    def wait_for_timeout(self, ms):
        return None

    def locator(self, *_a, **_k):
        return Anything()

    def get_by_role(self, *_a, **_k):
        return Anything()

    def evaluate(self, script, arg=None):
        if "lightboxAttrs" in script:
            return [[u, k] for u, k in self.candidates]
        if "new Image()" in script:
            out = {}
            for i, u in enumerate(arg["urls"]):
                if i < self.per_chunk:
                    n = int(u.rsplit("/", 1)[1].split(".")[0])
                    for h in self.handlers.get("response", []):
                        h(_Resp(u, make_png(40 + n, 40, (n, 1, 2))))
                    self.loaded.append(u)
                    out[u] = "load"
                else:
                    out[u] = "timeout"
            return out
        if "__ppScroller.metrics" in script:
            return {"target": "window", "height": 900, "top": 0, "client": 900, "atBottom": True}
        if "a.href" in script or "querySelectorAll('a[href]')" in script:
            return []
        return None


class _Resp:
    def __init__(self, url, body):
        self.url, self.status, self._body, self.frame = url, 200, body, None
        self.headers = {"content-type": "image/png"}

    def body(self):
        return self._body


def _run(dataset, db, images, *, n=30, per_chunk=4, budget_s=30, scroll=False):
    store = ImageStore(run_no=1, images=images)
    capture = NetworkImageCapture(store, page_url=PAGE)
    urls = [f"https://img.example.com/{i}.png" for i in range(n)]
    tab = FakeTab(capture, [(u, "img:srcset") for u in urls], per_chunk=per_chunk)
    downloader = HttpDownloader(store, DownloadRepository(db), DomainThrottle(min_delay=0), owner="t")
    kwargs = dict(scroll=scroll, scroll_passes=1, settle_ms=0, wait_ms=0, quiet_ms=100, timeout_ms=1000,
                  pause_after_load=False, idle_rounds=1, max_scrolls=3, max_seconds=5, max_images=0,
                  reveal_tabs=False, captcha_assist=False, headed=False, humanize=False,
                  downloader=downloader, in_page_budget_s=budget_s)
    return store, capture, tab, urls, kwargs


def _accounted(db, images, urls):
    queued = {r["source_url"] for r in db.query_all("SELECT source_url FROM downloads")}
    got = {u for u in urls if (images.find_by_url(u) or {"download_status": None})["download_status"] == "downloaded"}
    return got, queued


def test_every_candidate_saved_or_queued(dataset, db, images):
    store, capture, tab, urls, kwargs = _run(dataset, db, images)
    browser._capture_page(tab, PAGE, store, capture, **kwargs)
    store.flush()
    got, queued = _accounted(db, images, urls)
    assert got and set(urls) == got | queued and not got & queued
    capture.close()


def test_stop_during_page_saves_and_raises(dataset, db, images):
    store, capture, tab, urls, kwargs = _run(dataset, db, images, scroll=True)
    stopflag.request()
    with pytest.raises(StopRequested):
        browser._capture_page(tab, PAGE, store, capture, **kwargs)
    store.flush()
    got, queued = _accounted(db, images, urls)
    assert tab.loaded == []  # браузер не докачивал — всё в очередь загрузок
    assert queued == set(urls)
    capture.close()
