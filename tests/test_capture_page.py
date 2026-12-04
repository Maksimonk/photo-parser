"""Захват страницы без настоящего браузера: прокрутка сверху, кандидаты, бюджет докачки,
гарантия «не потерять фото», темп, мягкая остановка, множитель тайм-аутов."""

from __future__ import annotations

import pytest
from conftest import make_png

import parser.browser as browser
from parser import stopflag
from parser.browser import (
    adaptive_scroll,
    in_page_parallel,
    load_in_page,
    order_candidates,
    wait_until_quiet,
)
from parser.db import DownloadRepository
from parser.downloader import HttpDownloader
from parser.network_capture import NetworkImageCapture
from parser.storage import ImageStore
from parser.throttle import DomainThrottle


@pytest.fixture(autouse=True)
def _clean_stopflag():
    stopflag.reset()
    yield
    stopflag.reset()


class Store:
    def __init__(self) -> None:
        self.saved: list = []
        self.skipped_duplicates = 0


class ScrollPage:
    """Окно 800 px, высота 8000; журнал вызовов scroller'а по порядку."""

    url = "https://example.com/feed"

    def __init__(self, dom_batches=None) -> None:
        self.calls: list[str] = []
        self.dom_batches = list(dom_batches or [])

    def evaluate(self, script: str, arg=None):
        if "window.__ppScroller = " in script:
            return True
        if "__ppScroller.metrics" in script:
            return {"target": "window", "height": 8000, "top": 0, "client": 800, "atBottom": False}
        if "__ppScroller.reset" in script:
            self.calls.append("reset")
            return None
        if "__ppScroller.rect" in script:
            return None
        if "__ppScroller.step" in script:
            self.calls.append("step")
            return "window"
        if "lightboxAttrs" in script:  # сбор кандидатов из DOM
            self.calls.append("dom")
            return self.dom_batches.pop(0) if self.dom_batches else []
        return None

    def wait_for_timeout(self, ms: int) -> None:
        return None


def _scroll(page, **kw):
    return adaptive_scroll(page, capture=None, store=Store(), idle_rounds=99, pause_ms=0,
                           reveal_carousels=False, humanize=None, max_seconds=0, max_images=0,
                           confirm_extend=lambda *_a: None, **kw)


def test_scroll_starts_from_the_top():
    """п.12: карусели/вкладки увели страницу вниз — прокрутка сначала возвращается наверх."""
    page = ScrollPage()
    _scroll(page, max_scrolls=3)
    assert "step" in page.calls
    assert page.calls.index("reset") < page.calls.index("step")


def test_candidates_collected_while_scrolling():
    """F4: лента выгрузила старые карточки — их кандидаты уже в пуле."""
    first = [["https://cdn.example.com/card-1.jpg", "img:srcset"]]
    later = [["https://cdn.example.com/card-50.jpg", "img"], ["https://cdn.example.com/card-1.jpg", "img"]]
    page = ScrollPage(dom_batches=[first, later])
    pool: dict[str, str] = {}
    _scroll(page, max_scrolls=10, candidates=pool)
    assert pool == {"https://cdn.example.com/card-1.jpg": "img:srcset",
                    "https://cdn.example.com/card-50.jpg": "img"}


class FakeStay:
    """Страховка stay.py: ``left`` — куда увели вкладку (None — на своей странице)."""

    interactions_allowed = True

    def __init__(self, start_url: str) -> None:
        self.start_url = start_url
        self.left = None

    def should_stop(self) -> bool:
        return self.left is not None


class LeavingPage(ScrollPage):
    """Клик на дне уводит вкладку на чужую страницу: дальше DOM — чужой."""

    def __init__(self, stay: FakeStay, leave_after: int) -> None:
        super().__init__()
        self.stay = stay
        self.leave_after = leave_after
        self.steps = 0

    def evaluate(self, script: str, arg=None):
        if "__ppScroller.step" in script:
            self.steps += 1
            if self.steps == self.leave_after:
                self.url = "https://example.com/other"
                self.stay.left = self.url
        if "lightboxAttrs" in script:
            self.calls.append("dom")
            if self.url.endswith("/other"):
                return [["https://example.com/img/foreign.jpg", "img:srcset"]]
            return [["https://example.com/img/own.jpg", "img:srcset"]]
        return super().evaluate(script, arg)


def test_candidates_of_a_foreign_page_are_not_collected():
    """Клик увёл вкладку: прокрутка останавливается, а кандидаты чужой страницы в пул не идут
    (иначе после возврата их догрузили бы и записали этой странице)."""
    stay = FakeStay("https://example.com/feed")
    page = LeavingPage(stay, leave_after=12)
    pool: dict[str, str] = {}
    report: dict = {}
    _scroll(page, max_scrolls=50, candidates=pool, stay=stay, report=report)
    assert report["reason"] == "left"
    assert pool == {"https://example.com/img/own.jpg": "img:srcset"}


def test_candidates_read_during_navigation_are_dropped():
    stay = FakeStay("https://example.com/feed")
    page = ScrollPage(dom_batches=[[["https://example.com/img/x.jpg", "img"]]])
    real = page.evaluate

    def navigating(script, arg=None):
        out = real(script, arg)
        if "lightboxAttrs" in script:
            page.url = "https://example.com/other"  # переход случился, пока читали DOM
        return out

    page.evaluate = navigating
    pool: dict[str, str] = {}
    assert browser._collect_candidates_into(page, pool, stay=stay) == 0 and pool == {}
    # та же страница с якорем — своя
    page2 = ScrollPage(dom_batches=[[["https://example.com/img/y.jpg", "img"]]])
    page2.url = "https://example.com/feed#top"
    assert browser._collect_candidates_into(page2, pool, stay=stay) == 1


def test_stop_request_ends_scroll_and_reports_it():
    page = ScrollPage()
    report: dict = {}
    stopflag.request()
    scrolls, _ = _scroll(page, max_scrolls=300, report=report)
    assert scrolls == 0 and report["reason"] == "stop"
    assert "step" not in page.calls


# --- порядок и отбор кандидатов ------------------------------------------------------------------

def test_real_addresses_before_guesses():
    kinds = {
        "https://cdn.example.com/thumb_200x200.jpg": "img",
        "https://example.com/api/download/42": "href-link",
        "https://cdn.example.com/big.jpg": "lightbox",
        "https://cdn.example.com/w1600.jpg": "img:srcset",
        "https://cdn.example.com/seen.jpg": "img",
    }
    ordered = order_candidates(kinds, {"https://cdn.example.com/seen.jpg"})
    assert ordered[0] == "https://cdn.example.com/big.jpg"
    assert ordered[1] == "https://cdn.example.com/w1600.jpg"
    assert ordered[2] == "https://cdn.example.com/thumb_200x200.jpg"
    guess = "https://cdn.example.com/thumb.jpg"  # догадка из миниатюры
    assert guess in ordered and ordered.index(guess) > 2
    assert kinds[guess] == "speculative"
    assert ordered[-1] == "https://example.com/api/download/42"
    assert "https://cdn.example.com/seen.jpg" not in ordered


def _downloader(db, store):
    return HttpDownloader(store, DownloadRepository(db), DomainThrottle(min_delay=0, start_concurrency=4),
                          owner="test")


class LoadPage:
    """Вкладка для докачки: каждая порция «грузит» первые ``per_chunk`` адресов (тело ловит перехват)
    и сдвигает виртуальные часы; ``die_after`` — после стольких порций вкладка умирает."""

    def __init__(self, capture, clock, *, per_chunk=2, chunk_seconds=20.0, die_after=None):
        self.capture = capture
        self.clock = clock
        self.per_chunk = per_chunk
        self.chunk_seconds = chunk_seconds
        self.die_after = die_after
        self.chunks: list[dict] = []
        self.context = self

    def cookies(self):
        return [{"domain": ".example.com", "name": "sid", "value": "1"}]

    def evaluate(self, script, arg=None):
        if "new Image()" not in script:
            return None
        if self.die_after is not None and len(self.chunks) >= self.die_after:
            raise RuntimeError("Target page, context or browser has been closed")
        self.chunks.append(arg)
        self.clock[0] += self.chunk_seconds
        out = {}
        for i, u in enumerate(arg["urls"]):
            if i < self.per_chunk:
                n = int(u.rsplit("/", 1)[1].split(".")[0])
                self.capture._on_response(_Resp(u, make_png(30 + n, 30, (n, 7, 9))))
                out[u] = "load"
            else:
                out[u] = "timeout"
        return out

    def wait_for_timeout(self, ms):
        self.clock[0] += ms / 1000


class _Resp:
    def __init__(self, url, body):
        self.url, self.status, self._body, self.frame = url, 200, body, None
        self.headers = {"content-type": "image/png"}

    def body(self):
        return self._body


def _setup(images, monkeypatch, n):
    clock = [1000.0]
    monkeypatch.setattr(browser.time, "monotonic", lambda: clock[0])
    store = ImageStore(run_no=1, images=images)
    capture = NetworkImageCapture(store, page_url="https://example.com/gallery")
    urls = [f"https://img.example.com/{i}.png" for i in range(n)]
    kinds = {u: "img:srcset" for u in urls}
    return clock, store, capture, urls, kinds


def _accounted(images, db, urls):
    queued = {r["source_url"]: r for r in db.query_all("SELECT source_url, page_url, kind FROM downloads")}
    got = {u for u in urls if (images.find_by_url(u) or {"download_status": None})["download_status"] == "downloaded"}
    return got, queued


def test_budget_runs_out_every_photo_saved_or_queued(dataset, db, images, monkeypatch):
    """п.15: бюджет 30 с кончается посреди докачки — каждое из N фото скачано или в очереди с referer."""
    clock, store, capture, urls, kinds = _setup(images, monkeypatch, 40)
    page = LoadPage(capture, clock, per_chunk=8, chunk_seconds=20.0)
    browser._queue_page_candidates(page, capture, _downloader(db, store), store, "https://example.com/gallery",
                                   urls, kinds, budget_s=30, skip_browser=False)
    store.flush()
    got, queued = _accounted(images, db, urls)
    assert len(page.chunks) == 2  # третья порция не начата — бюджет
    assert got and set(urls) == got | set(queued)
    assert not got & set(queued)
    assert {r["page_url"] for r in queued.values()} == {"https://example.com/gallery"}


def test_tab_dies_mid_download_nothing_lost(dataset, db, images, monkeypatch):
    clock, store, capture, urls, kinds = _setup(images, monkeypatch, 30)
    page = LoadPage(capture, clock, per_chunk=8, chunk_seconds=1.0, die_after=1)
    with pytest.raises(RuntimeError):
        browser._queue_page_candidates(page, capture, _downloader(db, store), store,
                                       "https://example.com/gallery", urls, kinds, budget_s=30,
                                       skip_browser=False)
    store.flush()
    got, queued = _accounted(images, db, urls)
    assert len(got) == 8
    assert set(urls) == got | set(queued)


def test_stop_request_queues_without_browser(dataset, db, images, monkeypatch):
    clock, store, capture, urls, kinds = _setup(images, monkeypatch, 10)
    page = LoadPage(capture, clock)
    stopflag.request()
    browser._queue_page_candidates(page, capture, _downloader(db, store), store, "https://example.com/gallery",
                                   urls, kinds, budget_s=30, skip_browser=False)
    _, queued = _accounted(images, db, urls)
    assert page.chunks == [] and set(queued) == set(urls)


def test_known_filtered_before_the_cap(dataset, db, images, monkeypatch):
    """п.16: повторный визит — первые 1000 уже известны; хвост всё равно ставится в очередь."""
    clock, store, capture, urls, kinds = _setup(images, monkeypatch, 1200)
    for u in urls[:1000]:
        db.execute("INSERT INTO downloads (source_url, source_url_key, page_url, domain, kind, status, "
                   "created_at, updated_at) VALUES (?, ?, ?, ?, 'dom', 'done', 0, 0)",
                   (u, u.lower().replace("https://", ""), "https://example.com/gallery", "img.example.com"))
    downloader = _downloader(db, store)
    monkeypatch.setattr(downloader.repo, "known", lambda cands: set(urls[:1000]) & set(cands))
    browser._queue_page_candidates(LoadPage(capture, clock), capture, downloader, store,
                                   "https://example.com/gallery", urls, kinds, budget_s=0, skip_browser=True)
    pending = {r["source_url"] for r in db.query_all("SELECT source_url FROM downloads WHERE status = 'pending'")}
    assert pending == set(urls[1000:])


def test_body_lost_from_previous_tab_goes_to_queue(dataset, db, images):
    store = ImageStore(run_no=1, images=images)
    capture = NetworkImageCapture(store, page_url="https://example.com/a")
    capture.body_lost.update({"https://img.example.com/old.jpg": "https://example.com/a",
                              "https://img.example.com/mine.jpg": "https://example.com/b"})
    page = LoadPage(capture, [0.0])
    mine = browser._hand_over_body_lost(capture, _downloader(db, store), page, "https://example.com/b", store)
    assert mine == ["https://img.example.com/mine.jpg"]
    row = db.query_one("SELECT page_url, kind FROM downloads WHERE source_url = ?", ("https://img.example.com/old.jpg",))
    assert row["page_url"] == "https://example.com/a" and row["kind"] == browser.BODY_LOST_KIND


# --- темп докачки в браузере -----------------------------------------------------------------------

def test_in_page_parallel_follows_domain_pace(dataset, db, images):
    store = ImageStore(run_no=1, images=images)
    downloader = _downloader(db, store)
    assert in_page_parallel(downloader, "https://example.com/p") == 4  # начальный темп, не 16
    downloader.throttle.acquire("https://example.com/x.jpg")
    downloader.throttle.release("example.com", ok=False, throttled=True)  # 429 — вдвое меньше
    assert in_page_parallel(downloader, "https://example.com/p") == 2
    from parser.db import SiteRepository

    SiteRepository(db).mark_solo("example.com")  # 429/капча на домене: одна страница за раз
    assert in_page_parallel(downloader, "https://example.com/p") == 1
    assert in_page_parallel(None, "https://example.com/p") == browser.IN_PAGE_PARALLEL_DEFAULT


def test_load_in_page_stops_on_request(monkeypatch):
    calls = []

    class Page:
        def evaluate(self, *_a):
            calls.append(1)
            return {}

    class Cap:
        seen_urls: set = set()

    stopflag.request()
    left = load_in_page(Page(), Cap(), ["https://a/1.jpg", "https://a/2.jpg"], budget_s=30)
    assert left == ["https://a/1.jpg", "https://a/2.jpg"] and calls == []


# --- ожидания ----------------------------------------------------------------------------------------

class VirtualPage:
    def __init__(self, events=None):
        self.now = 0
        self.events = sorted(events or [], key=lambda e: e[0])

    def wait_for_timeout(self, ms):
        self.now += ms
        while self.events and self.events[0][0] <= self.now:
            self.events.pop(0)[1]()


class QuietCapture:
    def __init__(self):
        self.responses = 0
        self.busy = 0
        self.store = Store()

    def inflight(self):
        return self.busy


def test_settle_is_a_ceiling_quiet_page_released_early():
    """settle_ms — потолок: тихая страница отпускается через quiet, а не через settle."""
    page = VirtualPage()
    wait_until_quiet(page, QuietCapture(), quiet_ms=1500, max_ms=5000)
    assert page.now == 1500


def test_settle_ceiling_holds_for_busy_page():
    cap = QuietCapture()
    cap.busy = 3  # картинки в полёте всё время
    page = VirtualPage()
    wait_until_quiet(page, cap, quiet_ms=1500, max_ms=5000)
    assert page.now == 5000


def test_min_ms_is_a_floor():
    page = VirtualPage()
    wait_until_quiet(page, QuietCapture(), quiet_ms=500, max_ms=20000, min_ms=3000)
    assert page.now == 3000


# --- перегрузка сети: тайм-ауты загрузки ×factor --------------------------------------------------

def test_congestion_factor_scales_and_caps(monkeypatch):
    import parser.tabs_pace as tabs_pace

    monkeypatch.delattr(tabs_pace, "congestion", raising=False)
    assert browser.congestion_timeout_factor() == 1.0
    monkeypatch.setattr(tabs_pace, "congestion", lambda path=None: {"congested": True, "timeout_factor": 2.5},
                        raising=False)
    assert browser.congestion_timeout_factor() == 2.5
    monkeypatch.setattr(tabs_pace, "congestion", lambda path=None: {"timeout_factor": 40}, raising=False)
    assert browser.congestion_timeout_factor() == browser.TIMEOUT_FACTOR_MAX

    def broken(path=None):
        raise OSError("busy")

    monkeypatch.setattr(tabs_pace, "congestion", broken, raising=False)
    assert browser.congestion_timeout_factor() == 1.0
    assert browser.scaled_timeout_ms(45000, 2.5) == 112500
    assert browser.scaled_timeout_ms(45000, 1.0) == 45000
    assert browser.scaled_timeout_ms(45000, 3.0) == 135000
    assert browser.scaled_timeout_ms(15000, 3.0, cap_ms=browser.NETWORKIDLE_MAX_MS) == 30000


def test_page_navigation_uses_scaled_timeout(dataset, images, monkeypatch):
    import parser.tabs_pace as tabs_pace

    monkeypatch.setattr(tabs_pace, "congestion", lambda path=None: {"congested": True, "timeout_factor": 2.0},
                        raising=False)
    seen = {}

    class Page:
        url = "about:blank"

        def goto(self, url, wait_until=None, timeout=None):
            seen["timeout"] = timeout
            raise RuntimeError("stop here")

    store = ImageStore(run_no=1, images=images)
    capture = NetworkImageCapture(store, page_url="https://example.com/")
    with pytest.raises(RuntimeError, match="stop here"):
        browser._capture_page(Page(), "https://example.com/", store, capture, scroll=False, scroll_passes=1,
                              settle_ms=0, wait_ms=0, quiet_ms=100, timeout_ms=45000, pause_after_load=False,
                              idle_rounds=1, max_scrolls=1, max_seconds=1, max_images=0, attach=False)
    assert seen["timeout"] == 90000


# --- окно входа: дешёвая предпроверка --------------------------------------------------------------

def test_dismiss_auth_skips_role_search_without_labels():
    """Нет ни одной кнопки «Не сейчас»/«Skip» — 10 поисков по роли на фрейм не делаются."""

    class Frame:
        def __init__(self):
            self.checked = 0

        def evaluate(self, script, arg=None):
            if "want.some" in script:
                self.checked += 1
                return False
            return None  # крестик окна входа не найден

        def get_by_role(self, *_a, **_k):
            raise AssertionError("поиск по роли без нужды")

    class Page(Frame):
        url = "https://example.com/"
        frames: list = []
        main_frame = object()

    page = Page()
    assert browser.try_dismiss_auth(page) == 0
    assert page.checked == 1
