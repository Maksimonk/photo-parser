"""Ленты новостных сайтов (D-097): «дальше уже собрано», «Далее» без адреса, маршрутные #-адреса,
память лент, повтор разобранного после смены алгоритма."""

from __future__ import annotations

import time

from parser import config, feeds, urls
from parser.algo_version import requeue_after_algo_change, stored_version
from parser.browser import adaptive_scroll, click_load_more


# --- прокрутка: только уже собранное — стоп ------------------------------------------------------


class _Store:
    def __init__(self) -> None:
        self.saved: list = []
        self.skipped_duplicates = 0


class _FeedPage:
    """Бесконечная лента: каждый шаг высота растёт; первые ``fresh`` шагов — новые фото, потом повторы."""

    url = "https://news.test/feed"

    def __init__(self, store: _Store, fresh: int) -> None:
        self.store, self.fresh, self.height, self.steps = store, fresh, 4000, 0

    def evaluate(self, script: str, arg=None):
        if "window.__ppScroller = " in script:
            return True
        if "__ppScroller.metrics" in script:
            return {"target": "window", "height": self.height, "top": 0, "client": 800, "atBottom": False}
        if "__ppScroller.step" in script or "scrollBy" in script:
            self.steps += 1
            self.height += 1000
            if self.steps <= self.fresh:
                self.store.saved.append(object())
            else:
                self.store.skipped_duplicates += 2
            return "window"
        if "scrollHeight" in script:
            return self.height
        return None

    def wait_for_timeout(self, ms: int) -> None:
        return None


def _scroll(page, store, **kw):
    report: dict = {}
    scrolls, limited = adaptive_scroll(page, capture=None, store=store, idle_rounds=99, pause_ms=0,
                                       reveal_carousels=False, humanize=None, max_scrolls=200,
                                       confirm_extend=lambda *_a: None, report=report, **kw)
    return scrolls, limited, report


def test_feed_stops_when_only_known_images_come():
    store = _Store()
    scrolls, limited, report = _scroll(_FeedPage(store, fresh=5), store, known_stop=12)
    assert report["reason"] == "known" and not limited
    assert scrolls == 5 + 12 and len(store.saved) == 5 and report["grew"]


def test_without_rule_feed_goes_to_the_limit():
    """Прошлый заход обрезан / памяти нет — правило выключено: крутим до лимита, как раньше."""
    store = _Store()
    scrolls, limited, report = _scroll(_FeedPage(store, fresh=5), store, known_stop=0)
    assert report["reason"] == "limit" and limited and scrolls == 200


# --- память лент и повторный обход ---------------------------------------------------------------


def test_feed_memory_controls_the_rule(db):
    url = "https://news.test/feed?utm_source=x"
    assert feeds.known_stop_for(db, url) == 0  # памяти нет — до конца
    assert not feeds.record(db, url, {"reason": "end"}, scrolls=3, new_images=0)  # не лента
    assert feeds.record(db, url, {"reason": "limit", "grew": True}, scrolls=300, new_images=40)
    assert feeds.known_stop_for(db, url) == 0  # обрезана лимитом — в следующий раз глубже
    assert feeds.record(db, url, {"reason": "end", "grew": True}, scrolls=420, new_images=10)
    assert feeds.known_stop_for(db, "https://news.test/feed") == feeds.KNOWN_STOP_SCREENS
    row = db.query_one("SELECT visits, reached_end FROM feed_pages")
    assert row["visits"] == 2 and row["reached_end"] == 1


def test_recrawl_takes_feeds_not_only_seeds(db):
    from parser.db import LinkRepository
    from parser.watch import requeue_stale_seeds

    links = LinkRepository(db)
    old = "01.01.2020 00:00:00 UTC"
    for i, (url, depth) in enumerate((("https://news.test/", 0), ("https://news.test/sport", 2),
                                      ("https://news.test/article-1", 2))):
        db.execute("INSERT INTO links (link_id, url, source_url, status, url_key, domain, depth, discovered_at, "
                   "parsed_at) VALUES (?, ?, ?, 'parsed', ?, 'news.test', ?, ?, ?)",
                   (i + 1, url, url, urls.page_url_key(url), depth, old, old))
    feeds.record(db, "https://news.test/sport", {"reason": "end", "clicks": 3}, scrolls=10, new_images=5)
    assert requeue_stale_seeds(links, 1) == 2
    status = {r["url"]: r["status"] for r in db.query_all("SELECT url, status FROM links")}
    assert status == {"https://news.test/": None, "https://news.test/sport": None,
                      "https://news.test/article-1": "parsed"}


def test_algo_change_requeues_parsed_pages_once(db):
    for i, status in enumerate(("parsed", "parsed", "failed", None)):
        url = f"https://news.test/{i}"
        db.execute("INSERT INTO links (link_id, url, source_url, status, url_key, domain, depth, discovered_at) "
                   "VALUES (?, ?, ?, ?, ?, 'news.test', 1, 'x')", (i + 1, url, url, status, urls.page_url_key(url)))
    assert stored_version(db) == 1  # база до D-097: версии нет
    assert requeue_after_algo_change(db) == 2
    assert stored_version(db) == config.CRAWL_ALGO_VERSION
    assert db.query_one("SELECT COUNT(*) AS n FROM links WHERE status IS NULL")["n"] == 3
    db.execute("UPDATE links SET status = 'parsed' WHERE link_id = 1")
    assert requeue_after_algo_change(db) == 0  # второй раз — нет


# --- адреса: маршрут #…, обычный якорь ---------------------------------------------------------


def test_route_fragments_are_separate_pages():
    key = lambda u: urls.page_url_key(urls.stored_http_url(u))  # noqa: E731
    assert key("https://a.test/news#page=2") != key("https://a.test/news")
    assert key("https://a.test/#!/news/2") != key("https://a.test/#!/news/3")
    assert key("https://a.test/#/sport") == "a.test#/sport"
    assert key("https://a.test/news#comments") == key("https://a.test/news/")  # обычный якорь — та же
    assert urls.stored_http_url("https://a.test/news?utm_source=x#p2") == "https://a.test/news#p2"


# --- «Далее» без адреса: посты меняются на месте ----------------------------------------------------

_PAGER = """<!doctype html><meta charset=utf-8><body style="margin:0">
<div id=posts></div>
<nav class="pagination"><button id=next>Далее</button><a href="/news?page=2" rel="next" id=real>Next</a></nav>
<div class="slider"><button id=slide>›</button></div>
<script>
let page = 1;
const render = () => { document.getElementById('posts').innerHTML =
  [1,2,3].map(i => `<a href="/post-${page}-${i}">пост ${page}.${i}</a><br>`).join(''); };
render();
document.getElementById('next').onclick = () => {
  if (page >= 3) { document.getElementById('next').disabled = true; return; }
  page += 1; render(); window.__clicks = (window.__clicks || 0) + 1; };
document.getElementById('slide').onclick = () => { window.__slides = (window.__slides || 0) + 1; };
</script>"""


def test_next_button_without_href_is_clicked_until_last_page(chromium):
    from playwright.sync_api import sync_playwright

    seen: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.route("https://news.test/**", lambda r: r.fulfill(body=_PAGER, content_type="text/html"))
            page.goto("https://news.test/news")
            started = time.monotonic()
            clicks = click_load_more(page, None, on_hrefs=seen.extend, pause_ms=50)
            assert clicks >= 2 and page.evaluate("window.__clicks") == 2
            assert page.evaluate("window.__slides || 0") == 0  # «›» слайдера — не пагинация
            assert page.url == "https://news.test/news"  # ссылка ?page=2 не нажата: её возьмёт обход
            assert any("post-3-1" in h for h in seen) and any("post-2-2" in h for h in seen)
            assert time.monotonic() - started < 30
        finally:
            browser.close()
