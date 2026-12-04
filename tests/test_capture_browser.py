"""Захват страницы в настоящем headless Chromium без сети и без порта: страницы и картинки
отдаются через ``page.route`` (пропускается, если Chromium не запускается — песочница)."""

from __future__ import annotations

import pytest
from conftest import make_png

pytestmark = pytest.mark.browser

SITE = "https://site.test"


def _serve(page, html: str, hits: list[str]) -> None:
    png = make_png(64, 48)

    def handler(route):
        url = route.request.url
        if url.rstrip("/") == SITE or url.endswith(".html"):
            route.fulfill(status=200, content_type="text/html; charset=utf-8", body=html)
            return
        hits.append(url.split(SITE, 1)[-1])
        route.fulfill(status=200, content_type="image/png", body=png)

    page.route(f"{SITE}/**", handler)
    page.route(SITE, handler)


# 30 карточек, которые создают <img> только при появлении на экране (как React/Vue),
# ниже первого экрана; далеко внизу — карусель, к которой страницу уводят до прокрутки
_LAZY_CARDS = """<!doctype html><html><body style="margin:0">
<div style="height:1300px">шапка</div>
<div id="cards"></div>
<div style="height:20000px"></div>
<div class="carousel" id="car">карусель</div>
<script>
const box = document.getElementById('cards');
const io = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (!e.isIntersecting || e.target.dataset.done) continue;
    e.target.dataset.done = '1';
    const img = document.createElement('img');
    img.src = '/lazy/' + e.target.dataset.i + '.png';
    e.target.appendChild(img);
  }
});
for (let i = 0; i < 30; i++) {
  const d = document.createElement('div');
  d.style.height = '300px';
  d.dataset.i = i;
  box.appendChild(d);
  io.observe(d);
}
</script></body></html>"""


def test_cards_above_carousel_load_after_scroll(chromium, dataset, images):
    """п.12: карусель увела страницу вниз — прокрутка начинается сверху, все 30 карточек запрошены."""
    from e2e_support import use_local_browsers
    from parser.browser import adaptive_scroll, browser_session
    from parser.network_capture import NetworkImageCapture
    from parser.storage import ImageStore

    use_local_browsers()
    hits: list[str] = []
    with browser_session(headed=False, channel="chromium", user_data_dir="") as page:
        _serve(page, _LAZY_CARDS, hits)
        page.goto(f"{SITE}/cards.html", wait_until="load")
        page.evaluate("document.getElementById('car').scrollIntoView()")  # как advance_carousels
        page.wait_for_timeout(300)
        store = ImageStore(run_no=1, images=images, min_side=1)
        capture = NetworkImageCapture(store, page_url=f"{SITE}/cards.html")
        capture.attach(page)
        adaptive_scroll(page, capture, store, idle_rounds=2, max_scrolls=80, max_seconds=60,
                        pause_ms=120, humanize=None, confirm_extend=lambda *_a: None)
        page.wait_for_timeout(500)
        capture.close()
    lazy = {h for h in hits if h.startswith("/lazy/")}
    assert len(lazy) == 30


_LIGHTBOX = """<!doctype html><html><body>
<a href="/full/1.jpg" data-pswp-width="3000" data-pswp-height="2000"><img src="/t/1.jpg"></a>
<div class="fancy" data-src="/media/big2.jpg">открыть</div>
<a class="zoom" data-zoom-image="/z/3.jpg">лупа</a>
<div data-src="/ajax/fragment.html">кусок HTML</div>
<a href="/api/download/storage/9"><img src="/t/9.jpg"></a>
<a href="/news/10">новость</a>
</body></html>"""


def test_lightbox_originals_are_candidates(chromium):
    """F4: оригиналы из галерей с увеличением — кандидаты; HTML-кусок и обычная ссылка — нет."""
    from e2e_support import use_local_browsers
    from parser.browser import browser_session, collect_dom_candidates

    use_local_browsers()
    hits: list[str] = []
    with browser_session(headed=False, channel="chromium", user_data_dir="") as page:
        _serve(page, _LIGHTBOX, hits)
        page.goto(f"{SITE}/gallery.html", wait_until="load")
        kinds = {u.split(SITE, 1)[1]: k for u, k in collect_dom_candidates(page)}
    assert kinds["/full/1.jpg"] in ("href-original", "lightbox")
    assert kinds["/media/big2.jpg"] == "lightbox"
    assert kinds["/z/3.jpg"] == "lightbox"
    assert kinds["/api/download/storage/9"] == "href-link"
    assert "/ajax/fragment.html" not in kinds
    assert "/news/10" not in kinds
