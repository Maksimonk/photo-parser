"""E2E: настоящий headless Chromium собирает картинки с локального сайта-фикстуры.

Фиксируют текущее поведение эмуляции (скролл, lazy-load, карусели, «Показать ещё»,
cookie-баннер) на продовом коде целиком. Известные дефекты отмечены
``xfail(strict=True)``: после исправления тест начнёт проходить и потребует снять метку.
"""

from __future__ import annotations

import os

import pytest

from e2e_support import capture_once, db_rows, saved_paths
from parser.db import ImageRepository
from parser.storage import ImageStore

pytestmark = pytest.mark.browser


def _capture(site, db, path: str, **overrides):
    images = ImageRepository(db)
    # min_side=32 — как у CLI по умолчанию (настройка min_image_side)
    store = ImageStore(images=images, run_no=1, min_side=32)
    site.stats.reset()
    capture, hrefs = capture_once(site.url(path), store, **overrides)
    store.flush()
    return store, images, capture, hrefs


def _files_on_disk(root: str) -> list[str]:
    found = []
    for base, _dirs, names in os.walk(root):
        for name in names:
            if not name.endswith(".tmp"):
                found.append(os.path.join(base, name))
    return found


def test_static_gallery_every_photo_once(site, chromium, db):
    store, images, _, _ = _capture(site, db, "/static_gallery.html")
    expected = {f"/img/static-0{i}.jpg" for i in (1, 2, 5, 6, 7, 8)} | {
        "/img/static-03.png",
        "/img/static-04.webp",
    }
    assert saved_paths(store) == expected
    rows = db_rows(images)
    # URL с utm-меткой и повтор того же URL не дают второй строки
    assert set(rows) == expected
    assert {r["download_status"] for r in rows.values()} == {"downloaded"}


def test_static_gallery_second_visit_writes_nothing_new(site, chromium, db):
    """Повторный разбор той же страницы идемпотентен: ни файлов, ни строк сверху."""
    store1, images, _, _ = _capture(site, db, "/static_gallery.html")
    files_before = _files_on_disk(store1.all_dir)
    rows_before = images.count()
    store2 = ImageStore(images=images, run_no=2, min_side=32)
    capture_once(site.url("/static_gallery.html"), store2)
    store2.flush()
    assert len(_files_on_disk(store1.all_dir)) == len(files_before)
    assert images.count() == rows_before


def test_lazy_loaded_by_scroll_and_srcset_largest(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/lazy.html")
    got = saved_paths(store)
    # IntersectionObserver и нативный loading=lazy срабатывают только при скролле
    for path in ("/img/lazy-io-01.jpg", "/img/lazy-io-02.jpg",
                 "/img/lazy-native-01.jpg", "/img/lazy-native-02.jpg"):
        assert path in got
    # самые крупные кандидаты srcset (w и x) и <picture><source>
    assert "/img/srcset-w.jpg?w=1600&h=1200" in got
    assert "/img/srcset-x.jpg?w=900&h=600" in got
    assert "/img/picture.webp?w=1200&h=800" in got
    assert "/img/lazy-orig-01.jpg" in got  # data-original


def test_data_lazy_attribute(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/lazy.html")
    assert "/img/lazy-attr-01.jpg" in saved_paths(store)


def test_srcset_comma_in_url_makes_no_bogus_request(site, chromium, db):
    """URL до пробела по алгоритму HTML: запятые внутри ?crop=0,0,600,400 не режут кандидата."""
    store, _, _, _ = _capture(site, db, "/lazy.html")
    assert "/400&w=600&h=400" not in site.stats.snapshot()
    assert any(p.startswith("/img/comma.jpg?crop=0,0,600,400") for p in saved_paths(store))


def test_dom_candidates_unit(site, chromium):
    """Разбор DOM напрямую: виды источников и отсутствие data:/blob:."""
    from e2e_support import use_local_browsers
    from parser.browser import browser_session, collect_dom_candidates

    use_local_browsers()
    with browser_session(headed=False, channel="chromium", user_data_dir="") as page:
        page.goto(site.url("/meta_noscript.html"), wait_until="load")
        kinds = {url.split(str(site.port), 1)[1]: kind for url, kind in collect_dom_candidates(page)}
        assert kinds["/img/og-image.jpg"] == "meta"
        assert kinds["/img/noscript-01.jpg"] == "noscript"
        assert kinds["/img/orig-02.png"] == "href-original"
        page.goto(site.url("/broken_images.html"), wait_until="load")
        urls = [u for u, _k in collect_dom_candidates(page)]
        assert not any(u.startswith(("data:", "blob:")) for u in urls)


def test_css_backgrounds(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/css_bg.html")
    got = saved_paths(store)
    for path in ("/img/bg-class.jpg", "/img/bg-inline.jpg", "/img/bg-multi-a.jpg",
                 "/img/bg-multi-b.png"):
        assert path in got
    assert "/img/bg-set.jpg?w=1200&h=600" in got  # image-set 2x при DPR 2


def test_thumbnail_links_to_original(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/meta_noscript.html")
    got = saved_paths(store)
    assert "/img/orig-01.jpg?w=1600&h=1200" in got
    assert "/img/orig-02.png" in got


def test_meta_and_noscript_images(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/meta_noscript.html")
    got = saved_paths(store)
    for path in ("/img/og-image.jpg", "/img/twitter-image.jpg",
                 "/img/link-image-src.jpg", "/img/noscript-01.jpg"):
        assert path in got


def test_infinite_scroll_collects_all_batches(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/infinite.html")
    expected = {f"/img/feed-{b}-{i}.jpg" for b in range(1, 7) for i in range(1, 5)}
    assert saved_paths(store) == expected


def test_inner_scroll_area_is_scrolled_when_window_does_not_scroll(site, chromium, db):
    """Окно не прокручивается, лента — во внутреннем блоке (галерея ICPC): листать его."""
    store, _, _, _ = _capture(site, db, "/inner_scroll.html")
    expected = {f"/img/inner-{b}-{i}.jpg" for b in range(1, 6) for i in range(1, 5)}
    assert saved_paths(store) == expected


def test_finite_page_is_scrolled_to_the_end_despite_scroll_limit(site, chromium, db):
    """Лимит прокруток — от бесконечных лент; конечную страницу долистываем до низа."""
    store, _, _, _ = _capture(site, db, "/finite_long.html", max_scrolls=3)
    expected = {f"/img/finite-{i}.jpg" for i in range(1, 31)}
    assert saved_paths(store) == expected


def test_load_more_clicked_until_gone(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/load_more.html")
    expected = {"/img/more-0-1.jpg", "/img/more-0-2.jpg"} | {
        f"/img/more-{p}-{i}.jpg" for p in (1, 2, 3) for i in (1, 2, 3)
    }
    assert saved_paths(store) == expected


def test_carousel_slides(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/carousel.html")
    assert {f"/img/slide-{i}.jpg" for i in range(1, 6)} <= saved_paths(store)


def test_cookie_banner_dismissed(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/cookie.html")
    got = saved_paths(store)
    assert "/img/cookie-01.jpg" in got
    assert got & {"/img/cookie-after-accept.jpg", "/img/cookie-after-reject.jpg"}
    # «OK» вне баннера и в форме подписки не нажаты
    hits = site.stats.snapshot()
    assert "/img/decoy-ok-clicked.jpg" not in hits
    assert "/img/decoy-form-clicked.jpg" not in hits


def test_delayed_funding_choices_banner_accepted(site, chromium, db):
    """Окно согласия Funding Choices появляется через 1,5 с после загрузки (D-073): сбор его
    дожидается и жмёт «Соглашаюсь» (а не «Настройки»), картинка за окном догружается."""
    store, _, _, _ = _capture(site, db, "/consent/fc_delayed.html")
    got = saved_paths(store)
    assert "/img/fc-teaser.jpg" in got
    assert "/img/fc-after-accept.jpg" in got


def test_newsletter_popup_closed_not_subscribed(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/newsletter.html")
    got = saved_paths(store)
    assert "/img/news-01.jpg" in got
    assert "/img/news-after-close.jpg" in got  # окно закрыто крестиком
    assert "/img/news-subscribed-wrongly.jpg" not in site.stats.snapshot()


def test_age_gate_is_never_confirmed(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/age_gate.html")
    assert "/img/age-teaser.jpg" in saved_paths(store)
    assert "/img/age-restricted.jpg" not in site.stats.snapshot()


def test_captcha_page_is_detected(site, chromium):
    from e2e_support import use_local_browsers
    from parser.browser import browser_session
    from parser.captcha import page_captcha_reason

    use_local_browsers()
    with browser_session(headed=False, channel="chromium", user_data_dir="") as page:
        page.goto(site.url("/captcha.html"), wait_until="domcontentloaded")
        assert page_captcha_reason(page)
        page.goto(site.url("/static_gallery.html"), wait_until="domcontentloaded")
        assert page_captcha_reason(page) is None


def test_edge_case_images(site, chromium, db):
    store, images, _, _ = _capture(site, db, "/broken_images.html")
    rows = db_rows(images)
    got = saved_paths(store)
    # форматы, которые должны сохраняться как фото
    for path, fmt in (("/special/photo.avif", "avif"), ("/special/cmyk.jpg", "jpeg"),
                      ("/special/exif-rotated.jpg", "jpeg"), ("/special/animated.gif", "gif"),
                      ("/special/animated.webp", "webp"), ("/special/no-ct.jpg", "jpeg"),
                      ("/special/octet.jpg", "jpeg")):
        assert path in got, path
        assert rows[path]["format"] == fmt
    # blob:/data: не становятся строками: у blob случайное имя на каждый визит
    assert not [k for k in rows if k.startswith(("blob", "http")) or "blob:" in k]
    assert not images.db.query_all(
        "SELECT 1 FROM images WHERE source_url LIKE 'blob:%' OR source_url LIKE 'data:%'"
    )
    # редиректы: файл записан под конечным URL
    assert "/img/moved-target.jpg" in got
    assert "/img/redirected-target.jpg" in got
    # не фото: пустое тело, SVG, пиксель 1×1, text/html на .jpg — ни файла, ни downloaded
    for path in ("/special/zero.jpg", "/special/logo.svg", "/special/pixel.gif",
                 "/special/html-ct.jpg", "/special/truncated.jpg"):
        assert path not in got, path
        assert rows.get(path, {}).get("download_status") != "downloaded", path


def test_html_body_with_image_content_type_is_not_saved(site, chromium, db):
    store, images, _, _ = _capture(site, db, "/broken_images.html")
    assert "/special/html.jpg" not in saved_paths(store)
    row = db_rows(images)["/special/html.jpg"]
    assert row["download_status"] == "skipped" and row["error"].startswith("not_an_image")


def test_tiny_icon_is_not_saved_as_photo(site, chromium, db):
    store, _, _, _ = _capture(site, db, "/broken_images.html")
    assert "/special/icon.png" not in saved_paths(store)


def test_links_are_collected_from_page(site, chromium, db):
    """Ссылки приходят уже абсолютными (a.href разрешает браузер)."""
    _, _, _, hrefs = _capture(site, db, "/index.html")
    for href in ("/static_gallery.html", "/lazy.html", "/page/1.html", "/carousel.html"):
        assert site.url(href) in hrefs


def test_carousel_with_only_pagination_bullets(site, chromium, db):
    """Карусель без стрелок — только точки пагинации (pk-carousel у UEFA) и такая же
    в открытом shadow DOM: каждый слайд появляется лишь по клику на точку."""
    store, _, _, _ = _capture(site, db, "/bullet_carousel.html")
    got = saved_paths(store)
    assert {f"/img/bullet-slide-{i}.jpg" for i in range(1, 5)} <= got, got
    assert {f"/img/shadow-slide-{i}.jpg" for i in range(1, 4)} <= got, got


def test_perimeterx_403_is_captcha_not_a_failed_page(site, chromium, db):
    """Bloomberg: «Are you a robot?» + #px-captcha со статусом 403 — это капча
    (страница отложится как captcha и домен встанет на паузу), а не обычный 403."""
    from parser.outcomes import CaptchaBlocked

    with pytest.raises(CaptchaBlocked) as info:
        _capture(site, db, "/px_robot.html")
    assert info.value.strong


def test_captcha_on_open_waits_for_the_human_and_continues(site, chromium, db, monkeypatch):
    """С окном и человеком: капча при открытии — ждём, человек прошёл — та же
    страница собирается дальше (здесь «прохождение» = переход на настоящую страницу)."""
    import parser.browser as browser

    calls = []

    def human_solves(page, **kwargs):
        calls.append(kwargs)
        page.goto(site.url("/static_gallery.html"))
        return True

    monkeypatch.setattr(browser, "handle_if_captcha", human_solves)
    store, _, _, _ = _capture(site, db, "/px_robot.html", captcha_assist=True)
    assert calls and len(saved_paths(store)) >= 3


def test_captions_and_alt_reach_the_saved_variant(site, chromium, db):
    """alt/подпись доходят до сохранённого крупного варианта srcset; без <figcaption>
    подпись — текст карточки-ссылки, источник записан в metadata_json."""
    import json

    _capture(site, db, "/lazy.html")
    rows = db_rows(ImageRepository(db))
    assert rows["/img/srcset-w.jpg?w=1600&h=1200"]["alt_text"] == "srcset w"
    assert rows["/img/picture.webp?w=1200&h=800"]["alt_text"] == "picture"
    _capture(site, db, "/card.html")
    rows = db_rows(ImageRepository(db))
    card = rows["/img/card-news-01.jpg?w=2048"]
    assert card["caption"] == "Финал Лиги чемпионов"
    page = json.loads(card["metadata_json"])["page"]
    assert page["caption_source"] == "card_text" and page["link"].endswith("/news/final.html")
    fig = rows["/img/figure-01.jpg"]
    assert fig["caption"] == "Стадион перед матчем" and fig["alt_text"] == "Стадион"


def test_helper_clicks_never_leave_the_page(site, chromium, db):
    """«Показать ещё» на втором нажатии уводит скриптом: страховка возвращает на страницу,
    картинки чужой страницы не собираются, после двух возвратов клики выключаются."""
    store, images, _capture_obj, hrefs = _capture(site, db, "/nav_trap.html")
    got = saved_paths(store)
    assert {"/img/trap-0-1.jpg", "/img/trap-1-1.jpg"} <= got
    assert not any(p.startswith(("/img/lazy-", "/img/srcset-", "/img/picture")) for p in got), got
    rows = db_rows(images)
    assert all(r["page_url"].endswith("/nav_trap.html") for r in rows.values())


def test_link_clicks_are_blocked_and_remembered(site, chromium):
    from playwright.sync_api import sync_playwright

    from parser.stay import StayOnPage

    found = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(site.url("/nav_trap.html"))
        stay = StayOnPage(page, page.url, on_hrefs=found.extend, log=lambda _m: None)
        stay.install()
        page.click("#trap-link")
        page.wait_for_timeout(300)
        assert page.url.endswith("/nav_trap.html")  # не ушли
        assert stay.check() is False and found and found[0].endswith("/load_more.html")
        browser.close()


def test_every_photo_of_many_kinds_of_carousels(site, chromium, db):
    """D-135 (владелец 06.12.2026: «проверь, что пролистывает все карусели с фото»): 8 каруселей на странице,
    галерея на 25 фото, стрелки-div (старый Swiper, Fotorama, Owl), Bootstrap, Slick, скрытые слайды Splide и
    Flickity — каждое фото; ссылка «next» на другую страницу и слайд swiper-slide-next не нажимаются."""
    store, _, _, _ = _capture(site, db, "/carousels_mix.html")
    got = saved_paths(store)
    want = {f"/img/swiper{c}-{i}.jpg" for c in range(1, 9) for i in range(1, 4)}
    want |= {f"/img/long-{i}.jpg" for i in range(1, 26)}
    for name in ("divswiper", "fotorama", "owl", "bootstrap", "slick"):
        want |= {f"/img/{name}-{i}.jpg" for i in range(1, 5)}
    want |= {f"/img/{name}-{i}.jpg" for name in ("splide", "flick") for i in range(1, 4)}
    assert want <= got, sorted(want - got)
    hits = site.stats.snapshot()
    assert "/carousel_decoy_page.html" not in hits and "/img/decoy-slide-clicked.jpg" not in hits
