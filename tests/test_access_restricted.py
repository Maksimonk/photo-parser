"""Сайт не пускает с IP сервера (D-120): 451, GDPR, «Access Restricted {RM:102}», «Access denied» без капчи.

Сервер, 05.12.2026: такие сайты шли в карантин капчи и висели по кругу; русская «Нажмите и удерживайте»
(PerimeterX) капчей не считалась.
"""

from __future__ import annotations

import time

import pytest

from parser.captcha import quarantine
from parser.captcha.detect import access_block_reason, captcha_verdict
from parser.db import LinkRepository
from parser.db.repository import SiteRepository
from parser.outcomes import ACCESS_RETRY_SECONDS, AccessRestricted


@pytest.mark.parametrize("kw", [
    dict(status=451, title="", text=""),
    dict(status=200, title="Access Restricted", text="", visible_text_len=120),
    dict(status=403, title="", text="We are unable to allow access to this site {RM:102}", visible_text_len=90),
    dict(status=403, title="Access Denied", text="You don't have permission to access", visible_text_len=200),
    dict(status=200, title="Notice", text="This website is unavailable for legal reasons (GDPR)",
         visible_text_len=300),
    dict(status=403, title="Attention Required! | Cloudflare",
         text="Sorry, you have been blocked\nYou are unable to access example.com", visible_text_len=600),
    dict(status=403, title="Sucuri Website Firewall - Access Denied", text="", visible_text_len=400),
])
def test_access_block_pages(kw):
    assert access_block_reason(**kw)


@pytest.mark.parametrize("kw", [
    # заглушка антибота с виджетом — это капча, а не запрет
    dict(status=403, title="Access to this page has been denied", text="Press & Hold",
         selector_hits=["#px-captcha"], visible_text_len=100),
    dict(status=403, title="Access denied", text="", selector_hits=["#px-captcha"], visible_text_len=50),
    # Cloudflare с проверкой (виджет) — капча
    dict(status=403, title="Attention Required! | Cloudflare", text="Sorry, you have been blocked",
         iframe_srcs=["https://challenges.cloudflare.com/turnstile/v0"], visible_text_len=300),
    # длинная статья про «access denied» — не запрет
    dict(status=200, title="Access denied: how GDPR changed the web", text="x" * 10, visible_text_len=20000),
    dict(status=200, title="Top 451 photos", text="", visible_text_len=100),  # число в заголовке страницы с 200
    dict(status=200, title="Новости", text="Обычная страница", visible_text_len=100),
])
def test_not_access_block(kw):
    assert access_block_reason(**kw) is None


def test_russian_perimeterx_is_a_captcha():
    reason, blocking = captcha_verdict(
        title="wspa.com", text="Прежде чем мы продолжим… Нажмите и удерживайте, чтобы подтвердить, "
        "что вы человек (а не бот).", visible_text_len=110, large_images=0)
    assert reason and blocking


def test_ip_blocked_site_waits_out_of_captcha_quarantine_and_retry_reopens(db):
    from parser import config

    links, sites = LinkRepository(db), SiteRepository(db)
    urls = [f"https://geo.example/p/{i}" for i in range(3)]
    links.add_discovered(urls, source_url="https://geo.example/", depth=1)
    db.execute("UPDATE links SET status = 'parsing', attempts = 1 WHERE url = ?", (urls[0],))
    # раньше «Access denied» считался капчей: следы капчи у домена есть
    db.execute("INSERT INTO sites (domain, captcha_hits, updated_at) VALUES ('geo.example', 2, 0)")
    out = AccessRestricted("HTTP 451", http_status=451)
    links.mark_access_restricted(urls[0], out.detail, retry_in=ACCESS_RETRY_SECONDS, http_status=451)
    sites.mark_ip_blocked("geo.example", ACCESS_RETRY_SECONDS, reason=out.detail)
    row = links.get(urls[0])
    assert row["status"] == "failed" and row["attempts"] == 0  # попытка не засчитана, в dead не уйдёт
    assert row["last_error"].startswith("запрещено подключение с IP сервера: ")
    assert row["next_retry_at"] > time.time() + 6 * 86400
    assert sites.get("geo.example")["status"] == "ip_blocked"
    assert sites.paused_for("geo.example") > 6 * 86400  # остальные ссылки домена ждут
    assert quarantine.view(config.db_path()) == []  # не в карантине капчи — автопродолжение его не трогает
    blocked = quarantine.ip_blocked_view(config.db_path())
    assert [b["domain"] for b in blocked] == ["geo.example"] and blocked[0]["left_pages"] == 3
    assert "HTTP 451" in blocked[0]["note"]
    assert quarantine.ip_retry(db, "geo.example") == 1
    assert links.get(urls[0])["next_retry_at"] is None and sites.paused_for("geo.example") == 0
    assert quarantine.ip_blocked_view(config.db_path()) == []


def test_successful_page_clears_the_label(db):
    sites = SiteRepository(db)
    sites.mark_ip_blocked("geo.example", 1, reason="тест")
    sites.record_ok("geo.example")
    assert sites.get("geo.example")["status"] == "active"


def test_dashboard_ip_retry(dataset):
    from types import SimpleNamespace

    from parser import config
    from parser.dashboard import control_api
    from parser.db import initialize_database

    db = initialize_database()
    SiteRepository(db).mark_ip_blocked("geo.example", 3600, reason="тест")
    db.close()
    ctx = SimpleNamespace(db_path=config.db_path())
    status, view = control_api.handle_get("/api/control/quarantine", {}, ctx)
    assert status == 200 and [d["domain"] for d in view["ip_blocked"]] == ["geo.example"]
    status, out = control_api.handle_post("/api/control/quarantine/ip-retry", {"domain": "geo.example"},
                                          {"X-Photo-Parser": "1"}, ctx)
    assert status == 200 and out["domain"] == "geo.example"
    assert control_api.handle_post("/api/control/quarantine/ip-retry", {"domain": "geo.example"},
                                   {"X-Photo-Parser": "1"}, ctx)[0] == 404


@pytest.mark.browser
@pytest.mark.parametrize("path", ["/status/451", "/access_restricted.html"])
def test_e2e_blocked_site_is_labelled_not_hanging(site, chromium, dataset, monkeypatch, path):
    from test_e2e_crawl import run_cli

    from parser import config
    from parser.db import Database

    started = time.monotonic()
    run_cli(monkeypatch, "--url", site.url(path))
    assert time.monotonic() - started < 90  # не висит
    db = Database(config.db_path())
    try:
        row = db.query_one("SELECT status, last_error, attempts FROM links WHERE url LIKE ?", (f"%{path}",))
        assert row["status"] == "failed" and row["last_error"].startswith("запрещено подключение с IP сервера")
        assert db.query_one("SELECT status FROM sites WHERE status = 'ip_blocked'") is not None
        # ссылки страницы-заглушки не идут в очередь (картинки, пришедшие при загрузке, — как у капчи)
        assert db.query_one("SELECT COUNT(*) AS n FROM links")["n"] == 1
    finally:
        db.close()


# --- D-131: HTTP 403 на сайте, который ни разу не открылся, — тоже «не пускает с IP сервера» -------------


def _visit(forbidden):
    from parser.outcomes import HttpErrorPage

    def visit(url, depth, is_first, record_hrefs=None):
        if forbidden(url):
            raise HttpErrorPage(403)
        return ["https://example.com/x"]
    return visit


def test_403_on_site_never_opened_is_kept_waiting_and_listed(db):
    from parser import config
    from parser.crawl import crawl_site

    links, sites = LinkRepository(db), SiteRepository(db)
    seen = []

    def on_outcome(url, outcome):
        seen.append(outcome)
        if isinstance(outcome, AccessRestricted):
            sites.mark_ip_blocked("example.com", ACCESS_RETRY_SECONDS, reason=outcome.detail)

    crawl_site("https://example.com/", visit=_visit(lambda u: True), links=links, crawl_depth=1, run_id=1,
               on_outcome=on_outcome)
    row = links.get("https://example.com/")
    assert row["status"] == "failed" and row["attempts"] == 0 and row["http_status"] == 403
    assert "не пускает адрес сервера" in row["last_error"] and row["next_retry_at"] > time.time() + 6 * 86400
    assert isinstance(seen[0], AccessRestricted)
    blocked = quarantine.ip_blocked_view(config.db_path())
    assert [b["domain"] for b in blocked] == ["example.com"]  # список с кнопкой «Попробовать снова»


def test_403_on_working_site_is_an_ordinary_retry(db):
    from parser.crawl import crawl_site

    links = LinkRepository(db)
    crawl_site("https://example.com/", visit=_visit(lambda u: u.endswith("/x")), links=links, crawl_depth=1,
               run_id=1)
    assert links.is_parsed("https://example.com/")
    row = links.get("https://example.com/x")
    assert row["status"] == "failed" and row["last_error"] == "HTTP 403"  # как раньше: повтор с паузой


def test_old_403_links_are_parked_at_start_not_lost(db):
    from parser import config

    links, sites = LinkRepository(db), SiteRepository(db)
    links.add_discovered(["https://blocked.example/", "https://blocked.example/a", "https://ok.example/",
                          "https://ok.example/b"], source_url=None, depth=0)
    db.execute("UPDATE links SET status = 'dead', attempts = 3, http_status = 403, last_error = 'HTTP 403' "
               "WHERE url = 'https://blocked.example/'")
    db.execute("UPDATE links SET status = 'failed', attempts = 1, http_status = 403, last_error = 'HTTP 403' "
               "WHERE url = 'https://blocked.example/a'")
    db.execute("UPDATE links SET status = 'parsed' WHERE url = 'https://ok.example/'")
    db.execute("UPDATE links SET status = 'failed', attempts = 1, http_status = 403, last_error = 'HTTP 403' "
               "WHERE url = 'https://ok.example/b'")
    parked = links.park_forbidden_sites(retry_in=ACCESS_RETRY_SECONDS)
    for domain in parked:
        sites.mark_ip_blocked(domain, ACCESS_RETRY_SECONDS, reason="тест")
    assert parked == ["blocked.example"]
    for url in ("https://blocked.example/", "https://blocked.example/a"):
        row = links.get(url)
        assert row["status"] == "failed" and row["attempts"] == 0 and "не пускает адрес сервера" in row["last_error"]
    assert links.get("https://ok.example/b")["last_error"] == "HTTP 403"  # сайт открывался — не трогаем
    assert links.park_forbidden_sites(retry_in=ACCESS_RETRY_SECONDS) == []  # второй раз — ничего
    blocked = quarantine.ip_blocked_view(config.db_path())
    assert [b["domain"] for b in blocked] == ["blocked.example"] and blocked[0]["left_pages"] == 2
    assert quarantine.ip_retry(db, "blocked.example") == 2  # «Попробовать снова» — обе ссылки в очередь
