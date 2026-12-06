"""D-132: «Спарсить сайты с ошибками (403 и др.)» — ссылки, уже прошедшие сбор с ошибкой, в любом их виде
находятся, пишутся в файл и возвращаются в работу; разобранное не трогается, ничего не теряется."""

from __future__ import annotations

import time

import pytest

from parser import error_sites
from parser.db import LinkRepository
from parser.db.repository import ACCESS_NOTE_PREFIX, FORBIDDEN_403_NOTE, SiteRepository

PARKED = ACCESS_NOTE_PREFIX + FORBIDDEN_403_NOTE


@pytest.mark.parametrize("status,code,error,kind", [
    ("failed", 403, "HTTP 403", "403"),
    ("dead", None, "HTTP 403", "403"),
    (None, None, "повтор: временная ошибка (была dead) — HTTP 403", "403"),
    ("failed", 403, PARKED, "403"),  # отложенные D-131 — тоже 403
    ("captcha", 403, "капча: Cloudflare", "403"),
    ("failed", 451, ACCESS_NOTE_PREFIX + "HTTP 451", "ip"),
    ("failed", None, ACCESS_NOTE_PREFIX + "Access denied", "ip"),
    ("captcha", None, "капча: recaptcha", "captcha"),
    ("failed", 503, "HTTP 503", "server"),
    ("failed", None, "HTTP 429", "server"),
    ("failed", None, "net::ERR_HTTP_RESPONSE_CODE_FAILURE", "server"),
    ("failed", None, "Timeout 30000ms exceeded", "network"),
    ("dead", None, "net::ERR_NAME_NOT_RESOLVED", "network"),
    ("dead", None, "browser crashed", "other"),
    ("gone", 404, "HTTP 404", "gone"),
])
def test_classify(status, code, error, kind):
    assert error_sites.classify(status, code, error) == kind


def test_parse_kinds():
    assert error_sites.parse_kinds("") == ("403", "ip")
    assert error_sites.parse_kinds("403, captcha") == ("403", "captcha")
    assert "gone" not in error_sites.parse_kinds("all")
    with pytest.raises(ValueError):
        error_sites.parse_kinds("403,bogus")


def _seed(db):
    links = LinkRepository(db)
    links.add_discovered(["https://a.example/", "https://a.example/1", "https://a.example/2", "https://a.example/new",
                          "https://b.example/", "https://b.example/x", "https://c.example/", "https://d.example/",
                          "https://e.example/"], source_url=None, depth=0)

    def put(url, **cols):
        sets = ", ".join(f"{k} = ?" for k in cols)
        db.execute(f"UPDATE links SET {sets} WHERE url = ?", (*cols.values(), url))

    put("https://a.example/", status="failed", http_status=403, last_error=PARKED, attempts=0,
        next_retry_at=time.time() + 7 * 86400)  # отложено D-131
    put("https://a.example/1", status="dead", http_status=403, last_error="HTTP 403", attempts=3)
    put("https://a.example/2", status=None, last_error="повтор: временная ошибка (была dead) — HTTP 403")
    put("https://b.example/", status="parsed", http_status=200, last_error=None)  # уже прошла — не трогать
    put("https://b.example/x", status="captcha", http_status=403, last_error="капча: Cloudflare")
    put("https://c.example/", status="failed", http_status=None, last_error="Timeout 30000ms exceeded")
    put("https://d.example/", status="gone", http_status=404, last_error="HTTP 404")
    put("https://e.example/", status="parsing", http_status=403, last_error="HTTP 403",
        lease_owner="other", lease_expires_at=time.time() + 300)  # открывает другой сбор — не трогать
    return links


def test_find_every_form_of_403_and_nothing_else(db):
    _seed(db)
    found = error_sites.find(db, ("403",))
    assert sorted(r["url"] for r in found.rows) == [
        "https://a.example/", "https://a.example/1", "https://a.example/2", "https://b.example/x"]
    assert found.by_kind["network"] == 1 and found.by_kind["gone"] == 1
    assert found.domains == ["a.example", "b.example"]
    assert [r["url"] for r in error_sites.find(db, ("403",), domain="b.example").rows] == ["https://b.example/x"]


def test_reopen_keeps_parsed_and_history_and_lifts_site_pause(db, tmp_path):
    links = _seed(db)
    sites = SiteRepository(db)
    sites.mark_ip_blocked("a.example", 7 * 86400, reason="тест")
    sites.pause_manual("b.example", 3600, reason="вручную")
    found = error_sites.find(db, ("403",))
    path = error_sites.save_list(found.rows, str(tmp_path / "list.tsv"))
    text = open(path, encoding="utf-8").read()
    assert "https://a.example/1\t403\tdead\t403\tHTTP 403" in text and "https://b.example/x" in text
    done = error_sites.reopen(links, sites, found.rows, busy_batches=())
    assert done.links == 4 and done.pending == 1  # a.example/new — ждущая страница того же сайта
    for url in ("https://a.example/", "https://a.example/1", "https://a.example/2", "https://a.example/new",
                "https://b.example/x"):
        row = links.get(url)
        assert row["status"] is None and row["batch_id"] == done.batch_id and row["next_retry_at"] is None
    assert links.get("https://a.example/1")["last_error"] == "HTTP 403"  # история ошибки осталась
    assert links.get("https://a.example/1")["attempts"] == 0
    parsed = links.get("https://b.example/")
    assert parsed["status"] == "parsed" and parsed["batch_id"] is None  # уже прошла — как была
    assert links.get("https://e.example/")["status"] == "parsing"  # чужая аренда — как была
    assert links.get("https://c.example/")["status"] == "failed"  # не выбранный вид — как был
    assert links.get("https://d.example/")["status"] == "gone"
    row = sites.get("a.example")
    assert row["status"] == "active" and not row["backoff_until"]
    assert "a.example" in done.sites_resumed
    assert done.sites_kept_paused == ["b.example"] and sites.get("b.example")["status"] == "paused"


def test_second_run_picks_up_links_not_reached_by_the_first(db):
    links = _seed(db)
    sites = SiteRepository(db)
    first = error_sites.reopen(links, sites, error_sites.find(db, ("403",)).rows)
    # прошлый прогон прервали: одна ссылка разобрана, остальные так и ждут с прежней ошибкой в истории
    db.execute("UPDATE links SET status = 'parsed' WHERE url = 'https://a.example/1'")
    again = error_sites.find(db, ("403",))
    assert sorted(r["url"] for r in again.rows) == ["https://a.example/", "https://a.example/2", "https://b.example/x"]
    second = error_sites.reopen(links, sites, again.rows)
    assert second.batch_id > first.batch_id and links.get("https://a.example/")["batch_id"] == second.batch_id
    assert links.get("https://a.example/1")["status"] == "parsed"


def test_busy_batch_pages_stay_with_their_collect(db):
    links = _seed(db)
    db.execute("UPDATE links SET batch_id = 77 WHERE url = 'https://a.example/new'")
    done = error_sites.reopen(links, SiteRepository(db), error_sites.find(db, ("403",)).rows, busy_batches={77})
    assert done.pending == 0 and links.get("https://a.example/new")["batch_id"] == 77


def test_cli_list_changes_nothing(db, capsys):
    from parser.cli import main

    _seed(db)
    assert main(["retry-sites", "--list", "--kinds", "all"]) == 0
    out = capsys.readouterr().out
    assert "HTTP 403" in out and "тайм-ауты" in out
    assert LinkRepository(db).get("https://a.example/1")["status"] == "dead"


def test_cli_saves_list_reopens_and_runs_only_the_batch(db, tmp_path, monkeypatch, capsys):
    from parser import cli

    _seed(db)
    got = {}
    monkeypatch.setattr(cli, "cmd_run", lambda ns: got.setdefault("ns", ns) and 0)
    out_file = tmp_path / "retry.tsv"
    assert cli.main(["retry-sites", "--kinds", "403", "--out", str(out_file), "--", "--browsers", "2",
                     "--workers", "3", "--time-limit", "60"]) == 0
    ns = got["ns"]
    assert ns.batch and not ns.urls and ns.browsers == 2 and ns.workers == 3 and ns.time_limit == 60
    assert out_file.exists() and "https://b.example/x" in out_file.read_text(encoding="utf-8")
    row = LinkRepository(db).get("https://a.example/1")
    assert row["status"] is None and row["batch_id"] == ns.batch
    assert "пачка" in capsys.readouterr().out


def test_cli_rejects_urls_after_dashdash(db):
    from parser.cli import main

    _seed(db)
    assert main(["retry-sites", "--", "https://x.example/"]) == 1
    assert LinkRepository(db).get("https://a.example/1")["status"] == "dead"  # ничего не менял


def test_dashboard_task_builds_one_step():
    from parser.dashboard import control_api as c

    kind = c.KINDS["retry_sites"]
    assert tuple(k for k, _ in c._ERROR_KINDS) == error_sites.KIND_IDS
    values = c.validate(kind, {"kinds": ["403", "captcha"], "domain": "Example.com", "browsers": 2, "workers": 4})
    assert c.build_steps(kind, values) == [["retry-sites", "--kinds", "403,captcha", "--domain", "example.com", "--",
                                            "--browsers", "2", "--workers", "4", "--mode", "tabs"]]
    assert c.build_steps(kind, c.validate(kind, {})) == [["retry-sites", "--kinds", "403,ip", "--"]]
    with pytest.raises(ValueError):
        c.validate(kind, {"kinds": ["bogus"]})


def test_cli_end_to_end_collects_only_error_sites_and_keeps_the_rest(dataset, monkeypatch):
    """Настоящий ``run --batch`` (браузер подменён): открываются только сайты с 403, прочая очередь ждёт."""
    from contextlib import contextmanager

    import main as collector_main
    from parser import config
    from parser.cli import main as scraper_main
    from parser.db import Database, initialize_database

    @contextmanager
    def fake_browser(**kwargs):
        yield object()

    visited: list[str] = []

    def on_page(page, url, store, capture, **kw):
        visited.append(url)
        return page

    monkeypatch.setenv("PHOTO_PARSER_MIN_DOMAIN_DELAY", "0")
    monkeypatch.setattr(collector_main, "browser_session", fake_browser)
    monkeypatch.setattr(collector_main, "_run_capture_on_page", on_page)
    monkeypatch.setattr(collector_main, "collect_site_links", lambda page: [])
    db = initialize_database()
    try:
        _seed(db)
        LinkRepository(db).add_discovered(["https://queue.example/"], source_url=None, depth=0)
    finally:
        db.close()
    code = scraper_main(["retry-sites", "--kinds", "403", "--", "--depth", "2", "--no-profile", "--headless",
                         "--analysis", "manual"])
    assert code == 0
    assert sorted(visited) == ["https://a.example/", "https://a.example/1", "https://a.example/2",
                               "https://a.example/new", "https://b.example/x"]
    db = Database(config.db_path())
    try:
        links = LinkRepository(db)
        assert links.get("https://queue.example/")["status"] is None  # прочая очередь ждёт
        assert links.get("https://c.example/")["status"] == "failed"
        assert links.get("https://a.example/1")["status"] == "parsed"
        # разобранная страница сайта с ошибкой в пачку не попала и не открывалась (в посеве она без версии
        # алгоритма — штатное «алгоритм обновился» вернуло её в общую очередь, не в пачку)
        assert links.get("https://b.example/")["batch_id"] is None
    finally:
        db.close()
