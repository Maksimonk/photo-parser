"""Очередь links как job-queue: аренды, попытки, вердикты страниц, перезапуск браузера."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager

import pytest
from conftest import make_png

import main as cli
from parser import config
from parser.crawl import HrefList, crawl_site
from parser.db import Database, LinkRepository, RunRepository, SiteRepository
from parser.locks import ProcessLock
from parser.outcomes import (
    BrowserCrashed,
    CaptchaBlocked,
    HttpErrorPage,
    StopRequested,
    TimeLimitReached,
)

START = "https://example.com/"


def seed(links, *urls_, depth=1):
    links.add_discovered(list(urls_), source_url=START, depth=depth)


# --- аренда -------------------------------------------------------------------


def test_live_lease_hides_page_expired_lease_returns_it(db):
    links = LinkRepository(db)
    seed(links, "https://example.com/a")
    links.mark_parsing("https://example.com/a", depth=1, owner="w1", lease_seconds=60)
    assert links.next_unparsed("example.com", max_depth=1) is None
    db.execute("UPDATE links SET lease_expires_at = ?", (time.time() - 1,))
    assert links.next_unparsed("example.com", max_depth=1)["url"].endswith("/a")


def test_reclaim_stale_returns_abandoned_parsing(db):
    links = LinkRepository(db)
    seed(links, "https://example.com/a", "https://example.com/b")
    import socket

    dead_owner = f"{socket.gethostname()}:999999999"  # этот хост, процесса уже нет
    links.mark_parsing("https://example.com/a", depth=1, owner=dead_owner, lease_seconds=600)
    links.mark_parsing("https://example.com/b", depth=1)  # старый формат без аренды
    assert links.reclaim_stale("me:2") == 2
    row = links.get("https://example.com/a")
    # сбор убили вместе со страницей (D-127): попытка не в счёт, обрыв записан отдельно
    assert row["status"] is None and row["attempts"] == 0 and row["interrupts"] == 1
    assert links.get("https://example.com/b")["attempts"] == 1  # владельца нет вовсе — как раньше


def test_killed_collect_does_not_push_link_to_dead_early(db):
    """D-127: обрывы не по вине страницы не тратят попытки — но не больше MAX_INTERRUPT_REFUNDS раз."""
    import socket

    from parser.db.repository import MAX_INTERRUPT_REFUNDS

    links = LinkRepository(db)
    seed(links, "https://example.com/a")
    dead_owner = f"{socket.gethostname()}:999999999"
    for i in range(MAX_INTERRUPT_REFUNDS):
        links.mark_parsing("https://example.com/a", depth=1, owner=dead_owner, lease_seconds=600)
        links.reclaim_stale("me:2")
        assert links.get("https://example.com/a")["attempts"] == 0
    # страница, видимо, сама роняет сбор — дальше обрыв считается обычной попыткой
    links.mark_parsing("https://example.com/a", depth=1, owner=dead_owner, lease_seconds=600)
    links.reclaim_stale("me:2")
    row = links.get("https://example.com/a")
    assert row["attempts"] == 1 and row["interrupts"] == MAX_INTERRUPT_REFUNDS


def test_retaking_page_of_killed_worker_from_queue_keeps_attempts(db):
    """D-127: соседний сбор берёт из очереди страницу умершего воркера (аренда истекла) — попытка не в счёт;
    страница живого воркера, у которой истекла аренда (висела), — засчитана."""
    import socket

    links = LinkRepository(db)
    seed(links, "https://example.com/a", "https://example.com/b")
    me = f"{socket.gethostname()}:{os.getpid()}"
    links.mark_parsing("https://example.com/a", depth=1, owner=f"{socket.gethostname()}:999999999",
                       lease_seconds=60)
    links.mark_parsing("https://example.com/b", depth=1, owner=f"{socket.gethostname()}:{os.getppid()}",
                       lease_seconds=60)
    db.execute("UPDATE links SET lease_expires_at = ?", (time.time() - 1,))
    assert links.mark_parsing("https://example.com/a", depth=1, owner=me, lease_seconds=60, exclusive=True) == 1
    assert links.mark_parsing("https://example.com/b", depth=1, owner=me, lease_seconds=60, exclusive=True) == 2
    assert links.get("https://example.com/a")["interrupts"] == 1


# --- попытки и dead -----------------------------------------------------------


def test_generic_failure_retries_next_run_until_dead(db):
    links = LinkRepository(db)
    calls: list[str] = []

    def boom(url, depth, is_first, record_hrefs=None):
        calls.append(url)
        if url.endswith("/bad"):
            raise RuntimeError("renderer exploded")
        return ["https://example.com/bad"]

    for run in (1, 2, 3):
        crawl_site(START, visit=boom, links=links, crawl_depth=1, run_id=run,
                   confirm_reparse=lambda u, r: True)
    row = links.get("https://example.com/bad")
    assert row["status"] == "dead" and row["attempts"] == 3
    assert "renderer exploded" in row["last_error"]
    calls.clear()
    crawl_site(START, visit=boom, links=links, crawl_depth=1, run_id=4,
               confirm_reparse=lambda u, r: True)
    assert not any(u.endswith("/bad") for u in calls)  # dead больше не трогаем
    assert links.retry_failed() == 1
    assert links.get("https://example.com/bad")["status"] is None


# --- вердикты страниц ---------------------------------------------------------


def _visit_raising(exc_for):
    def visit(url, depth, is_first, record_hrefs=None):
        exc = exc_for(url)
        if exc is not None:
            raise exc
        return ["https://example.com/x"]
    return visit


def test_404_is_gone_and_crawl_continues(db):
    links = LinkRepository(db)
    seed(links, "https://example.com/y")
    visit = _visit_raising(lambda u: HttpErrorPage(404) if u.endswith("/x") else None)
    stats = crawl_site(START, visit=visit, links=links, crawl_depth=1, run_id=1)
    assert links.get("https://example.com/x")["status"] == "gone"
    assert links.get("https://example.com/x")["http_status"] == 404
    assert links.is_parsed("https://example.com/y")
    assert stats.outcomes["gone"] == 1 and stats.visit_errors == 0


def test_503_retry_after_defers_and_pauses_domain(db):
    links = LinkRepository(db)
    sites = SiteRepository(db)
    seen: list[tuple[str, object]] = []

    def on_outcome(url, outcome):
        seen.append((url, outcome))
        sites.backoff("example.com", outcome.retry_after, reason=outcome.detail)

    visit = _visit_raising(lambda u: HttpErrorPage(503, retry_after=120) if u.endswith("/x") else None)
    crawl_site(START, visit=visit, links=links, crawl_depth=1, run_id=1, on_outcome=on_outcome)
    row = links.get("https://example.com/x")
    assert row["status"] == "failed" and row["next_retry_at"] > time.time() + 100
    assert seen and seen[0][1].http_status == 503
    # следующий прогон сразу: ссылка ждёт срока, домен на паузе
    assert links.next_unparsed("example.com", max_depth=1, run_id=2) is None


def test_captcha_marks_page_and_retries_later(db):
    links = LinkRepository(db)
    visit = _visit_raising(lambda u: CaptchaBlocked("капча", retry_after=600) if u.endswith("/x") else None)
    crawl_site(START, visit=visit, links=links, crawl_depth=1, run_id=1)
    row = links.get("https://example.com/x")
    assert row["status"] == "captcha" and row["next_retry_at"] > time.time()
    db.execute("UPDATE links SET next_retry_at = ? WHERE url_key = 'example.com/x'", (time.time() - 1,))
    assert links.next_unparsed("example.com", max_depth=1, run_id=2)["url"].endswith("/x")


def test_domain_backoff_skips_domain_until_expiry(db):
    links = LinkRepository(db)
    seed(links, "https://example.com/a", "https://other.org/b")
    SiteRepository(db).backoff("example.com", 3600, reason="429")
    nxt = links.next_unparsed("example.com", max_depth=1)
    assert nxt["url"].startswith("https://other.org")


# --- прерывания ----------------------------------------------------------------


def test_time_limit_releases_link_without_counting_attempt(db):
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        raise TimeLimitReached("лимит")

    with pytest.raises(TimeLimitReached):
        crawl_site(START, visit=visit, links=links, crawl_depth=0, run_id=1)
    row = links.get(START)
    assert row["status"] is None and row["attempts"] == 0


def test_keyboard_interrupt_releases_link(db):
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        raise StopRequested("SIGTERM")

    with pytest.raises(StopRequested):
        crawl_site(START, visit=visit, links=links, crawl_depth=0, run_id=1)
    assert links.get(START)["status"] is None


def test_browser_crash_is_healed_by_restart(db):
    links = LinkRepository(db)
    crashes = {"n": 0}
    restarts: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        if url.endswith("/x") and crashes["n"] == 0:
            crashes["n"] += 1
            raise BrowserCrashed("Target crashed")
        return ["https://example.com/x"] if is_first else []

    stats = crawl_site(START, visit=visit, links=links, crawl_depth=1, run_id=1,
                       on_browser_crash=lambda exc: restarts.append(str(exc)) or True)
    assert restarts and stats.browser_restarts == 1
    assert links.is_parsed("https://example.com/x")


def test_browser_killer_page_becomes_dead(db):
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        if url.endswith("/killer"):
            raise BrowserCrashed("Target crashed")
        return ["https://example.com/killer", "https://example.com/fine"]

    crawl_site(START, visit=visit, links=links, crawl_depth=1, run_id=1, max_attempts=2,
               on_browser_crash=lambda exc: True)
    assert links.get("https://example.com/killer")["status"] in ("dead", "failed")
    assert links.is_parsed("https://example.com/fine")


def test_redirect_final_url_is_marked_parsed_alias(db):
    links = LinkRepository(db)

    def visit(url, depth, is_first, record_hrefs=None):
        out = HrefList(["https://example.com/new-home"])
        out.final_url = "https://example.com/new-home"
        return out

    crawl_site("https://example.com/old", visit=visit, links=links, crawl_depth=1, run_id=1)
    assert links.is_parsed("https://example.com/old")
    assert links.is_parsed("https://example.com/new-home")


# --- прогоны ----------------------------------------------------------------------


def test_stale_running_run_becomes_interrupted(db):
    runs = RunRepository(db)
    runs.start(1, url="https://example.com", all_dir="x", parser_version="t")
    db.execute("UPDATE runs SET pid = 999999999 WHERE run_id = 1")
    assert runs.reconcile_stale() == [1]
    row = runs.get(1)
    assert row["status"] == "interrupted" and row["finished_at"]


# --- CLI ---------------------------------------------------------------------------


@contextmanager
def fake_browser(**kwargs):
    yield object()


def run_cli(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["main.py", *argv, "--headless"])
    monkeypatch.setattr("sys.stdin", None)
    return cli.main()


def stub(monkeypatch, on_page, hrefs=()):
    monkeypatch.setattr(cli, "browser_session", fake_browser)
    monkeypatch.setattr(cli, "_run_capture_on_page", on_page)
    monkeypatch.setattr(cli, "collect_site_links", lambda page: list(hrefs))


def open_db():
    return Database(config.db_path())


def test_second_collector_runs_alongside(dataset, monkeypatch, capsys):
    """D-082: при идущем сборе второй не отказывает, а берёт свой замок (collector.lock.run2)."""
    stub(monkeypatch, lambda page, url, store, capture, **kw: page)
    with ProcessLock(config.collector_lock_path(), purpose="other"):
        assert run_cli(monkeypatch, "--url", "https://example.com/") == cli.EXIT_OK
    assert "параллельно" in capsys.readouterr().out


def test_sigterm_interrupts_run_and_keeps_queue(dataset, monkeypatch):
    def on_page(page, url, store, capture, **kw):
        store.add(body=make_png(64, 48), url="https://cdn.example.com/a.png",
                  page_url=url, content_type="image/png", status=200)
        raise StopRequested("signal 15")

    stub(monkeypatch, on_page)
    assert run_cli(monkeypatch, "--url", "https://example.com/") == cli.EXIT_INTERRUPTED
    db = open_db()
    try:
        run = RunRepository(db).get(1)
        assert run["status"] == "interrupted" and run["stop_reason"] == "signal"
        assert LinkRepository(db).get("https://example.com/")["status"] is None
        assert db.query_one("SELECT COUNT(*) AS n FROM images")["n"] == 1
    finally:
        db.close()


def test_time_limit_does_not_mark_unopened_page_parsed(dataset, monkeypatch):
    opened: list[str] = []

    def on_page(page, url, store, capture, **kw):
        opened.append(url)
        return page

    stub(monkeypatch, on_page, hrefs=["https://example.com/next"])
    rc = run_cli(monkeypatch, "--url", "https://example.com/", "--crawl-depth", "1",
                 "--time-limit-seconds", "0")
    assert rc == cli.EXIT_INTERRUPTED
    assert opened == []
    db = open_db()
    try:
        assert LinkRepository(db).get("https://example.com/")["status"] is None
        assert RunRepository(db).get(1)["stop_reason"] == "time_limit"
    finally:
        db.close()


def test_restart_after_kill_reconciles_and_resumes(dataset, monkeypatch):
    """Имитация kill -9: running-прогон и parsing-страница от мёртвого процесса."""
    db = open_db()
    try:
        from parser.db import initialize_database

        initialize_database().close()
        RunRepository(db).start(1, url="https://example.com/", all_dir="x", parser_version="t")
        db.execute("UPDATE runs SET pid = 999999999")
        links = LinkRepository(db)
        links.mark_parsing("https://example.com/", depth=0, owner="ghost:1", lease_seconds=3600)
    finally:
        db.close()
    visited: list[str] = []

    def on_page(page, url, store, capture, **kw):
        visited.append(url)
        return page

    stub(monkeypatch, on_page)
    monkeypatch.setattr("parser.crawl.ask_reparse", lambda url: False)
    assert run_cli(monkeypatch, "--url", "https://example.com/") == cli.EXIT_OK
    assert visited == ["https://example.com/"]
    db = open_db()
    try:
        assert RunRepository(db).get(1)["status"] == "interrupted"
        assert RunRepository(db).get(2)["status"] == "finished"
        assert LinkRepository(db).is_parsed("https://example.com/")
    finally:
        db.close()
    assert os.path.isfile(config.collector_lock_path())


def test_reclaim_spares_live_sibling_workers(db):
    """Аренда живого соседа-воркера (тот же хост, живой pid) не отбирается."""
    import os
    import socket

    links = LinkRepository(db)
    seed(links, "https://example.com/a")
    sibling = f"{socket.gethostname()}:{os.getppid()}"  # заведомо живой процесс
    links.mark_parsing("https://example.com/a", depth=1, owner=sibling, lease_seconds=600)
    assert links.reclaim_stale(f"{socket.gethostname()}:{os.getpid()}") == 0
    assert links.get("https://example.com/a")["status"] == "parsing"


def test_exclusive_claim_and_busy_domains(db):
    import os
    import socket

    links = LinkRepository(db)
    seed(links, "https://example.com/a", "https://example.com/b", "https://other.org/c")
    me = f"{socket.gethostname()}:{os.getpid()}"
    sibling = f"{socket.gethostname()}:{os.getppid()}"
    assert links.mark_parsing("https://example.com/a", depth=1, owner=sibling,
                              lease_seconds=600, exclusive=True) == 1
    # та же страница уже у соседа — второй захват не проходит
    assert links.mark_parsing("https://example.com/a", depth=1, owner=me,
                              lease_seconds=600, exclusive=True) == 0
    # домен занят соседом — берём другой
    nxt = links.next_unparsed("example.com", max_depth=1, busy_owner=me)
    assert nxt["url"].startswith("https://other.org")
    assert links.others_busy(me)


def test_run_ids_are_allocated_atomically(db):
    runs = RunRepository(db)
    assert [runs.allocate(), runs.allocate(), runs.allocate()] == [1, 2, 3]


def test_orphaned_run_is_shown_interrupted_without_writing(tmp_path):
    """Прогон оборвался, нового сбора не было: дашборд и status показывают interrupted, база не меняется."""
    import socket

    from parser.db import initialize_database
    from parser.db.repository import effective_run, run_orphaned

    db = initialize_database(str(tmp_path / "c.sqlite"))
    with db.transaction():
        db.execute("INSERT INTO runs (run_id, status, started_at, pid, host, heartbeat_at) "
                   "VALUES (10, 'running', 'x', 999999, ?, 0)", (socket.gethostname(),))
    row = dict(db.query_one("SELECT * FROM runs WHERE run_id = 10"))
    assert run_orphaned(row)
    shown = effective_run(row)
    assert shown["status"] == "interrupted" and "в базе пока running" in shown["stop_reason"]
    assert db.query_one("SELECT status FROM runs WHERE run_id = 10")["status"] == "running"
    import os
    alive = {**row, "pid": os.getppid()}  # живой процесс — прогон идёт
    assert not run_orphaned(alive) and effective_run(alive)["status"] == "running"
    db.close()
