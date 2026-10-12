"""python -m scraper: verify / sweep / migrate / run / resume / retry-failed."""

from __future__ import annotations

import os
from contextlib import contextmanager

from conftest import make_png

import main as collector_main
from parser import config
from parser.cli import main as scraper_main
from parser.db import Database, ImageRepository, LinkRepository, apply_migrations, initialize_database
from parser.maintenance import migrate, sweep, verify
from parser.storage import ImageStore


def _store_some(db):
    images = ImageRepository(db)
    store = ImageStore(run_no=1, images=images)
    a = store.add(body=make_png(40, 40, color=(1, 2, 3)), url="https://cdn.example.com/a.png",
                  page_url="https://example.com/", content_type="image/png", status=200)
    return images, a


def test_verify_ok_then_detects_missing_file_and_orphan(dataset):
    db = initialize_database()
    try:
        images, item = _store_some(db)
        assert verify(db).ok
        os.remove(item.global_path)
        orphan = os.path.join(config.raw_all_dir(), "zz", "zz", "orphan.png")
        os.makedirs(os.path.dirname(orphan))
        with open(orphan, "wb") as fh:
            fh.write(make_png(30, 30))
        report = verify(db)
        assert not report.ok
        text = report.render()
        assert "без файла" in text and "файлы без строки" in text
    finally:
        db.close()


def test_sweep_dry_run_changes_nothing_apply_quarantines(dataset):
    db = initialize_database()
    try:
        images, item = _store_some(db)
        orphan = os.path.join(config.raw_all_dir(), "zz", "zz", "orphan.png")
        os.makedirs(os.path.dirname(orphan))
        with open(orphan, "wb") as fh:
            fh.write(make_png(30, 30))
        tmp = item.global_path + ".123.abcd.tmp"
        with open(tmp, "wb") as fh:
            fh.write(b"half")
        os.utime(tmp, (1, 1))  # старый обрывок записи

        dry = sweep(db, apply=False)
        assert os.path.exists(orphan) and os.path.exists(tmp)
        assert "файлы без строк" in dry.render()

        done = sweep(db, apply=True)
        assert not os.path.exists(tmp)
        assert not os.path.exists(orphan)
        assert os.path.isfile(os.path.join(config.orphans_dir(), "zz", "zz", "orphan.png"))
        assert os.path.isfile(item.global_path)  # живые файлы на месте
        assert done.actions
        assert verify(db).ok
    finally:
        db.close()


def test_sweep_marks_rows_without_files_deleted(dataset):
    db = initialize_database()
    try:
        images, item = _store_some(db)
        os.remove(item.global_path)
        sweep(db, apply=True)
        row = images.find_by_url("https://cdn.example.com/a.png")
        assert row["download_status"] == "deleted" and row["sha256"]  # метаданные остались
    finally:
        db.close()


def test_migrate_dry_run_leaves_original_untouched(dataset, future_schema):
    old, _new = future_schema
    path = config.db_path()
    db = Database(path)
    try:
        apply_migrations(db, upto=old)
        db.execute("INSERT INTO runs (run_id, status, started_at) VALUES (1, 'finished', 'x')")
    finally:
        db.close()
    report = migrate(path, dry_run=True)
    assert report.ok, report.render()
    check = Database(path)
    try:
        assert check.query_one("SELECT MAX(version) AS v FROM schema_migrations")["v"] == old
    finally:
        check.close()
    real = migrate(path)
    assert real.ok, real.render()
    assert any("резервная копия" in a for a in real.actions)


@contextmanager
def fake_browser(**kwargs):
    yield object()


def test_scraper_run_and_resume(dataset, monkeypatch, capsys):
    visited: list[str] = []
    graph = {
        "https://example.com/": ["https://example.com/a", "https://example.com/b"],
        "https://example.com/a": ["https://example.com/a/deep"],
    }

    def on_page(page, url, store, capture, **kw):
        visited.append(url)
        if url.endswith("/b") and visited.count(url) == 1:
            from parser.outcomes import StopRequested

            raise StopRequested("signal 15")  # «kill» на второй странице
        return page

    def hrefs(page):
        return graph.get(visited[-1], [])

    monkeypatch.setattr(collector_main, "browser_session", fake_browser)
    monkeypatch.setattr(collector_main, "_run_capture_on_page", on_page)
    monkeypatch.setattr(collector_main, "collect_site_links", hrefs)
    rc = scraper_main(["run", "https://example.com/", "--depth", "1", "--no-profile", "--headless"])
    assert rc == collector_main.EXIT_INTERRUPTED
    db = Database(config.db_path())
    try:
        links = LinkRepository(db)
        assert links.is_parsed("https://example.com/")
        assert links.get("https://example.com/b")["status"] is None
    finally:
        db.close()
    # продолжение одной командой: глубина берётся из прерванного прогона
    rc = scraper_main(["resume", "--no-profile", "--headless"])
    assert rc == 0
    db = Database(config.db_path())
    try:
        links = LinkRepository(db)
        for url in ("https://example.com/a", "https://example.com/b"):
            assert links.is_parsed(url), url
        assert links.get("https://example.com/a/deep")["status"] is None  # глубина 2 > 1
    finally:
        db.close()
    assert visited.count("https://example.com/") == 1
    # автономный режим не протекает в процесс после прогона (меню снова может спрашивать)
    assert "PHOTO_PARSER_UNATTENDED" not in os.environ
    out = capsys.readouterr().out
    assert "остановлен" in out


def test_retry_failed_command(dataset, capsys):
    db = initialize_database()
    try:
        links = LinkRepository(db)
        links.add_discovered(["https://example.com/x"], source_url="https://example.com/", depth=1)
        links.mark_parsing("https://example.com/x", depth=1)
        links.mark_failed("https://example.com/x", max_attempts=1)
        assert links.get("https://example.com/x")["status"] == "dead"
    finally:
        db.close()
    assert scraper_main(["retry-failed"]) == 0
    db = Database(config.db_path())
    try:
        assert LinkRepository(db).get("https://example.com/x")["status"] is None
    finally:
        db.close()


def _old_db_with_live_wal(path, old):
    """База v1 (код с future_schema знает v2) в режиме WAL с незачекпойнченной записью и открытым писателем —
    как настоящая база, которую дашборд/сбор держит открытой."""
    import sqlite3

    db = Database(path)
    try:
        apply_migrations(db, upto=old)
    finally:
        db.close()
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("INSERT INTO runs (run_id, status, started_at) VALUES (1, 'finished', 'x')")
    assert os.path.getsize(path + "-wal") > 0
    return writer


def _fingerprint(path):
    import hashlib

    out = {}
    for suffix in ("", "-wal"):
        with open(path + suffix, "rb") as fh:
            out[suffix] = hashlib.sha256(fh.read()).hexdigest()
    return out


def test_migrate_dry_run_does_not_change_a_single_byte(dataset, future_schema):
    path = config.db_path()
    old, new = future_schema
    writer = _old_db_with_live_wal(path, old)
    try:
        before = _fingerprint(path)
        def listing_now():
            # activity.log — журнал действий: строка о пробном прогоне туда пишется намеренно
            return sorted(n for n in os.listdir(os.path.dirname(path)) if n != "activity.log")

        listing = listing_now()
        report = migrate(path, dry_run=True)
        assert report.ok, report.render()
        assert report.checks["версия после"] == new
        assert _fingerprint(path) == before  # WAL не слит в файл
        assert listing_now() == listing  # ни копий, ни временных каталогов рядом с БД
    finally:
        writer.close()


def test_status_and_verify_never_migrate_an_old_database(dataset, capsys, future_schema):
    path = config.db_path()
    old, _new = future_schema
    writer = _old_db_with_live_wal(path, old)
    try:
        before = _fingerprint(path)
        for command in ("status", "verify", "sweep"):
            assert scraper_main([command]) != 0
            assert "migrate --dry-run" in capsys.readouterr().out
        assert _fingerprint(path) == before
        assert not os.path.exists(os.path.join(os.path.dirname(path), "backups"))
    finally:
        writer.close()
    check = Database(path, read_only=True)
    try:
        assert check.query_one("SELECT MAX(version) AS v FROM schema_migrations")["v"] == old
    finally:
        check.close()


def test_status_and_verify_are_read_only_on_current_schema(dataset):
    path = config.db_path()
    initialize_database(path).close()
    before = _fingerprint(path) if os.path.exists(path + "-wal") else None
    mtime = os.stat(path).st_mtime_ns
    assert scraper_main(["status", "--json"]) == 0
    assert scraper_main(["verify"]) == 0
    assert scraper_main(["sweep"]) == 0
    assert os.stat(path).st_mtime_ns == mtime
    if before is not None:
        assert _fingerprint(path) == before


def test_run_defaults_to_a_window_and_a_human(monkeypatch):
    """Режим один: окно и ожидание человека (капча, cookie, вход). Не ждём, только
    когда ответить некому — нет терминала."""
    from parser import cli

    class FakeDb:
        def query_one(self, *a, **k):
            return None

    def args_for(argv, *, tty):
        monkeypatch.setattr(cli, "_has_tty", lambda: tty)
        return cli.build_run_args(cli.build_parser().parse_args(argv), FakeDb())

    a = args_for(["run", "https://example.com/"], tty=True)
    assert a.headed is True and a.unattended is False and a.pause_after_load is False
    a = args_for(["run", "https://example.com/", "--pause-after-load", "--captcha-timeout", "0"], tty=True)
    assert a.pause_after_load is True and a.captcha_timeout == 0
    a = args_for(["run", "--headless"], tty=True)
    assert a.headed is False and a.unattended is False
    # cron / nohup: спросить некого — автономно, но окно по-прежнему по умолчанию
    a = args_for(["run"], tty=False)
    assert a.unattended is True and a.headed is True
    # воркер без stdin: капчу ждёт в своём окне, паузы с Enter нет
    a = args_for(["worker", "--slot", "1"], tty=False)
    assert a.unattended is False and a.headed is True and a.pause_after_load is False
