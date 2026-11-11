"""Database creation and migration behaviour."""

from __future__ import annotations

import os

import pytest

from parser import config
from parser.db import Database, apply_migrations, current_version, initialize_database
from parser.db.migrations import LATEST_VERSION


def table_names(db: Database) -> set[str]:
    rows = db.query_all("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {row["name"] for row in rows}


def column_names(db: Database, table: str) -> set[str]:
    return {row["name"] for row in db.query_all(f"PRAGMA table_info({table})")}


def test_database_file_and_dirs_are_created(dataset):
    nested = os.path.join(str(dataset), "nested", "deeper", "db.sqlite")
    db = initialize_database(nested)
    try:
        assert os.path.isfile(nested)
    finally:
        db.close()


def test_default_path_comes_from_config(dataset):
    db = initialize_database()
    try:
        assert os.path.abspath(db.path) == os.path.abspath(config.db_path())
    finally:
        db.close()


def test_schema_has_expected_tables_and_indexes(db):
    assert {"images", "runs", "schema_migrations", "links", "blocked_attempts"} <= table_names(db)
    indexes = {
        row["name"]
        for row in db.query_all("SELECT name FROM sqlite_master WHERE type = 'index'")
    }
    assert "idx_images_source_url_key" in indexes
    assert "idx_images_sha256" in indexes
    assert "idx_images_keep_status" not in indexes
    assert "idx_images_phash" in indexes
    assert "idx_images_needs_face" not in indexes
    assert "idx_links_url_key" in indexes
    assert "idx_blocked_attempts_url_key" in indexes
    triggers = {
        row["name"] for row in db.query_all("SELECT name FROM sqlite_master WHERE type = 'trigger'")
    }
    assert "images_touch_updated_at" in triggers


def test_migrations_bring_schema_to_latest_version(db):
    assert current_version(db) == LATEST_VERSION
    columns = column_names(db, "images")
    assert {"phash", "duplicate_of"} <= columns
    assert "has_person" not in columns
    assert "keep_status" not in columns
    assert "embedding_path" not in columns
    assert "source_id" not in columns and "final_url" not in columns
    assert "is_animated" not in columns
    assert "mime_type" not in columns and "content_type" not in columns
    assert "url" in column_names(db, "links")
    assert "all_dir" in column_names(db, "runs")
    assert "out_dir" not in column_names(db, "runs")
    blocked_cols = column_names(db, "blocked_attempts")
    assert {
        "url",
        "url_key",
        "by_domain",
        "by_url",
        "by_pattern",
        "matched_pattern",
        "matched_lines",
        "parsed_anyway",
    } <= blocked_cols



def test_links_parsing_status_is_allowed(db):
    from parser.db import LinkRepository

    links = LinkRepository(db)
    links.mark_parsing("https://example.com/now", depth=1, domain="example.com")
    assert links.get("https://example.com/now")["status"] == "parsing"
    links.mark_parsed("https://example.com/now", depth=1, domain="example.com")
    assert links.get("https://example.com/now")["status"] == "parsed"


def test_links_failed_status_is_allowed(db):
    from parser.db import LinkRepository

    links = LinkRepository(db)
    links.mark_parsing("https://example.com/bad", depth=1, domain="example.com")
    links.mark_failed("https://example.com/bad")
    assert links.get("https://example.com/bad")["status"] == "failed"


def test_links_blocked_status_is_allowed(db):
    from parser.db import LinkRepository

    links = LinkRepository(db)
    links.mark_blocked("https://evil.com/ads", depth=1, domain="evil.com")
    assert links.get("https://evil.com/ads")["status"] == "blocked"


def test_links_popup_closed_status_is_allowed(db):
    from parser.db import LinkRepository

    links = LinkRepository(db)
    assert links.mark_popup_closed(
        "https://ads.example/click?ysclid=1",
        source_url="https://site.example/page",
    )
    row = links.get("https://ads.example/click")
    assert row["status"] == "popup_closed"
    assert row["url"] == "https://ads.example/click"
    assert row["source_url"] == "https://site.example/page"
    assert links.mark_popup_closed("https://ads.example/click") is False
    assert links.mark_popup_closed("about:blank") is False
    assert links.next_unparsed("ads.example", max_depth=2) is None
    assert links.stats()["popup_closed"] == 1


def test_popup_closed_promoted_when_found_as_href(db):
    from parser.db import LinkRepository

    links = LinkRepository(db)
    links.mark_popup_closed("https://example.com/also", source_url="https://x/")
    added = links.add_discovered(
        ["https://example.com/also"],
        source_url="https://example.com/",
        depth=1,
    )
    assert added == 0
    assert links.get("https://example.com/also")["status"] is None
    assert links.next_unparsed("example.com", max_depth=1)["url"] == "https://example.com/also"



def test_analysis_database_is_created_empty(dataset):
    from parser.analysis_db import initialize_analysis_database
    from parser import config

    db = initialize_analysis_database()
    try:
        assert os.path.isfile(config.analysis_db_path())
        tables = {
            row["name"]
            for row in db.query_all("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert "image_analysis_legacy" in tables and "image_analysis" not in tables
        n = db.query_one("SELECT COUNT(*) AS n FROM v_image_summary")
        assert n["n"] == 0
    finally:
        db.close()



def test_duplicate_status_is_allowed(db, images):
    from parser.db import DOWNLOAD_DUPLICATE, ImageRecord

    image_id = images.save(
        ImageRecord(source_url="https://cdn.example.com/a.jpg", download_status=DOWNLOAD_DUPLICATE)
    )
    assert images.get(image_id)["download_status"] == DOWNLOAD_DUPLICATE


def test_migrations_are_idempotent(db):
    assert apply_migrations(db) == []
    assert current_version(db) == LATEST_VERSION


def test_reopening_existing_database_keeps_data(dataset, images):
    image_id = images.save(_record("https://example.com/a.jpg"))
    path = images.db.path
    images.db.close()

    reopened = initialize_database(path)
    try:
        from parser.db import ImageRepository

        again = ImageRepository(reopened)
        assert again.get(image_id) is not None
        assert current_version(reopened) == LATEST_VERSION
    finally:
        reopened.close()


def test_wal_and_foreign_keys_are_enabled(db):
    journal = db.query_one("PRAGMA journal_mode")[0]
    assert journal.lower() == "wal"
    assert db.query_one("PRAGMA foreign_keys")[0] == 1


def _record(url: str):
    from parser.db import ImageRecord

    return ImageRecord(source_url=url, page_url="https://example.com/page")


def test_database_from_the_old_migration_chain_is_refused(dataset):
    """База старой цепочки (001_initial_schema … 012) не мигрируется «поверх»:
    понятная ошибка, файл не трогается."""
    import sqlite3

    from parser import config
    from parser.db import SchemaHistoryMismatch, initialize_database

    path = config.db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name TEXT, applied_at TEXT)")
    conn.executemany("INSERT INTO schema_migrations VALUES (?, ?, 'x')",
                     [(1, "001_initial_schema"), (12, "012_image_occurrences")])
    conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY)")
    conn.execute("INSERT INTO images VALUES (1)")  # есть данные — решает человек
    conn.commit()
    conn.close()
    before = open(path, "rb").read()
    with pytest.raises(SchemaHistoryMismatch, match="старой цепочкой"):
        initialize_database(path)
    assert open(path, "rb").read() == before


def test_new_migration_is_applied_on_top_of_baseline(dataset, future_schema):
    from parser import config
    from parser.db import initialize_database

    old, new = future_schema
    path = config.db_path()
    db = Database(path)
    try:
        apply_migrations(db, upto=old)
    finally:
        db.close()
    db = initialize_database(path)
    try:
        assert current_version(db) == new
        assert "test_col" in column_names(db, "runs")
    finally:
        db.close()


def test_empty_database_of_the_old_chain_is_set_aside_and_recreated(dataset, capsys):
    """Пустую базу старой цепочки терять нечего: файл уходит в backups/, база
    создаётся заново (так обновляются тестовые/свежие установки)."""
    import sqlite3

    from parser import config
    from parser.analysis_db import initialize_analysis_database

    pairs = ((config.db_path(), initialize_database),
             (config.analysis_db_path(), initialize_analysis_database))
    for path, _ in pairs:  # обе старые — как у реального пользователя
        os.makedirs(os.path.dirname(path), exist_ok=True)
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name TEXT, applied_at TEXT)")
        conn.execute("INSERT INTO schema_migrations VALUES (1, '001_old_chain', 'x')")
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY)")
        conn.commit()
        conn.close()
    for path, init in pairs:
        db = init(path)
        try:
            names = [r["name"] for r in db.query_all("SELECT name FROM schema_migrations ORDER BY version")]
            # вся цепочка кода применена; номера могут идти с пропуском (миграции параллельных веток)
            from parser.analysis_db import ANALYSIS_MIGRATIONS
            from parser.db.migrations import MIGRATIONS

            chain = MIGRATIONS if init is initialize_database else ANALYSIS_MIGRATIONS
            assert names == [m.name for m in chain] and current_version(db) == chain[-1].version
        finally:
            db.close()
        backups = os.listdir(os.path.join(os.path.dirname(path), "backups"))
        assert any(n.startswith(os.path.basename(path) + ".old-chain-empty.") for n in backups)
    assert "отложена" in capsys.readouterr().out


def test_cli_prints_a_message_not_a_traceback_for_a_foreign_database(dataset, capsys):
    import sqlite3

    from parser import config
    from parser.cli import main as scraper_main

    path = config.db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name TEXT, applied_at TEXT)")
    conn.execute("INSERT INTO schema_migrations VALUES (1, '001_old_chain', 'x')")
    conn.execute("CREATE TABLE links (link_id INTEGER PRIMARY KEY)")
    conn.execute("INSERT INTO links VALUES (1)")
    conn.commit()
    conn.close()
    assert scraper_main(["run", "--headless", "--no-profile"]) != 0
    assert "старой цепочкой" in capsys.readouterr().out
