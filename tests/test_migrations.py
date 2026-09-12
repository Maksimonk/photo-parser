"""Database creation and migration behaviour."""

from __future__ import annotations

import os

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


def test_migration_006_drops_runs_out_dir(dataset):
    from parser.db import Database, apply_migrations, initialize_database

    path = os.path.join(str(dataset), "old-runs.sqlite")
    db = Database(path)
    try:
        apply_migrations(db, upto=5)
        assert "out_dir" in column_names(db, "runs")
        db.execute(
            "INSERT INTO runs (run_id, status, url, out_dir, all_dir, started_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (1, "finished", "https://example.com/", "/old/raw_run", "raw_all",
             "2020-01-01T00:00:00Z"),
        )
        applied = apply_migrations(db)
        assert "006_drop_runs_out_dir" in applied
        assert "out_dir" not in column_names(db, "runs")
        assert "all_dir" in column_names(db, "runs")
        row = db.query_one("SELECT run_id, url, all_dir FROM runs")
        assert row["run_id"] == 1 and row["url"] == "https://example.com/"
        assert row["all_dir"] == "raw_all"
    finally:
        db.close()
    initialize_database(path).close()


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


def test_migration_007_allows_popup_closed(dataset):
    from parser.db import Database, LinkRepository, apply_migrations, initialize_database

    path = os.path.join(str(dataset), "old-links.sqlite")
    db = Database(path)
    try:
        apply_migrations(db, upto=6)
        db.execute(
            "INSERT INTO links (url, source_url, status, url_key, domain, "
            "depth, discovered_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "https://example.com/",
                "https://example.com/",
                "parsed",
                "example.com",
                "example.com",
                0,
                "2020-01-01T00:00:00Z",
            ),
        )
        applied = apply_migrations(db)
        assert "007_links_popup_closed" in applied
        LinkRepository(db).mark_popup_closed("https://ads.example/x")
        assert LinkRepository(db).get("https://ads.example/x")["status"] == "popup_closed"
        assert LinkRepository(db).get("https://example.com/")["status"] == "parsed"
    finally:
        db.close()
    initialize_database(path).close()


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
        assert "image_analysis" in tables
        n = db.query_one("SELECT COUNT(*) AS n FROM image_analysis")
        assert n["n"] == 0
    finally:
        db.close()


def test_migration_004_drops_analysis_columns(dataset):
    from parser.db import Database, apply_migrations, initialize_database

    path = os.path.join(str(dataset), "old.sqlite")
    db = Database(path)
    try:
        apply_migrations(db, upto=3)
        assert "keep_status" in column_names(db, "images")
        db.execute(
            "INSERT INTO images (source_url, source_url_key, discovered_at, "
            "created_at, updated_at, keep_status) VALUES (?, ?, ?, ?, ?, ?)",
            (
                "https://cdn.example.com/a.jpg",
                "cdn.example.com/a.jpg",
                "2020-01-01T00:00:00Z",
                "2020-01-01T00:00:00Z",
                "2020-01-01T00:00:00Z",
                "keep",
            ),
        )
        applied = apply_migrations(db)
        assert "004_split_analysis" in applied
        assert "keep_status" not in column_names(db, "images")
        row = db.query_one("SELECT source_url FROM images")
        assert row["source_url"].endswith("a.jpg")
    finally:
        db.close()
    initialize_database(path).close()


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
