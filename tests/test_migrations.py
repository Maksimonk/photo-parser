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
    assert "idx_images_keep_status" in indexes
    assert "idx_images_phash" in indexes
    assert "idx_images_needs_face" in indexes
    assert "idx_links_url_key" in indexes
    assert "idx_blocked_attempts_url_key" in indexes
    triggers = {
        row["name"] for row in db.query_all("SELECT name FROM sqlite_master WHERE type = 'trigger'")
    }
    assert "images_touch_updated_at" in triggers


def test_migrations_bring_schema_to_latest_version(db):
    assert current_version(db) == LATEST_VERSION
    columns = column_names(db, "images")
    assert {"phash", "duplicate_of", "has_person", "face_count", "embedding_path"} <= columns
    assert "source_id" not in columns and "final_url" not in columns
    assert "is_animated" not in columns
    assert "mime_type" not in columns and "content_type" not in columns
    assert "url" in column_names(db, "links")
    blocked_cols = column_names(db, "blocked_attempts")
    assert {"url", "url_key", "by_domain", "by_url", "by_pattern", "matched_pattern", "parsed_anyway"} <= blocked_cols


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
