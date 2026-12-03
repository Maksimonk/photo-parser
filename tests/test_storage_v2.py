"""Хранилище v2: файлы по содержимому, окна падения, проверка картинок, миграция v7→новая."""

from __future__ import annotations

import errno
import io
import os

import pytest
from conftest import make_png

from parser import config
from parser.db import (
    LATEST_VERSION,
    Database,
    ImageRepository,
    SchemaTooNew,
    apply_migrations,
    initialize_database,
)
from parser.storage import ImageStore, StorageFatal


def store_for(images, **kw):
    return ImageStore(run_no=1, images=images, **kw)


def add(store, body, url, page="https://example.com/p", ctype="image/png"):
    return store.add(body=body, url=url, page_url=page, content_type=ctype, status=200)


def all_files(root: str) -> list[str]:
    return sorted(
        os.path.join(b, n) for b, _d, names in os.walk(root) for n in names
    )


def jpeg(width=64, height=48, color=(10, 120, 200)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_file_written_but_row_lost_is_adopted_not_duplicated(dataset, images, monkeypatch):
    """kill между rename файла и COMMIT: следующая встреча тех же байтов не пишет копию."""
    body = make_png(width=40, height=30, color=(1, 2, 3))
    store = store_for(images)
    real_save = images.save

    def crash(record):
        raise RuntimeError("SIGKILL посреди транзакции")

    monkeypatch.setattr(images, "save", crash)
    with pytest.raises(RuntimeError):
        add(store, body, "https://cdn.example.com/a.png")
    assert images.count() == 0
    files = all_files(config.raw_all_dir())
    assert len(files) == 1  # файл-сирота уже на диске

    monkeypatch.setattr(images, "save", real_save)
    fresh = store_for(images)  # «перезапуск процесса»
    item = add(fresh, body, "https://cdn.example.com/a.png")
    assert item is not None
    assert "/.incoming/" in files[0]  # до номера байты лежат во временной папке
    now = all_files(config.raw_all_dir())
    assert len(now) == 1 and now[0] == item.global_path  # сирота усыновлена и получила номер
    row = images.find_by_url("https://cdn.example.com/a.png")
    assert row["download_status"] == "downloaded"
    assert os.path.join(config.data_dir(), row["path"]) == now[0]
    assert os.path.basename(now[0]) == f"{row['image_id']}.png"
    assert images.file_for_sha(item.sha256)["path"] == row["path"]


def test_duplicate_and_its_link_commit_together(dataset, images, monkeypatch):
    """Дубликат без duplicate_of больше невозможен: строка и связь — одна транзакция."""
    store = store_for(images, batch_size=10)  # обе строки остаются в буфере до flush
    body = make_png(width=20, height=20, color=(9, 9, 9))
    add(store, body, "https://a.example.com/x.png")
    add(store, body, "https://b.example.com/y.png")

    def boom(*args, **kwargs):
        raise RuntimeError("kill между строкой и связью")

    monkeypatch.setattr(images, "mark_duplicate", boom)
    with pytest.raises(RuntimeError):
        store.flush()
    assert images.count() == 0  # откат целиком
    monkeypatch.undo()
    store.flush()
    dup = images.find_by_url("https://b.example.com/y.png")
    orig = images.find_by_url("https://a.example.com/x.png")
    assert dup["download_status"] == "duplicate" and dup["duplicate_of"] == orig["image_id"]


def test_html_with_image_content_type_is_skipped_not_saved(dataset, images):
    store = store_for(images)
    html = b"<!doctype html><html><body>login</body></html>"
    assert add(store, html, "https://cdn.example.com/x.jpg", ctype="image/jpeg") is None
    assert all_files(config.raw_all_dir()) == []
    row = images.find_by_url("https://cdn.example.com/x.jpg")
    assert row["download_status"] == "skipped" and row["error"].startswith("not_an_image")


def test_truncated_jpeg_is_failed_not_saved(dataset, images):
    store = store_for(images)
    body = jpeg(400, 300)
    assert add(store, body[: len(body) // 2], "https://cdn.example.com/t.jpg", ctype="image/jpeg") is None
    assert all_files(config.raw_all_dir()) == []
    row = images.find_by_url("https://cdn.example.com/t.jpg")
    assert row["download_status"] == "failed" and row["error"].startswith("truncated")


def test_small_icon_skipped_by_min_side(dataset, images):
    store = store_for(images, min_side=32)
    assert add(store, make_png(16, 16), "https://cdn.example.com/icon.png") is None
    assert store.skipped_small == 1
    assert images.find_by_url("https://cdn.example.com/icon.png") is None
    assert add(store, make_png(32, 40), "https://cdn.example.com/ok.png") is not None


def test_too_large_body_is_skipped(dataset, images):
    store = store_for(images, max_bytes=1000)
    body = jpeg(300, 300, color=(1, 1, 1)) + b"\0" * 2000
    assert add(store, body, "https://cdn.example.com/big.jpg", ctype="image/jpeg") is None
    row = images.find_by_url("https://cdn.example.com/big.jpg")
    assert row["download_status"] == "skipped" and row["error"].startswith("too_large")


def test_disk_full_is_fatal_and_flagged(dataset, images, monkeypatch):
    import parser.storage as storage

    def full(path, body):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(storage, "_atomic_write", full)
    store = store_for(images)
    with pytest.raises(StorageFatal):
        add(store, make_png(30, 30), "https://cdn.example.com/a.png")
    assert isinstance(store.fatal_error, StorageFatal)


def test_missing_registered_file_is_rewritten_by_content(dataset, images):
    store = store_for(images)
    body = make_png(30, 30, color=(5, 6, 7))
    item = add(store, body, "https://cdn.example.com/a.png")
    os.remove(item.global_path)
    again = store_for(images)
    item2 = add(again, body, "https://cdn.example.com/b.png")
    assert item2 is not None and os.path.isfile(item2.global_path)
    assert item2.global_path == os.path.join(config.raw_all_dir(), f"{item2.db_id}.png")


def test_same_url_new_content_clears_stale_duplicate_link(dataset, images):
    store = store_for(images)
    shared = make_png(30, 30, color=(50, 50, 50))
    add(store, shared, "https://a.example.com/orig.png")
    add(store, shared, "https://b.example.com/copy.png")
    assert images.find_by_url("https://b.example.com/copy.png")["duplicate_of"]
    later = store_for(images)
    add(later, make_png(30, 30, color=(200, 0, 0)), "https://b.example.com/copy.png")
    row = images.find_by_url("https://b.example.com/copy.png")
    assert row["download_status"] == "downloaded" and row["duplicate_of"] is None


def test_occurrences_and_phash_recorded(dataset, images):
    store = store_for(images)
    body = make_png(30, 30, color=(1, 100, 1))
    add(store, body, "https://cdn.example.com/a.png", page="https://example.com/one")
    add(store, body, "https://cdn.example.com/a.png", page="https://example.com/two")
    row = images.find_by_url("https://cdn.example.com/a.png")
    assert row["phash"] and row["phash_algo"] == "dhash8"
    pages = {
        r["page_key"]
        for r in images.db.query_all(
            "SELECT page_key FROM image_occurrences WHERE image_id = ?", (row["image_id"],)
        )
    }
    assert pages == {"example.com/one", "example.com/two"}


def test_two_stores_same_content_one_file(dataset, images):
    """Даже без блокировки два «процесса» не создадут две копии одних байтов."""
    db2 = Database(config.db_path())
    try:
        s1 = store_for(images)
        s2 = ImageStore(run_no=1, images=ImageRepository(db2))
        body = make_png(30, 30, color=(3, 3, 3))
        add(s1, body, "https://x.example.com/1.png")
        add(s2, body, "https://y.example.com/2.png")
        assert len(all_files(config.raw_all_dir())) == 1
    finally:
        db2.close()


# --- миграция на новую схему ---------------------------------------------------


def _make_v1_database(path: str, data_dir: str, old: int = 1) -> str:
    """База на базовой схеме v1 с картинкой, файлом и ссылкой в работе."""
    import hashlib

    db = Database(path)
    try:
        apply_migrations(db, upto=old)
        body = make_png(30, 30, color=(70, 80, 90))
        digest = hashlib.sha256(body).hexdigest()
        rel = os.path.join("collector", "raw_all", digest[:2], digest[2:4], f"{digest}.png")
        os.makedirs(os.path.dirname(os.path.join(data_dir, rel)), exist_ok=True)
        with open(os.path.join(data_dir, rel), "wb") as fh:
            fh.write(body)
        db.execute("INSERT INTO runs (run_id, status, started_at) VALUES (1, 'running', 'x')")
        # discovered_at (NOT NULL до миграции 005, D-067) — только если колонка в этой версии схемы есть
        cols = "image_id, run_id, source_url, source_url_key, page_url, path, sha256, download_status, " \
               "created_at, updated_at"
        values = "1, 1, 'https://cdn.example.com/a.png', 'cdn.example.com/a.png', 'https://example.com/p', " \
                 "?, ?, 'downloaded', 'x', 'x'"
        if "discovered_at" in {r["name"] for r in db.query_all("PRAGMA table_info(images)")}:
            cols, values = cols + ", discovered_at", values + ", 'x'"
        db.execute(f"INSERT INTO images ({cols}) VALUES ({values})", (rel, digest))
        db.execute(
            "INSERT INTO image_files (sha256, path, first_seen_at) VALUES (?, ?, 'x')", (digest, rel)
        )
        db.execute(
            "INSERT INTO links (link_id, url, source_url, status, url_key, domain, depth, discovered_at) "
            "VALUES (1, 'https://example.com/p', 'https://example.com/p', 'parsing', 'example.com/p', "
            "'example.com', 0, 'x')"
        )
    finally:
        db.close()
    return rel


def test_new_migration_backs_up_and_keeps_data(dataset, future_schema):
    path = config.db_path()
    old, new = future_schema
    rel = _make_v1_database(path, config.data_dir(), old)
    db = initialize_database()
    try:
        backups = os.listdir(os.path.join(os.path.dirname(path), "backups"))
        assert len(backups) == 1 and f".v{old}." in backups[0]
        assert db.query_one("SELECT MAX(version) AS v FROM schema_migrations")["v"] == new
        assert db.query_one("SELECT status FROM links WHERE link_id = 1")["status"] == "parsing"
        assert db.query_one("SELECT path FROM images WHERE image_id = 1")["path"] == rel
        assert db.query_one("SELECT COUNT(*) AS n FROM image_files")["n"] == 1
    finally:
        db.close()


def test_newer_schema_is_refused(dataset):
    db = initialize_database()
    db.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, 'future', 'x')",
        (LATEST_VERSION + 1,),
    )
    db.close()
    with pytest.raises(SchemaTooNew):
        initialize_database()


def test_second_writer_of_same_bytes_becomes_duplicate(dataset, images):
    """Два писателя (воркеры) сохранили одни байты под разными URL почти одновременно:
    второй не становится вторым «оригиналом», а получает duplicate_of первого."""
    db2 = Database(config.db_path())
    try:
        body = make_png(30, 30, color=(9, 8, 7))
        a = ImageStore(run_no=1, images=images, batch_size=10)
        b = ImageStore(run_no=1, images=ImageRepository(db2), batch_size=10)
        add(a, body, "https://x.example.com/1.png")
        add(b, body, "https://y.example.com/2.png")  # b ещё не знает про запись a
        a.flush()
        b.flush()
        first = images.find_by_url("https://x.example.com/1.png")
        second = images.find_by_url("https://y.example.com/2.png")
        assert first["download_status"] == "downloaded"
        assert second["download_status"] == "duplicate" and second["duplicate_of"] == first["image_id"]
    finally:
        db2.close()
