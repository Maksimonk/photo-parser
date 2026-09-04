"""ImageStore + SQLite: dual-write, numbering, dedup, run deletion, enrichment."""

from __future__ import annotations

import os

import pytest
from conftest import make_png

from parser import config
from parser.storage import (
    ImageStore,
    delete_run,
    next_image_number,
    next_run_number,
    run_dir_name,
)


def store_for(run_no: int, images=None, **kwargs) -> ImageStore:
    out = os.path.join(config.runs_dir(), run_dir_name(run_no))
    return ImageStore(out, run_no=run_no, images=images, **kwargs)


def add(store: ImageStore, body: bytes, url: str, page_url="https://example.com/page"):
    return store.add(
        body=body, url=url, page_url=page_url, content_type="image/png", status=200
    )


def test_photo_is_written_to_run_and_global_dirs(dataset, images):
    store = store_for(1, images)
    item = add(store, make_png(), "https://cdn.example.com/a.png")
    store.write_manifest()

    assert os.path.isfile(item.path) and os.path.isfile(item.global_path)
    assert os.path.basename(item.path) == os.path.basename(item.global_path)
    assert "images" not in os.listdir(store.out_dir)


def test_one_by_one_beacon_is_not_saved(dataset, images):
    store = store_for(1, images)
    item = add(store, make_png(width=1, height=1), "https://cdn.example.com/pixel.gif")
    store.flush()
    assert item is None and store.skipped_trackers == 1
    assert images.find_by_url("https://cdn.example.com/pixel.gif") is None


def test_row_is_created_with_technical_metadata(dataset, images):
    store = store_for(1, images)
    item = add(store, make_png(width=12, height=9), "https://cdn.example.com/a.png")
    store.flush()

    row = images.find_by_url("https://cdn.example.com/a.png")
    assert row["download_status"] == "downloaded" and row["downloaded_at"]
    assert row["width"] == 12 and row["height"] == 9
    assert row["format"] == "png"
    assert row["sha256"] == item.sha256 and row["file_size"] == item.size_bytes
    assert row["run_id"] == 1
    # путь относительный от корня датасета — датасет переносим между машинами
    assert row["path"] == os.path.join("collector", "raw_all", os.path.basename(item.global_path))
    assert not os.path.isabs(row["path"])


def test_svg_is_not_saved(dataset, images):
    store = store_for(1, images)
    body = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="8"></svg>'
    item = store.add(
        body=body,
        url="https://cdn.example.com/icon.svg",
        page_url="https://example.com/page",
        content_type="image/svg+xml",
        status=200,
    )
    store.flush()

    assert item is None and store.skipped_svg == 1
    assert images.find_by_url("https://cdn.example.com/icon.svg") is None


def test_svg_bytes_skipped_even_if_labelled_png(dataset, images):
    store = store_for(1, images)
    body = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="8"></svg>'
    item = store.add(
        body=body,
        url="https://cdn.example.com/logo.png",
        page_url="https://example.com/page",
        content_type="image/png",
        status=200,
    )
    store.flush()

    assert item is None and store.skipped_svg == 1
    assert images.find_by_url("https://cdn.example.com/logo.png") is None
    assert images.count() == 0


def test_svg_failure_is_not_recorded(dataset, images):
    store = store_for(1, images)
    store.record_failure(
        url="https://cdn.example.com/logo.svg",
        page_url="https://example.com/page",
        http_status=404,
        error="HTTP 404",
    )
    store.flush()
    assert store.skipped_svg == 1
    assert store.recorded_failures == 0
    assert images.find_by_url("https://cdn.example.com/logo.svg") is None
    assert images.count() == 0


def test_manifest_carries_db_id(dataset, images):
    store = store_for(1, images)
    item = add(store, make_png(), "https://cdn.example.com/a.png")
    store.write_manifest()
    assert item.db_id == images.find_by_url("https://cdn.example.com/a.png")["image_id"]


def test_each_photo_is_committed_without_waiting_for_flush(dataset, images):
    store = store_for(1, images)
    item = add(store, make_png(), "https://cdn.example.com/a.png")

    assert not store._pending
    assert item.db_id is not None
    assert os.path.isfile(item.global_path)
    row = images.find_by_url("https://cdn.example.com/a.png")
    assert row["download_status"] == "downloaded"
    assert row["image_id"] == item.db_id


def test_writes_are_batched_until_flush(dataset, images):
    store = store_for(1, images, batch_size=10)
    for i in range(5):
        add(store, make_png(color=(i, i, i)), f"https://cdn.example.com/{i}.png")
    assert images.count() == 0  # ещё в буфере

    store.flush()
    assert images.count() == 5


def test_batch_flushes_automatically_at_threshold(dataset, images):
    store = store_for(1, images, batch_size=3)
    for i in range(3):
        add(store, make_png(color=(i, 9, 9)), f"https://cdn.example.com/{i}.png")
    assert images.count() == 3


def test_duplicate_within_run_is_recorded_not_written(dataset, images):
    store = store_for(1, images)
    body = make_png()
    original = add(store, body, "https://cdn.example.com/a.png")
    assert add(store, body, "https://cdn.example.com/a-copy.png") is None
    store.flush()

    assert store.skipped_duplicates == 1
    assert len(store.saved) == 1
    assert len(os.listdir(config.raw_all_dir())) == 1
    # второй URL не теряется: он попадает в БД дубликатом первого
    copy = images.find_by_url("https://cdn.example.com/a-copy.png")
    assert copy["download_status"] == "duplicate"
    assert copy["duplicate_of"] == original.db_id
    assert copy["keep_status"] == "reject" and copy["reject_reason"] == "duplicate"


def test_same_url_seen_twice_stays_a_single_downloaded_row(dataset, images):
    """Повторная встреча того же URL — не дубликат: строка не должна ссылаться на себя."""
    store = store_for(1, images)
    body = make_png(color=(9, 8, 7))
    item = add(store, body, "https://cdn.example.com/a.png")
    assert add(store, body, "https://cdn.example.com/a.png?utm_source=feed") is None
    store.write_manifest()

    assert images.count() == 1
    row = images.get(item.db_id)
    assert row["download_status"] == "downloaded"
    assert row["duplicate_of"] is None and row["keep_status"] == "unknown"


def test_recrawl_of_same_url_keeps_row_intact(dataset, images):
    body = make_png(color=(3, 3, 3))
    first = store_for(1, images)
    item = add(first, body, "https://cdn.example.com/a.png")
    first.write_manifest()

    second = store_for(2, images)
    assert add(second, body, "https://cdn.example.com/a.png") is None
    second.write_manifest()

    assert images.count() == 1
    row = images.get(item.db_id)
    assert row["download_status"] == "downloaded"
    assert row["duplicate_of"] is None and row["keep_status"] == "unknown"


def test_cross_run_duplicate_is_linked_not_rewritten(dataset, images):
    body = make_png(color=(1, 2, 3))
    first = store_for(1, images)
    original = add(first, body, "https://cdn.example.com/a.png")
    first.write_manifest()

    second = store_for(2, images)
    assert add(second, body, "https://other.example.org/mirror.png") is None
    second.write_manifest()

    # второй файл на диск не пишется
    assert len(os.listdir(config.raw_all_dir())) == 1
    # но URL сохранён отдельной строкой со ссылкой на оригинал
    mirror = images.find_by_url("https://other.example.org/mirror.png")
    assert mirror["duplicate_of"] == original.db_id
    assert mirror["keep_status"] == "reject" and mirror["reject_reason"] == "duplicate"
    assert mirror["path"] == images.get(original.db_id)["path"]
    # статус отличается от downloaded: своей копии у этой строки нет
    assert mirror["download_status"] == "duplicate"
    assert mirror["downloaded_at"] is None
    assert images.get(original.db_id)["download_status"] == "downloaded"


def test_duplicate_status_is_not_counted_as_downloaded(dataset, images):
    body = make_png(color=(4, 5, 6))
    first = store_for(1, images)
    add(first, body, "https://cdn.example.com/a.png")
    first.write_manifest()

    second = store_for(2, images)
    add(second, body, "https://cdn.example.com/mirror.png")
    second.write_manifest()

    # ровно один файл и ровно одна строка с собственной копией
    assert images.count("download_status = 'downloaded'") == 1
    assert images.count("download_status = 'duplicate'") == 1
    assert len(os.listdir(config.raw_all_dir())) == 1


def test_global_numbering_skips_gaps(dataset, images):
    all_dir = config.raw_all_dir()
    os.makedirs(all_dir, exist_ok=True)
    for number in (1, 2, 6, 7, 8):
        with open(os.path.join(all_dir, f"{number:020d}.png"), "wb") as f:
            f.write(b"x")
    assert next_image_number() == 9

    store = store_for(1, images)
    item = add(store, make_png(), "https://cdn.example.com/next.png")
    assert item.image_id == f"{9:020d}"


def test_run_numbering_skips_gaps(dataset):
    runs_dir = config.runs_dir()
    for number in (3, 7):
        os.makedirs(os.path.join(runs_dir, run_dir_name(number)), exist_ok=True)
    assert next_run_number() == 8


def test_run_number_is_not_reused_after_run_deletion(dataset, images, runs):
    runs.start(1, url="https://example.com", out_dir="x", all_dir="y", parser_version="test")
    store = store_for(1, images)
    add(store, make_png(), "https://cdn.example.com/a.png")
    store.write_manifest()
    delete_run(1, images=images, runs=runs)

    # папки прогона больше нет, но номер занят: на него ссылаются строки images
    assert next_run_number(runs=runs) == 2


def test_failures_are_recorded_and_never_deleted(dataset, images):
    store = store_for(1, images)
    store.record_failure(
        url="https://cdn.example.com/broken.jpg",
        page_url="https://example.com/page",
        http_status=403,
        error="HTTP 403",
    )
    row = images.find_by_url("https://cdn.example.com/broken.jpg")
    assert row["download_status"] == "failed"
    assert row["download_attempts"] == 1 and row["http_status"] == 403
    assert row["path"] is None


def test_repeated_failures_accumulate_attempts(dataset, images):
    store = store_for(1, images)
    for _ in range(3):
        store.record_failure(
            url="https://cdn.example.com/broken.jpg",
            page_url="https://example.com/page",
            http_status=500,
            error="HTTP 500",
        )
    store.flush()
    row = images.find_by_url("https://cdn.example.com/broken.jpg")
    assert row["download_attempts"] == 3 and row["download_status"] == "failed"


def test_non_image_response_is_recorded_as_skipped(dataset, images):
    store = store_for(1, images)
    store.record_failure(
        url="https://cdn.example.com/fake.jpg",
        page_url="https://example.com/page",
        http_status=200,
        error="not an image: text/html",
        status="skipped",
    )
    store.flush()
    row = images.find_by_url("https://cdn.example.com/fake.jpg")
    assert row["download_status"] == "skipped"
    assert row["error"] == "not an image: text/html"


def test_dom_meta_is_attached_to_existing_rows(dataset, images):
    store = store_for(1, images)
    add(store, make_png(), "https://cdn.example.com/a.png")
    updated = store.apply_dom_meta(
        {"https://cdn.example.com/a.png?utm_source=x": {"alt": "Иван", "caption": "Фото дня"}}
    )
    row = images.find_by_url("https://cdn.example.com/a.png")
    assert updated == 1
    assert row["alt_text"] == "Иван" and row["caption"] == "Фото дня"


def test_flush_restores_pending_on_db_error(dataset, images):
    store = store_for(1, images, batch_size=2)
    add(store, make_png(), "https://cdn.example.com/a.png")
    assert store._pending

    def boom(records):
        raise RuntimeError("disk full")

    store.images.save_many = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        store.flush()
    assert len(store._pending) == 1


def test_delete_run_marks_rows_even_if_files_already_gone(dataset, images, runs):
    runs.start(1, url="https://example.com", out_dir="x", all_dir="y", parser_version="test")
    store = store_for(1, images)
    item = add(store, make_png(), "https://cdn.example.com/a.png")
    store.write_manifest()
    os.remove(item.global_path)

    delete_run(1, images=images, runs=runs)
    row = images.get(item.db_id)
    assert row["download_status"] == "deleted"


def test_delete_run_removes_files_but_keeps_rows(dataset, images, runs):
    runs.start(1, url="https://example.com", out_dir="x", all_dir="y", parser_version="test")
    store = store_for(1, images)
    item = add(store, make_png(), "https://cdn.example.com/a.png")
    store.write_manifest()

    run_dir, removed = delete_run(1, images=images, runs=runs)

    assert removed == 1
    assert not os.path.exists(run_dir)
    assert not os.path.exists(item.global_path)
    row = images.get(item.db_id)
    assert row is not None and row["download_status"] == "deleted"
    assert runs.get(1)["status"] == "deleted"


def test_deleted_file_is_downloaded_again_on_next_run(dataset, images, runs):
    body = make_png(color=(7, 7, 7))
    first = store_for(1, images)
    add(first, body, "https://cdn.example.com/a.png")
    first.write_manifest()
    delete_run(1, images=images, runs=runs)

    second = store_for(2, images)
    item = add(second, body, "https://cdn.example.com/a.png")
    second.write_manifest()
    # файла на диске больше не было, значит копия пишется заново
    assert item is not None and os.path.isfile(item.global_path)


def test_store_works_without_database(dataset):
    store = store_for(1, None)
    item = add(store, make_png(), "https://cdn.example.com/a.png")
    store.write_manifest()
    assert item is not None and os.path.isfile(item.global_path)
    assert not os.path.exists(config.db_path())


def test_phash_enrichment_fills_null_fields(dataset, images):
    from parser.enrich import enrich_phash, link_phash_duplicates

    store = store_for(1, images)
    add(store, make_png(color=(10, 20, 30)), "https://cdn.example.com/a.png")
    add(store, make_png(color=(200, 100, 50)), "https://cdn.example.com/b.png")
    store.write_manifest()
    assert images.count("phash IS NULL") == 2

    processed = enrich_phash(images, verbose=False)
    assert processed == 2
    assert images.count("phash IS NULL") == 0
    assert images.count("phash_algo = 'dhash8'") == 2

    linked = link_phash_duplicates(images, verbose=False)
    # одноцветные картинки одного размера дают одинаковый dhash
    assert linked >= 1
    assert images.count("duplicate_of IS NOT NULL") == linked
