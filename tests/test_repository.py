"""ImageRepository: inserts, lookups, enrichment, dedup, no physical deletes."""

from __future__ import annotations

import json

import pytest

from parser.db import (
    DOWNLOAD_DOWNLOADED,
    DOWNLOAD_FAILED,
    ImageRecord,
)


def record(url: str = "https://cdn.example.com/img/person_123456.jpg", **kwargs) -> ImageRecord:
    kwargs.setdefault("page_url", "https://www.example.com/articles/john-doe")
    return ImageRecord(source_url=url, **kwargs)


def test_insert_and_get_by_id(images):
    image_id = images.save(record(sha256="a" * 64, file_size=1234))
    row = images.get(image_id)
    assert row["source_url"].endswith("person_123456.jpg")
    assert row["file_size"] == 1234
    assert row["created_at"] and row["updated_at"]


def test_domains_are_normalised(images):
    image_id = images.save(record())
    row = images.get(image_id)
    # domain = домен страницы (без www), не CDN; отдельных page_domain/image_domain нет (D-067)
    assert row["domain"] == "example.com"
    assert "page_domain" not in row.keys() and "image_domain" not in row.keys()


def test_nullable_fields_stay_null(images):
    row = images.get(images.save(record()))
    for column in ("sha256", "phash", "duplicate_of", "downloaded_at", "error"):
        assert row[column] is None
    assert row["download_status"] == "pending"
    assert "keep_status" not in row.keys()


def test_find_by_url_ignores_tracking_params_and_scheme(images):
    images.save(record("https://cdn.example.com/img/a.jpg?w=1200"))
    assert images.find_by_url("http://cdn.example.com/img/a.jpg?w=1200&utm_source=tg") is not None
    assert images.find_by_url("https://cdn.example.com/img/a.jpg?w=1200#frag") is not None
    # значимый параметр меняет файл — это другой URL
    assert images.find_by_url("https://cdn.example.com/img/a.jpg?w=300") is None


def test_image_row_is_saved_without_tracking_marks(images):
    image_id = images.save(
        record(
            "https://cdn.example.com/img/a.jpg?w=1200&ysclid=abc&utm_source=ya",
            page_url="https://example.com/news?id=5&yclid=1",
        )
    )
    row = images.get(image_id)
    assert row["source_url"] == "https://cdn.example.com/img/a.jpg?w=1200"
    assert row["page_url"] == "https://example.com/news?id=5"
    assert images.find_by_url("https://cdn.example.com/img/a.jpg?w=1200&fbclid=z") is not None


def test_same_url_twice_updates_single_row(images):
    first = images.save(record(sha256="b" * 64))
    second = images.save(record(sha256="b" * 64, file_size=999))
    assert first == second
    assert images.count() == 1
    assert images.get(first)["file_size"] == 999


def test_reencountering_url_updates_technical_fields(images):
    image_id = images.save(record())
    images.save(record(sha256="f" * 64))
    row = images.get(image_id)
    assert row["sha256"] == "f" * 64


def test_attempts_accumulate_across_runs(images):
    image_id = images.save(record(download_attempts=1))
    images.save(record(download_attempts=1))
    assert images.get(image_id)["download_attempts"] == 2


def test_failure_does_not_downgrade_downloaded_row(images):
    image_id = images.save(
        record(
            download_status=DOWNLOAD_DOWNLOADED,
            path="collector/raw_all/1.jpg",
            sha256="a" * 64,
            download_attempts=1,
        )
    )
    images.save(
        record(download_status=DOWNLOAD_FAILED, error="HTTP 404", http_status=404, download_attempts=1)
    )
    row = images.get(image_id)
    assert row["download_status"] == DOWNLOAD_DOWNLOADED
    assert row["path"] == "collector/raw_all/1.jpg" and row["sha256"] == "a" * 64
    assert row["error"] is None
    assert row["download_attempts"] == 2


def test_mark_failed_does_not_un_download(images):
    image_id = images.save(record(download_status=DOWNLOAD_DOWNLOADED, path="collector/raw_all/1.jpg"))
    images.mark_failed(image_id, http_status=500, error="HTTP 500")
    row = images.get(image_id)
    assert row["download_status"] == DOWNLOAD_DOWNLOADED
    assert row["path"] == "collector/raw_all/1.jpg" and row["error"] is None
    assert row["download_attempts"] == 1


def test_created_at_is_not_overwritten_on_update(images):
    """Когда найдена — created_at (бывший discovered_at всегда был ему равен, D-067)."""
    image_id = images.save(record())
    images.db.execute("UPDATE images SET created_at = '01.01.2020 00:00:00 UTC' WHERE image_id = ?", (image_id,))
    images.save(record(file_size=10))
    assert images.get(image_id)["created_at"] == "01.01.2020 00:00:00 UTC"


def test_response_details_live_in_metadata_json(images):
    """color_mode, etag, last_modified, frame_url — ключи metadata_json, повторная запись их не теряет."""
    image_id = images.save(record(color_mode="RGB", etag='"abc"', last_modified="Mon, 01 Jan 2026 00:00:00 GMT",
                                  frame_url="https://www.example.com/frame", metadata={"page": {"k": 1}}))
    images.save(record(file_size=10))  # проход без этих сведений
    meta = json.loads(images.get(image_id)["metadata_json"])
    assert meta == {"page": {"k": 1}, "color_mode": "RGB", "etag": '"abc"',
                    "last_modified": "Mon, 01 Jan 2026 00:00:00 GMT", "frame_url": "https://www.example.com/frame"}
    assert not {"color_mode", "etag", "last_modified", "frame_url"} & set(images.get(image_id).keys())


def test_find_by_sha256_returns_earliest_row(images):
    first = images.save(record("https://cdn.example.com/1.jpg", sha256="c" * 64))
    images.save(record("https://cdn.example.com/2.jpg", sha256="c" * 64))
    assert images.find_by_sha256("c" * 64)["image_id"] == first


def test_same_sha256_allowed_for_different_urls(images):
    images.save(record("https://cdn.example.com/1.jpg", sha256="d" * 64))
    images.save(record("https://other.example.org/2.jpg", sha256="d" * 64))
    assert images.count("sha256 = ?", ("d" * 64,)) == 2


def test_download_lifecycle(images):
    image_id = images.save(record())
    images.mark_downloading(image_id)
    assert images.get(image_id)["download_status"] == "downloading"

    images.mark_downloaded(image_id, path="collector/raw_all/1.jpg", file_size=10, width=8, height=6)
    row = images.get(image_id)
    assert row["download_status"] == DOWNLOAD_DOWNLOADED
    assert row["downloaded_at"] and row["path"] == "collector/raw_all/1.jpg"


def test_failure_keeps_row_and_counts_attempts(images):
    image_id = images.save(record())
    images.mark_failed(image_id, http_status=403, error="HTTP 403")
    images.mark_failed(image_id, http_status=429, error="HTTP 429")
    row = images.get(image_id)
    assert row["download_status"] == DOWNLOAD_FAILED
    assert row["download_attempts"] == 2
    assert row["http_status"] == 429 and row["error"] == "HTTP 429"
    assert images.count() == 1


def test_record_failure_does_not_double_count_attempts(images):
    image_id = images.record_failure(record(http_status=403, error="HTTP 403"))
    row = images.get(image_id)
    assert row["download_status"] == DOWNLOAD_FAILED
    assert row["download_attempts"] == 1
    assert row["http_status"] == 403


def test_updated_at_changes_on_update(images):
    image_id = images.save(record())
    before = images.get(image_id)["updated_at"]
    images.update(image_id, error="boom", updated_at="2030-01-01T00:00:00+00:00")
    assert images.get(image_id)["updated_at"] != before


def test_mark_duplicate_sets_reject_and_avoids_cycles(images):
    original = images.save(record("https://cdn.example.com/orig.jpg", sha256="e" * 64))
    copy = images.save(record("https://cdn.example.com/copy.jpg", sha256="e" * 64))
    images.mark_duplicate(copy, original)

    row = images.get(copy)
    assert row["duplicate_of"] == original
    assert row["download_status"] == "duplicate"

    # копия копии ссылается на корень, а не на промежуточную запись
    third = images.save(record("https://cdn.example.com/copy2.jpg", sha256="e" * 64))
    images.mark_duplicate(third, copy)
    assert images.get(third)["duplicate_of"] == original

    # ссылка на себя игнорируется
    images.mark_duplicate(original, original)
    assert images.get(original)["duplicate_of"] is None


def test_batch_insert_runs_in_single_transaction(images):
    batch = [record(f"https://cdn.example.com/{i}.jpg", sha256=f"{i:064d}") for i in range(50)]
    ids = images.save_many(batch)
    assert len(ids) == 50 and len(set(ids)) == 50
    assert images.count() == 50


def test_failed_transaction_rolls_back(images):
    images.save(record("https://cdn.example.com/keep.jpg"))
    with pytest.raises(RuntimeError):
        with images.db.transaction():
            images.save(record("https://cdn.example.com/rolled-back.jpg"))
            raise RuntimeError("boom")
    assert images.find_by_url("https://cdn.example.com/rolled-back.jpg") is None
    assert images.find_by_url("https://cdn.example.com/keep.jpg") is not None


def test_iter_where_paginates_without_loading_everything(images):
    images.save_many(
        [record(f"https://cdn.example.com/{i}.jpg", path=f"collector/raw_all/{i}.jpg",
                download_status=DOWNLOAD_DOWNLOADED) for i in range(25)]
    )
    seen = list(images.iter_where("phash IS NULL AND download_status = 'downloaded'",
                                  batch_size=7))
    assert len(seen) == 25
    assert [int(row["image_id"]) for row in seen] == sorted(int(r["image_id"]) for r in seen)


def test_mark_files_deleted_keeps_rows(images):
    image_id = images.save(
        record(path="collector/raw_all/00000000000000000001.jpg", download_status=DOWNLOAD_DOWNLOADED)
    )
    touched = images.mark_files_deleted(["collector/raw_all/00000000000000000001.jpg"])
    row = images.get(image_id)
    assert touched == 1
    assert row is not None
    assert row["download_status"] == "deleted"


def test_fill_missing_page_titles_from_siblings(images):
    images.save(record(
        "https://cdn.example.com/early.jpg",
        page_url="https://example.com/doc",
        page_title=None,
    ))
    images.save(record(
        "https://cdn.example.com/later.jpg",
        page_url="https://example.com/doc",
        page_title="Документы клиники",
    ))
    other = images.save(record(
        "https://cdn.example.com/other.jpg",
        page_url="https://other.com/x",
        page_title=None,
    ))
    n = images.fill_missing_page_titles()
    assert n == 1
    assert images.find_by_url("https://cdn.example.com/early.jpg")["page_title"] == "Документы клиники"
    assert images.get(other)["page_title"] is None


def test_stats_summarises_table(images):
    images.save(record("https://cdn.example.com/1.jpg", download_status=DOWNLOAD_DOWNLOADED))
    images.save(record("https://cdn.example.com/2.jpg", download_status=DOWNLOAD_FAILED))
    stats = images.stats()
    assert stats["total"] == 2
    assert stats["by_download_status"]["failed"] == 1
    assert stats["top_domains"][0][0] == "example.com"


def test_run_lifecycle(runs, images):
    runs.start(7, url="https://example.com",
               all_dir="data/collector/raw_all", parser_version="test")
    assert runs.get(7)["status"] == "running"

    runs.update_progress(
        7, saved=1, skipped_duplicates=0, skipped_empty=0, capture_errors=0
    )
    mid = runs.get(7)
    assert mid["status"] == "running" and mid["saved"] == 1 and mid["finished_at"] is None

    runs.finish(7, saved=3, skipped_duplicates=1, skipped_empty=0, capture_errors=0)
    row = runs.get(7)
    assert row["status"] == "finished" and row["saved"] == 3 and row["finished_at"]
    runs.update_progress(
        7, saved=99, skipped_duplicates=0, skipped_empty=0, capture_errors=0
    )
    assert runs.get(7)["saved"] == 3

    runs.mark_deleted(7)
    assert runs.get(7)["status"] == "deleted"
