"""ImageStore + SQLite: raw_all, numbering, dedup, enrichment."""

from __future__ import annotations

import io
import json
import os

import pytest
from conftest import make_png

from parser import config
from parser.storage import ImageStore, next_run_number


def store_for(run_no: int, images=None, **kwargs) -> ImageStore:
    return ImageStore(run_no=run_no, images=images, **kwargs)


def add(store: ImageStore, body: bytes, url: str, page_url="https://example.com/page"):
    return store.add(
        body=body, url=url, page_url=page_url, content_type="image/png", status=200
    )


def files_in(root: str) -> list[str]:
    """Все файлы под raw_all (каталоги ab/cd/ — не файлы)."""
    return [os.path.join(b, n) for b, _d, names in os.walk(root) for n in names]


def test_photo_is_written_to_raw_all(dataset, images):
    store = store_for(1, images)
    item = add(store, make_png(), "https://cdn.example.com/a.png")
    store.flush()

    assert os.path.isfile(item.path) and item.path == item.global_path
    # плоско, по номеру фото: raw_all/<image_id>.png (D-096)
    assert item.global_path == os.path.join(config.raw_all_dir(), f"{item.db_id}.png")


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
    assert row["path"] == os.path.join("collector", "raw_all", f"{row['image_id']}.png")
    assert images.file_for_sha(item.sha256)["path"] == row["path"]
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


def test_flush_assigns_db_id(dataset, images):
    store = store_for(1, images)
    item = add(store, make_png(), "https://cdn.example.com/a.png")
    store.flush()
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
    assert len(files_in(config.raw_all_dir())) == 1
    # второй URL не теряется: он попадает в БД дубликатом первого
    copy = images.find_by_url("https://cdn.example.com/a-copy.png")
    assert copy["download_status"] == "duplicate"
    assert copy["duplicate_of"] == original.db_id


def test_same_url_seen_twice_stays_a_single_downloaded_row(dataset, images):
    """Повторная встреча того же URL — не дубликат: строка не должна ссылаться на себя."""
    store = store_for(1, images)
    body = make_png(color=(9, 8, 7))
    item = add(store, body, "https://cdn.example.com/a.png")
    assert add(store, body, "https://cdn.example.com/a.png?utm_source=feed") is None
    store.flush()

    assert images.count() == 1
    row = images.get(item.db_id)
    assert row["download_status"] == "downloaded"
    assert row["duplicate_of"] is None


def test_recrawl_of_same_url_keeps_row_intact(dataset, images):
    body = make_png(color=(3, 3, 3))
    first = store_for(1, images)
    item = add(first, body, "https://cdn.example.com/a.png")
    first.flush()

    second = store_for(2, images)
    assert add(second, body, "https://cdn.example.com/a.png") is None
    second.flush()

    assert images.count() == 1
    row = images.get(item.db_id)
    assert row["download_status"] == "downloaded"
    assert row["duplicate_of"] is None


def test_cross_run_duplicate_is_linked_not_rewritten(dataset, images):
    body = make_png(color=(1, 2, 3))
    first = store_for(1, images)
    original = add(first, body, "https://cdn.example.com/a.png")
    first.flush()

    second = store_for(2, images)
    assert add(second, body, "https://other.example.org/mirror.png") is None
    second.flush()

    # второй файл на диск не пишется
    assert len(files_in(config.raw_all_dir())) == 1
    # но URL сохранён отдельной строкой со ссылкой на оригинал
    mirror = images.find_by_url("https://other.example.org/mirror.png")
    assert mirror["duplicate_of"] == original.db_id
    assert mirror["path"] == images.get(original.db_id)["path"]
    # статус отличается от downloaded: своей копии у этой строки нет
    assert mirror["download_status"] == "duplicate"
    assert mirror["downloaded_at"] is None
    assert images.get(original.db_id)["download_status"] == "downloaded"


def test_duplicate_status_is_not_counted_as_downloaded(dataset, images):
    body = make_png(color=(4, 5, 6))
    first = store_for(1, images)
    add(first, body, "https://cdn.example.com/a.png")
    first.flush()

    second = store_for(2, images)
    add(second, body, "https://cdn.example.com/mirror.png")
    second.flush()

    # ровно один файл и ровно одна строка с собственной копией
    assert images.count("download_status = 'downloaded'") == 1
    assert images.count("download_status = 'duplicate'") == 1
    assert len(files_in(config.raw_all_dir())) == 1


def test_existing_numbered_files_are_never_overwritten(dataset, images):
    """Старые 20-значные файлы лежат рядом и не перезаписываются новыми."""
    all_dir = config.raw_all_dir()
    os.makedirs(all_dir, exist_ok=True)
    for number in (1, 2, 6, 7, 8):
        with open(os.path.join(all_dir, f"{number:020d}.png"), "wb") as f:
            f.write(b"x")

    store = store_for(1, images)
    item = add(store, make_png(), "https://cdn.example.com/next.png")
    assert item.global_path == os.path.join(all_dir, f"{item.db_id}.png")
    for number in (1, 2, 6, 7, 8):
        with open(os.path.join(all_dir, f"{number:020d}.png"), "rb") as f:
            assert f.read() == b"x"


def test_run_numbering_uses_database_max(dataset, runs):
    assert next_run_number(runs=runs) == 1
    runs.start(7, url="https://example.com", all_dir="y", parser_version="test")
    assert next_run_number(runs=runs) == 8


def test_run_progress_updates_before_finish(dataset, images, runs):
    store = store_for(1, images)
    assert runs.get(1)["status"] == "running"
    assert runs.get(1)["saved"] == 0
    add(store, make_png(), "https://cdn.example.com/a.png")
    row = runs.get(1)
    assert row["status"] == "running" and row["finished_at"] is None
    assert row["saved"] == 1
    add(store, make_png(color=(10, 20, 30)), "https://cdn.example.com/b.png")
    assert runs.get(1)["saved"] == 2
    runs.finish(1, saved=2, skipped_duplicates=0, skipped_empty=0, capture_errors=0)
    store._sync_run_progress()
    assert runs.get(1)["status"] == "finished" and runs.get(1)["saved"] == 2


def test_run_number_is_not_reused_after_failed_run(dataset, images, runs):
    runs.start(1, url="https://example.com", all_dir="y", parser_version="test")
    store = store_for(1, images)
    add(store, make_png(), "https://cdn.example.com/a.png")
    store.flush()
    runs.finish(1, saved=1, skipped_duplicates=0, skipped_empty=0, capture_errors=0, status="failed")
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


def test_dom_meta_finds_the_saved_bigger_variant(dataset, images):
    """Сохранён ?imwidth=2048, на странице показан ?imwidth=640: подпись не теряется."""
    store = store_for(1, images)
    add(store, make_png(), "https://cdn.example.com/p/news.jpeg?imwidth=2048")
    add(store, make_png(color=(9, 9, 9)), "https://cdn.example.com/p/other.jpeg?imwidth=2048")
    meta = {"https://cdn.example.com/p/news.jpeg?imwidth=640": {
        "alt": "Матч", "caption": "Бавария — Аталанта", "context": {"caption_source": "card_text",
                                                                  "link": "https://example.com/a"}}}
    assert store.apply_dom_meta(meta, page_url="https://example.com/page") == 1
    row = images.find_by_url("https://cdn.example.com/p/news.jpeg?imwidth=2048")
    assert row["alt_text"] == "Матч" and row["caption"] == "Бавария — Аталанта"
    assert json.loads(row["metadata_json"])["page"]["caption_source"] == "card_text"
    # другая картинка той же страницы не задета
    assert images.find_by_url("https://cdn.example.com/p/other.jpeg?imwidth=2048")["alt_text"] is None


def test_exif_goes_to_metadata_json_without_gps(dataset, images):
    from PIL import Image

    im = Image.new("RGB", (64, 64), (120, 30, 30))
    exif = Image.Exif()
    exif[271] = "Canon"
    exif[272] = "EOS 5D"
    exif[0x8825] = {2: (55.0, 45.0, 0.0)}  # GPS — читать нельзя
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    store = store_for(1, images)
    store.add(body=buf.getvalue(), url="https://cdn.example.com/cam.jpg", page_url="https://example.com/page",
              content_type="image/jpeg", status=200)
    store.flush()
    meta = json.loads(images.find_by_url("https://cdn.example.com/cam.jpg")["metadata_json"])
    assert meta["exif"]["make"] == "Canon" and meta["exif"]["model"] == "EOS 5D"
    assert "gps" not in json.dumps(meta).lower()
    # подписи со страницы дописываются к EXIF, а не затирают его
    store.apply_dom_meta({"https://cdn.example.com/cam.jpg": {"alt": "x", "context": {"loading": "lazy"}}})
    meta = json.loads(images.find_by_url("https://cdn.example.com/cam.jpg")["metadata_json"])
    assert meta["exif"]["make"] == "Canon" and meta["page"]["loading"] == "lazy"


def test_flush_restores_pending_on_db_error(dataset, images):
    store = store_for(1, images, batch_size=2)
    add(store, make_png(), "https://cdn.example.com/a.png")
    assert store._pending

    def boom(records):
        raise RuntimeError("disk full")

    store.images.save = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        store.flush()
    assert len(store._pending) == 1


def test_store_works_without_database(dataset):
    store = store_for(1, None)
    item = add(store, make_png(), "https://cdn.example.com/a.png")
    store.flush()
    assert item is not None and os.path.isfile(item.global_path)
    assert not os.path.exists(config.db_path())


def test_phash_enrichment_fills_null_fields(dataset, images):
    from parser.enrich import enrich_phash, link_phash_duplicates

    store = store_for(1, images)
    add(store, make_png(color=(10, 20, 30)), "https://cdn.example.com/a.png")
    add(store, make_png(color=(200, 100, 50)), "https://cdn.example.com/b.png")
    store.flush()
    # phash теперь считается при сохранении; enrich нужен для старых строк без него
    assert images.count("phash IS NULL") == 0
    images.db.execute("UPDATE images SET phash = NULL, phash_algo = NULL")
    assert images.count("phash IS NULL") == 2

    processed = enrich_phash(images, verbose=False)
    assert processed == 2
    assert images.count("phash IS NULL") == 0
    assert images.count("phash_algo = 'dhash8'") == 2

    linked = link_phash_duplicates(images, verbose=False)
    # одноцветные картинки дают dhash 0…0 — это не «одна картинка», такие не связываем
    assert linked == 0
    assert images.count("duplicate_of IS NOT NULL") == 0


def test_late_image_of_previous_page_keeps_its_own_title(dataset, images):
    """Картинка прошлой страницы докачалась, когда браузер уже на следующей (uefa → iphones)."""
    store = store_for(1, images)
    store.set_page_title("Футбол", page_url="https://a.example/")
    store.set_page_title("Айфоны", page_url="https://b.example/")
    add(store, make_png(width=10, height=10), "https://cdn.a.example/x.png", page_url="https://a.example/")
    add(store, make_png(width=11, height=10), "https://cdn.b.example/y.png", page_url="https://b.example/")
    add(store, make_png(width=12, height=10), "https://cdn.c.example/z.png", page_url="https://c.example/")
    store.flush()
    assert images.find_by_url("https://cdn.a.example/x.png")["page_title"] == "Футбол"
    assert images.find_by_url("https://cdn.b.example/y.png")["page_title"] == "Айфоны"
    assert not images.find_by_url("https://cdn.c.example/z.png")["page_title"]  # чужой не берём
