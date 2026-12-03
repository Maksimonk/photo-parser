"""Сырые фото плоско, по номеру: raw_all/<image_id>.<ext> (D-096)."""

from __future__ import annotations

import os

import pytest
from conftest import make_png

from parser import config
from parser.db import ImageRepository
from parser.storage import ImageStore


def add(store, body, url, page="https://example.com/p"):
    return store.add(body=body, url=url, page_url=page, content_type="image/png", status=200)


def raw_files() -> list[str]:
    root = config.raw_all_dir()
    return sorted(os.path.relpath(os.path.join(b, n), root) for b, _d, names in os.walk(root) for n in names)


def test_batch_with_duplicate_of_unflushed_original(dataset, images):
    store = ImageStore(run_no=1, images=images, batch_size=10)
    body = make_png(30, 30, color=(1, 1, 1))
    first = add(store, body, "https://cdn.example.com/a.png")
    add(store, body, "https://cdn.example.com/copy.png")  # дубль, оригинал ещё в пачке
    other = add(store, make_png(31, 30, color=(2, 2, 2)), "https://cdn.example.com/b.png")
    store.flush()

    a = images.find_by_url("https://cdn.example.com/a.png")
    copy = images.find_by_url("https://cdn.example.com/copy.png")
    b = images.find_by_url("https://cdn.example.com/b.png")
    assert raw_files() == sorted([f"{a['image_id']}.png", f"{b['image_id']}.png"])
    assert copy["path"] == a["path"] and copy["duplicate_of"] == a["image_id"]
    assert first.global_path.endswith(f"/{a['image_id']}.png") and os.path.isfile(first.global_path)
    assert other.global_path.endswith(f"/{b['image_id']}.png")
    assert store.known_sha[first.sha256].path == a["path"]  # кеш тоже знает новый путь


def test_same_bytes_from_second_writer_leave_no_copy(dataset, db):
    """Два воркера скачали одно и то же: второй становится дублем, его копия в .incoming удаляется."""
    body = make_png(30, 30, color=(3, 3, 3))
    one = ImageStore(run_no=1, images=ImageRepository(db), batch_size=10)
    two = ImageStore(run_no=1, images=ImageRepository(db), batch_size=10)
    add(one, body, "https://cdn.example.com/a.png")
    add(two, body, "https://cdn.example.com/b.png")  # .incoming/<sha>.png записан дважды
    one.flush()
    two.flush()

    repo = ImageRepository(db)
    a = repo.find_by_url("https://cdn.example.com/a.png")
    b = repo.find_by_url("https://cdn.example.com/b.png")
    assert raw_files() == [f"{a['image_id']}.png"]
    assert b["download_status"] == "duplicate" and b["path"] == a["path"]
    assert repo.file_for_sha(a["sha256"])["path"] == a["path"]


def test_same_url_with_new_bytes_keeps_old_file(dataset, images):
    """Адрес отдал новые байты: строка та же, старый файл не затирается (на него могут ссылаться)."""
    store = ImageStore(run_no=1, images=images)
    old = add(store, make_png(30, 30, color=(4, 4, 4)), "https://cdn.example.com/a.png")
    new = add(store, make_png(30, 30, color=(5, 5, 5)), "https://cdn.example.com/a.png")
    image_id = images.find_by_url("https://cdn.example.com/a.png")["image_id"]
    assert raw_files() == [f"{image_id}.png", f"{image_id}_2.png"]
    assert images.file_for_sha(old.sha256)["path"].endswith(f"/{image_id}.png")
    assert images.file_for_sha(new.sha256)["path"].endswith(f"/{image_id}_2.png")


def test_failed_transaction_puts_file_back_to_incoming(dataset, images):
    store = ImageStore(run_no=1, images=images)
    body = make_png(30, 30, color=(6, 6, 6))
    real = store._sync_run_progress
    fail = {"on": True}

    def flaky():
        if fail["on"]:
            raise RuntimeError("сбой после переименования")
        real()

    store._sync_run_progress = flaky
    with pytest.raises(RuntimeError):
        add(store, body, "https://cdn.example.com/a.png")
    assert images.count() == 0
    files = raw_files()
    assert len(files) == 1 and files[0].startswith(".incoming/")

    fail["on"] = False
    store.flush()  # повтор пачки: файл получает номер
    row = images.find_by_url("https://cdn.example.com/a.png")
    assert raw_files() == [f"{row['image_id']}.png"]


def test_video_is_numbered_and_same_bytes_share_file(dataset, db):
    from parser.videos import store_video

    root = config.data_dir()
    vid, sha = store_video(db, body=b"video-bytes-1", url="https://cdn.example.com/a.mp4",
                           page_url="https://example.com/v", content_type="video/mp4", run_id=None)
    again, _ = store_video(db, body=b"video-bytes-1", url="https://cdn.example.com/b.mp4",
                           page_url="https://example.com/v", content_type="video/mp4", run_id=None)
    paths = {r["video_id"]: r["path"] for r in db.query_all("SELECT video_id, path FROM videos")}
    assert paths[vid] == os.path.join("collector", "videos", f"{vid}.mp4") == paths[again]
    folder = os.path.join(root, "collector", "videos")
    assert sorted(os.listdir(folder)) == [".incoming", f"{vid}.mp4"]
    assert os.listdir(os.path.join(folder, ".incoming")) == []
