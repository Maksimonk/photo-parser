"""Хранение: заголовок страниц с utm-метками, номер файла после отката коммита, причина отказа
своего потока, проверка байтов вне общего замка, счётчик сохранённых без роста памяти."""

from __future__ import annotations

import os
import threading
import time

from conftest import make_png

from parser import config, imageinfo
from parser.storage import ImageStore, _SavedLog


def add(store, body, url, page="https://example.com/p"):
    return store.add(body=body, url=url, page_url=page, content_type="image/png", status=200)


def test_page_title_reaches_rows_of_page_with_utm(dataset, images):
    """В базе page_url без меток: заголовок, пришедший позже картинок, всё равно дописывается."""
    store = ImageStore(run_no=1, images=images)
    page = "https://news.example/a?utm_source=tg&utm_medium=social"
    add(store, make_png(30, 30, color=(5, 5, 5)), "https://news.example/i.png", page=page)
    store.set_page_title("Заголовок статьи", page_url=page)
    assert images.find_by_url("https://news.example/i.png")["page_title"] == "Заголовок статьи"


def test_numbered_file_left_by_rolled_back_commit_is_reused(dataset, images):
    """Питание пропало после переименования в <id>.png, но до коммита: номер выдаётся снова, файл тот
    же — берём его, а не пишем <id>_2.png (старый стал бы сиротой)."""
    body = make_png(30, 30, color=(7, 8, 9))
    os.makedirs(config.raw_all_dir(), exist_ok=True)
    with open(os.path.join(config.raw_all_dir(), "1.png"), "wb") as fh:
        fh.write(body)
    store = ImageStore(run_no=1, images=images)
    item = add(store, body, "https://cdn.example/x.png")
    row = images.find_by_url("https://cdn.example/x.png")
    assert int(row["image_id"]) == 1 and row["path"].endswith("raw_all/1.png")
    assert sorted(n for n in os.listdir(config.raw_all_dir()) if not n.startswith(".")) == ["1.png"]
    assert item.global_path.endswith("/1.png")


def test_numbered_file_with_other_bytes_is_kept(dataset, images):
    """Под номером лежат ЧУЖИЕ байты — не трогаем, пишем <id>_2 как раньше."""
    os.makedirs(config.raw_all_dir(), exist_ok=True)
    with open(os.path.join(config.raw_all_dir(), "1.png"), "wb") as fh:
        fh.write(make_png(31, 31, color=(1, 1, 1)))
    store = ImageStore(run_no=1, images=images)
    add(store, make_png(30, 30, color=(2, 2, 2)), "https://cdn.example/y.png")
    assert images.find_by_url("https://cdn.example/y.png")["path"].endswith("raw_all/1_2.png")


def test_last_reject_is_per_thread(dataset, images):
    store = ImageStore(run_no=1, images=images, min_side=32)
    seen = {}

    def tiny():
        add(store, make_png(8, 8), "https://cdn.example/tiny.png")
        time.sleep(0.2)
        seen["tiny"] = store.last_reject

    t = threading.Thread(target=tiny)
    t.start()
    time.sleep(0.05)
    add(store, make_png(40, 40, color=(3, 4, 5)), "https://cdn.example/ok.png")
    seen["ok"] = store.last_reject
    t.join()
    assert seen == {"tiny": "too_small", "ok": None}


def test_empty_and_svg_bodies_have_a_reason(dataset, images):
    store = ImageStore(run_no=1, images=images)
    assert add(store, b"", "https://cdn.example/e.png") is None and store.last_reject == "empty_body"
    store.add(body=b"<svg/>", url="https://cdn.example/v", page_url="https://example.com/p",
              content_type="image/svg+xml", status=200)
    assert store.last_reject == "svg"


def test_byte_checks_run_outside_the_store_lock(dataset, images, monkeypatch):
    """Два потока: проверка байтов (PIL) идёт одновременно, а не по очереди."""
    real = imageinfo.validate

    def slow(*a, **kw):
        time.sleep(0.4)
        return real(*a, **kw)

    monkeypatch.setattr(imageinfo, "validate", slow)
    store = ImageStore(run_no=1, images=images)
    threads = [threading.Thread(target=add, args=(store, make_png(30 + i, 30, color=(i, 9, 9)),
                                                  f"https://cdn.example/p{i}.png")) for i in range(3)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert time.monotonic() - t0 < 1.0  # по очереди было бы ≥ 1,2 с
    assert len(store.saved) == 3


def test_saved_log_counts_all_keeps_tail():
    log = _SavedLog(tail=3)
    for i in range(10):
        log.append(i)
    assert len(log) == 10 and list(log) == [7, 8, 9] and log[-1] == 9 and log


def test_phash_duplicates_skip_deleted_and_uniform_and_keep_largest(dataset, images):
    """Визуальные дубли (п.6): удалённые строки не становятся «оригиналом», однотонные 0…0/f…f не
    связываются, оригинал группы — самая крупная картинка, а не самый ранний image_id."""
    from parser.enrich import link_phash_duplicates

    store = ImageStore(run_no=1, images=images)
    sizes = {"small": (20, 20), "big": (60, 50), "gone": (90, 90), "z1": (30, 30), "z2": (31, 30),
             "f1": (32, 30), "f2": (33, 30)}
    ids = {}
    for i, (name, (w, h)) in enumerate(sizes.items()):
        add(store, make_png(w, h, color=(i * 20, 3, 4)), f"https://cdn.example/{name}.png")
        ids[name] = int(images.find_by_url(f"https://cdn.example/{name}.png")["image_id"])
    store.flush()
    same = "0f0f0f0f0f0f0f0f"
    for name in ("small", "big", "gone"):
        images.db.execute("UPDATE images SET phash = ? WHERE image_id = ?", (same, ids[name]))
    images.db.execute("UPDATE images SET download_status = 'deleted' WHERE image_id = ?", (ids["gone"],))
    images.db.execute("UPDATE images SET phash = '0000000000000000' WHERE image_id IN (?, ?)",
                      (ids["z1"], ids["z2"]))
    images.db.execute("UPDATE images SET phash = 'FFFFFFFFFFFFFFFF' WHERE image_id IN (?, ?)",
                      (ids["f1"], ids["f2"]))

    assert link_phash_duplicates(images, verbose=False) == 1
    small = images.db.query_one("SELECT * FROM images WHERE image_id = ?", (ids["small"],))
    assert int(small["duplicate_of"]) == ids["big"]          # крупнее, хотя image_id больше
    gone = images.db.query_one("SELECT * FROM images WHERE image_id = ?", (ids["gone"],))
    assert gone["duplicate_of"] is None and gone["download_status"] == "deleted"
    assert images.count("duplicate_of IS NOT NULL") == 1     # однотонные не тронуты

    # то же для поиска с допуском (max_distance > 0)
    images.db.execute("UPDATE images SET duplicate_of = NULL, download_status = 'downloaded' "
                      "WHERE image_id = ?", (ids["small"],))
    images.db.execute("UPDATE images SET phash = '0f0f0f0f0f0f0f0e' WHERE image_id = ?", (ids["small"],))
    assert link_phash_duplicates(images, max_distance=2, verbose=False) == 1
    small = images.db.query_one("SELECT * FROM images WHERE image_id = ?", (ids["small"],))
    assert int(small["duplicate_of"]) == ids["big"]
