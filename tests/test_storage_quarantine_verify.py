"""verify/sweep и карантин: файл, ушедший в карантин (строки deleted), — ожидаемое состояние.
verify не пишет «ЕСТЬ ПРОБЛЕМЫ», sweep --apply не стирает его запись в реестре, и после
restore-deleted следующая встреча тех же байтов не пишет вторую копию."""

from __future__ import annotations

import os

from conftest import make_png

from parser import config
from parser.analysis import photo_base
from parser.db import ImageRepository, initialize_database
from parser.maintenance import sweep, verify
from parser.storage import ImageStore


def _add(store, body, url):
    return store.add(body=body, url=url, page_url="https://example.com/p", content_type="image/png", status=200)


def test_quarantine_is_not_a_problem_and_sweep_keeps_registry(dataset):
    db = initialize_database()
    try:
        images = ImageRepository(db)
        store = ImageStore(run_no=1, images=images)
        body = make_png(40, 40, color=(9, 8, 7))
        item = _add(store, body, "https://cdn.example.com/q.png")
        _add(store, make_png(41, 40, color=(1, 1, 1)), "https://cdn.example.com/live.png")
        res = photo_base.quarantine_photos(db.path, [item.sha256], data_dir=config.data_dir(), now=1e9,
                                           tag="t", reason="лиц нет")
        assert res["files"] == 1 and not os.path.exists(item.global_path)
        # служебный файл Finder в raw_all — не сирота
        with open(os.path.join(config.raw_all_dir(), ".DS_Store"), "wb") as fh:
            fh.write(b"x")

        report = verify(db)
        assert report.ok, report.render()
        assert report.checks["в карантине (файл убран, строки deleted — это не ошибка)"] == 1

        swept = sweep(db, apply=True)
        assert swept.checks["реестр: файлы в карантине (не трогаю)"] == 1
        assert images.file_for_sha(item.sha256) is not None  # реестр помнит путь
        assert os.path.exists(os.path.join(config.raw_all_dir(), ".DS_Store"))

        back = photo_base.restore_deleted(res["quarantine"], db.path, data_dir=config.data_dir())
        assert back["files"] == 1 and os.path.isfile(item.global_path)
        # тот же файл новым адресом — дубль на место из реестра, второй копии нет
        again = ImageStore(run_no=2, images=images)
        _add(again, body, "https://other.example.com/same.png")
        row = images.find_by_url("https://other.example.com/same.png")
        assert row["download_status"] == "duplicate"
        names = [n for n in os.listdir(config.raw_all_dir()) if not n.startswith(".")]
        assert len(names) == 2
        assert verify(db).ok
    finally:
        db.close()


def test_registry_without_file_and_without_deleted_rows_is_still_a_problem(dataset):
    db = initialize_database()
    try:
        images = ImageRepository(db)
        store = ImageStore(run_no=1, images=images)
        item = _add(store, make_png(40, 40, color=(2, 3, 4)), "https://cdn.example.com/x.png")
        os.remove(item.global_path)  # пропал сам, строка всё ещё «скачано»
        assert not verify(db).ok
    finally:
        db.close()
