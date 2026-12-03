"""renumber-files: старые raw_all/ab/cd/<sha256> → raw_all/<image_id> (D-096)."""

from __future__ import annotations

import hashlib
import os

import pytest
from conftest import make_png

from parser import config
from parser.analysis_db import initialize_analysis_database
from parser.renumber import Busy, run_renumber


def _legacy(db, image_id: int, body: bytes, url: str, *, status="downloaded", dup_of=None, write=True) -> str:
    sha = hashlib.sha256(body).hexdigest()
    rel = os.path.join("collector", "raw_all", sha[:2], sha[2:4], f"{sha}.png")
    if write:
        full = os.path.join(config.data_dir(), rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as fh:
            fh.write(body)
    db.execute("INSERT OR IGNORE INTO runs (run_id, status, started_at) VALUES (1, 'done', 'x')")
    db.execute(
        "INSERT INTO images (image_id, run_id, source_url, source_url_key, page_url, path, sha256, "
        "download_status, duplicate_of, created_at, updated_at) VALUES (?, 1, ?, ?, 'https://e.test/p', ?, ?, ?, ?, 'x', 'x')",
        (image_id, url, url, rel, sha, status, dup_of))
    db.execute("INSERT OR IGNORE INTO image_files (sha256, path, first_seen_at) VALUES (?, ?, 'x')", (sha, rel))
    return sha


@pytest.fixture
def legacy(db):
    a = _legacy(db, 5, make_png(30, 30, color=(1, 2, 3)), "https://cdn.test/a.png")
    _legacy(db, 9, make_png(30, 30, color=(1, 2, 3)), "https://cdn.test/a-copy.png", status="duplicate", dup_of=5)
    b = _legacy(db, 7, make_png(31, 30, color=(4, 5, 6)), "https://cdn.test/b.png")
    _legacy(db, 8, make_png(32, 30, color=(7, 8, 9)), "https://cdn.test/lost.png", write=False)
    adb = initialize_analysis_database()
    for sha, iid in ((a, 5), (b, 7)):
        adb.execute("INSERT INTO analysis_images (sha256, image_id, path) VALUES (?, ?, ?)",
                    (sha, iid, db.query_one("SELECT path FROM image_files WHERE sha256 = ?", (sha,))["path"]))
    adb.close()
    return {"a": a, "b": b}


def _raw() -> list[str]:
    root = config.raw_all_dir()
    return sorted(os.path.relpath(os.path.join(b, n), root) for b, _d, ns in os.walk(root) for n in ns)


def test_dry_run_changes_nothing(db, legacy):
    before = _raw()
    report = run_renumber(apply=False)
    assert report.images_todo == 2 and len(report.missing) == 1 and report.images_moved == 0
    assert _raw() == before


def test_apply_moves_files_and_paths_in_both_databases(db, legacy):
    report = run_renumber(apply=True)
    assert report.images_moved == 2 and report.missing and report.dirs_removed >= 4
    assert _raw() == ["5.png", "7.png"]
    assert sorted(os.listdir(config.raw_all_dir())) == ["5.png", "7.png"]  # пустых ab/cd не осталось
    rows = {r["image_id"]: r["path"] for r in db.query_all("SELECT image_id, path FROM images")}
    assert rows[5] == rows[9] == os.path.join("collector", "raw_all", "5.png")  # и у дубля
    assert rows[7] == os.path.join("collector", "raw_all", "7.png")
    assert db.query_one("SELECT path FROM image_files WHERE sha256 = ?", (legacy["a"],))["path"] == rows[5]
    adb = initialize_analysis_database()
    try:
        assert adb.query_one("SELECT path FROM analysis_images WHERE sha256 = ?", (legacy["b"],))["path"] == rows[7]
    finally:
        adb.close()
    assert report.backups  # копии баз до изменений

    again = run_renumber(apply=True)  # повторно — ничего не делает
    assert again.images_moved == 0 and again.images_done == 2 and not again.backups


def test_interrupted_move_is_finished_by_rerun(db, legacy):
    """Обрыв между переносом файла и записью в базу: повтор находит файл по sha256."""
    old = db.query_one("SELECT path FROM image_files WHERE sha256 = ?", (legacy["a"],))["path"]
    os.replace(os.path.join(config.data_dir(), old), os.path.join(config.raw_all_dir(), "5.png"))
    report = run_renumber(apply=True)
    assert report.images_moved == 2
    assert db.query_one("SELECT path FROM images WHERE image_id = 5")["path"].endswith("raw_all/5.png")
    assert _raw() == ["5.png", "7.png"]


def test_refuses_while_collecting(db, legacy, monkeypatch):
    import parser.locks as locks

    monkeypatch.setattr(locks, "any_collecting", lambda: True)
    with pytest.raises(Busy):
        run_renumber(apply=True)
