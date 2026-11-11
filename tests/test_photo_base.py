"""Общая база фото (вкладка «База фото»): каждая собранная картинка и что о ней знает анализ."""

from __future__ import annotations

from parser.analysis import photo_base
from parser.analysis_db import initialize_analysis_database
from parser.db import initialize_database


def _world(tmp_path):
    cdb_path = str(tmp_path / "database.sqlite")
    cdb = initialize_database(cdb_path)
    with cdb.transaction():
        for i, (sha, status) in enumerate((("good", "downloaded"), ("empty", "downloaded"), ("new", "downloaded"),
                                           (None, "failed"), ("small", "downloaded")), 1):
            cdb.execute("INSERT INTO images (image_id, source_url, source_url_key, page_url, page_title, page_domain, "
                        "domain, sha256, download_status, width, height, discovered_at, created_at, updated_at) "
                        "VALUES (?, ?, ?, 'https://a.ru/p', 'Страница', 'a.ru', 'a.ru', ?, ?, 640, 480, 'x', 'x', 'x')",
                        (i, f"https://a.ru/{i}.jpg", f"k{i}", sha, status))
    cdb.close()
    adb = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    with adb.transaction():
        adb.execute("INSERT INTO analysis_images (sha256, image_id, status) VALUES ('good', 1, 'done')")
        adb.execute("INSERT INTO analysis_images (sha256, image_id, status, reject_reason) VALUES ('empty', 2, 'rejected', 'no_face')")
        adb.execute("INSERT INTO analysis_images (sha256, image_id, status, reject_reason) VALUES ('small', 5, 'rejected', 'too_small')")
        for fid, reason in ((1, None), (2, "pose_not_frontal"), (3, "low_confidence")):
            adb.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, reject_reason, created_at) "
                        "VALUES (?, 'good', 0, 0, 9, 9, ?, 0)", (fid, reason))
        adb.execute("INSERT INTO face_pose_decision (face_id, filter_version, cone, decision, computed_at) "
                    "VALUES (1, 'v', 7.5, 'keep', 0)")
    return adb, cdb_path


def test_every_collected_image_with_what_analysis_knows(tmp_path):
    adb, cdb_path = _world(tmp_path)
    res = photo_base.rows(adb, cdb_path)
    by_id = {r["image_id"]: r for r in res["items"]}
    assert [r["image_id"] for r in res["items"]] == [5, 4, 3, 2, 1]  # новые сверху, все строки сбора
    assert by_id[1]["faces"] == 2 and by_id[1]["good"] == 1 and by_id[1]["best_cone"] == 7.5  # ложное лицо — не лицо
    assert by_id[1]["analysis"] == "лиц 2, годных 1"
    assert by_id[2]["analysis"] == "лиц нет" and by_id[3]["analysis"] == "ещё не в анализе"
    assert by_id[4]["analysis"] == "не скачано" and by_id[5]["analysis"] == "слишком мелкая картинка"
    assert res["counts"] == {"all": 5, "good": 1, "faces": 1, "no_face": 1, "pending": 1, "skipped": 2}
    assert [r["image_id"] for r in photo_base.rows(adb, cdb_path, kind="skipped")["items"]] == [5, 4]
    page = photo_base.rows(adb, cdb_path, limit=2)
    rest = photo_base.rows(adb, cdb_path, after=page["next"], limit=10)
    assert [r["image_id"] for r in page["items"] + rest["items"]] == [5, 4, 3, 2, 1]
    text = b"".join(photo_base.table_csv(adb, cdb_path)).decode("utf-8-sig").splitlines()
    assert text[0].startswith("фото №;сайт;страница") and len(text) == 6
    assert text[-1].split(";")[13] == "лиц 2, годных 1"
    adb.close()


def test_one_photo_by_number_and_no_excel_copy(tmp_path, monkeypatch):
    """Окно фото по ссылке с главной: одна строка по номеру; в Excel/ — только домены, базы фото там нет."""
    from types import SimpleNamespace

    from parser.dashboard import review_api

    monkeypatch.setenv("PHOTO_PARSER_EXCEL_DIR", str(tmp_path / "Excel"))
    adb, cdb_path = _world(tmp_path)
    assert [r["image_id"] for r in photo_base.rows(adb, cdb_path, image_id=2)["items"]] == [2]
    ctx = SimpleNamespace(analysis_path=adb.path, db_path=cdb_path, data_dir=str(tmp_path))
    status, out = review_api.handle_get("/api/review/photos", {"image": ["1"], "limit": ["1"]}, ctx)
    assert status == 200 and [r["image_id"] for r in out["items"]] == [1] and out["items"][0]["a_status"] == "done"
    assert "file" not in out and not hasattr(photo_base, "write_file") and not hasattr(review_api, "photos_xlsx")
    assert not (tmp_path / "Excel").exists()
    adb.close()


def test_delete_no_face_moves_files_to_quarantine(tmp_path, monkeypatch):
    """«Лиц нет» → «Удалить выбранные»: файл — в карантин collector/deleted/, строка — deleted."""
    import json
    import os
    import sqlite3
    from types import SimpleNamespace

    from parser.dashboard import review_api

    adb, cdb_path = _world(tmp_path)
    data = tmp_path / "data"
    monkeypatch.setenv("PHOTO_PARSER_DATA_DIR", str(data))
    files = {i: f"collector/raw_all/x/{i}.jpg" for i in (1, 2)}
    con = sqlite3.connect(cdb_path)
    for i, rel in files.items():
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).write_bytes(b"img")
        con.execute("UPDATE images SET path = ? WHERE image_id = ?", (rel, i))
    con.commit()
    con.close()
    ctx = SimpleNamespace(analysis_path=adb.path, db_path=cdb_path, data_dir=str(data))
    headers = {"X-Photo-Parser": "1"}
    # №1 — с лицами: не трогается; №2 — «лиц нет»: уходит
    status, out = review_api.handle_post("/api/review/photos/delete", {"image_ids": [1, 2]}, headers, ctx)
    assert status == 200 and out["deleted"] == 1 and out["files"] == 1 and out["skipped"] == 1
    assert (data / files[1]).exists() and not (data / files[2]).exists()
    moved = os.path.join(out["quarantine"], files[2])
    assert os.path.isfile(moved)
    manifest = json.load(open(os.path.join(out["quarantine"], "manifest.json"), encoding="utf-8"))
    assert manifest["files"][0]["images"][0]["image_id"] == 2
    con = sqlite3.connect(cdb_path)
    assert con.execute("SELECT download_status FROM images WHERE image_id = 2").fetchone()[0] == "deleted"
    assert con.execute("SELECT download_status FROM images WHERE image_id = 1").fetchone()[0] == "downloaded"
    con.close()
    # без заголовка записи — отказ
    assert review_api.handle_post("/api/review/photos/delete", {"image_ids": [2]}, {}, ctx)[0] == 403
    adb.close()
