"""Общая база фото (вкладка «Фото» → «Таблица»): каждая собранная картинка и что о ней знает анализ."""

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


def test_excel_copy_is_rewritten_only_when_needed(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from parser import domains_file
    from parser.dashboard import review_api

    monkeypatch.setenv("PHOTO_PARSER_EXCEL_DIR", str(tmp_path / "Excel"))
    adb, cdb_path = _world(tmp_path)
    path = photo_base.file_path()
    assert path == str(tmp_path / "Excel" / "photos.xlsx")
    res = photo_base.write_file(adb, cdb_path)
    assert res["changed"] and res["rows"] == 5
    sheet = domains_file.read(path)[0]
    texts = [t for _, t in sheet]
    assert texts[:len(photo_base.HEAD)] == photo_base.HEAD  # заголовок, затем строки
    assert {f"https://a.ru/{i}.jpg" for i in range(1, 6)} <= set(texts)
    assert not photo_base.write_file(adb, cdb_path)["changed"]  # ничего не поменялось — не трогаем
    os.utime(path, (1, 1))  # файл тронули руками — переписать как в базе
    assert photo_base.write_file(adb, cdb_path)["changed"]
    adb.execute("UPDATE analysis_images SET status = 'pending' WHERE sha256 = 'empty'")
    assert photo_base.write_file(adb, cdb_path)["changed"]  # база поменялась
    # дашборд: та же таблица файлом и путь к копии
    ctx = SimpleNamespace(analysis_path=adb.path, db_path=cdb_path, data_dir=str(tmp_path))
    body = review_api.photos_xlsx({"kind": ["good"]}, ctx)
    assert body[:2] == b"PK"
    status, out = review_api.handle_get("/api/review/photos", {}, ctx)
    assert status == 200 and out["file"]["path"] == path and out["file"]["updated_at"]
    adb.close()
