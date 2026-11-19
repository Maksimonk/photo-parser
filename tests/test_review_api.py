"""API раздела «Разметка»: чтение, запись только с заголовком, ошибки — 400."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from parser.analysis import multimodel as mm
from parser.analysis.taxonomy import EnsembleRules
from parser.analysis.zoo.base import Prediction
from parser.analysis_db import initialize_analysis_database
from parser.dashboard import review_api


@pytest.fixture
def ctx(tmp_path):
    path = str(tmp_path / "analysis.sqlite")
    db = initialize_analysis_database(path)
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, created_at) VALUES (1, 's', 0, 0, 9, 9, 0)")
        mm.store_predictions(db, 1, "clip", "v1", [Prediction.categorical("glasses", {"sunglasses": .9, "none": .1})], 0)
        mm.store_predictions(db, 1, "parsing", "v1", [Prediction.categorical("glasses", {"none": .9, "sunglasses": .1})], 0)
        mm.recompute_ensemble(db, 1, EnsembleRules(), time.time())
    db.close()
    return SimpleNamespace(analysis_path=path, db_path=str(tmp_path / "none.sqlite"), data_dir=str(tmp_path))


def test_summary_faces_flags(ctx):
    status, summary = review_api.handle_get("/api/review/summary", {}, ctx)
    assert status == 200 and summary["open_flags"] == 1
    assert any(a["name"] == "glasses" and a["hotkeys"]["3"] == "sunglasses" for a in summary["attributes"])
    status, faces = review_api.handle_get("/api/review/faces", {"attribute": ["glasses"]}, ctx)
    assert status == 200 and faces["items"][0]["value"] == "unable_to_identify"
    status, flags = review_api.handle_get("/api/review/flags", {}, ctx)
    assert flags["items"][0]["details"]["text"].startswith("clip: sunglasses 0.90")


def test_write_requires_header_and_valid_values(ctx):
    body = {"face_id": 1, "attribute": "glasses", "value": "eyeglasses"}
    assert review_api.handle_post("/api/review/label", body, {}, ctx)[0] == 403
    headers = {"X-Photo-Parser": "1", "Cookie": "reviewer=Максим"}
    status, out = review_api.handle_post("/api/review/label", body, headers, ctx)
    assert status == 200 and out["value"] == "eyeglasses"
    assert review_api.handle_get("/api/review/summary", {}, ctx)[1]["open_flags"] == 0
    bad = review_api.handle_post("/api/review/label", {**body, "value": "monocle"}, headers, ctx)
    assert bad[0] == 400
    status, out = review_api.handle_post("/api/review/undo", {"face_id": 1, "attribute": "glasses"}, headers, ctx)
    assert status == 200 and out["undone"]
    db = initialize_analysis_database(ctx.analysis_path)
    try:
        assert db.query_one("SELECT reviewer FROM manual_labels ORDER BY id LIMIT 1")["reviewer"] == "Максим"
    finally:
        db.close()


def test_unknown_routes_are_not_ours(ctx):
    assert review_api.handle_get("/api/images", {}, ctx) is None
    assert review_api.handle_get("/api/review/nope", {}, ctx)[0] == 404


def test_original_is_served_by_sha_and_only_inside_dataset(ctx, tmp_path):
    import hashlib

    sha_ok, sha_out = hashlib.sha256(b"a").hexdigest(), hashlib.sha256(b"b").hexdigest()
    (tmp_path / "frames").mkdir()
    (tmp_path / "frames" / "f.jpg").write_bytes(b"jpegbytes")
    db = initialize_analysis_database(ctx.analysis_path)
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, path, status) VALUES (?, 'frames/f.jpg', 'done')", (sha_ok,))
        db.execute("INSERT INTO analysis_images (sha256, path, status) VALUES (?, '../../etc/passwd', 'done')", (sha_out,))
    db.close()
    assert review_api.original_image(sha_ok, ctx) == ("image/jpeg", b"jpegbytes")
    assert review_api.original_image(sha_out, ctx) is None  # путь вне датасета
    assert review_api.original_image("../x", ctx) is None


def test_thumbnail_of_fresh_download_comes_from_collector(ctx, tmp_path):
    """Свежескачанное анализ ещё не видел: миниатюра «Последних фото» — по файлу из базы сбора."""
    import hashlib
    import io

    from PIL import Image

    from parser.db import initialize_database

    (tmp_path / "collector").mkdir()
    Image.new("RGB", (800, 600), (200, 50, 50)).save(tmp_path / "collector" / "new.jpg")
    sha = hashlib.sha256(b"fresh").hexdigest()
    ctx.db_path = str(tmp_path / "database.sqlite")
    cdb = initialize_database(ctx.db_path)
    with cdb.transaction():
        cdb.execute("INSERT INTO images (image_id, source_url, source_url_key, path, sha256, download_status, "
                    "created_at, updated_at) VALUES (1, 'https://a.ru/i.jpg', 'k', 'collector/new.jpg', ?, "
                    "'downloaded', 'x', 'x')", (sha,))
    cdb.close()
    body = review_api.image_thumbnail(sha, ctx)
    assert body is not None and body[:2] == b"\xff\xd8"  # JPEG
    assert Image.open(io.BytesIO(body)).size == (320, 240)
    assert review_api.image_thumbnail(hashlib.sha256(b"none").hexdigest(), ctx) is None


def test_search_route_and_export_guards(ctx):
    status, res = review_api.handle_get("/api/review/search", {}, ctx)
    assert status == 200 and [i["face_id"] for i in res["items"]] == [1] and res["settings"]["max_cone"] == 15.0
    # строже 15°: у лица нет оценки позы — не берём
    assert review_api.handle_get("/api/review/search", {"max_cone": ["12"]}, ctx)[1]["total"] == 0
    assert review_api.handle_get("/api/review/search", {"status": ["nope"]}, ctx)[0] == 400
    body = {"params": {"max_cone": "12"}}
    assert review_api.handle_post("/api/review/search/export", body, {}, ctx)[0] == 403
    status, out = review_api.handle_post("/api/review/search/export", body, {"X-Photo-Parser": "1"}, ctx)
    assert status == 400 and "ничего не найдено" in out["error"]
    assert review_api.export_file("../../etc/passwd") is None
    assert review_api.export_file("faces-export-20260101-000000.zip") is None  # нет такого файла


def test_summary_counts_found_faces(ctx):
    assert review_api.handle_get("/api/review/summary", {}, ctx)[1]["found"] == 1
    assert b"".join(review_api.search_csv({}, ctx)).decode("utf-8-sig").count("\n") == 2


def test_get_routes_open_the_database_read_only(ctx, monkeypatch):
    """GET не пишет в analysis.sqlite (D-067): ни миграций, ни PRAGMA optimize — только mode=ro."""
    from parser.db.connection import Database

    opened = []
    real_init = Database.__init__

    def spy(self, path, **kw):
        opened.append(kw.get("read_only", False))
        real_init(self, path, **kw)

    monkeypatch.setattr(Database, "__init__", spy)
    import parser.analysis_db as adb

    monkeypatch.setattr(adb, "apply_migrations", lambda *a, **k: pytest.fail("миграции на GET"))
    for route in ("summary", "faces", "flags", "queue", "face/1", "pairs", "groups", "merge-candidates",
                  "models", "images", "search", "photos"):
        status, _ = review_api.handle_get(f"/api/review/{route}", {}, ctx)
        assert status == 200, route
    assert opened and all(opened), "GET открыл базу на запись"
