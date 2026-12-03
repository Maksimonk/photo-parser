"""Выгрузка в zip (``scraper export --zip``): состав, столбцы, фильтры, ручные метки, манифест."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import zipfile

import cv2
import numpy as np
import pytest

from parser.analysis import export_zip as ez
from parser.analysis.config import AnalysisConfig
from parser.analysis_db import initialize_analysis_database
from parser.db import initialize_database

QUIET = {"log": lambda _m: None}


@pytest.fixture
def world(tmp_path):
    data = tmp_path / "data"
    raw = data / "collector" / "raw_all"
    raw.mkdir(parents=True)
    adb_path, cdb_path = str(tmp_path / "analysis.sqlite"), str(tmp_path / "database.sqlite")
    adb, cdb = initialize_analysis_database(adb_path), initialize_database(cdb_path)
    rng = np.random.default_rng(0)
    for i, (sha, page) in enumerate((("s1", "https://a.ru/p1"), ("s2", "https://www.b.com/p2")), start=1):
        img = (rng.random((400, 600, 3)) * 255).astype(np.uint8)
        rel = f"collector/raw_all/{sha}.jpg"
        cv2.imwrite(str(data / rel), img)
        with adb.transaction():
            adb.execute("INSERT INTO analysis_images (sha256, image_id, path, width, height, status) "
                        "VALUES (?, ?, ?, 600, 400, 'done')", (sha, i, rel))
        with cdb.transaction():
            cdb.execute(
                "INSERT INTO images (image_id, source_url, source_url_key, page_url, page_title, domain, "
                "path, sha256, download_status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'downloaded', 'x', 'x')",
                (i, f"{page}/img.jpg", f"{page}/img.jpg", page, f"Страница {i}",
                 page.split("/")[2], rel, sha))
            cdb.execute("INSERT INTO image_occurrences (image_id, page_key, page_url, first_seen_at) "
                        "VALUES (?, ?, ?, 1.0)", (i, f"k{i}", page))
            if i == 1:  # тот же снимок ещё на одной странице
                cdb.execute("INSERT INTO image_occurrences (image_id, page_key, page_url, first_seen_at) "
                            "VALUES (1, 'k-extra', 'https://a.ru/other', 2.0)")
    with adb.transaction():
        faces = ((1, "s1", None, 1, 0.9), (2, "s1", None, 2, 0.4), (3, "s2", None, 1, 0.8),
                 (4, "s2", "too_small", None, 0.2), (5, "s2", "low_confidence", None, 0.1))
        for fid, sha, reject, person, quality in faces:
            adb.execute("INSERT INTO faces (face_id, sha256, image_id, x, y, w, h, det_score, detector, "
                        "reject_reason, created_at) VALUES (?, ?, 1, 200, 100, 80, 100, 0.95, 'scrfd', ?, 0)",
                        (fid, sha, reject))
            adb.execute("INSERT INTO face_quality (face_id, total, sharpness) VALUES (?, ?, 10.5)", (fid, quality))
            if person:
                adb.execute("INSERT OR IGNORE INTO persons (person_id, n_faces) VALUES (?, 0)", (person,))
                adb.execute("INSERT INTO face_person (face_id, person_id, is_best) VALUES (?, ?, ?)",
                            (fid, person, int(fid == 1)))
        contrib = json.dumps([{"model": "fairface", "version": "ff-1", "value": "female", "confidence": 0.8},
                              {"model": "clip_b16", "version": "clip-2", "value": "male", "confidence": 0.6}])
        for fid in (1, 2, 3, 4):
            adb.execute("INSERT INTO face_attribute_ensemble (face_id, attribute, value, confidence, agreement_score, "
                        "n_models, contributing_models_json, rule_version, computed_at) "
                        "VALUES (?, 'gender', 'female', 0.7, 0.5, 2, ?, 'rules-v9', 0)", (fid, contrib))
            adb.execute("INSERT INTO face_attribute_ensemble (face_id, attribute, value, value_num, confidence, "
                        "computed_at) VALUES (?, 'age_estimate', NULL, 31.5, 0.6, 0)", (fid,))
            adb.execute("INSERT INTO face_attribute_ensemble (face_id, attribute, value, confidence, computed_at) "
                        "VALUES (?, 'skin_tone', 'type_3', 0.6, 0)", (fid,))
        # лицо 1: метка «male» заменила «female»; лицо 2: метку сняли (значение NULL)
        adb.execute("INSERT INTO manual_labels (id, face_id, attribute, value, reviewer, created_at, superseded_by) "
                    "VALUES (1, 1, 'gender', 'female', 'anna', 100, 2)")
        adb.execute("INSERT INTO manual_labels (id, face_id, attribute, value, reviewer, created_at) "
                    "VALUES (2, 1, 'gender', 'male', 'anna', 200)")
        adb.execute("INSERT INTO manual_labels (id, face_id, attribute, value, reviewer, created_at, superseded_by) "
                    "VALUES (3, 2, 'gender', 'male', 'anna', 100, 4)")
        adb.execute("INSERT INTO manual_labels (id, face_id, attribute, value, reviewer, created_at, note) "
                    "VALUES (4, 2, 'gender', NULL, 'anna', 300, 'undo')")
        adb.execute("INSERT INTO review_flags (face_id, attribute_or_check, reason, created_at) "
                    "VALUES (3, 'gender', 'спор моделей', 0)")
        # лицо 2 убрано как дубль
        adb.execute("INSERT INTO face_dup_face_decisions (face_id, group_key, decision, source, reviewer, created_at) "
                    "VALUES (2, 1, 'drop', 'manual', 'anna', 50)")
    adb.close()
    cdb.close()
    yield {"analysis": adb_path, "collector": cdb_path, "data": str(data), "out": str(tmp_path / "export")}


def _run(world, **kw) -> tuple[dict, zipfile.ZipFile]:
    filters = kw.pop("filters", ez.ExportFilters())
    result = ez.export_zip(AnalysisConfig(), filters=filters, out_dir=world["out"], analysis_db=world["analysis"],
                           collector_db=world["collector"], data_dir=world["data"], **kw, **QUIET)
    return result, zipfile.ZipFile(result["path"])


def _csv(zf: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    text = zf.read(name).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def test_archive_contents_columns_and_manual_precedence(world):
    result, zf = _run(world)
    names = set(zf.namelist())
    assert {"faces.csv", "attributes.csv", "attributes.jsonl", "labels_history.csv", "images.csv",
            "dup_decisions.csv", "manifest.json", "LICENSES.md"} <= names
    assert {"faces/a.ru/p1_1.jpg", "faces/a.ru/p2_2.jpg", "faces/b.com/p1_3.jpg", "faces/b.com/noperson_4.jpg"} <= names
    assert not any("_5.jpg" in n for n in names)  # ложное срабатывание — не лицо
    assert zf.getinfo("faces/a.ru/p1_1.jpg").compress_type == zipfile.ZIP_STORED
    assert zf.getinfo("faces.csv").compress_type == zipfile.ZIP_DEFLATED
    crop = cv2.imdecode(np.frombuffer(zf.read("faces/a.ru/p1_1.jpg"), np.uint8), cv2.IMREAD_COLOR)
    assert crop is not None and crop.shape[0] > 100
    faces = {int(r["face_id"]): r for r in _csv(zf, "faces.csv")}
    assert set(faces) == {1, 2, 3, 4}
    f1, f2, f3 = faces[1], faces[2], faces[3]
    assert f1["source_url"] == "https://a.ru/p1/img.jpg" and f1["page_title"] == "Страница 1" and f1["domain"] == "a.ru"
    assert f1["gender"] == "male" and f1["gender__source"] == "manual" and f1["gender__confidence"] == "1.0"
    assert f2["gender"] == "female" and f2["gender__source"] == "model"  # метку сняли — снова модели
    assert f1["age_estimate"] == "31.5" and f1["quality_total"] == "0.9" and f1["is_best"] == "1"
    assert f2["excluded"] == "1" and f2["accepted"] == "0" and f1["accepted"] == "1"
    assert f3["open_flags"] == "1" and faces[4]["accepted"] == "0" and faces[4]["person_id"] == ""
    assert "skin_tone" not in f1  # чувствительное — только по --include-sensitive
    attrs = _csv(zf, "attributes.csv")
    g1 = next(r for r in attrs if r["face_id"] == "1" and r["attribute"] == "gender")
    assert g1["source"] == "manual" and g1["manual_reviewer"] == "anna" and g1["model_value"] == "female"
    models = json.loads(g1["contributing_models"])
    assert [(m["model"], m["version"]) for m in models] == [("fairface", "ff-1"), ("clip_b16", "clip-2")]
    jsonl = [json.loads(line) for line in zf.read("attributes.jsonl").decode().splitlines()]
    assert len(jsonl) == len(attrs) and not any(r["attribute"] == "skin_tone" for r in jsonl)
    history = _csv(zf, "labels_history.csv")
    assert [(r["id"], r["current"], r["removed"]) for r in history] == [
        ("1", "0", "0"), ("2", "1", "0"), ("3", "0", "0"), ("4", "1", "1")]
    images = _csv(zf, "images.csv")
    s1 = [r for r in images if r["sha256"] == "s1"]
    assert {r["kind"] for r in s1} == {"image", "occurrence"}
    assert {r["page_url"] for r in s1} == {"https://a.ru/p1", "https://a.ru/other"}
    decisions = _csv(zf, "dup_decisions.csv")
    assert [(r["kind"], r["face_id"], r["decision"]) for r in decisions] == [("face", "2", "drop")]
    assert result["faces"] == 4 and result["crops"] == 4


def test_manifest_hashes_and_metadata(world):
    result, zf = _run(world)
    manifest = json.loads(zf.read("manifest.json"))
    for name, meta in manifest["files"].items():
        data = zf.read(name)
        assert hashlib.sha256(data).hexdigest() == meta["sha256"] and len(data) == meta["bytes"]
    assert set(manifest["files"]) == set(zf.namelist()) - {"manifest.json"}
    assert manifest["row_counts"]["faces.csv"] == 4
    assert "010_dups_all" in manifest["migrations"]["analysis"] and manifest["migrations"]["collector"]
    assert manifest["crop"]["key"] and manifest["crop"]["code_version"] >= 4
    assert manifest["watermarks"]["max_face_id"] == 5 and manifest["watermarks"]["max_manual_label_id"] == 4
    assert manifest["rule_versions"] == ["rules-v9"] and "scrfd" in manifest["models"]
    assert manifest["sensitive_attributes"]["included"] is False
    assert "skin_tone" in manifest["sensitive_attributes"]["excluded"]
    assert "InsightFace" in zf.read("LICENSES.md").decode()
    # атомарно: .part не остаётся
    assert not [n for n in os.listdir(world["out"]) if n.endswith(".part")]


def test_filters(world):
    _, zf = _run(world, filters=ez.ExportFilters(accepted_only=True))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"1", "3"}
    _, zf = _run(world, filters=ez.ExportFilters(accepted_only=True, no_open_flags=True))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"1"}
    _, zf = _run(world, filters=ez.ExportFilters(verified_only=True))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"1", "2"}  # метка у 1, ручное решение у 2
    _, zf = _run(world, filters=ez.ExportFilters(domains=["www.b.com"]))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"3", "4"}
    _, zf = _run(world, filters=ez.ExportFilters(persons=[1]))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"1", "3"}
    _, zf = _run(world, filters=ez.ExportFilters(attributes=[("gender", "male")]))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"1"}
    _, zf = _run(world, filters=ez.ExportFilters(attributes=[("age_estimate", "31.5")], min_quality=0.5))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"1", "3"}
    with pytest.raises(ValueError):
        ez.parse_attribute_filters(["gender"])


def test_sensitive_originals_and_xlsx(world):
    _, zf = _run(world, filters=ez.ExportFilters(include_sensitive=True), include_originals=True, xlsx=True)
    faces = _csv(zf, "faces.csv")
    assert faces[0]["skin_tone"] == "type_3"
    assert {"originals/s1.jpg", "originals/s2.jpg", "faces.xlsx"} <= set(zf.namelist())
    manifest = json.loads(zf.read("manifest.json"))
    assert manifest["sensitive_attributes"]["included"] is True and manifest["sensitive_attributes"]["excluded"] == []
    assert "ВКЛЮЧЕНЫ" in zf.read("LICENSES.md").decode()


def test_cli_export_zip(world, monkeypatch):
    from parser.analysis import cli

    monkeypatch.setenv("PHOTO_PARSER_DATA_DIR", world["data"])
    lines: list[str] = []
    parser = cli.build_parser()
    args = parser.parse_args(["export", "--zip", "--out", world["out"], "--accepted-only", "--attribute",
                              "gender=female"])
    args.db = world["collector"]
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_DB", world["analysis"])
    assert cli.cmd_export(args, out=lines.append) == 0
    archives = [n for n in os.listdir(world["out"]) if n.endswith(".zip")]
    assert len(archives) == 1
    zf = zipfile.ZipFile(os.path.join(world["out"], archives[0]))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"3"}
    bad = parser.parse_args(["export", "--zip", "--attribute", "nonsense"])
    assert cli.cmd_export(bad, out=lines.append) == 2


def _make_cutout(world):
    """Снимок s2 — вырезанный портрет: PNG, слева (до x = 280, через лицо) прозрачный (фон удалён)."""
    from PIL import Image

    rgba = np.zeros((400, 600, 4), np.uint8)
    rgba[:, :, :3] = 200
    rgba[:, 280:, 3] = 255  # слева — альфа 0, под ней чёрное (как у mipt.ru); граница — через кадр лица
    rel = "collector/raw_all/s2.png"
    Image.fromarray(rgba, "RGBA").save(os.path.join(world["data"], rel))
    for path in (world["analysis"], world["collector"]):
        db = initialize_analysis_database(path) if path == world["analysis"] else initialize_database(path)
        table = "analysis_images" if path == world["analysis"] else "images"
        with db.transaction():
            db.execute(f"UPDATE {table} SET path = ? WHERE sha256 = 's2'", (rel,))
        db.close()


def test_cutouts_gray_fill_filter_and_keep_alpha(world):
    _make_cutout(world)
    _, zf = _run(world)
    rows = {r["face_id"]: r for r in _csv(zf, "faces.csv")}
    assert (rows["3"]["cutout"], rows["1"]["cutout"]) == ("1", "0")
    assert float(rows["3"]["alpha_share"]) == pytest.approx(280 / 600, abs=1e-3) and rows["1"]["alpha_share"] == "0.0"
    crop = cv2.imdecode(np.frombuffer(zf.read(rows["3"]["crop_file"]), np.uint8), cv2.IMREAD_COLOR)
    assert np.abs(crop[5, 5].astype(int) - 128).max() <= 3  # прозрачное — серое, не чёрное
    _, zf = _run(world, filters=ez.ExportFilters(cutouts="exclude"))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"1", "2"}
    _, zf = _run(world, filters=ez.ExportFilters(cutouts="only"))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"3", "4"}
    # --keep-alpha: кроп прозрачного снимка — PNG с альфой, обычного — JPEG как раньше
    result, zf = _run(world, keep_alpha=True)
    rows = {r["face_id"]: r for r in _csv(zf, "faces.csv")}
    assert rows["3"]["crop_file"].endswith(".png") and rows["1"]["crop_file"].endswith(".jpg")
    png = cv2.imdecode(np.frombuffer(zf.read(rows["3"]["crop_file"]), np.uint8), cv2.IMREAD_UNCHANGED)
    assert png.shape[2] == 4 and png[5, 5, 3] == 0 and set(np.unique(png[:, :, 3])) == {0, 255}
    assert result["manifest"]["crop"]["keep_alpha"] is True
    assert ez.export_zip(AnalysisConfig(), filters=ez.ExportFilters(cutouts="maybe"), out_dir=world["out"],
                         analysis_db=world["analysis"], **QUIET)["error"].startswith("--cutouts")


def test_pose_columns_and_angle_filters(world):
    db = initialize_analysis_database(world["analysis"])
    with db.transaction():
        for fid, cone in ((1, 5.0), (3, 13.0)):
            db.execute("INSERT INTO face_pose_decision (face_id, filter_version, used, fallback, yaw, pitch, roll, cone, "
                       "decision, computed_at) VALUES (?, 'v', 'ens', 0, ?, 0, 1, ?, 'keep', 0)", (fid, cone, cone))
    db.close()
    _, zf = _run(world)
    rows = {r["face_id"]: r for r in _csv(zf, "faces.csv")}
    assert rows["1"]["pose_cone"] == "5.0" and rows["1"]["pose_decision"] == "keep" and rows["4"]["pose_cone"] == ""
    _, zf = _run(world, filters=ez.ExportFilters(max_cone=12.0))  # строже 15°: только самые прямые
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"1"}
    _, zf = _run(world, filters=ez.ExportFilters(max_cone=12.0, accepted_only=True))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"1"}
    _, zf = _run(world, filters=ez.ExportFilters(face_ids=[3, 4]))  # вкладка «Найдено»: ровно эти лица
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"3", "4"}


def test_found_faces_export_keeps_any_section_with_originals(world):
    """«Выгрузить найденное» из любого раздела «Лиц» (D-084): ровно выбранные лица, даже ложные, и исходники."""
    _, zf = _run(world, filters=ez.ExportFilters(face_ids=[4, 5]), include_originals=True)
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"4", "5"}  # 5 — low_confidence, но выбран человеком
    assert [n for n in zf.namelist() if n.startswith("originals/")] == ["originals/s2.jpg"]
    _, zf = _run(world)  # без списка ложные лица по-прежнему не выгружаются
    assert "5" not in {r["face_id"] for r in _csv(zf, "faces.csv")}


def test_passport_background_version_next_to_crops(world, monkeypatch):
    """Белый фон (D-091, D-093): в архиве faces/, faces_bg/ и faces_mask/ с теми же именами (PNG без потерь),
    замеры и движок — в faces.csv; ключ сервиса — не в выгрузке."""
    import cv2

    from parser.analysis import background as bgm

    class Fake:
        def person(self, bgr):
            m = np.zeros(bgr.shape[:2], np.float32)
            m[bgr.shape[0] // 4:, bgr.shape[1] // 4: 3 * bgr.shape[1] // 4] = 1
            return m

        def face_points(self, bgr):
            return None

    monkeypatch.setenv("PHOTO_PARSER_FACE_BG", "1")
    monkeypatch.setenv("PHOTO_PARSER_BGREMOVE_KEY", "secret-key-1")
    monkeypatch.setattr(bgm.Tools, "get", classmethod(lambda cls, log=None, **kw: Fake()))
    monkeypatch.setattr(bgm, "cutter_for", lambda s, log=None: None)
    result, zf = _run(world, filters=ez.ExportFilters(face_ids=[1, 3]))
    names = zf.namelist()
    plain = sorted(n[len("faces/"):].rsplit(".", 1)[0] for n in names if n.startswith("faces/") and n.endswith(".jpg"))
    with_bg = sorted(n[len("faces_bg/"):].rsplit(".", 1)[0] for n in names if n.startswith("faces_bg/"))
    masks = sorted(n[len("faces_mask/"):].rsplit(".", 1)[0] for n in names if n.startswith("faces_mask/"))
    assert plain and plain == with_bg == masks and result["counts"]["faces_bg/"] == 2
    assert all(n.endswith(".png") for n in names if n.startswith(("faces_bg/", "faces_mask/")))
    mask = cv2.imdecode(np.frombuffer(zf.read([n for n in names if n.startswith("faces_mask/")][0]), np.uint8),
                        cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(mask)) <= {0, 255}
    rows = {r["face_id"]: r for r in _csv(zf, "faces.csv")}
    assert rows["1"]["crop_bg_file"].startswith("faces_bg/") and float(rows["1"]["bg_light"]) > 99
    assert rows["1"]["crop_mask_file"].startswith("faces_mask/") and rows["1"]["bg_engine"].startswith("mediapipe")
    manifest = json.loads(zf.read("manifest.json"))
    assert manifest["passport_background"]["folder"] == "faces_bg/"
    assert manifest["passport_background"]["mask_folder"] == "faces_mask/"
    assert all(b"secret-key-1" not in zf.read(n) for n in names if n.endswith((".json", ".csv")))
