"""Чистка схем баз (D-067): автоархив старых ответов, миграции сбора 004+ и анализа 017+."""

from __future__ import annotations

import os
import re
from types import SimpleNamespace

import pytest

from parser.analysis_db import ANALYSIS_MIGRATIONS
from parser.db import Database, apply_migrations
from parser.db.migrations import MIGRATIONS

STAMP_RE = re.compile(r"^\d\d\.\d\d\.\d{4} \d\d:\d\d:\d\d UTC$")


def _objects(db: Database, kind: str) -> set[str]:
    return {r["name"] for r in db.query_all("SELECT name FROM sqlite_master WHERE type = ?", (kind,))}


def _version_of(chain, name: str) -> int:
    return next(m.version for m in chain if m.name == name)


# --- сбор 004 -----------------------------------------------------------------------------------


def test_collector_004_indexes_trigger_and_iso_times(tmp_path):
    path = str(tmp_path / "database.sqlite")
    db = Database(path)
    try:
        apply_migrations(db, upto=3)
        db.execute("INSERT INTO images (image_id, source_url, source_url_key, discovered_at, created_at, "
                   "updated_at) VALUES (1, 'https://a/1.jpg', 'a/1.jpg', 'x', 'x', '2026-10-11T21:12:24Z')")
        db.execute("INSERT INTO images (image_id, source_url, source_url_key, discovered_at, created_at, "
                   "updated_at) VALUES (2, 'https://a/2.jpg', 'a/2.jpg', 'x', 'x', '11.10.2026 21:12:24 UTC')")
        db.execute("INSERT INTO sites (domain, delay_s, updated_at) VALUES ('?', 1.0, 1), ('a', 1.0, 1)")
        applied = apply_migrations(db)
        assert applied[0] == "004_indexes_time_fix"
        times = {r["image_id"]: r["updated_at"] for r in db.query_all("SELECT image_id, updated_at FROM images")}
        assert times == {1: "11.10.2026 21:12:24 UTC", 2: "11.10.2026 21:12:24 UTC"}
        assert [r["domain"] for r in db.query_all("SELECT domain FROM sites")] == ["a"]
        assert {"idx_links_order", "idx_images_path"} <= _objects(db, "index")
        # триггер: обновление без updated_at — метка в формате кода, не ISO
        db.execute("UPDATE images SET http_status = 200 WHERE image_id = 2")
        stamp = db.query_one("SELECT updated_at FROM images WHERE image_id = 2")["updated_at"]
        assert STAMP_RE.match(stamp) and stamp != "11.10.2026 21:12:24 UTC"
        plan = " ".join(r[3] for r in db.query_all("EXPLAIN QUERY PLAN UPDATE images SET error = 'x' WHERE path = ?",
                                                   ("p",)))
        assert "idx_images_path" in plan
    finally:
        db.close()


# --- сбор 005 -----------------------------------------------------------------------------------


def test_collector_005_moves_response_details_to_metadata_and_drops_columns(tmp_path):
    import json

    db = Database(str(tmp_path / "database.sqlite"))
    try:
        apply_migrations(db, upto=4)
        db.execute("INSERT INTO runs (run_id, status, started_at) VALUES (1, 'finished', 'x')")
        db.execute("INSERT INTO images (image_id, source_url, source_url_key, page_url, domain, page_domain, "
                   "image_domain, color_mode, frame_count, etag, last_modified, frame_url, discovered_at, "
                   "created_at, updated_at, metadata_json) VALUES "
                   "(1, 'https://c/1.jpg', 'c/1.jpg', 'https://a/p', 'a', 'a', 'c', 'RGB', 1, '\"e1\"', 'Mon', "
                   "'https://a/f', 'x', 'x', 'x', '{\"page\": {\"k\": 1}}'), "
                   "(2, 'https://c/2.jpg', 'c/2.jpg', NULL, 'c', NULL, 'c', NULL, NULL, NULL, NULL, NULL, 'x', 'x', "
                   "'x', NULL)")
        assert apply_migrations(db, upto=5) == ["005_drop_dead_columns"]
        cols = {r["name"] for r in db.query_all("PRAGMA table_info(images)")}
        gone = {"page_domain", "image_domain", "frame_count", "discovered_at", "color_mode", "etag",
                "last_modified", "frame_url"}
        assert not gone & cols
        assert "metadata_json" not in {r["name"] for r in db.query_all("PRAGMA table_info(runs)")}
        assert "settings_json" not in {r["name"] for r in db.query_all("PRAGMA table_info(sites)")}
        meta = {r["image_id"]: r["metadata_json"] for r in db.query_all("SELECT image_id, metadata_json FROM images")}
        assert json.loads(meta[1]) == {"page": {"k": 1}, "color_mode": "RGB", "etag": '"e1"', "last_modified": "Mon",
                                       "frame_url": "https://a/f"}
        assert meta[2] is None  # нечего переносить — metadata_json не появляется
        assert db.query_one("SELECT COUNT(*) AS n FROM runs")["n"] == 1
        assert any(".pre-005." in n for n in os.listdir(tmp_path / "backups"))
    finally:
        db.close()


# --- анализ 017 ---------------------------------------------------------------------------------


def test_analysis_017_indexes_and_trigger(tmp_path):
    path = str(tmp_path / "analysis.sqlite")
    db = Database(path)
    try:
        apply_migrations(db, upto=16, migrations=ANALYSIS_MIGRATIONS)
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        db.execute("INSERT INTO faces (face_id, sha256, created_at) VALUES (1, 's', 0)")
        db.execute("INSERT INTO image_analysis (image_id, created_at, updated_at) VALUES (1, 'x', '2026-10-11T21:12:24Z')")
        applied = apply_migrations(db, upto=_version_of(ANALYSIS_MIGRATIONS, "017_indexes_time_fix"),
                                   migrations=ANALYSIS_MIGRATIONS)
        assert applied == ["017_indexes_time_fix"]
        indexes = _objects(db, "index")
        assert {"idx_faces_good", "idx_fap_model_attr"} <= indexes
        assert not {"idx_fap_attr", "idx_fap_model"} & indexes
        assert db.query_one("SELECT updated_at FROM image_analysis")["updated_at"] == "11.10.2026 21:12:24 UTC"
        db.execute("UPDATE image_analysis SET face_count = 1")
        assert STAMP_RE.match(db.query_one("SELECT updated_at FROM image_analysis")["updated_at"])
        # план «годные лица → idx_faces_good» проверен EXPLAIN на копии настоящей базы: на одной
        # строке после ANALYZE планировщику проход дешевле индекса
        assert any(".pre-017." in n for n in os.listdir(tmp_path / "backups"))
    finally:
        db.close()


def test_chains_end_where_the_code_says():
    """Номера миграций D-067: сбор 004+, анализ 017+ (хвосты цепочек)."""
    assert [m.version for m in MIGRATIONS] == list(range(1, len(MIGRATIONS) + 1))
    versions = [m.version for m in ANALYSIS_MIGRATIONS]
    assert versions == sorted(set(versions)) and 17 in versions


# --- автоархив устаревших ответов моделей -------------------------------------------------------


GOOD_BOX = (0.35, 0.25, 0.30, 0.40)


@pytest.fixture
def env(dataset, tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from analysis_fakes import FakeClock, FakeDetector, FakeEmbedder, FakeWorld
    from parser.analysis import detectors as detectors_module
    from parser.db import ImageRepository, initialize_database

    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "no-models"))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    monkeypatch.setattr(detectors_module.HaarDetector, "available", classmethod(lambda cls: False))
    db = initialize_database()
    world = FakeWorld()
    yield SimpleNamespace(db=db, repo=ImageRepository(db), world=world, clock=FakeClock(),
                          detector=FakeDetector(world), embedder=FakeEmbedder(world))
    db.close()


class Gender:
    name = "gender-fake"
    attributes = ("gender",)

    def __init__(self, version: str):
        self.version = version

    def predict(self, ctx):
        from parser.analysis.zoo.base import Prediction

        return [Prediction.categorical("gender", {"male": .9, "female": .1})]


def _run(env, models):
    from parser.analysis.config import AnalysisConfig
    from parser.analysis.pipeline import run_analysis

    return run_analysis(AnalysisConfig(), detector=env.detector, embedder=env.embedder, now=env.clock,
                        log=lambda _m: None, attribute_models=models)


def _rows(sql, params=()):
    from parser.analysis_db import initialize_analysis_database

    adb = initialize_analysis_database()
    try:
        return [dict(r) for r in adb.query_all(sql, params)]
    finally:
        adb.close()


def test_superseded_predictions_are_archived_after_each_pass(env):
    """Новая версия модели посчитана — старый ответ уходит в prediction_archive сам (не вручную)."""
    from analysis_fakes import FakeFace, photo_like, png_bytes, store_image

    env.world.add((320, 240), [FakeFace(GOOD_BOX, 0, score=0.95)])
    store_image(env.repo, "one", png_bytes(photo_like(320, 240, 1)))
    _run(env, {"gender-fake": Gender("1")})
    assert {r["model_version"] for r in _rows("SELECT model_version FROM face_attribute_predictions")} == {"1"}
    env.clock.advance(10)
    summary = _run(env, {"gender-fake": Gender("2")})
    assert summary.get("archived_predictions") == 1
    assert {r["model_version"] for r in _rows("SELECT model_version FROM face_attribute_predictions")} == {"2"}
    archived = _rows("SELECT model_version FROM prediction_archive")
    assert [r["model_version"] for r in archived] == ["1"]
    assert "archived_predictions" not in _run(env, {"gender-fake": Gender("2")})  # повтор — нечего переносить


# --- db restore ---------------------------------------------------------------------------------


def _image_count(path: str) -> int:
    db = Database(path, read_only=True)
    try:
        return int(db.query_one("SELECT COUNT(*) AS n FROM images")["n"])
    finally:
        db.close()


@pytest.fixture
def collector_with_backup(dataset):
    from parser import config, db_maintenance as dm
    from parser.db import ImageRecord, ImageRepository, initialize_database

    db = initialize_database()
    repo = ImageRepository(db)
    for i in range(3):
        repo.save(ImageRecord(source_url=f"https://example.com/{i}.jpg", page_url="https://example.com/"))
    db.close()
    backup = dm.backup_daily(config.db_path())["path"]
    db = Database(config.db_path())
    db.execute("DELETE FROM images WHERE image_id > 1")
    db.close()
    return backup


def test_db_restore_brings_the_copy_back_and_keeps_the_current_base(collector_with_backup, capsys):
    from parser import config
    from parser.cli import main

    assert _image_count(config.db_path()) == 1
    assert main(["db", "restore", collector_with_backup]) == 1  # без --yes — только план
    assert _image_count(config.db_path()) == 1 and "добавьте --yes" in capsys.readouterr().out
    assert main(["db", "restore", collector_with_backup, "--yes"]) == 0
    assert _image_count(config.db_path()) == 3
    safety = [n for n in os.listdir(os.path.join(config.database_dir(), "backups")) if ".pre-restore." in n]
    assert len(safety) == 1
    assert _image_count(os.path.join(config.database_dir(), "backups", safety[0])) == 1
    assert main(["db", "backups"]) == 0 and "pre-restore" in capsys.readouterr().out


def test_db_restore_refuses_while_collecting_and_from_a_broken_copy(collector_with_backup, capsys):
    from parser import config, db_maintenance as dm
    from parser.locks import ProcessLock

    with ProcessLock(config.collector_lock_path(), purpose="test collector"):
        with pytest.raises(dm.RestoreRefused, match="сбор"):
            dm.restore_backup(collector_with_backup)
    broken = os.path.join(os.path.dirname(collector_with_backup), "database.sqlite.broken.bak")
    with open(collector_with_backup, "rb") as src, open(broken, "wb") as dst:
        data = bytearray(src.read())
        data[5000:9000] = b"\xff" * 4000  # испорченные страницы
        dst.write(bytes(data))
    with pytest.raises(dm.RestoreRefused):
        dm.restore_plan(broken)
    assert _image_count(config.db_path()) == 1  # ничего не тронуто


# --- анализ 018: персоны пары — текущие -----------------------------------------------------------


def test_analysis_018_pair_persons_follow_face_person(tmp_path):
    """Пары читают персону лица из face_person: перекластеризация и слияние сразу видны (D-067)."""
    from parser.analysis import face_groups

    db = Database(str(tmp_path / "analysis.sqlite"))
    try:
        apply_migrations(db, upto=17, migrations=ANALYSIS_MIGRATIONS)
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s1', 'done'), ('s2', 'done')")
        db.execute("INSERT INTO faces (face_id, sha256, created_at) VALUES (1, 's1', 0), (2, 's2', 0)")
        db.execute("INSERT INTO persons (person_id, n_faces) VALUES (10, 1), (20, 1), (99, 0)")
        db.execute("INSERT INTO face_person (face_id, person_id) VALUES (1, 10), (2, 20)")
        # снимок на момент поиска пары устарел: персона 99 уже без лиц
        db.execute("INSERT INTO face_pairs (face_a, face_b, person_a, person_b, kind, similarity, computed_at) "
                   "VALUES (1, 2, 99, 20, 'maybe_same', 0.5, 0)")
        apply_migrations(db, upto=18, migrations=ANALYSIS_MIGRATIONS)
        cols = {r["name"] for r in db.query_all("PRAGMA table_info(face_pairs)")}
        assert not {"person_a", "person_b"} & cols
        pair = db.query_one("SELECT person_a, person_b FROM v_face_pairs")
        assert (pair["person_a"], pair["person_b"]) == (10, 20)
        items = face_groups.merge_candidates(db)["items"]
        assert [(i["person_a"], i["person_b"]) for i in items] == [(10, 20)]
        db.execute("UPDATE face_person SET person_id = 10 WHERE face_id = 2")  # слили в одного человека
        assert face_groups.merge_candidates(db)["items"] == []
    finally:
        db.close()


# --- анализ 019: вектор лица — только в face_embeddings ------------------------------------------


def _analysis_at_18_with_vectors(path: str) -> Database:
    db = Database(path)
    apply_migrations(db, upto=18, migrations=ANALYSIS_MIGRATIONS)
    db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
    synced, only_faces = b"\x01" * 16, b"\x02" * 16
    # лицо 1: копия вектора из face_embeddings (несколько эмбеддеров); лицо 2: один эмбеддер —
    # вектор жил только в faces
    db.execute("INSERT INTO faces (face_id, sha256, embedding, embedder, embedder_version, embedding_dim, created_at) "
               "VALUES (1, 's', ?, 'arcface', 'v1', 4, 5), (2, 's', ?, 'sface', 'v2', 4, 6), (3, 's', NULL, NULL, NULL, "
               "NULL, 7)", (synced, only_faces))
    db.execute("INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
               "VALUES (1, 'arcface', 'v1', 4, ?, 1), (1, 'sface', 'v2', 4, ?, 1)", (synced, b"\x03" * 16))
    db.execute("INSERT INTO persons (person_id, n_faces) VALUES (10, 2), (20, 0)")
    db.execute("INSERT INTO face_person (face_id, person_id) VALUES (1, 10), (2, 10)")
    return db


def test_analysis_019_moves_lone_vectors_and_drops_the_copy(tmp_path):
    db = _analysis_at_18_with_vectors(str(tmp_path / "analysis.sqlite"))
    try:
        assert apply_migrations(db, upto=19, migrations=ANALYSIS_MIGRATIONS) == ["019_drop_face_embedding_copy"]
        cols = {r["name"] for r in db.query_all("PRAGMA table_info(faces)")}
        assert not {"embedding", "embedder", "embedder_version", "embedding_dim"} & cols
        vectors = {(r["face_id"], r["model_name"]): (r["model_version"], r["vector"]) for r in db.query_all(
            "SELECT * FROM face_embeddings")}
        assert vectors[(2, "sface")] == ("v2", b"\x02" * 16)  # перенесён, не потерян
        assert vectors[(1, "arcface")] == ("v1", b"\x01" * 16) and len(vectors) == 3
        persons = {r["person_id"]: r["embedder"] for r in db.query_all("SELECT person_id, embedder FROM persons")}
        assert persons == {10: "arcface", 20: None}  # 1 arcface + 1 sface — поровну, по имени
        assert any(".pre-019." in n for n in os.listdir(tmp_path / "backups"))
    finally:
        db.close()


def test_analysis_019_stops_when_a_vector_would_be_lost(tmp_path):
    db = _analysis_at_18_with_vectors(str(tmp_path / "analysis.sqlite"))
    try:
        # тот же ключ (лицо, модель, версия), другие байты — переносить нельзя, удалять тоже
        db.execute("INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
                   "VALUES (2, 'sface', 'v2', 4, ?, 1)", (b"\x09" * 16,))
        with pytest.raises(RuntimeError, match="не совпал"):
            apply_migrations(db, migrations=ANALYSIS_MIGRATIONS)
        assert "embedding" in {r["name"] for r in db.query_all("PRAGMA table_info(faces)")}
        assert db.query_one("SELECT MAX(version) AS v FROM schema_migrations")["v"] == 18
    finally:
        db.close()


# --- анализ 020: сводка по картинке — представление -------------------------------------------------


def test_analysis_020_summary_view_replaces_the_table(tmp_path):
    db = Database(str(tmp_path / "analysis.sqlite"))
    try:
        apply_migrations(db, upto=19, migrations=ANALYSIS_MIGRATIONS)
        db.execute("INSERT INTO analysis_images (sha256, image_id, status, face_count, detector) VALUES "
                   "('s1', 1, 'done', 2, 'yunet'), ('s2', 2, 'rejected', 0, 'yunet'), ('s3', 3, 'pending', NULL, NULL)")
        db.execute("INSERT INTO faces (face_id, sha256, reject_reason, created_at) VALUES "
                   "(1, 's1', NULL, 0), (2, 's1', 'low_confidence', 0)")
        db.execute("INSERT INTO face_quality (face_id, total, sharpness) VALUES (1, 0.7, 30), (2, 0.9, 50)")
        db.execute("INSERT INTO image_analysis (image_id, person_count, face_count, created_at, updated_at) "
                   "VALUES (1, 5, 2, 'x', 'x')")  # устаревший person_count
        assert apply_migrations(db, upto=20, migrations=ANALYSIS_MIGRATIONS) == ["020_image_summary_view"]
        tables = _objects(db, "table")
        assert "image_analysis_legacy" in tables and "image_analysis" not in tables
        assert db.query_one("SELECT person_count FROM image_analysis_legacy")["person_count"] == 5  # данные целы
        assert "analysis_touch_updated_at" not in _objects(db, "trigger")
        rows = {r["image_id"]: dict(r) for r in db.query_all("SELECT * FROM v_image_summary")}
        assert sorted(rows) == [1, 2]  # не разобранная детектором — не в сводке
        one = rows[1]
        assert (one["face_count"], one["person_count"], one["has_person"], one["has_face"]) == (2, 1, 1, 1)
        assert one["quality_score"] == 0.7 and one["blur_score"] == 50  # качество — годного лица
        assert (rows[2]["has_face"], rows[2]["quality_score"]) == (0, None)
    finally:
        db.close()


# --- анализ 021: одна текущая строка ручной истории --------------------------------------------------


def test_analysis_021_one_current_row_per_key(tmp_path):
    from parser.analysis.history import append_current

    db = Database(str(tmp_path / "analysis.sqlite"))
    try:
        apply_migrations(db, upto=21, migrations=ANALYSIS_MIGRATIONS)
        first, closed = append_current(db, "manual_labels", {"face_id": 1, "attribute": "gender"},
                                       {"value": "male", "reviewer": "a", "created_at": 1.0})
        second, closed = append_current(db, "manual_labels", {"face_id": 1, "attribute": "gender"},
                                        {"value": "female", "reviewer": "a", "created_at": 2.0})
        assert closed == first
        rows = {r["id"]: r["superseded_by"] for r in db.query_all("SELECT id, superseded_by FROM manual_labels")}
        assert rows == {first: second, second: None}
        with pytest.raises(Exception, match="UNIQUE"):  # вторая текущая на тот же ключ — отказ базы
            db.execute("INSERT INTO manual_labels (face_id, attribute, value, created_at) VALUES (1, 'gender', 'x', 3)")
        for table, key in (("face_dup_face_decisions", "face_id"), ("manual_best_face", "person_id")):
            extra = {"decision": "drop"} if table == "face_dup_face_decisions" else {"face_id": 5}
            append_current(db, table, {key: 7}, {**extra, "created_at": 1.0})
            append_current(db, table, {key: 7}, {**extra, "created_at": 2.0})
            assert db.query_one(f"SELECT COUNT(*) AS n FROM {table} WHERE superseded_by IS NULL")["n"] == 1
    finally:
        db.close()


def test_analysis_021_refuses_when_history_already_has_two_current_rows(tmp_path):
    db = Database(str(tmp_path / "analysis.sqlite"))
    try:
        apply_migrations(db, upto=20, migrations=ANALYSIS_MIGRATIONS)
        db.execute("INSERT INTO manual_labels (face_id, attribute, value, created_at) VALUES "
                   "(1, 'gender', 'male', 1), (1, 'gender', 'female', 2)")
        with pytest.raises(RuntimeError, match="manual_labels"):
            apply_migrations(db, migrations=ANALYSIS_MIGRATIONS)
        assert db.query_one("SELECT COUNT(*) AS n FROM manual_labels WHERE superseded_by IS NULL")["n"] == 2
        assert db.query_one("SELECT MAX(version) AS v FROM schema_migrations")["v"] == 20
    finally:
        db.close()
