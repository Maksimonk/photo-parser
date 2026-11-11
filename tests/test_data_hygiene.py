"""Этап 5.2: словарь данных, миграции 003 (сбор) и 009 (анализ), user_version, копии."""

from __future__ import annotations

import os
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from parser import config, data_dictionary as dd
from parser.analysis_db import ANALYSIS_MIGRATIONS, initialize_analysis_database
from parser.db import Database, apply_migrations, initialize_database
from parser.db.migrations import LATEST_VERSION, MIGRATIONS
from parser.db_maintenance import (
    archive_superseded_predictions,
    backup_daily,
    dedupe_open_flags,
    prune_daily_backups,
)

SNAPSHOT_DIR = os.environ.get(
    "PHOTO_PARSER_SNAPSHOT_DIR",
    "/private/tmp/claude-501/-Users-maksim-Code-photo-parser--claude-worktrees-scraper-hardening-"
    "face-analysis-611625/9eb0981d-5018-480e-ad0e-2399d36cf027/scratchpad/audit_db",
)


def _objects(db: Database) -> dict[str, list[str]]:
    out = {}
    for r in db.query_all("SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
                          "AND name NOT LIKE 'sqlite_%'"):
        out[r["name"]] = [c["name"] for c in db.query_all("SELECT name FROM pragma_table_info(?)", (r["name"],))]
    return out


def test_data_dictionary_covers_every_column(dataset):
    """Новая таблица/колонка без описания в parser/data_dictionary.py — тест падает."""
    collector = initialize_database()
    analysis = initialize_analysis_database()
    try:
        missing, stale = [], []
        for kind, db in ((dd.COLLECTOR, collector), (dd.ANALYSIS, analysis)):
            objects = _objects(db)
            for table, cols in objects.items():
                if not dd.table_description(kind, table):
                    missing.append(f"{kind}.{table}")
                for col in cols:
                    entry = dd.column(kind, table, col)
                    if entry is None or not entry.description.strip():
                        missing.append(f"{kind}.{table}.{col}")
            for table, entries in dd.DICTIONARY[kind].items():
                if table not in objects:
                    stale.append(f"{kind}.{table}")
                    continue
                stale += [f"{kind}.{table}.{c}" for c in entries if c != "_" and c not in objects[table]]
        assert not missing, "нет описания в parser/data_dictionary.py: " + ", ".join(missing)
        assert not stale, "описаны несуществующие колонки: " + ", ".join(stale)
    finally:
        collector.close()
        analysis.close()


def test_time_columns_point_to_described_columns():
    for kind, tables in dd.TIME_COLUMNS.items():
        for table, col in tables.items():
            entry = dd.column(kind, table, col)
            assert entry is not None and entry.unit in ("epoch", "stamp"), f"{kind}.{table}.{col}"


def test_user_version_mirrors_schema_version(dataset):
    collector = initialize_database()
    analysis = initialize_analysis_database()
    try:
        assert collector.user_version == LATEST_VERSION == MIGRATIONS[-1].version
        assert analysis.user_version == ANALYSIS_MIGRATIONS[-1].version
    finally:
        collector.close()
        analysis.close()


def test_user_version_is_set_on_databases_migrated_earlier(dataset):
    """База, где все миграции уже были, но user_version = 0 (как в бою до 009) — догоняется."""
    db = initialize_database()
    db.user_version = 0
    db.close()
    db = initialize_database()
    try:
        assert db.user_version == LATEST_VERSION
    finally:
        db.close()


def test_meta_columns_are_seeded_and_reseeded_when_dictionary_changes(dataset, monkeypatch):
    db = initialize_database()
    try:
        n = db.query_one("SELECT COUNT(*) AS n FROM meta_columns")["n"]
        assert n == len(dd.rows_for(dd.COLLECTOR))
        row = db.query_one("SELECT description, unit, deprecated FROM meta_columns "
                           "WHERE db = 'collector' AND tbl = 'sites' AND col = 'backoff_until'")
        assert row["description"] and row["unit"] == "epoch" and row["deprecated"] == 0
        assert dd.sync_meta_columns(db, dd.COLLECTOR) is False  # без изменений — не трогаем
    finally:
        db.close()
    changed = dict(dd.DICTIONARY[dd.COLLECTOR]["runs"])
    changed["status"] = dd.Col("новое описание")
    monkeypatch.setitem(dd.DICTIONARY[dd.COLLECTOR], "runs", changed)
    db = initialize_database()
    try:
        row = db.query_one("SELECT description FROM meta_columns WHERE tbl = 'runs' AND col = 'status'")
        assert row["description"] == "новое описание"
    finally:
        db.close()


def test_collector_view_joins_image_files(db, images):
    from parser.db import ImageRecord

    image_id = images.save(ImageRecord(source_url="https://example.com/a.jpg", page_url="https://example.com/"))
    db.execute("UPDATE images SET sha256 = 'abc' WHERE image_id = ?", (image_id,))
    db.execute("INSERT INTO image_files (sha256, path, file_size, first_seen_at) VALUES ('abc', 'x/abc.jpg', 10, 'now')")
    row = db.query_one("SELECT * FROM v_image_full WHERE image_id = ?", (image_id,))
    assert row["file_path"] == "x/abc.jpg" and row["file_size"] == 10


# --- миграция 009 на синтетических данных -------------------------------------------------------


def _analysis_at_008(path: str) -> Database:
    db = Database(path)
    apply_migrations(db, upto=8, migrations=ANALYSIS_MIGRATIONS)
    db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s1', 'done')")
    for face_id in (1, 2):
        db.execute("INSERT INTO faces (face_id, sha256, created_at) VALUES (?, 's1', 1.0)", (face_id,))
    flags = [
        # точный дубль открытого флага: остаётся новейший (id 2)
        (1, None, "gender", "low_conf", 10.0),
        (1, None, "gender", "low_conf", 11.0),
        # одна проверка — две причины: это не дубль
        (2, None, "face_detection", "face_count_mismatch", 12.0),
        (2, None, "face_detection", "detectors_disagree", 12.0),
        # флаг пары без лица
        (None, "[1, 2]", "same_person", "pair", 13.0),
        (None, "[1, 2]", "same_person", "pair", 14.0),
    ]
    for face_id, pair, check, reason, at in flags:
        db.execute("INSERT INTO review_flags (face_id, face_pair_json, attribute_or_check, reason, created_at) "
                   "VALUES (?, ?, ?, ?, ?)", (face_id, pair, check, reason, at))
    preds = [
        (1, "gender", "m", "clip", "v1", 100.0),   # вытеснен v2
        (1, "gender", "m", "clip", "v2", 200.0),
        (1, "age", None, "clip", "v1", 100.0),     # у age нет v2 — остаётся
        (2, "gender", "f", "other", "v1", 100.0),
    ]
    for face_id, attr, value, model, version, at in preds:
        db.execute("INSERT INTO face_attribute_predictions (face_id, attribute, value, model_name, model_version, "
                   "computed_at) VALUES (?, ?, ?, ?, ?, ?)", (face_id, attr, value, model, version, at))
    return db


def test_migration_009_dedupes_flags_archives_predictions_and_backs_up(tmp_path):
    path = str(tmp_path / "analysis.sqlite")
    db = _analysis_at_008(path)
    try:
        assert apply_migrations(db, migrations=ANALYSIS_MIGRATIONS)[0] == "009_data_hygiene"
        flags = {r["id"]: (r["status"], r["resolved_by"]) for r in db.query_all("SELECT * FROM review_flags")}
        assert flags[1] == ("resolved", "migration:dedupe") and flags[2] == ("open", None)
        assert flags[3][0] == flags[4][0] == "open"
        assert flags[5] == ("resolved", "migration:dedupe") and flags[6][0] == "open"
        left = {(r["attribute"], r["model_version"]) for r in db.query_all(
            "SELECT * FROM face_attribute_predictions WHERE face_id = 1")}
        assert left == {("gender", "v2"), ("age", "v1")}
        archived = db.query_all("SELECT * FROM prediction_archive")
        assert [(r["face_id"], r["model_version"]) for r in archived] == [(1, "v1")]
        assert archived[0]["archived_at"] > 0
        with pytest.raises(Exception, match="UNIQUE"):
            db.execute("INSERT INTO review_flags (face_id, attribute_or_check, reason, created_at) "
                       "VALUES (2, 'face_detection', 'detectors_disagree', 1)")
        db.execute("INSERT INTO review_flags (face_id, attribute_or_check, reason, status, created_at) "
                   "VALUES (2, 'face_detection', 'detectors_disagree', 'resolved', 1)")  # закрытые — сколько угодно
        assert db.user_version == ANALYSIS_MIGRATIONS[-1].version
        backups = os.listdir(tmp_path / "backups")
        assert any(".pre-009." in name for name in backups)
        assert dedupe_open_flags(db) == 0 and archive_superseded_predictions(db) == 0
        full = db.query_one("SELECT * FROM v_face_full WHERE face_id = 1")
        assert full["excluded"] == 0 and full["is_manual_face"] == 0 and full["manual_labels"] == 0
    finally:
        db.close()


def test_sync_flags_keeps_working_with_unique_open_index(tmp_path):
    """multimodel.sync_flags: несколько причин одной проверки и повторный пересчёт — без дублей."""
    pytest.importorskip("numpy")
    from parser.analysis import multimodel

    db = Database(str(tmp_path / "analysis.sqlite"))
    try:
        apply_migrations(db, migrations=ANALYSIS_MIGRATIONS)
        flags = [multimodel.FlagSpec("face_count_mismatch", 0.6, "a"),
                 multimodel.FlagSpec("detectors_disagree", 0.8, "b")]
        for _ in range(3):
            multimodel.sync_flags(db, face_id=7, check="face_detection", flags=flags, details={}, now=1.0)
            multimodel.sync_flags(db, face_id=None, check="same_person", flags=flags[:1], details={},
                                  now=1.0, pair=(3, 2))
        rows = db.query_all("SELECT reason FROM review_flags WHERE status = 'open'")
        assert sorted(r["reason"] for r in rows) == ["detectors_disagree", "face_count_mismatch", "face_count_mismatch"]
        multimodel.sync_flags(db, face_id=7, check="face_detection", flags=flags[:1], details={}, now=2.0)
        assert db.query_one("SELECT COUNT(*) AS n FROM review_flags WHERE status = 'open'")["n"] == 2
    finally:
        db.close()


@pytest.mark.skipif(not os.path.isfile(os.path.join(SNAPSHOT_DIR, "analysis.sqlite")),
                    reason="нет снимка настоящих баз (PHOTO_PARSER_SNAPSHOT_DIR)")
def test_migrations_on_a_copy_of_the_real_databases(dataset):
    target = os.path.dirname(config.db_path())
    os.makedirs(target, exist_ok=True)
    shutil.copy(os.path.join(SNAPSHOT_DIR, "database.sqlite"), config.db_path())
    shutil.copy(os.path.join(SNAPSHOT_DIR, "analysis.sqlite"), config.analysis_db_path())
    before = sqlite3.connect(config.analysis_db_path())
    total = before.execute("SELECT COUNT(*) FROM face_attribute_predictions").fetchone()[0]
    open_flags = before.execute("SELECT COUNT(*) FROM review_flags WHERE status = 'open'").fetchone()[0]
    before.close()
    db = initialize_database()
    db.close()
    a = sqlite3.connect(config.analysis_db_path())
    try:
        kept = a.execute("SELECT COUNT(*) FROM face_attribute_predictions").fetchone()[0]
        archived = a.execute("SELECT COUNT(*) FROM prediction_archive").fetchone()[0]
        assert kept + archived == total and archived > 0
        # «последняя версия» каждой модели не изменилась: в архиве нет ни одной самой новой
        assert a.execute("""SELECT COUNT(*) FROM prediction_archive x WHERE NOT EXISTS (
            SELECT 1 FROM face_attribute_predictions p WHERE p.face_id = x.face_id AND p.attribute = x.attribute
               AND p.model_name = x.model_name AND p.computed_at > x.computed_at)""").fetchone()[0] == 0
        now_open = a.execute("SELECT COUNT(*) FROM review_flags WHERE status = 'open'").fetchone()[0]
        deduped = a.execute("SELECT COUNT(*) FROM review_flags WHERE resolved_by = 'migration:dedupe'").fetchone()[0]
        assert now_open + deduped == open_flags
        assert a.execute("PRAGMA user_version").fetchone()[0] == ANALYSIS_MIGRATIONS[-1].version
        assert a.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        a.close()


# --- ежедневные копии ------------------------------------------------------------------------------


def test_backup_daily_makes_one_checked_copy_per_day(tmp_path):
    path = str(tmp_path / "database.sqlite")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (x)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()
    now = datetime(2026, 10, 19, 12, tzinfo=timezone.utc)
    first = backup_daily(path, now=now)
    assert first["created"] and first["check"] == "ok"
    assert os.path.basename(first["path"]) == "database.sqlite.daily.20261019T120000Z.bak"
    copy = sqlite3.connect(first["path"])
    assert copy.execute("SELECT x FROM t").fetchone() == (1,)
    copy.close()
    again = backup_daily(path, now=now + timedelta(hours=3))
    assert again["created"] is False and again["path"] == first["path"]


def test_backup_rotation_keeps_7_daily_and_4_weekly(tmp_path):
    path = str(tmp_path / "analysis.sqlite")
    sqlite3.connect(path).close()
    folder = tmp_path / "backups"
    folder.mkdir()
    start = datetime(2026, 10, 19, tzinfo=timezone.utc)
    for day in range(60):
        moment = start - timedelta(days=day)
        (folder / f"analysis.sqlite.daily.{moment.strftime('%Y%m%dT%H%M%SZ')}.bak").write_bytes(b"x")
    (folder / "analysis.sqlite.pre-009.20200101T000000Z.bak").write_bytes(b"keep")
    removed = prune_daily_backups(path)
    left = sorted(os.listdir(folder))
    assert "analysis.sqlite.pre-009.20200101T000000Z.bak" in left
    daily = [n for n in left if ".daily." in n]
    assert len(daily) == 11 and len(removed) == 49
    newest = sorted(daily)[-7:]
    assert newest[-1].startswith("analysis.sqlite.daily.20261019")
    assert newest[0].startswith("analysis.sqlite.daily.20261013")
