"""Механизм миграций (п. 6 разбора 04.12.2026): по набору версий, SchemaTooNew для обеих баз,
проверенная копия перед миграцией (временный файл → integrity_check → rename), 3 последние копии."""

from __future__ import annotations

import os

import pytest

from parser import config
from parser.db import migrations as mig
from parser.db.connection import Database
from parser.db.migrations import Migration, SchemaTooNew, apply_migrations


@pytest.fixture(autouse=True)
def _forget_copies(monkeypatch):
    monkeypatch.setattr(mig, "_MADE", {})
    monkeypatch.delenv(mig.UPGRADE_BACKUP_ENV, raising=False)


CHAIN_A = (
    Migration(1, "001_t", ("CREATE TABLE t (x INTEGER)",)),
    Migration(3, "003_u", ("CREATE TABLE u (y INTEGER)",)),
)
# параллельная ветка добавила 002 «посередине» — после 003 у уже мигрированной базы
CHAIN_B = (
    Migration(1, "001_t", ("CREATE TABLE t (x INTEGER)",)),
    Migration(2, "002_v", ("CREATE TABLE v (z INTEGER)",)),
    Migration(3, "003_u", ("CREATE TABLE u (y INTEGER)",)),
)


def _tables(db):
    return {r["name"] for r in db.query_all("SELECT name FROM sqlite_master WHERE type='table'")}


def test_lower_numbered_migration_added_later_is_applied(tmp_path):
    db = Database(str(tmp_path / "x.sqlite"))
    try:
        assert apply_migrations(db, migrations=CHAIN_A) == ["001_t", "003_u"]
        db.execute("INSERT INTO t VALUES (1)")
        assert apply_migrations(db, migrations=CHAIN_B) == ["002_v"]
        assert "v" in _tables(db)
        assert apply_migrations(db, migrations=CHAIN_B) == []
        assert mig.pending_migrations(db, CHAIN_B) == []
    finally:
        db.close()


def test_newer_schema_is_refused_before_any_write(tmp_path):
    db = Database(str(tmp_path / "x.sqlite"))
    try:
        apply_migrations(db, migrations=CHAIN_B)
        with pytest.raises(SchemaTooNew, match="версии 3"):
            apply_migrations(db, migrations=CHAIN_B[:2])
        # версия «из середины», которой нет в коде (база прошла чужую 002)
        with pytest.raises(SchemaTooNew, match="v2"):
            apply_migrations(db, migrations=CHAIN_A)
    finally:
        db.close()


def test_analysis_database_has_schema_too_new_and_keeps_its_dictionary():
    from parser.analysis_db import ANALYSIS_MIGRATIONS, initialize_analysis_database

    adb = initialize_analysis_database()
    future = ANALYSIS_MIGRATIONS[-1].version + 1
    adb.execute("INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, 'future', 'x')", (future,))
    marker = adb.query_one("SELECT COUNT(*) AS n FROM meta_columns")["n"]
    adb.execute("DELETE FROM meta_columns WHERE rowid IN (SELECT rowid FROM meta_columns LIMIT 1)")
    adb.close()
    with pytest.raises(SchemaTooNew):
        initialize_analysis_database()
    check = Database(config.analysis_db_path(), read_only=True)
    try:  # словарь «нового кода» не перезаписан старым
        assert check.query_one("SELECT COUNT(*) AS n FROM meta_columns")["n"] == marker - 1
    finally:
        check.close()


def test_collector_database_refuses_unknown_version_in_the_middle():
    from parser.db import initialize_database

    db = initialize_database()
    db.execute("INSERT INTO schema_migrations (version, name, applied_at) VALUES (-5, 'other', 'x')")
    db.close()
    with pytest.raises(SchemaTooNew):
        initialize_database()


def _db_with_rows(path):
    db = Database(str(path))
    apply_migrations(db, migrations=CHAIN_A[:1])
    db.execute("INSERT INTO t VALUES (1)")
    return db


def test_backup_is_written_to_tmp_and_checked(tmp_path, monkeypatch):
    path = tmp_path / "x.sqlite"
    db = _db_with_rows(path)
    try:
        folder = tmp_path / "backups"
        folder.mkdir()
        stale = folder / "x.sqlite.pre-003.20200101T000000Z.bak.tmp"  # обрыв прошлой копии (kill -9)
        stale.write_bytes(b"half")
        monkeypatch.setattr(mig, "verified_copy_check", lambda p: "*** page 3: btree corrupt")
        with pytest.raises(RuntimeError, match="integrity_check"):
            apply_migrations(db, migrations=CHAIN_B)
        assert os.listdir(folder) == []  # ни .bak, ни .tmp; миграции не применены
        assert mig.applied_versions(db) == {1}
        monkeypatch.undo()
        monkeypatch.setattr(mig, "_MADE", {})
        assert apply_migrations(db, migrations=CHAIN_B) == ["002_v", "003_u"]
        names = os.listdir(folder)
        assert len(names) == 1 and names[0].startswith("x.sqlite.pre-002.") and names[0].endswith(".bak")
        assert mig.verified_copy_check(str(folder / names[0])) == "ok"
    finally:
        db.close()


def test_one_copy_per_run_and_only_three_kept(tmp_path):
    path = tmp_path / "x.sqlite"
    db = _db_with_rows(path)
    folder = tmp_path / "backups"
    folder.mkdir()
    old = [f"x.sqlite.pre-00{i}.2020010{i}T000000Z.bak" for i in range(1, 5)]
    for name in old + ["x.sqlite.daily.20200101T000000Z.bak", "x.sqlite.pre-restore.20200101T000000Z.bak",
                       "y.sqlite.pre-001.20200101T000000Z.bak", "x.sqlite.v1.20200105T000000Z.bak"]:
        (folder / name).write_bytes(b"x")
    try:
        first = mig.pre_migration_backup(db, "pre-002")
        assert mig.pre_migration_backup(db, "pre-003") == first  # тот же прогон — одна копия
    finally:
        db.close()
    left = set(os.listdir(folder))
    assert os.path.basename(first) in left
    assert {"x.sqlite.daily.20200101T000000Z.bak", "x.sqlite.pre-restore.20200101T000000Z.bak",
            "y.sqlite.pre-001.20200101T000000Z.bak"} <= left
    ours = sorted(n for n in left if n.startswith("x.sqlite.") and (".pre-0" in n or ".v1." in n))
    assert len(ours) == 3 and "x.sqlite.v1.20200105T000000Z.bak" in ours


def test_update_copy_is_reused_instead_of_a_second_full_copy(tmp_path, monkeypatch):
    path = tmp_path / "x.sqlite"
    db = _db_with_rows(path)
    upgrade_dir = tmp_path / "upgrade-copy"
    upgrade_dir.mkdir()
    (upgrade_dir / "x.sqlite").write_bytes(b"copy made by update stage one")
    monkeypatch.setenv(mig.UPGRADE_BACKUP_ENV, str(upgrade_dir))
    try:
        assert mig.pre_migration_backup(db, "pre-002") == str(upgrade_dir / "x.sqlite")
    finally:
        db.close()
    assert not (tmp_path / "backups").exists()


def test_empty_database_gets_no_copy(tmp_path):
    db = Database(str(tmp_path / "x.sqlite"))
    try:
        apply_migrations(db, migrations=CHAIN_A[:1])
        apply_migrations(db, migrations=CHAIN_B)
    finally:
        db.close()
    assert not (tmp_path / "backups").exists()


def test_doctor_sees_a_skipped_migration_below_the_maximum(monkeypatch):
    from parser import doctor
    from parser.analysis_db import initialize_analysis_database
    from parser.db import initialize_database

    initialize_database().close()
    initialize_analysis_database().close()
    assert doctor.check_databases({})[0] == "ok"
    db = Database(config.db_path())
    db.execute("DELETE FROM schema_migrations WHERE version = 2")
    db.close()
    status, text, hint = doctor.check_databases({})
    assert status == "warn" and "v2" in text and "upgrade" in hint
