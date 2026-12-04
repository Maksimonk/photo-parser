"""Ежедневное обслуживание (F10): копии обеих баз из фонового потока, экспорт ручной разметки (хранится
всегда), обрезка растущих журналов."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta, timezone

from parser import config, upkeep
from parser import db_maintenance as dm
from parser.db import Database, initialize_database

DAY = datetime(2026, 12, 2, 4, 0, tzinfo=timezone.utc)


def _bases_with_labels() -> None:
    initialize_database().close()
    adb = Database(config.analysis_db_path())
    try:
        adb.execute("INSERT INTO analysis_images (sha256, image_id, status) VALUES ('s1', 1, 'done')")
        face = adb.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, detector, detector_version,"
                           " created_at) VALUES ('s1', 1, 1, 2, 30, 40, 0.9, 'd', '1', 0)").lastrowid
        adb.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, detector, detector_version,"
                    " created_at) VALUES ('s1', 1, 50, 2, 30, 40, 0.9, 'd', '1', 0)")
        adb.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
                    "VALUES (?, 'gender', 'f', 'M', 1)", (face,))
        adb.execute("INSERT INTO review_flags (face_id, attribute_or_check, reason, severity, status, created_at, "
                    "resolved_at, resolved_by) VALUES (?, 'age', 'x', 1, 'resolved', 1, 2, 'manual:M')", (face,))
        adb.execute("INSERT INTO review_flags (face_id, attribute_or_check, reason, severity, status, created_at, "
                    "resolved_at, resolved_by) VALUES (?, 'age', 'y', 1, 'resolved', 1, 2, 'pipeline:rules')", (face,))
    finally:
        adb.close()


def _rows(path: str, table: str) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(f"SELECT * FROM {table}").fetchall()
    finally:
        conn.close()


def test_daily_care_copies_both_bases_and_exports_labels_once_a_day():
    _bases_with_labels()
    res = dm.daily_care(config.db_path(), config.analysis_db_path(), now=DAY, log=lambda _t: None)
    assert res["done"] and len(res["copies"]) == 2
    for path in res["copies"]:
        assert dm.quick_check(path) == "ok"
    export = res["labels"]["path"]
    assert res["labels"]["created"] and os.path.basename(export).startswith("analysis.labels.")
    assert len(_rows(export, "manual_labels")) == 1
    assert [r[-1] for r in _rows(export, "review_flags")] == ["manual:M"]  # только закрытые человеком
    assert len(_rows(export, "faces_ref")) == 1  # только упомянутое лицо, с рамкой и sha256
    assert dm.read_high_water() >= 0
    again = dm.daily_care(config.db_path(), config.analysis_db_path(), now=DAY + timedelta(hours=3))
    assert not again["done"] and "есть" in again["why"]
    # экспорт разметки — не копия базы: в список копий для восстановления не попадает
    assert all("labels" not in b["path"] for b in dm.list_backups())


def test_busy_defers_the_copy_but_not_longer_than_a_day():
    _bases_with_labels()
    dm.daily_care(config.db_path(), config.analysis_db_path(), now=DAY, log=lambda _t: None)
    next_day = DAY + timedelta(hours=21)  # уже другие сутки (UTC), прошлой копии 21 ч
    res = dm.daily_care(config.db_path(), config.analysis_db_path(), busy="идёт сбор", now=next_day)
    assert not res["done"] and "идёт сбор" in res["why"]
    later = DAY + timedelta(hours=25)
    res = dm.daily_care(config.db_path(), config.analysis_db_path(), busy="идёт сбор", now=later,
                        log=lambda _t: None)
    assert res["done"] and len(res["copies"]) == 2


def test_label_export_written_only_when_labels_change_and_never_pruned():
    _bases_with_labels()
    first = dm.export_labels(config.analysis_db_path(), now=DAY)
    same = dm.export_labels(config.analysis_db_path(), now=DAY + timedelta(days=1))
    assert not same["created"] and same["path"] == first["path"]
    adb = Database(config.analysis_db_path())
    try:
        adb.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
                    "VALUES (1, 'age', '30', 'M', 5)")
    finally:
        adb.close()
    second = dm.export_labels(config.analysis_db_path(), now=DAY + timedelta(days=2))
    assert second["created"] and second["path"] != first["path"]
    assert os.path.isfile(first["path"])  # старые экспорты остаются
    assert dm.latest_labels_export(config.database_dir()) == second["path"]
    folder = dm.labels_dir(config.database_dir())
    assert not [n for n in os.listdir(folder) if n.endswith(".tmp")]


def test_trim_logs_keeps_the_tail_of_growing_logs(monkeypatch):
    monkeypatch.setattr(upkeep, "LOG_MAX_BYTES", 2000)
    monkeypatch.setattr(upkeep, "LOG_KEEP_BYTES", 500)
    folder = config.database_dir()
    os.makedirs(os.path.join(folder, "tasks"), exist_ok=True)
    big = "".join(f"line {i}\n" for i in range(1000))
    for name in ("analysis.log", os.path.join("tasks", "t1.log"), "console-other.log"):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as fh:
            fh.write(big)
    done = upkeep.trim_logs()
    assert sorted(os.path.basename(p) for p in done) == ["analysis.log", "t1.log"]
    with open(os.path.join(folder, "analysis.log"), encoding="utf-8") as fh:
        text = fh.read()
    assert text.startswith("# … начало журнала обрезано") and text.endswith("line 999\n")
    assert os.path.getsize(os.path.join(folder, "console-other.log")) == len(big)  # чужие не трогаем


def test_upkeep_housekeep_intervals_and_switch(monkeypatch):
    import parser.db_maintenance as dmod

    calls = []
    monkeypatch.setattr(dmod, "daily_care", lambda *a, **k: calls.append(k.get("busy")) or {"done": False})
    monkeypatch.setattr(upkeep, "trim_logs", lambda: calls.append("trim"))
    monkeypatch.setattr(upkeep, "busy_reason", lambda **_k: None)
    keeper = upkeep.Upkeep(restart=None, log=lambda _t: None)
    keeper.housekeep(now=1_000_000.0)
    keeper.housekeep(now=1_000_060.0)  # минута — рано
    assert calls == [None, "trim"]
    keeper.housekeep(now=1_000_000.0 + upkeep.CARE_MINUTES * 60)
    assert calls == [None, "trim", None]
    monkeypatch.setenv(upkeep.CARE_SWITCH, "0")
    keeper.housekeep(now=2_000_000.0)
    assert len(calls) == 3
