"""Восстановление баз из копий (п. 5 разбора 04.12.2026, решение владельца): одна база без второй —
отказ без --force; связь баз проверяется и по sha256; номера фото не выдаются повторно."""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from parser import config
from parser import db_maintenance as dm
from parser.db import Database, ImageRecord, ImageRepository, initialize_database


def _save_images(n: int, start: int = 0) -> list[int]:
    db = initialize_database()
    try:
        repo = ImageRepository(db)
        return [repo.save(ImageRecord(source_url=f"https://example.com/{start + i}.jpg",
                                      page_url="https://example.com/")) for i in range(n)]
    finally:
        db.close()


def _analysis_rows(ids: list[int], *, sha: str = "sha") -> None:
    adb = Database(config.analysis_db_path())
    try:
        for image_id in ids:
            adb.execute("INSERT OR REPLACE INTO analysis_images (sha256, image_id, status) VALUES (?, ?, 'done')",
                        (f"{sha}{image_id}", image_id))
    finally:
        adb.close()


def _set_sha(ids: list[int], sha: str = "sha") -> None:
    db = Database(config.db_path())
    try:
        for image_id in ids:
            db.execute("UPDATE images SET sha256 = ? WHERE image_id = ?", (f"{sha}{image_id}", image_id))
    finally:
        db.close()


MOMENT = datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc)


def _daily_pair():
    c = dm.backup_daily(config.db_path(), now=MOMENT)["path"]
    a = dm.backup_daily(config.analysis_db_path(), now=MOMENT.replace(minute=1))["path"]
    return c, a


def test_single_base_restore_is_refused_without_force_and_pair_is_suggested(capsys):
    from parser.cli import main

    ids = _save_images(3)
    _set_sha(ids)
    _analysis_rows(ids)
    collector_copy, analysis_copy = _daily_pair()
    plan = dm.restore_plan(collector_copy)
    assert plan["needs_pair"] and plan["suggested_partner"] == analysis_copy
    with pytest.raises(dm.RestoreRefused, match="--force"):
        dm.restore_backup(collector_copy)
    assert main(["db", "restore", collector_copy, "--yes"]) == 1
    out = capsys.readouterr().out
    assert analysis_copy in out and "--force" in out
    # пара — без --force
    assert main(["db", "restore", collector_copy, analysis_copy, "--yes"]) == 0
    safety = [n for n in os.listdir(config.backups_dir()) if ".pre-restore." in n]
    assert len(safety) == 2


def test_partner_must_be_the_other_base():
    ids = _save_images(2)
    _analysis_rows(ids)
    collector_copy, _analysis_copy = _daily_pair()
    with pytest.raises(dm.RestoreRefused, match="второй базы"):
        dm.restore_plan(collector_copy, collector_copy)


def test_image_ids_are_not_reissued_after_restoring_an_old_collector_copy():
    first = _save_images(3)
    copy = dm.backup_daily(config.db_path(), now=MOMENT)["path"]
    later = _save_images(3, start=100)  # 4, 5, 6 — анализ уже знает эти номера
    assert later == [first[-1] + 1, first[-1] + 2, first[-1] + 3]
    _analysis_rows(first + later)
    plan = dm.restore_plan(copy)
    assert plan["beyond_copy"] == 3
    res = dm.restore_backup(copy, force=True)
    assert res["id_placeholder"] == later[-1]
    fresh = _save_images(1, start=200)
    assert fresh == [later[-1] + 1]  # не 4: номер 4 уже принадлежит снимку в анализе
    assert dm.read_high_water() >= later[-1]
    assert dm.drop_passed_placeholders(config.db_path()) == 1
    db = Database(config.db_path(), read_only=True)
    try:
        assert db.query_one("SELECT COUNT(*) AS n FROM images WHERE source_url_key LIKE 'restore-placeholder:%'")[
            "n"] == 0
    finally:
        db.close()


def test_numbered_files_also_raise_the_ceiling():
    _save_images(2)
    copy = dm.backup_daily(config.db_path(), now=MOMENT)["path"]
    os.makedirs(config.raw_all_dir(), exist_ok=True)
    open(os.path.join(config.raw_all_dir(), "41.jpg"), "wb").close()
    open(os.path.join(config.raw_all_dir(), "40_2.png"), "wb").close()
    res = dm.restore_backup(copy)  # анализ пуст — пара не нужна
    assert res["id_placeholder"] == 41
    assert _save_images(1, start=300) == [42]


def test_sha_mismatch_is_seen_in_the_link():
    ids = _save_images(3)
    _set_sha(ids)
    _analysis_rows(ids)
    link = dm.pair_link(config.db_path(), config.analysis_db_path())
    assert link == {"orphans": 0, "sha_mismatch": 0, "url_new_bytes": 0, "rows": 3}
    _set_sha(ids[:1], sha="other")
    assert dm.pair_link(config.db_path(), config.analysis_db_path())["sha_mismatch"] == 1
    adb = Database(config.analysis_db_path())
    adb.execute("UPDATE analysis_images SET status = 'rejected' WHERE image_id = ?", (ids[0],))
    adb.close()
    assert dm.pair_link(config.db_path(), config.analysis_db_path())["sha_mismatch"] == 0


def test_same_url_new_bytes_is_not_a_reissued_number(capsys):
    """Тот же адрес позже отдал другие байты: строка сбора перешла на новый sha256, старый файл остался
    в реестре (``<номер>_2`` рядом) — анализ старого снимка не «привязан к чужому фото» (сервер, 05.12)."""
    ids = _save_images(2)
    _set_sha(ids)
    _analysis_rows(ids)
    db = Database(config.db_path())
    try:
        ImageRepository(db).register_file(sha256=f"sha{ids[0]}", path=f"collector/raw_all/{ids[0]}.jpg",
                                          file_size=1, width=1, height=1, format="jpeg")
    finally:
        db.close()
    _set_sha(ids[:1], sha="newbytes")
    link = dm.pair_link(config.db_path(), config.analysis_db_path())
    assert (link["sha_mismatch"], link["url_new_bytes"]) == (0, 1)
    initialize_database().close()
    assert "sha256" not in capsys.readouterr().out


def test_opening_the_base_warns_about_sha_mismatch(capsys):
    ids = _save_images(2)
    _set_sha(ids)
    _analysis_rows(ids)
    _set_sha(ids[:1], sha="reissued")
    initialize_database().close()
    assert "sha256" in capsys.readouterr().out
    from parser.errors import read_entries

    assert any(e["code"] == "analysis_sha_mismatch" for e in read_entries())
