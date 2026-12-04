"""Карантин удалённых фото (F8): объём, ручная очистка старше N дней, пометка строк, без автоудаления."""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

from conftest import make_png

from parser import config, quarantine_files as qf
from parser.analysis import photo_base
from parser.cli import main as scraper_main
from parser.db import ImageRepository, initialize_database
from parser.storage import ImageStore

DAY = 86400.0


def _quarantine(db, color, url, *, age_days):
    store = ImageStore(run_no=1, images=ImageRepository(db))
    item = store.add(body=make_png(40, 40, color=color), url=url, page_url="https://example.com/p",
                     content_type="image/png", status=200)
    res = photo_base.quarantine_photos(db.path, [item.sha256], data_dir=config.data_dir(),
                                       now=time.time() - age_days * DAY, tag=f"t{age_days}", reason="лиц нет")
    return item, res["quarantine"]


def test_summary_and_purge_old_batches_only(dataset):
    db = initialize_database()
    try:
        old_item, old_dir = _quarantine(db, (1, 2, 3), "https://c.example/old.png", age_days=40)
        new_item, new_dir = _quarantine(db, (4, 5, 6), "https://c.example/new.png", age_days=2)
        data = config.data_dir()

        info = qf.summary(data)
        assert info["files"] == 2 and info["batches"] == 2 and info["bytes"] > 0
        assert info["older_than"]["30"]["files"] == 1 and info["oldest"]

        plan = qf.purge(data, older_than_days=30)  # по умолчанию — только посчитать
        assert plan["dry_run"] and plan["files"] == 1 and plan["bytes"] > 0
        old_file = os.path.join(old_dir, os.path.relpath(old_item.global_path, data))
        assert os.path.isfile(old_file)

        done = qf.purge(data, older_than_days=30, dry_run=False)
        assert done["files"] == 1 and done["rows_marked"] == 1
        assert not os.path.exists(old_file)
        assert os.path.isfile(os.path.join(new_dir, os.path.relpath(new_item.global_path, data)))
        # строка осталась (deleted) с пометкой; manifest — тоже, с датой очистки
        row = ImageRepository(db).find_by_url("https://c.example/old.png")
        assert row["download_status"] == "deleted"
        mark = json.loads(row["metadata_json"])["quarantine_purged"]
        assert mark["note"].startswith("удалено из карантина ")
        with open(os.path.join(old_dir, "manifest.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
        assert manifest["purged_at"] and manifest["files"]
        fresh = ImageRepository(db).find_by_url("https://c.example/new.png")
        assert "quarantine_purged" not in (fresh["metadata_json"] or "")
        assert qf.summary(data)["files"] == 1
    finally:
        db.close()


def test_cli_asks_before_deleting_and_shows_volume(dataset, capsys):
    db = initialize_database()
    try:
        item, folder = _quarantine(db, (7, 7, 7), "https://c.example/a.png", age_days=45)
    finally:
        db.close()
    path = os.path.join(folder, os.path.relpath(item.global_path, config.data_dir()))
    lines: list[str] = []
    ns = SimpleNamespace(quarantine_action="purge", older_than="30d", yes=False, dry_run=False, json=False)
    assert qf.run_cli(ns, out=lines.append, ask=lambda _q: "нет") == 1
    assert os.path.isfile(path)
    assert any("файлов 1" in line for line in lines)  # объём показан до вопроса
    assert qf.run_cli(ns, out=lines.append, ask=lambda _q: "да") == 0
    assert not os.path.exists(path)


def test_cli_list_and_yes(dataset, capsys):
    db = initialize_database()
    try:
        item, folder = _quarantine(db, (8, 8, 8), "https://c.example/b.png", age_days=31)
    finally:
        db.close()
    assert scraper_main(["quarantine", "list"]) == 0
    assert "старше 30 дней: файлов 1" in capsys.readouterr().out
    assert scraper_main(["quarantine", "purge", "--older-than", "30d", "--dry-run"]) == 0
    assert os.path.isfile(os.path.join(folder, os.path.relpath(item.global_path, config.data_dir())))
    assert scraper_main(["quarantine", "purge", "--older-than", "30d", "--yes"]) == 0
    assert not os.path.exists(os.path.join(folder, os.path.relpath(item.global_path, config.data_dir())))


def test_nothing_without_quarantine(dataset):
    assert qf.summary(config.data_dir())["files"] == 0
    assert qf.purge(config.data_dir(), older_than_days=30, dry_run=False)["files"] == 0
    assert qf.parse_days("30d") == 30 and qf.parse_days("7") == 7
