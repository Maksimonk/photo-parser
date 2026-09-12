"""Журнал ошибок и сверка analysis.sqlite с исходником."""

from __future__ import annotations

import os

from parser import config
from parser.analysis_db import (
    check_aligned_with_collector,
    initialize_analysis_database,
)
from parser.db import ImageRecord
from parser.db.models import utcnow
from parser.errors import dump_to_terminal, read_entries, report


def _insert_analysis(image_id: int) -> None:
    db = initialize_analysis_database()
    try:
        now = utcnow()
        db.execute(
            "INSERT INTO image_analysis "
            "(image_id, keep_status, created_at, updated_at) "
            "VALUES (?, 'unknown', ?, ?)",
            (image_id, now, now),
        )
    finally:
        db.close()


def test_report_writes_concrete_line(dataset, capsys):
    report("page_open", "https://example.com/a", "TimeoutError: net::ERR")
    out = capsys.readouterr().out
    assert "[!] page_open: https://example.com/a: TimeoutError: net::ERR" in out
    text = open(config.errors_log_path(), encoding="utf-8").read()
    assert text.startswith("# at\tcode\twhere\terror\n")
    assert "page_open\thttps://example.com/a\tTimeoutError: net::ERR" in text


def test_empty_analysis_matches_collector(dataset, images, capsys):
    images.save(ImageRecord(source_url="https://cdn.example.com/a.jpg"))
    orphans = check_aligned_with_collector()
    assert orphans == []
    assert "базы не совпадают" not in capsys.readouterr().out
    assert not os.path.isfile(config.errors_log_path())


def test_matching_analysis_id_is_silent(dataset, images, capsys):
    image_id = images.save(ImageRecord(source_url="https://cdn.example.com/a.jpg"))
    _insert_analysis(image_id)
    orphans = check_aligned_with_collector()
    assert orphans == []
    assert "базы не совпадают" not in capsys.readouterr().out
    assert not os.path.isfile(config.errors_log_path())


def test_orphan_analysis_id_warns_and_logs(dataset, images, capsys):
    images.save(ImageRecord(source_url="https://cdn.example.com/a.jpg"))
    _insert_analysis(99)
    orphans = check_aligned_with_collector()
    assert orphans == [99]
    out = capsys.readouterr().out
    assert "базы не совпадают" in out
    assert "image_analysis.image_id=99" in out
    assert "images.image_id=99" in out
    text = open(config.errors_log_path(), encoding="utf-8").read()
    assert "analysis_orphan" in text
    assert "image_analysis.image_id=99" in text
    assert "нет database.sqlite:images.image_id=99" in text


def test_many_orphans_rest_go_to_log(dataset, images, capsys):
    images.save(ImageRecord(source_url="https://cdn.example.com/a.jpg"))
    for image_id in range(20, 35):
        _insert_analysis(image_id)
    orphans = check_aligned_with_collector()
    assert orphans == list(range(20, 35))
    out = capsys.readouterr().out
    assert "базы не совпадают" in out
    assert "image_id=20" in out
    assert "ещё 5 id" in out
    text = open(config.errors_log_path(), encoding="utf-8").read()
    assert text.count("analysis_orphan") == 15
    assert "image_id=34" in text


def test_dump_to_terminal_prints_journal(dataset, capsys):
    report("page_open", "https://example.com/a", "TimeoutError: net::ERR")
    capsys.readouterr()
    assert dump_to_terminal() == 0
    out = capsys.readouterr().out
    assert "ошибки:" in out
    assert "[!] page_open: https://example.com/a: TimeoutError: net::ERR" in out
    rows = read_entries(limit=None)
    assert rows[0]["code"] == "page_open"
    assert rows[0]["where"] == "https://example.com/a"


def test_dump_to_terminal_empty(dataset, capsys):
    assert dump_to_terminal() == 0
    assert "ошибок нет" in capsys.readouterr().out


def test_missing_collector_treats_all_analysis_as_orphans(dataset, capsys):
    _insert_analysis(7)
    collector = os.path.join(str(dataset), "missing-collector.sqlite")
    orphans = check_aligned_with_collector(collector)
    assert orphans == [7]
    out = capsys.readouterr().out
    assert "базы не совпадают" in out
    assert "нет файла исходника" in out
    assert "image_id=7" in out
