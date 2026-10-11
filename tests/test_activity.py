"""Журнал действий activity.log."""

from __future__ import annotations

import os

from parser import config
from parser.activity import count_entries, log, read_entries
from parser.errors import report


def test_activity_log_path_default(dataset):
    assert config.activity_log_path() == str(dataset / "database" / "activity.log")


def test_log_writes_table_row(dataset):
    log("image_saved", "https://cdn.example.com/a.jpg", "file=0001.jpg 8x6", level="ok")
    path = config.activity_log_path()
    text = open(path, encoding="utf-8").read()
    assert text.startswith("# at\tlevel\taction\twhere\tdetail\n")
    assert "ok\timage_saved\thttps://cdn.example.com/a.jpg\tfile=0001.jpg 8x6" in text
    rows = read_entries(limit=None)
    assert len(rows) == 1
    assert rows[0]["action"] == "image_saved"
    assert rows[0]["level"] == "ok"
    assert rows[0]["where"] == "https://cdn.example.com/a.jpg"
    assert count_entries() == 1


def test_report_also_writes_activity(dataset, capsys):
    report("page_open", "https://example.com/x", "TimeoutError: net::ERR")
    capsys.readouterr()
    rows = read_entries(limit=None)
    assert rows[-1]["action"] == "page_open"
    assert rows[-1]["level"] == "error"
    assert rows[-1]["where"] == "https://example.com/x"


def test_read_entries_returns_tail(dataset):
    for i in range(5):
        log("event", f"where-{i}", f"n={i}")
    tail = read_entries(limit=2)
    assert [row["detail"] for row in tail] == ["n=3", "n=4"]


def test_tabs_and_newlines_are_flattened(dataset):
    log("note", "a\tb", "line1\nline2")
    row = read_entries(limit=None)[0]
    assert "\t" not in row["where"]
    assert "\n" not in row["detail"]
    assert row["where"] == "a b"
    assert row["detail"] == "line1 line2"


def test_missing_file_is_empty(dataset):
    assert not os.path.isfile(config.activity_log_path())
    assert read_entries() == []
    assert count_entries() == 0


def test_unwritable_log_never_breaks_the_caller(monkeypatch, tmp_path):
    """Журнал вспомогательный: нет прав на запись — действие всё равно завершается."""
    from parser import activity, config

    blocked = tmp_path / "ro"
    blocked.mkdir()
    blocked.chmod(0o500)
    try:
        monkeypatch.setattr(config, "activity_log_path", lambda: str(blocked / "activity.log"))
        activity.log("migrate", "db", "{}")  # не бросает
    finally:
        blocked.chmod(0o700)
