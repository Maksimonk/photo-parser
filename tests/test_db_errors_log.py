"""errors.log: ротация, ошибка записи не роняет вызывающий код, счётчик без перечитывания (раздел 4)."""

from __future__ import annotations

import os

from parser import config, errors


def test_report_survives_unwritable_log(tmp_path, monkeypatch, capsys):
    target = tmp_path / "errors-as-dir"
    target.mkdir()  # IsADirectoryError при записи
    monkeypatch.setenv("PHOTO_PARSER_ERRORS", str(target))
    errors.report("download", "https://x/1.jpg", "ConnectionReset")  # не поднимает
    assert "download" in capsys.readouterr().out


def test_errors_log_is_trimmed_in_place(monkeypatch):
    monkeypatch.setattr(errors, "MAX_BYTES", 4000)
    monkeypatch.setattr(errors, "KEEP_BYTES", 1000)
    for i in range(200):
        errors.report("e", f"where{i}", "x" * 20, quiet=True)
    path = config.errors_log_path()
    assert os.path.getsize(path) < 4000 + 200
    entries = errors.read_entries(limit=None)
    assert entries[-1]["where"] == "where199"
    with open(path, encoding="utf-8") as fh:
        assert fh.readline().startswith("# at")


def test_trim_keeps_the_same_file_for_open_writers(tmp_path):
    path = tmp_path / "analysis.log"
    writer = open(path, "a", encoding="utf-8")  # другой процесс держит журнал открытым (O_APPEND)
    try:
        for i in range(500):
            writer.write(f"line {i}\n")
        writer.flush()
        inode = os.stat(path).st_ino
        assert errors.trim_log(str(path), max_bytes=1000, keep_bytes=200)
        writer.write("after trim\n")
        writer.flush()
    finally:
        writer.close()
    assert os.stat(path).st_ino == inode
    text = path.read_text()
    assert text.endswith("line 499\nafter trim\n") and "line 0\n" not in text
    assert not errors.trim_log(str(path), max_bytes=10_000, keep_bytes=200)


def test_count_entries_is_cached_and_counts_recent():
    errors.report("a", "w", "e", quiet=True)
    errors.report("b", "w", "e", quiet=True)
    assert errors.count_entries() == 2
    assert errors.count_entries() == 2
    errors.report("c", "w", "e", quiet=True)
    assert errors.count_entries() == 3
    assert errors.count_since(3600) == 3
