"""Массовая загрузка ссылок из queue.txt."""

from __future__ import annotations

from parser import config
from parser.db import LinkRepository
from parser.queuefile import ensure_queue_file, import_queue, read_queue_lines


def test_queue_file_path_default(dataset):
    assert config.queue_file_path() == str(dataset / "database" / "queue.txt")


def test_ensure_creates_commented_template(dataset):
    path = ensure_queue_file()
    text = open(path, encoding="utf-8").read()
    assert path.endswith("queue.txt")
    assert "один URL на строку" in text
    assert "block/urls.txt" in text


def test_import_adds_new_skips_known_and_junk(dataset, db, capsys):
    links = LinkRepository(db)
    links.mark_parsed("https://example.com/old", domain="example.com", depth=1)
    path = ensure_queue_file()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            "# комментарий\n"
            "\n"
            "https://example.com/a\n"
            "https://www.example.com/a/\n"
            "https://example.com/old\n"
            "mailto:hi@example.com\n"
            "просто текст\n"
            "https://cdn.example.com/pic.jpg\n"
            "https://example.com/b?ysclid=from-search&utm_source=ya\n"
        )
    result = import_queue(links)
    assert result.added == 2
    assert result.known == 1
    assert result.skipped >= 2
    assert links.get("https://example.com/a")["status"] is None
    assert links.get("https://example.com/b")["source_url"] == "queue.txt"
    assert links.get("https://example.com/b?ysclid=other")["url"] == "https://example.com/b"
    assert links.is_parsed("https://example.com/old")
    assert links.get("https://cdn.example.com/pic.jpg") is None


def test_import_custom_path(dataset, db):
    links = LinkRepository(db)
    custom = dataset / "my-seeds.txt"
    custom.write_text("https://other.com/x\n", encoding="utf-8")
    result = import_queue(links, path=str(custom))
    assert result.added == 1
    assert links.get("https://other.com/x")["source_url"] == "my-seeds.txt"


def test_read_queue_skips_comments(dataset):
    path = ensure_queue_file()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# hi\nhttps://example.com/\n")
    assert read_queue_lines() == ["https://example.com/"]
