"""Файл очереди: разобранные ссылки комментируются, а не удаляются."""

from __future__ import annotations

import pytest

from parser import config
from parser.db import LinkRepository
from parser.queuefile import PARSED_MARK, comment_parsed, import_queue


@pytest.fixture
def links(db):
    return LinkRepository(db)


def test_parsed_links_are_commented_not_deleted(dataset, links):
    path = config.queue_file_path()
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# мои ссылки\n\nhttps://example.com/a\nexample.com/b/\nhttps://example.com/c\n")
    result = import_queue(links, path=path)
    assert result.added == 3 and result.commented == 0
    links.mark_parsed("https://example.com/a")
    links.mark_parsed("https://example.com/b")
    links.mark_failed("https://example.com/c", error="HTTP 503", http_status=503)
    assert comment_parsed(links, path=path) == 2
    text = open(path, encoding="utf-8").read().splitlines()
    assert text[0] == "# мои ссылки" and text[1] == ""
    assert text[2].startswith(PARSED_MARK) and text[2].endswith(": https://example.com/a")
    assert text[3].startswith(PARSED_MARK) and text[3].endswith(": example.com/b/")
    assert text[4] == "https://example.com/c"  # не разобрана — остаётся активной
    # повторно — ничего не меняется, комментарии не плодятся
    assert comment_parsed(links, path=path) == 0
    assert import_queue(links, path=path).known == 1


def test_labelled_line_is_commented_and_counted_as_picked_up(dataset, links):
    """Строка «URL #3» (метка категории, D-099): после разбора комментируется, «не подхваченной» не считается."""
    import os

    from parser.queuefile import pending_file_lines

    path = config.queue_file_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("https://ria.ru/a #3\nhttps://ria.ru/b\n")
    result = import_queue(links, path=path)
    assert result.added == 2
    assert pending_file_lines(links, path=path) == (2, 0)  # обе строки уже в базе
    links.mark_parsed("https://ria.ru/a")
    links.mark_parsed("https://ria.ru/b")
    assert comment_parsed(links, path=path) == 2
    text = open(path, encoding="utf-8").read().splitlines()
    assert text[0].startswith(PARSED_MARK) and text[0].endswith(": https://ria.ru/a #3")
