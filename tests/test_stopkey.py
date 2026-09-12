"""Два пробела ставят флаг стопа после страницы."""

from parser.stopkey import PageStop


def test_two_spaces_request_stop():
    stop = PageStop()
    stop.feed(" ")
    assert not stop.requested
    stop.feed(" ")
    assert stop.requested


def test_other_key_resets_space_count():
    stop = PageStop()
    stop.feed(" x ")
    assert not stop.requested
    stop.feed(" ")
    assert stop.requested


def test_clear_allows_two_spaces_again():
    stop = PageStop()
    stop.feed("  ")
    assert stop.requested
    stop.clear()
    assert not stop.requested
    stop.feed("  ")
    assert stop.requested
