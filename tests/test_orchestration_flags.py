"""main.py: адрес без схемы (меню и --url), явные флаги --parse-queue важнее settings.json."""

from __future__ import annotations

import pytest

import main as collector_main
from parser.menu import seed_url
from parser.settings import RunSettings, save_settings


@pytest.mark.parametrize("raw, url", [
    ("iphones.ru", "https://iphones.ru"),
    ("  example.com/page?utm_source=x ", "https://example.com/page"),
    ("http://example.com/a", "http://example.com/a"),
    ("", None),
    ("mailto:me@example.com", None),
    ("ftp://example.com/", None),
])
def test_menu_seed_url(raw, url):
    assert seed_url(raw) == url


def test_explicit_dests_only_flags_from_command_line():
    ap = collector_main.build_parser()
    given = collector_main.explicit_dests(ap, ["--parse-queue", "--max-pages", "5", "--headless"])
    assert {"parse_queue", "max_pages", "headed"} <= given
    assert "max_images" not in given
    # умолчания парсера не испорчены
    assert ap.parse_args([]).max_pages == collector_main.build_parser().parse_args([]).max_pages


def _capture(monkeypatch) -> list:
    seen: list = []

    def run_capture(args, *_rest):
        seen.append(args)
        return 0

    monkeypatch.setattr(collector_main, "run_capture", run_capture)
    return seen


def test_parse_queue_keeps_explicit_limits(dataset, monkeypatch):
    save_settings(RunSettings(max_pages=50, max_images=70))
    seen = _capture(monkeypatch)
    monkeypatch.setattr("sys.argv", ["main.py", "--parse-queue", "--no-dashboard",
                                     "--max-pages", "3", "--max-images", "4"])
    assert collector_main.main() == 0
    assert (seen[0].max_pages, seen[0].max_images) == (3, 4)


def test_parse_queue_takes_settings_without_flags(dataset, monkeypatch):
    save_settings(RunSettings(max_pages=50, max_images=70))
    seen = _capture(monkeypatch)
    monkeypatch.setattr("sys.argv", ["main.py", "--parse-queue", "--no-dashboard"])
    assert collector_main.main() == 0
    assert (seen[0].max_pages, seen[0].max_images) == (50, 70)


def test_url_without_scheme_gets_https(dataset, monkeypatch):
    seen = _capture(monkeypatch)
    monkeypatch.setattr("sys.argv", ["main.py", "--url", "iphones.ru", "--no-dashboard"])
    assert collector_main.main() == 0
    assert seen[0].url == "https://iphones.ru"


def test_main_url_keeps_computer_awake(dataset, monkeypatch):
    from parser import keepawake

    events: list[str] = []
    monkeypatch.setattr(keepawake, "start", lambda **_kw: events.append("start") or "proc")
    monkeypatch.setattr(keepawake, "stop", lambda proc: events.append(f"stop {proc}"))
    monkeypatch.setattr(collector_main, "run_capture", lambda *a: events.append("run") or 0)
    monkeypatch.setattr("sys.argv", ["main.py", "--url", "https://example.com/", "--no-dashboard"])
    assert collector_main.main() == 0
    assert events == ["start", "run", "stop proc"]


def test_main_url_reads_settings_but_flags_win(dataset, monkeypatch):
    save_settings(RunSettings(max_images=70, crawl_depth=2, analysis_mode="manual"))
    seen = _capture(monkeypatch)
    monkeypatch.setattr("sys.argv", ["main.py", "--url", "https://example.com/", "--no-dashboard",
                                     "--max-images", "4"])
    assert collector_main.main() == 0
    assert seen[0].max_images == 4 and seen[0].crawl_depth == 2 and seen[0].analysis_mode == "manual"
