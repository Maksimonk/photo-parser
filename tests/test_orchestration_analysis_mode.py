"""Режим анализа idle («когда сбор не идёт»): сбор фоновый анализ не запускает."""

from __future__ import annotations

import pytest

from parser import analysis_background
from parser.cli import build_parser, main as scraper_main
from parser.settings import RunSettings, load_settings, save_settings
from test_watch_stop import stub_browser


@pytest.fixture
def started(monkeypatch) -> list:
    calls: list = []
    monkeypatch.setattr(analysis_background, "start_background_analysis",
                        lambda **kw: calls.append(kw.get("mode")) or None)
    return calls


def test_idle_is_accepted_everywhere(dataset):
    assert build_parser().parse_args(["run", "--analysis", "idle"]).analysis_mode == "idle"
    save_settings(RunSettings(analysis_mode="idle"))
    assert load_settings().analysis_mode == "idle"
    assert analysis_background.configured_mode() == "idle"


@pytest.mark.parametrize("how", ["flag", "settings"])
def test_run_with_idle_mode_does_not_start_analysis(dataset, monkeypatch, started, how):
    stub_browser(monkeypatch)
    extra = ["--analysis", "idle"] if how == "flag" else []
    if how == "settings":
        save_settings(RunSettings(analysis_mode="idle"))
    assert scraper_main(["run", "https://example.com/1", "--no-profile", "--headless", *extra]) == 0
    assert started == []


def test_run_in_background_mode_starts_analysis(dataset, monkeypatch, started):
    stub_browser(monkeypatch)
    assert scraper_main(["run", "https://example.com/1", "--no-profile", "--headless"]) == 0
    assert started == ["background"]
