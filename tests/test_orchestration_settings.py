"""settings.json: пустой/битый файл не роняет сбор; запись атомарная; адрес из меню — с https://."""

from __future__ import annotations

import json
import os

import pytest

from parser import config, settings as settings_mod
from parser.settings import RunSettings, load_settings, save_settings


@pytest.fixture(autouse=True)
def _fresh_warnings():
    settings_mod._BROKEN_WARNED.clear()
    yield
    settings_mod._BROKEN_WARNED.clear()


@pytest.mark.parametrize("content", ["", "{", "[1, 2]"])
def test_broken_settings_fall_back_to_defaults(dataset, capsys, content):
    path = settings_mod.settings_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    assert load_settings() == RunSettings()
    if content != "[1, 2]":
        assert "испорчен" in capsys.readouterr().err
    with open(path, encoding="utf-8") as fh:
        assert fh.read() == content  # сам файл не трогаем


def test_broken_settings_use_newest_backup(dataset, capsys):
    path = settings_mod.settings_path()
    save_settings(RunSettings(analysis_mode="manual"))
    folder = os.path.join(config.database_dir(), "settings_backups")
    os.makedirs(folder, exist_ok=True)
    stem, ext = os.path.splitext(os.path.basename(path))
    with open(os.path.join(folder, f"{stem}-20260101-000000-aaaa{ext}"), "w", encoding="utf-8") as fh:
        json.dump(RunSettings(analysis_mode="idle").to_json(), fh)
    with open(os.path.join(folder, f"{stem}-20260202-000000-bbbb{ext}"), "w", encoding="utf-8") as fh:
        fh.write("")  # самая свежая копия тоже битая — берём следующую
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("")
    assert load_settings().analysis_mode == "idle"
    assert "копию" in capsys.readouterr().err


def test_run_survives_empty_settings(dataset, monkeypatch):
    from parser.cli import main as scraper_main
    from test_watch_stop import stub_browser

    path = settings_mod.settings_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("")
    stub_browser(monkeypatch)
    assert scraper_main(["run", "https://example.com/1", "--no-profile", "--headless", "--analysis", "manual"]) == 0


def test_save_is_atomic(dataset, monkeypatch):
    path = save_settings(RunSettings(analysis_mode="manual"))

    def broken_dump(*_a, **_k):
        raise OSError("диск полон")

    monkeypatch.setattr(settings_mod.json, "dump", broken_dump)
    with pytest.raises(OSError):
        save_settings(RunSettings(analysis_mode="idle"))
    monkeypatch.undo()
    assert load_settings(path).analysis_mode == "manual"  # прежний файл цел
    assert not [n for n in os.listdir(os.path.dirname(path)) if ".tmp" in n]
