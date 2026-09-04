"""Настройки прогона: None, объём, файл JSON."""

from __future__ import annotations

import pytest

from parser import config
from parser.settings import (
    SETTING_SPECS,
    UNLIMITED_DEPTH,
    RunSettings,
    apply_assignment,
    format_assignment,
    format_settings_table,
    help_text,
    load_settings,
    save_settings,
)


def test_volume_default_is_depth_zero():
    crawl = RunSettings().resolve_crawl()
    assert crawl["crawl_depth"] == 0
    assert crawl["same_domain_only"] is False


def test_resolve_whole_site_is_unlimited_same_domain():
    crawl = RunSettings(crawl_whole_site=True).resolve_crawl()
    assert crawl["same_domain_only"] is True
    assert crawl["crawl_depth"] == UNLIMITED_DEPTH
    assert crawl["time_limit_seconds"] is None


def test_resolve_depth_only():
    crawl = RunSettings(crawl_depth=2, max_pages=None).resolve_crawl()
    assert crawl["crawl_depth"] == 2
    assert crawl["same_domain_only"] is False


def test_settings_roundtrip(dataset):
    path = save_settings(RunSettings(crawl_depth=1, headed=False, time_limit_seconds=30))
    loaded = load_settings(path)
    assert loaded.crawl_depth == 1
    assert loaded.headed is False
    assert loaded.time_limit_seconds == 30
    assert loaded.max_images is None


def test_apply_assignment_max_pages():
    settings = RunSettings()
    apply_assignment(settings, "max_pages=2")
    assert settings.max_pages == 2
    apply_assignment(settings, "crawl_whole_site=true")
    assert settings.crawl_whole_site is True
    apply_assignment(settings, "time_limit_seconds=none")
    assert settings.time_limit_seconds is None


def test_help_text_lists_keys():
    text = help_text()
    assert "max_pages" in text and "crawl_whole_site" in text
    assert "time_limit_seconds" in text
    one = help_text("max_pages")
    assert "Максимум страниц" in one


def test_menu_keys_match_json_fields():
    for spec in SETTING_SPECS:
        if spec.field:
            assert spec.key == spec.field


def test_old_setting_aliases_are_rejected():
    settings = RunSettings()
    with pytest.raises(ValueError, match="неизвестный ключ"):
        apply_assignment(settings, "whole_site=true")
    with pytest.raises(ValueError, match="неизвестный ключ"):
        apply_assignment(settings, "time_limit=30")


def test_settings_menu_is_four_columns_with_type():
    spec = next(s for s in SETTING_SPECS if s.key == "humanize")
    line = format_assignment(spec, RunSettings(humanize=None), width=24, value_width=8)
    assert "....." not in line
    parts = line.split()
    assert parts == ["humanize", "None", "true", "boolean"]
    table = format_settings_table(RunSettings(headed=False))
    header = table.splitlines()[0]
    assert table.lstrip().startswith("key")
    assert "value" in header and "default" in header and "type" in header
    headed = next(row for row in table.splitlines() if row.strip().startswith("headed"))
    parts = headed.split()
    assert parts[0] == "headed" and parts[1] == "false"
    assert "true" in parts and parts[-1] == "boolean"
    crawl_depth = next(
        row for row in table.splitlines() if row.strip().startswith("crawl_depth")
    )
    assert crawl_depth.split()[-1] == "integer"
    user_data = next(
        row for row in table.splitlines() if row.strip().startswith("user_data_dir")
    )
    assert user_data.split()[-1] == "string"


def test_default_paths_split_collector_and_database(dataset):
    assert config.data_root() == str(dataset)
    assert config.collector_dir() == str(dataset / "collector")
    assert config.database_dir() == str(dataset / "database")
    assert config.raw_all_dir() == str(dataset / "collector" / "raw_all")
    assert config.runs_dir() == str(dataset / "collector" / "raw_run")
    assert config.db_path() == str(dataset / "database" / "database.sqlite")
    assert config.settings_file() == str(dataset / "database" / "settings.json")
    assert config.blocklist_path() == str(dataset / "database" / "block")
