"""Настройки прогона: None, объём, файл JSON."""

from __future__ import annotations

import pytest

from parser import config
from parser.block import Blocklist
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
    apply_assignment(settings, "log_known_links=true")
    assert settings.log_known_links is True
    apply_assignment(settings, "log_known_links=none")
    assert settings.log_known_links is None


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
    line = format_assignment(
        spec, RunSettings(humanize=None), width=24, value_width=8, color=False
    )
    assert "....." not in line
    parts = line.split()
    assert parts == ["humanize", "None", "true", "boolean"]
    table = format_settings_table(RunSettings(headed=False), color=False)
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


def test_blocklists_render_sorted_on_separate_lines():
    settings = RunSettings()
    blocklist = Blocklist()
    apply_assignment(settings, "blocked_domains+=zzz.com", blocklist=blocklist)
    apply_assignment(settings, "blocked_domains+=Ads.Example.com", blocklist=blocklist)
    apply_assignment(settings, "blocked_domains+=aaa.com", blocklist=blocklist)
    apply_assignment(
        settings, "blocked_urls+=https://b.example/x", blocklist=blocklist
    )
    apply_assignment(
        settings, "blocked_urls+=https://a.example/x", blocklist=blocklist
    )
    assert blocklist.domains == ["aaa.com", "ads.example.com", "zzz.com"]

    spec = next(item for item in SETTING_SPECS if item.key == "blocked_domains")
    lines = format_assignment(spec, settings, blocklist=blocklist, color=False)
    rows = lines.splitlines()
    assert rows[0].split()[:2] == ["blocked_domains", "aaa.com"]
    assert [row.split()[0] for row in rows[1:]] == ["ads.example.com", "zzz.com"]

    table = format_settings_table(settings, blocklist, color=False)
    domain_block = table[table.index("blocked_domains") : table.index("blocked_urls")]
    assert domain_block.index("aaa.com") < domain_block.index("ads.example.com")
    assert domain_block.index("ads.example.com") < domain_block.index("zzz.com")
    assert ", " not in domain_block
    url_block = table[table.index("blocked_urls") : table.index("blocked_patterns")]
    assert url_block.index("https://a.example/x") < url_block.index("https://b.example/x")


def test_bool_values_are_green_and_red():
    table = format_settings_table(
        RunSettings(headed=True, system_profile=False),
        color=True,
    )
    assert "\033[32mtrue\033[0m" in table
    assert "\033[31mfalse\033[0m" in table
    plain = format_settings_table(RunSettings(headed=False), color=False)
    assert "\033[32m" not in plain and "\033[31m" not in plain
    headed = next(row for row in plain.splitlines() if row.strip().startswith("headed"))
    assert headed.split()[1] == "false"


def test_default_paths_split_collector_and_database(dataset):
    assert config.data_root() == str(dataset)
    assert config.collector_dir() == str(dataset / "collector")
    assert config.database_dir() == str(dataset / "database")
    assert config.raw_all_dir() == str(dataset / "collector" / "raw_all")
    assert config.db_path() == str(dataset / "database" / "database.sqlite")
    assert config.analysis_db_path() == str(dataset / "database" / "analysis.sqlite")
    assert config.errors_log_path() == str(dataset / "database" / "errors.log")
    assert config.console_log_path() == str(dataset / "database" / "console.log")
    assert config.activity_log_path() == str(dataset / "database" / "activity.log")
    assert config.queue_file_path() == str(dataset / "database" / "queue.txt")
    assert config.settings_file() == str(dataset / "database" / "settings.json")
    assert config.blocklist_path() == str(dataset / "database" / "block")
