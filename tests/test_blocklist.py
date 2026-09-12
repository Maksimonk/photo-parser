"""Списки запрещённых доменов, ссылок и regexp."""

from __future__ import annotations

import json
import os

import pytest

from parser.block import (
    BlockPolicy,
    Blocklist,
    apply_blocklist_assignment,
    ensure_blocklist_file,
    load_blocklist,
    normalize_listed_domain,
    normalize_listed_url,
    save_blocklist,
)
from parser.settings import RunSettings, apply_assignment, help_text, load_settings, save_settings


def test_normalize_domain_from_host_and_url():
    assert normalize_listed_domain("www.Ads.Example.com") == "ads.example.com"
    assert normalize_listed_domain("https://ads.example.com/path") == "ads.example.com"
    assert normalize_listed_url("example.com/login") == "https://example.com/login"
    assert (
        normalize_listed_url("https://example.com/news?id=5&ysclid=AAA")
        == "https://example.com/news?id=5"
    )


def test_listed_url_matches_regardless_of_click_id():
    blocklist = Blocklist()
    apply_blocklist_assignment(
        blocklist, "url_list", "=", "https://example.com/secret?ysclid=from-ad"
    )
    assert blocklist.urls == ["https://example.com/secret"]
    assert blocklist.matches_url("https://example.com/secret")
    assert blocklist.matches_url("https://www.example.com/secret/?gclid=1&yclid=2")


def test_policy_skips_when_allow_is_not_true():
    blocklist = Blocklist(domains=["evil.com"], urls=["https://example.com/secret"])
    url_domain = "https://evil.com/page"
    url_site = "https://example.com/secret"

    none_policy = BlockPolicy(blocklist)
    d = none_policy.evaluate(url_domain)
    assert d.by_domain and not d.by_url and d.skip
    assert "не парсю" in d.messages[0]

    skip_policy = BlockPolicy(blocklist, allow_blocked_domains=False)
    d = skip_policy.evaluate(url_domain)
    assert d.skip and "не парсю" in d.messages[0]

    allow_policy = BlockPolicy(blocklist, allow_blocked_domains=True)
    d = allow_policy.evaluate(url_domain)
    assert not d.skip and "true" in d.messages[0]

    url_skip = BlockPolicy(blocklist, allow_blocked_urls=False)
    u = url_skip.evaluate(url_site)
    assert u.by_url and u.skip and "запрещённых ссылок" in u.messages[0]


def test_url_may_be_on_both_lists():
    blocklist = Blocklist(
        domains=["example.com"],
        urls=["https://www.example.com/secret"],
    )
    policy = BlockPolicy(
        blocklist, allow_blocked_domains=False, allow_blocked_urls=False
    )
    hit = policy.evaluate("https://example.com/secret")
    assert hit.by_domain and hit.by_url and hit.skip
    assert len(hit.messages) == 2
    assert "example.com" in hit.matched_lines
    assert "https://www.example.com/secret" in hit.matched_lines


def test_both_lists_independent_flags():
    blocklist = Blocklist(
        domains=["example.com"],
        urls=["https://example.com/secret"],
    )
    # домен запрещён жёстко, ссылка — с предупреждением: всё равно skip из-за домена
    policy = BlockPolicy(
        blocklist, allow_blocked_domains=False, allow_blocked_urls=None
    )
    hit = policy.evaluate("https://example.com/secret")
    assert hit.skip and hit.by_domain and hit.by_url


def test_matching_lines_collects_every_list_hit():
    blocklist = Blocklist(
        domains=["example.com", "secret.example.com"],
        urls=["https://example.com/login"],
        patterns=[r"/(login|cart)(/|$)", r"example\.com"],
    )
    lines = blocklist.matching_lines("https://secret.example.com/login")
    assert "example.com" in lines
    assert "secret.example.com" in lines
    assert "https://example.com/login" not in lines
    assert r"/(login|cart)(/|$)" in lines
    assert r"example\.com" in lines
    hit = BlockPolicy(blocklist).evaluate("https://example.com/login")
    assert hit.matched_lines == (
        "example.com",
        "https://example.com/login",
        r"/(login|cart)(/|$)",
        r"example\.com",
    )


def test_pattern_matches_url_key_and_is_case_insensitive():
    blocklist = Blocklist(patterns=[r"/(login|cart)(/|$)"])
    policy = BlockPolicy(blocklist, allow_blocked_patterns=False)
    hit = policy.evaluate("https://Shop.Example.com/Login")
    assert hit.by_pattern and hit.skip
    assert hit.matched_pattern == r"/(login|cart)(/|$)"
    assert "шаблон" in hit.messages[0]
    assert not policy.evaluate("https://example.com/about").matched


def test_listed_domain_covers_subdomains_not_lookalikes():
    blocklist = Blocklist(domains=["youtube.com", "google.com"])
    policy = BlockPolicy(blocklist, allow_blocked_domains=False)
    for url in (
        "https://youtube.com/watch",
        "https://www.youtube.com/shorts/x",
        "https://music.youtube.com/watch",
        "https://accounts.google.com/signin",
        "https://developers.google.com/maps",
    ):
        hit = policy.evaluate(url)
        assert hit.by_domain and hit.skip, url
    assert not policy.evaluate("https://notyoutube.com/").by_domain
    assert not policy.evaluate("https://google.com.evil.net/").by_domain
    assert not policy.evaluate("https://example.com/").by_domain


def test_pattern_flag_omitted_skips():
    blocklist = Blocklist(patterns=[r"ads"])
    hit = BlockPolicy(blocklist).evaluate("https://cdn.example.com/ads/pixel")
    assert hit.by_pattern and hit.skip
    assert "не парсю" in hit.messages[0]


def test_url_may_be_on_all_three_lists():
    blocklist = Blocklist(
        domains=["example.com"],
        urls=["https://example.com/secret"],
        patterns=[r"/secret"],
    )
    hit = BlockPolicy(
        blocklist,
        allow_blocked_domains=False,
        allow_blocked_urls=False,
        allow_blocked_patterns=False,
    ).evaluate("https://example.com/secret")
    assert hit.by_domain and hit.by_url and hit.by_pattern and hit.skip
    assert len(hit.messages) == 3


def test_invalid_pattern_rejected_on_assign():
    blocklist = Blocklist()
    with pytest.raises(ValueError, match="регулярное"):
        apply_blocklist_assignment(blocklist, "pattern_list", "+=", "[unterminated")


def test_pattern_assignment_keeps_comma_as_part_of_regex():
    blocklist = Blocklist()
    apply_blocklist_assignment(blocklist, "pattern_list", "+=", r"a{1,3}")
    assert blocklist.patterns == [r"a{1,3}"]
    assert BlockPolicy(blocklist).evaluate("https://example.com/aaa").by_pattern


def test_blocklist_roundtrip_and_assignment(dataset):
    blocklist = Blocklist()
    apply_blocklist_assignment(blocklist, "domain_list", "+=", "ads.com, tracker.net")
    apply_blocklist_assignment(
        blocklist, "url_list", "+=", "https://example.com/a, https://example.com/b"
    )
    apply_blocklist_assignment(blocklist, "pattern_list", "+=", r"/login")
    path = save_blocklist(blocklist)
    assert os.path.isdir(path) and os.path.basename(path) == "block"
    loaded = load_blocklist(path)
    assert loaded.domains == ["ads.com", "tracker.net"]
    assert loaded.matches_url("https://www.example.com/a/")
    assert loaded.matching_pattern("https://example.com/login") == r"/login"
    apply_blocklist_assignment(loaded, "domain_list", "-=", "ads.com")
    assert loaded.domains == ["tracker.net"]
    apply_blocklist_assignment(loaded, "domain_list", "=", "none")
    assert loaded.domains == []


def test_text_files_ignore_comments_and_blank_lines(dataset):
    directory = save_blocklist(Blocklist())
    with open(os.path.join(directory, "domains.txt"), "w", encoding="utf-8") as f:
        f.write("# комментарий\n\n  ads.example.com  \n# ещё\ntracker.net\n")
    with open(os.path.join(directory, "patterns.txt"), "w", encoding="utf-8") as f:
        f.write("# regexp\n/(cart)(/|$)\n")
    loaded = load_blocklist(directory)
    assert loaded.domains == ["ads.example.com", "tracker.net"]
    assert loaded.matching_pattern("https://shop.test/cart") == r"/(cart)(/|$)"


def test_legacy_json_is_loaded_if_txt_missing(dataset):
    json_path = os.path.join(str(dataset), "blocklist.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "domains": ["old.com"],
                "urls": ["https://old.com/x"],
                "patterns": [r"/legacy"],
            },
            f,
        )
    loaded = load_blocklist()
    assert loaded.domains == ["old.com"]
    assert loaded.matches_url("https://www.old.com/x/")
    assert loaded.matching_pattern("https://old.com/legacy") == r"/legacy"


def test_ensure_migrates_json_into_text_files(dataset):
    json_path = os.path.join(str(dataset), "blocklist.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"domains": ["from-json.com"], "urls": [], "patterns": []}, f)
    directory = ensure_blocklist_file()
    assert os.path.basename(directory) == "block"
    assert os.path.isfile(os.path.join(directory, "domains.txt"))
    loaded = load_blocklist(directory)
    assert loaded.domains == ["from-json.com"]


def test_legacy_txt_dir_is_loaded_and_migrated(dataset):
    old = os.path.join(str(dataset), "blocklist")
    os.makedirs(old)
    with open(os.path.join(old, "domains.txt"), "w", encoding="utf-8") as f:
        f.write("legacy.com\n")
    loaded = load_blocklist()
    assert loaded.domains == ["legacy.com"]
    directory = ensure_blocklist_file()
    assert os.path.isfile(os.path.join(directory, "domains.txt"))
    assert load_blocklist(directory).domains == ["legacy.com"]


def test_saved_blocklist_files_are_sorted(dataset):
    blocklist = Blocklist()
    apply_blocklist_assignment(blocklist, "domain_list", "+=", "zzz.com, aaa.com")
    path = save_blocklist(blocklist)
    text = open(os.path.join(path, "domains.txt"), encoding="utf-8").read()
    items = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert items == ["aaa.com", "zzz.com"]


def test_settings_assignment_updates_blocklist(dataset):
    settings = RunSettings()
    blocklist = Blocklist()
    apply_assignment(settings, "blocked_domains+=evil.com", blocklist=blocklist)
    apply_assignment(settings, "blocked_patterns+=/secret", blocklist=blocklist)
    apply_assignment(settings, "allow_blocked_domains=false", blocklist=blocklist)
    apply_assignment(settings, "allow_blocked_patterns=false", blocklist=blocklist)
    assert blocklist.domains == ["evil.com"]
    assert blocklist.patterns == ["/secret"]
    assert settings.allow_blocked_domains is False
    assert settings.allow_blocked_patterns is False
    save_settings(settings)
    save_blocklist(blocklist)
    assert load_settings().allow_blocked_patterns is False
    assert "blocked_patterns" in help_text()
    assert "None и false" in help_text("allow_blocked_patterns")
