"""URL normalisation rules that back the uniqueness key."""

from __future__ import annotations

import pytest

from parser.urls import normalize_domain, page_url_key, url_key


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://example.com/a.jpg", "example.com"),
        ("https://www.example.com/a.jpg", "example.com"),
        ("https://CDN.Example.COM/a.jpg", "cdn.example.com"),
        ("https://sub.example.com./a.jpg", "sub.example.com"),
    ],
)
def test_normalize_domain(url, expected):
    assert normalize_domain(url) == expected


def test_http_and_https_share_one_key():
    assert url_key("http://example.com/a.jpg") == url_key("https://example.com/a.jpg")


def test_www_and_fragment_do_not_matter():
    assert url_key("https://www.example.com/a.jpg#top") == url_key("https://example.com/a.jpg")


def test_tracking_params_are_dropped():
    assert url_key("https://example.com/a.jpg?utm_source=tg&fbclid=1") == "example.com/a.jpg"


def test_meaningful_params_are_kept_and_sorted():
    assert url_key("https://example.com/a.jpg?w=1200&h=800") == "example.com/a.jpg?h=800&w=1200"
    assert url_key("https://example.com/a.jpg?w=1200") != url_key("https://example.com/a.jpg?w=300")


def test_path_case_is_preserved():
    # многие CDN различают регистр в пути, склеивать такие URL нельзя
    assert url_key("https://example.com/A.jpg") != url_key("https://example.com/a.jpg")


def test_default_port_is_dropped_and_custom_port_kept():
    assert url_key("https://example.com:443/a.jpg") == url_key("https://example.com/a.jpg")
    assert url_key("http://example.com:80/a.jpg") == url_key("http://example.com/a.jpg")
    assert url_key("https://example.com:8443/a.jpg") != url_key("https://example.com/a.jpg")


def test_garbage_input_does_not_crash():
    assert url_key("") == ""
    assert normalize_domain("не url вовсе") == ""
    assert url_key("data:image/png;base64,AAAA") != ""
    assert url_key("http://[") == "http://["


def test_page_url_key_treats_trailing_slash_as_same_page():
    assert page_url_key("https://example.com") == page_url_key("https://www.example.com/")
    assert page_url_key("https://example.com/a/") == "example.com/a"
