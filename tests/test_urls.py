"""URL normalisation rules that back the uniqueness key."""

from __future__ import annotations

import pytest

from parser.urls import (
    is_tracking_param,
    normalize_domain,
    page_url_key,
    strip_tracking_url,
    url_key,
)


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
    assert url_key("https://example.com/a.jpg?ysclid=abc") == "example.com/a.jpg"
    assert url_key("https://example.com/a.jpg?ymclid=1&w=1200") == "example.com/a.jpg?w=1200"


@pytest.mark.parametrize(
    "raw, expected",
    [
        # метка в конце, в начале и в середине query — одна страница
        (
            "https://example.com/news?id=5&ysclid=AAA",
            "https://example.com/news?id=5",
        ),
        (
            "https://example.com/news?ysclid=AAA&id=5",
            "https://example.com/news?id=5",
        ),
        (
            "https://example.com/news?utm_source=ya&id=5&yclid=1&sort=new",
            "https://example.com/news?id=5&sort=new",
        ),
        (
            "https://example.com/news?gclid=x&ymclid=y&fbclid=z",
            "https://example.com/news",
        ),
        (
            "https://example.com/news?id=5&ysclid=AAA#frag",
            "https://example.com/news?id=5",
        ),
        (
            "https://example.com/news?YsClId=AAA&UTM_campaign=x",
            "https://example.com/news",
        ),
        (
            "https://example.com/news?id=5&erid=Kra23&srsltid=1",
            "https://example.com/news?id=5",
        ),
    ],
)
def test_strip_tracking_keeps_real_params_wherever_marks_sit(raw, expected):
    assert strip_tracking_url(raw) == expected


def test_page_keys_ignore_click_ids_in_any_position():
    clean = page_url_key("https://example.com/news?id=5")
    assert page_url_key("https://example.com/news?id=5&ysclid=1") == clean
    assert page_url_key("https://example.com/news?ysclid=1&id=5") == clean
    assert page_url_key("https://www.example.com/news/?id=5&gclid=x&yclid=y") == clean


def test_is_tracking_param_covers_families():
    assert is_tracking_param("ysclid")
    assert is_tracking_param("YMCLID")
    assert is_tracking_param("utm_source")
    assert is_tracking_param("gad_campaignid")
    assert not is_tracking_param("id")
    assert not is_tracking_param("w")
    assert not is_tracking_param("page")
    assert not is_tracking_param("q")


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


def test_instagram_share_utm_source_is_the_same_page():
    from parser.urls import same_page_url

    share = (
        "https://www.instagram.com/djharps/"
        "?utm_source=ig_web_copy_link&utm_campaign=share&igsh=abc"
    )
    clean = "https://www.instagram.com/djharps/"
    assert strip_tracking_url(share) == "https://www.instagram.com/djharps/"
    assert page_url_key(share) == page_url_key(clean)
    assert same_page_url(share, clean)
    assert same_page_url(share, "https://instagram.com/djharps")
    assert not same_page_url(share, "https://www.instagram.com/miley/")


def test_numeric_from_is_pagination_not_a_tracking_mark():
    """``?from=20`` и ``?from=40`` — разные страницы ленты; ``?from=vk`` — метка источника."""
    assert page_url_key("https://x.ru/feed?from=20") != page_url_key("https://x.ru/feed?from=40")
    assert strip_tracking_url("https://x.ru/feed?from=20") == "https://x.ru/feed?from=20"
    assert strip_tracking_url("https://x.ru/a?from=vk&id=1") == "https://x.ru/a?id=1"
    assert is_tracking_param("from") and is_tracking_param("from", "telegram")
    assert not is_tracking_param("from", "20")
    assert not is_tracking_param("source", "3") and is_tracking_param("ref", "main")


def test_cyrillic_domain_and_its_punycode_are_one_site():
    from parser.urls import ascii_host

    assert ascii_host("сайт.рф") == "xn--80aswg.xn--p1ai"
    assert normalize_domain("https://www.сайт.рф/") == "xn--80aswg.xn--p1ai"
    assert normalize_domain("https://Сайт.РФ/") == normalize_domain("https://xn--80aswg.xn--p1ai/")
    assert page_url_key("https://сайт.рф/news") == page_url_key("https://xn--80aswg.xn--p1ai/news")


def test_non_ascii_path_and_its_percent_form_are_one_key():
    assert page_url_key("https://x.ru/Новости") == page_url_key("https://x.ru/%D0%9D%D0%BE%D0%B2%D0%BE%D1%81%D1%82%D0%B8")
    assert page_url_key("https://x.ru/Новости").isascii()


@pytest.mark.parametrize("old, new", [
    ("example.com/a?b=1", "example.com/a?b=1"),  # ASCII — без изменений
    ("сайт.рф/news", "xn--80aswg.xn--p1ai/news"),
    ("сайт.рф:8080/Новости#page=2", "xn--80aswg.xn--p1ai:8080/%D0%9D%D0%BE%D0%B2%D0%BE%D1%81%D1%82%D0%B8#page=2"),
    ("x.ru/Новости", "x.ru/%D0%9D%D0%BE%D0%B2%D0%BE%D1%81%D1%82%D0%B8"),
])
def test_rekey_old_keys_matches_new_key_rules(old, new):
    from parser.urls import rekey

    assert rekey(old) == new
    assert rekey(rekey(old)) == rekey(old)  # повтор ничего не меняет


def test_rekey_equals_fresh_key():
    from parser.urls import rekey

    for url in ("https://сайт.рф/Новости?q=да", "https://www.пример.рф/a/", "http://сайт.рф:81/x#page=3"):
        old_like = page_url_key(url).replace("xn--80aswg.xn--p1ai", "сайт.рф")
        assert rekey(page_url_key(url)) == page_url_key(url)
        assert rekey(old_like) == page_url_key(url)
