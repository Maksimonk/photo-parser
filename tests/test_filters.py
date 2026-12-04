"""Фильтры image/video и подбор расширения — на них держится весь перехват."""

from __future__ import annotations

import pytest

from parser.browser import upgrade_candidates
from parser.filters import ext_for, is_image, is_svg, is_tiny_beacon, is_tracker, is_video


@pytest.mark.parametrize(
    "url, content_type, expected",
    [
        ("https://x/a.jpg", "image/jpeg", True),
        ("https://x/a", "image/webp; charset=binary", True),
        # CDN без Content-Type — решает расширение
        ("https://x/a.png", "", True),
        ("https://x/a.png", "application/octet-stream", True),
        ("https://x/a.php", "", False),
        # сервер сказал html — расширение не важно
        ("https://x/a.jpg", "text/html", False),
        # видео не картинка
        ("https://x/a.mp4", "video/mp4", False),
        ("https://x/clip.webm", "", False),
        ("data:image/png;base64,AA", "", True),
        # вектор / логотипы — не фото
        ("https://x/logo.svg", "image/svg+xml", False),
        ("https://x/logo.svg", "", False),
        ("https://x/logo.svgz", "application/octet-stream", False),
        ("https://x/a", "image/svg+xml", False),
        ("data:image/svg+xml;base64,PHN2Zz4=", "", False),
        # Adobe Analytics на чужом домене — не картинка
        (
            "https://securemetrics.apple.com/b/ss/applestoreww/1/JS-2.23.0/s1?AQB=1",
            "image/gif",
            False,
        ),
        ("https://example.omtrdc.net/b/ss/rsid/1/H.24.4/s1", "image/gif", False),
    ],
)
def test_is_image(url, content_type, expected):
    assert is_image(url, content_type) is expected


def test_adobe_metrics_url_is_tracker():
    apple = (
        "https://securemetrics.apple.com/b/ss/applestoreww/1/JS-2.23.0/"
        "s56248042859380?AQB=1&pageName=apple+-+index"
    )
    assert is_tracker(apple)
    assert not is_image(apple, "image/gif")
    assert not is_tracker("https://www.apple.com/v/home/home.jpg")


def test_is_svg_by_type_and_extension():
    assert is_svg("https://x/logo.svg", "")
    assert is_svg("https://x/a", "image/svg+xml")
    assert is_svg("data:image/svg+xml;utf8,<svg/>", "")
    assert not is_svg("https://x/a.png", "image/png")


def test_tiny_beacon_is_1x1_not_real_photo():
    assert is_tiny_beacon(1, 1)
    assert is_tiny_beacon(1, 20)
    assert not is_tiny_beacon(16, 16)
    assert not is_tiny_beacon(None, 1)


def test_is_video_by_content_type_and_extension():
    assert is_video("https://x/a", "video/mp4")
    assert is_video("https://x/stream.m3u8", "")
    assert not is_video("https://x/a.jpg", "image/jpeg")


@pytest.mark.parametrize("url, ct", [
    ("https://x/ivan.tsoy.jpg", "image/jpeg"),       # транслит «Ц» → ts — не .ts
    ("https://x/mr.tsvetkov-portrait.webp", ""),
    ("https://x/best.movies/1.jpg", "image/jpeg"),  # .mov в середине пути
    ("https://x/a.mpdf/2.png", ""),
    ("https://x/clip.mp4", "image/jpeg"),          # сервер прямо сказал «картинка»
])
def test_video_extension_only_at_path_end(url, ct):
    assert not is_video(url, ct)


@pytest.mark.parametrize("url", ["https://x/seg-12.ts", "https://x/a.MOV", "https://x/m/manifest.mpd",
                                 "https://x/v.mp4?token=1"])
def test_video_extension_at_path_end_is_video(url):
    assert is_video(url, "")


@pytest.mark.parametrize(
    "content_type, url, expected",
    [
        ("image/jpeg", "https://x/whatever", ".jpg"),
        ("image/webp", "https://x/a.png", ".webp"),  # заголовок важнее расширения
        ("", "https://x/a.jpeg", ".jpg"),
        ("", "https://x/a.PNG?w=1", ".png"),
        ("", "https://x/no-extension", ".bin"),
    ],
)
def test_ext_for(content_type, url, expected):
    assert ext_for(content_type, url) == expected


def test_upgrade_candidates_strip_resize_markers():
    urls = ["https://cdn.x/resize/600x400/photos/a.jpg?w=600&utm_source=x"]
    candidates = upgrade_candidates(urls)
    assert urls[0] in candidates  # исходный URL остаётся первым кандидатом
    assert "https://cdn.x/photos/a.jpg?w=600&utm_source=x" in candidates
    # без дублей
    assert len(candidates) == len(set(candidates))


def test_wikimedia_thumbnail_upgrades_to_upload_original():
    thumb = ("https://thumb.wikimedia.org/wikipedia/commons/thumb/b/bd/"
             "A_Stream_of_Stars_over_Paranal.jpg/500px-A_Stream_of_Stars_over_Paranal.jpg")
    candidates = upgrade_candidates([thumb])
    assert ("https://upload.wikimedia.org/wikipedia/commons/b/bd/"
            "A_Stream_of_Stars_over_Paranal.jpg") in candidates
    # старый вид (миниатюра на upload.*) — по-прежнему тот же хост
    legacy = ("https://upload.wikimedia.org/wikipedia/commons/thumb/f/fe/X.jpg/250px-X.jpg")
    assert "https://upload.wikimedia.org/wikipedia/commons/f/fe/X.jpg" in upgrade_candidates([legacy])
