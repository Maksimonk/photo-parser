"""Decide which network responses are images (and not video)."""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import urlparse, unquote

IMAGE_TYPES = (
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/gif",
    "image/bmp",
    "image/avif",
    "image/x-icon",
    "image/vnd.microsoft.icon",
)

VIDEO_MARKERS = (
    "video/",
    ".mp4",
    ".webm",
    ".mkv",
    ".mov",
    ".m4v",
    ".m3u8",
    ".ts",
    ".mpd",
)

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".avif", ".svg", ".ico")
SKIP_IMAGE_EXT = (".svg", ".svgz")

# Счётчики и пиксели аналитики отвечают image/gif, но это не картинки страницы.
# Хосты — выделенные коллекторы; /b/ss/ — Adobe AppMeasurement на любом домене
# (в т.ч. securemetrics.apple.com).
TRACKER_HOST_SUFFIXES = (
    "omtrdc.net",
    "2o7.net",
    "demdex.net",
    "everesttech.net",
    "google-analytics.com",
    "scorecardresearch.com",
    "quantserve.com",
    "mc.yandex.ru",
    "mc.yandex.com",
)
# картинки капчи (reCAPTCHA/hCaptcha: payload, иконки) — не контент страницы
TRACKER_PATH_MARKERS = ("/b/ss/", "/recaptcha/", "/hcaptcha/")


def _path_lower(url: str) -> str:
    path = unquote(urlparse(url).path).lower()
    return path.split("?")[0]


# расширение видео — только в конце пути (раньше — подстрокой: ``ivan.tsoy.jpg``, ``best.movies/1.jpg``
# считались видео: транслит «Ц» → ts)
_VIDEO_EXT_RE = re.compile(
    r"(?:" + "|".join(re.escape(m) for m in VIDEO_MARKERS if m.startswith(".")) + r")/?$")


def is_video(url: str, content_type: str) -> bool:
    ct = (content_type or "").lower().split(";")[0].strip()
    if ct.startswith("video/"):
        return True
    if ct.startswith("image/"):
        return False  # сервер прямо сказал «картинка» — расширение в адресе не важно
    if ct in ("application/vnd.apple.mpegurl", "application/x-mpegurl", "application/dash+xml"):
        return True
    return bool(_VIDEO_EXT_RE.search(_path_lower(url)))


def is_tracker(url: str) -> bool:
    """Adobe/GA/comScore и т.п.: запрос маскируется под картинку."""
    if not url or url.startswith("data:"):
        return False
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = _path_lower(url)
    if any(marker in path for marker in TRACKER_PATH_MARKERS):
        return True
    return any(host == suffix or host.endswith("." + suffix) for suffix in TRACKER_HOST_SUFFIXES)


def is_tiny_beacon(width: Optional[int], height: Optional[int]) -> bool:
    """1×N / N×1 — типичный tracking pixel, не фото."""
    if width is None or height is None:
        return False
    return min(width, height) <= 1


def is_svg(url: str, content_type: str = "") -> bool:
    """Логотипы и вектор: не фото, в датасет не берём."""
    ct = (content_type or "").lower().split(";")[0].strip()
    if "svg" in ct:
        return True
    low_url = (url or "").lower()
    if low_url.startswith("data:image/svg"):
        return True
    path = _path_lower(url)
    return path.endswith(SKIP_IMAGE_EXT)


def is_image(url: str, content_type: str) -> bool:
    if is_video(url, content_type):
        return False
    if is_tracker(url):
        return False
    if is_svg(url, content_type):
        return False
    if (url or "").startswith("data:"):
        return (content_type or "").lower().startswith("image/") or url.startswith("data:image/")
    ct = (content_type or "").lower().split(";")[0].strip()
    if ct.startswith("image/"):
        return True
    if ct in IMAGE_TYPES:
        return True
    # some CDNs omit Content-Type — fall back to extension
    if not ct or ct in ("application/octet-stream", "binary/octet-stream"):
        return _path_lower(url).endswith(IMAGE_EXT) and not is_svg(url, content_type)
    return False


def ext_for(content_type: str, url: str) -> str:
    ct = (content_type or "").lower().split(";")[0].strip()
    mapping = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "image/gif": ".gif",
        "image/bmp": ".bmp",
        "image/avif": ".avif",
        "image/x-icon": ".ico",
        "image/vnd.microsoft.icon": ".ico",
    }
    if ct in mapping:
        return mapping[ct]
    path = _path_lower(url)
    for ext in IMAGE_EXT:
        if path.endswith(ext):
            return ".jpg" if ext == ".jpeg" else ext
    return ".bin"
