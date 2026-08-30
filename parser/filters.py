"""Decide which network responses are images (and not video)."""

from __future__ import annotations

from urllib.parse import urlparse, unquote

IMAGE_TYPES = (
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/gif",
    "image/bmp",
    "image/avif",
    "image/svg+xml",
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


def _path_lower(url: str) -> str:
    path = unquote(urlparse(url).path).lower()
    return path.split("?")[0]


def is_video(url: str, content_type: str) -> bool:
    ct = (content_type or "").lower().split(";")[0].strip()
    if ct.startswith("video/"):
        return True
    low = _path_lower(url)
    return any(m in low for m in VIDEO_MARKERS if m.startswith(".")) or any(
        m in ct for m in ("application/vnd.apple.mpegurl", "application/x-mpegurl")
    )


def is_image(url: str, content_type: str) -> bool:
    if is_video(url, content_type):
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
        return _path_lower(url).endswith(IMAGE_EXT)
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
        "image/svg+xml": ".svg",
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
