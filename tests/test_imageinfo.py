"""probe/dhash: метаданные из байтов, устойчивость к мусору и image-бомбам."""

from __future__ import annotations

import struct
import zlib

from conftest import make_png

from parser.imageinfo import ImageInfo, dhash, hamming_distance, mime_for_format, probe


def fake_huge_png(width: int = 100_000, height: int = 100_000) -> bytes:
    """Валидный PNG-заголовок, объявляющий 10 гигапикселей (тело не нужно)."""
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    chunk = b"IHDR" + ihdr
    return signature + struct.pack(">I", len(ihdr)) + chunk + struct.pack(">I", zlib.crc32(chunk))


def test_probe_reads_real_metadata():
    info = probe(make_png(width=12, height=7))
    assert (info.width, info.height, info.format) == (12, 7, "png")
    assert info.frame_count == 1 and info.color_mode == "RGB"


def test_probe_and_dhash_survive_garbage():
    assert probe(b"") == ImageInfo()
    assert probe(b"not an image at all") == ImageInfo()
    assert dhash(b"not an image") is None


def test_decompression_bomb_is_rejected_not_decoded():
    bomb = fake_huge_png()
    assert probe(bomb) == ImageInfo()  # защита Pillow сработала, процесс жив
    assert dhash(bomb) is None


def test_dhash_is_stable_and_comparable():
    a = dhash(make_png(width=64, height=48, color=(200, 30, 30)))
    b = dhash(make_png(width=32, height=24, color=(200, 30, 30)))  # та же картинка меньше
    assert a is not None and len(a) == 16
    assert hamming_distance(a, b) == 0
    assert hamming_distance(a, "z" * 16) is None


def test_probe_reads_svg_without_pillow():
    body = (
        b'<?xml version="1.0"?>\n'
        b"<!-- logo -->\n"
        b'<svg xmlns="http://www.w3.org/2000/svg" width="24px" height="16" viewBox="0 0 48 32">'
        b'<circle cx="8" cy="8" r="8"/></svg>'
    )
    info = probe(body)
    assert (info.width, info.height, info.format) == (24, 16, "svg")


def test_probe_svg_uses_viewbox_when_width_is_percent():
    body = b'<svg viewBox="0 0 512 256" width="100%" height="100%"></svg>'
    info = probe(body)
    assert (info.width, info.height, info.format) == (512, 256, "svg")


def test_probe_does_not_treat_html_with_embedded_svg_as_svg():
    html = b"<!DOCTYPE html><html><body><svg width='10' height='10'></svg></body></html>"
    assert probe(html) == ImageInfo()


def test_mime_for_format_prefers_known_format():
    assert mime_for_format("png", "application/octet-stream") == "image/png"
    assert mime_for_format(None, "image/webp; charset=x") == "image/webp"
    assert mime_for_format(None, "") is None
