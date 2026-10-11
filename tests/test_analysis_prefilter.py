"""Prefilter: декодирование в RGB, dHash, индекс почти-дубликатов."""

from __future__ import annotations

import io
import random

import pytest
from PIL import Image

from parser import imageinfo
from parser.analysis.decode import (
    DecodeError,
    MissingFileError,
    decode_rgb,
    dhash_image,
    load_rgb,
)
from parser.analysis.dedup import NearDupIndex, band_radius, decide, flip_masks


def encode(image: Image.Image, fmt: str, **kwargs) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


def gradient(width: int = 120, height: int = 80) -> Image.Image:
    image = Image.new("RGB", (width, height))
    image.putdata([(x * 2 % 256, y * 3 % 256, (x + y) % 256) for y in range(height) for x in range(width)])
    return image


# --- декодирование -----------------------------------------------------------------


def test_exif_orientation_is_applied():
    image = Image.new("RGB", (120, 80), (200, 10, 10))
    exif = Image.Exif()
    exif[0x0112] = 6  # повернуть на 90° по часовой
    decoded = decode_rgb(encode(image, "JPEG", exif=exif.tobytes()))
    assert decoded.size == (80, 120)
    assert decoded.mode == "RGB"


@pytest.mark.parametrize("mode", ["CMYK", "L", "LA", "RGBA", "1", "I;16"])
def test_modes_become_rgb(mode):
    if mode == "I;16":
        image = Image.new("I;16", (40, 30))
        image.putdata([i * 50 for i in range(40 * 30)])
        body = encode(image, "PNG")
    elif mode == "CMYK":
        body = encode(Image.new("CMYK", (40, 30), (0, 255, 255, 0)), "JPEG")
    elif mode in ("LA", "RGBA"):
        body = encode(Image.new(mode, (40, 30)), "PNG")
    else:
        body = encode(Image.new(mode, (40, 30)), "PNG")
    decoded = decode_rgb(body)
    assert decoded.mode == "RGB" and decoded.size == (40, 30)


def test_transparent_pixels_become_white():
    image = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    assert decode_rgb(encode(image, "PNG")).getpixel((5, 5)) == (255, 255, 255)
    palette = Image.new("P", (10, 10), 0)
    palette.info["transparency"] = 0
    assert decode_rgb(encode(palette, "PNG", transparency=0)).getpixel((1, 1)) == (255, 255, 255)


def test_animated_gif_uses_first_frame():
    frames = [Image.new("RGB", (20, 20), color) for color in ((250, 0, 0), (0, 0, 250))]
    body = encode(frames[0], "GIF", save_all=True, append_images=frames[1:], duration=100)
    red, green, blue = decode_rgb(body).getpixel((10, 10))
    assert red > 200 and blue < 50


def test_avif_is_decoded_when_pillow_supports_it():
    from PIL import features

    if not features.check("avif"):
        pytest.skip("Pillow собран без AVIF")
    decoded = decode_rgb(encode(Image.new("RGB", (64, 48), (10, 200, 10)), "AVIF"))
    assert decoded.size == (64, 48)


def test_heic_without_plugin_and_garbage_are_decode_errors():
    from parser.analysis import decode

    heic_head = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + b"\x00" * 64
    if not decode.HEIF_AVAILABLE:
        with pytest.raises(DecodeError):
            decode_rgb(heic_head)
    with pytest.raises(DecodeError):
        decode_rgb(b"<html>not an image</html>")
    with pytest.raises(DecodeError):
        decode_rgb(b"")
    # режем пополам, а не по фиксированному байту: zlib-ng в Linux-колёсах Pillow
    # жмёт сильнее, и PNG целиком помещался в «первые 200 байт» (CI не падал там, где должен)
    whole = encode(gradient(), "PNG")
    truncated = whole[: len(whole) // 2]
    with pytest.raises(DecodeError):
        decode_rgb(truncated)


def test_broken_exif_does_not_reject_readable_image(monkeypatch):
    from parser.analysis import decode

    def explode(image):
        raise SyntaxError("broken EXIF")

    monkeypatch.setattr(decode.ImageOps, "exif_transpose", explode)
    decoded = decode_rgb(encode(gradient(), "JPEG"))
    assert decoded.size == (120, 80)


def test_missing_file(tmp_path):
    with pytest.raises(MissingFileError):
        load_rgb(str(tmp_path / "nope.jpg"))
    with pytest.raises(MissingFileError):
        load_rgb(str(tmp_path))


def test_dhash_matches_collector_algorithm():
    body = encode(gradient(), "PNG")
    assert dhash_image(decode_rgb(body)) == imageinfo.dhash(body)


# --- почти-дубликаты ----------------------------------------------------------------


def test_band_neighbourhood_size():
    assert band_radius(6) == 1 and band_radius(3) == 0 and band_radius(10) == 2
    assert flip_masks(0) == [0]
    assert len(flip_masks(1)) == 17
    assert len(flip_masks(2)) == 1 + 16 + 120
    assert all(bin(m).count("1") <= 2 for m in flip_masks(2))


@pytest.mark.parametrize("threshold", [0, 3, 6, 10])
def test_index_is_exact_for_any_threshold(threshold):
    rng = random.Random(threshold)
    index = NearDupIndex(threshold)
    base = rng.getrandbits(64)
    index.add("base", f"{base:016x}", area=1)
    for distance in range(0, threshold + 4):
        for _ in range(5):
            probe = flip_bits(base, distance, rng)
            found = [m.key for m in index.query(f"{probe:016x}")]
            assert found == (["base"] if distance <= threshold else []), distance


def flip_bits(value: int, count: int, rng: random.Random) -> int:
    for bit in rng.sample(range(64), count):
        value ^= 1 << bit
    return value


def test_index_finds_everything_within_threshold():
    rng = random.Random(1)
    index = NearDupIndex(6)
    base = rng.getrandbits(64)
    index.add("base", f"{base:016x}", area=100)
    for distance in range(0, 7):
        probe = flip_bits(base, distance, rng)
        [match] = index.query(f"{probe:016x}")
        assert match.key == "base" and match.distance == distance
    for distance in (7, 12, 30):
        probe = flip_bits(base, distance, rng)
        assert index.query(f"{probe:016x}") == []


def test_index_matches_bruteforce_on_random_hashes():
    rng = random.Random(2)
    index = NearDupIndex(6)
    stored = {}
    base = rng.getrandbits(64)
    for i in range(400):
        # половина — родственники base, половина — случайные
        value = flip_bits(base, rng.randint(0, 12), rng) if i % 2 else rng.getrandbits(64)
        stored[f"k{i}"] = value
        index.add(f"k{i}", f"{value:016x}", area=i)
    for _ in range(50):
        probe = flip_bits(base, rng.randint(0, 10), rng)
        expected = {k for k, v in stored.items() if bin(v ^ probe).count("1") <= 6}
        got = {m.key for m in index.query(f"{probe:016x}")}
        assert got == expected


def test_index_remove_and_disable():
    index = NearDupIndex(6)
    index.add("a", "00000000000000ff", area=10)
    assert [m.key for m in index.query("00000000000000fe")] == ["a"]
    index.remove("a")
    assert index.query("00000000000000fe") == [] and len(index) == 0
    off = NearDupIndex(-1)
    off.add("a", "00000000000000ff", area=10)
    assert off.query("00000000000000ff") == [] and not off.enabled


def test_decide_keeps_highest_resolution():
    index = NearDupIndex(6)
    index.add("old", "0f0f0f0f0f0f0f0f", area=200 * 150)
    matches = index.query("0f0f0f0f0f0f0f0e")
    assert decide("new", 100 * 75, matches).canonical == "old"
    bigger = decide("new", 400 * 300, matches)
    assert bigger.canonical is None and bigger.demote == ("old",)
    same = decide("new", 200 * 150, matches)
    assert same.canonical == "old"  # равенство — остаётся тот, кто пришёл раньше
    assert decide("new", 10, []).canonical is None



def test_canonical_is_the_largest_match_not_the_closest():
    """Ревью: C1 (100) ближе, C2 (1000) дальше — новая (500) не должна стать каноном."""
    from parser.analysis.dedup import Match

    c1 = Match(key="C1", distance=2, area=100)
    c2 = Match(key="C2", distance=5, area=1000)
    decision = decide("N", 500, [c1, c2])
    assert decision.canonical == "C2" and decision.demote == ()
    bigger = decide("N", 5000, [c1, c2])
    assert bigger.canonical is None and set(bigger.demote) == {"C1", "C2"}



def test_16bit_frame_keeps_its_exposure():
    """Ревью: тёмный 16-битный снимок растягивался до «светлого» (среднее 44 → 176)."""
    import io

    import numpy as np
    from PIL import Image

    from parser.analysis.decode import decode_rgb

    dark8 = np.full((64, 64), 40, dtype=np.uint8)
    dark8[20:40, 20:40] = 60
    wide = (dark8.astype(np.uint16) * 257)
    buf = io.BytesIO()
    Image.fromarray(wide).save(buf, format="PNG")  # Pillow откроет как I;16
    decoded = np.asarray(decode_rgb(buf.getvalue()).convert("L"), dtype=np.float64)
    assert abs(decoded.mean() - dark8.mean()) < 1.5
