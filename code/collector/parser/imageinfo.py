"""Probe raw image bytes for technical metadata (Pillow is optional)."""

from __future__ import annotations

import io
import re
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

try:  # Pillow нужен только для метаданных; сбор картинок работает и без него
    from PIL import Image

    # Потолок против decompression bomb поднят до ~0.5 гигапикселя: панорамы
    # проходят, а специально раздутый файл вернёт ImageInfo()/None вместо OOM —
    # dhash декодирует картинку целиком, полностью снимать лимит нельзя.
    Image.MAX_IMAGE_PIXELS = 512_000_000
    _PIL_OK = True
except Exception:  # noqa: BLE001
    _PIL_OK = False


@contextmanager
def _quiet_pillow():
    """Битые/экзотические файлы — норма для краулера, warnings только шумят в CLI."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield

FORMAT_TO_MIME = {
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "avif": "image/avif",
    "tiff": "image/tiff",
    "ico": "image/x-icon",
    "svg": "image/svg+xml",
}

# Pillow SVG не открывает (нужен отдельный рендерер). Формат и размеры
# берём из разметки: корневой <svg>, width/height или viewBox.
_XML_DECL = re.compile(r"^<\?xml\b[^?]*\?>", re.IGNORECASE)
_COMMENT = re.compile(r"^<!--.*?-->", re.DOTALL)
_DOCTYPE_SVG = re.compile(r"^<!DOCTYPE\s+svg\b", re.IGNORECASE)
_SVG_OPEN = re.compile(r"<svg\b", re.IGNORECASE)
_SVG_ATTR = re.compile(
    r"""\b(width|height|viewbox)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""",
    re.IGNORECASE,
)
_SVG_LENGTH = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*(px)?$", re.IGNORECASE)
_SVG_VIEWBOX = re.compile(
    r"^\s*[+-]?[0-9.]+(?:e[+-]?[0-9]+)?[, ]+[+-]?[0-9.]+(?:e[+-]?[0-9]+)?[, ]+"
    r"([0-9.]+(?:e[+-]?[0-9]+)?)[, ]+([0-9.]+(?:e[+-]?[0-9]+)?)",
    re.IGNORECASE,
)


@dataclass
class ImageInfo:
    width: Optional[int] = None
    height: Optional[int] = None
    format: Optional[str] = None
    color_mode: Optional[str] = None
    frame_count: Optional[int] = None
    # EXIF без координат (GPS не читается): дата съёмки, камера, объектив, экспозиция, автор
    exif: dict[str, Any] = field(default_factory=dict)


# EXIF: имя → номер тега. Главный IFD и Exif-IFD; GPS-IFD (0x8825) не читается намеренно
_EXIF_MAIN = {"make": 271, "model": 272, "software": 305, "datetime": 306, "artist": 315,
              "copyright": 33432, "orientation": 274, "description": 270}
_EXIF_SUB = {"datetime_original": 36867, "lens": 42036, "f_number": 33437, "exposure_time": 33434,
             "iso": 34855, "focal_length": 37386}


def _exif_value(value: Any) -> Any:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        value = value.replace("\x00", "").strip()
        return value[:200] or None
    if isinstance(value, (int, bool)):
        return int(value)
    try:
        number = float(value)  # IFDRational и т. п.
    except (TypeError, ValueError):
        return None
    return round(number, 6) if number == number else None


def read_exif(im: Any) -> dict[str, Any]:
    """Короткая выжимка EXIF для metadata_json; ошибки EXIF не мешают сбору."""
    try:
        exif = im.getexif()
    except Exception:  # noqa: BLE001
        return {}
    if not exif:
        return {}
    out: dict[str, Any] = {}
    for name, tag in _EXIF_MAIN.items():
        value = _exif_value(exif.get(tag))
        if value is not None:
            out[name] = value
    try:
        sub = exif.get_ifd(0x8769)
    except Exception:  # noqa: BLE001
        sub = {}
    for name, tag in _EXIF_SUB.items():
        value = _exif_value(sub.get(tag)) if sub else None
        if value is not None:
            out[name] = value
    return out


def pillow_available() -> bool:
    return _PIL_OK


def probe(body: bytes) -> ImageInfo:
    """Размер/формат/палитра из самих байтов, без сети и без повторного чтения."""
    if not body:
        return ImageInfo()
    svg = _probe_svg(body)
    if svg is not None:
        return svg
    if not _PIL_OK:
        return ImageInfo()
    try:
        with _quiet_pillow(), Image.open(io.BytesIO(body)) as im:
            frames = getattr(im, "n_frames", 1)
            return ImageInfo(
                width=im.width,
                height=im.height,
                format=(im.format or "").lower() or None,
                color_mode=im.mode or None,
                frame_count=int(frames) if frames else 1,
            )
    except Exception:  # noqa: BLE001 — битые/незнакомые файлы не должны ломать сбор
        return ImageInfo()


def _decode_head(body: bytes, limit: int = 8192) -> str:
    head = body[:limit]
    if head.startswith(b"\xef\xbb\xbf"):
        head = head[3:]
    return head.decode("utf-8", errors="replace")


def _strip_svg_preamble(text: str) -> str:
    s = text.lstrip()
    decl = _XML_DECL.match(s)
    if decl:
        s = s[decl.end() :].lstrip()
    while True:
        comment = _COMMENT.match(s)
        if not comment:
            break
        s = s[comment.end() :].lstrip()
    return s


def _is_svg_document(text: str) -> bool:
    head = _strip_svg_preamble(text)
    return bool(_DOCTYPE_SVG.match(head) or _SVG_OPEN.match(head))


def _svg_length(value: str) -> Optional[int]:
    match = _SVG_LENGTH.match((value or "").strip())
    if not match:
        return None
    number = float(match.group(1))
    if number <= 0:
        return None
    return int(round(number))


def _svg_viewbox_size(value: str) -> tuple[Optional[int], Optional[int]]:
    match = _SVG_VIEWBOX.match((value or "").replace(",", " "))
    if not match:
        return None, None
    width, height = float(match.group(1)), float(match.group(2))
    return (
        int(round(width)) if width > 0 else None,
        int(round(height)) if height > 0 else None,
    )


def _probe_svg(body: bytes) -> Optional[ImageInfo]:
    text = _decode_head(body, 16_384)
    if not _is_svg_document(text):
        return None
    width = height = None
    view_w = view_h = None
    head = _strip_svg_preamble(text)
    opened = _SVG_OPEN.search(head)
    if opened:
        end = head.find(">", opened.start())
        tag = head[opened.start() : end + 1] if end != -1 else head[opened.start() : opened.start() + 800]
        for name, double, single, bare in _SVG_ATTR.findall(tag):
            value = double or single or bare
            key = name.lower()
            if key == "width":
                width = _svg_length(value)
            elif key == "height":
                height = _svg_length(value)
            elif key == "viewbox":
                view_w, view_h = _svg_viewbox_size(value)
    return ImageInfo(
        width=width or view_w,
        height=height or view_h,
        format="svg",
    )


# --- проверка «это действительно картинка» ---------------------------------

PHASH_ALGO = "dhash8"
DEFAULT_MAX_BYTES = 50 * 1024 * 1024
# расширение файла по настоящему формату (Pillow), а не по Content-Type
FORMAT_EXT = {
    "jpeg": ".jpg",
    "mpo": ".jpg",
    "png": ".png",
    "webp": ".webp",
    "gif": ".gif",
    "bmp": ".bmp",
    "avif": ".avif",
    "tiff": ".tif",
    "ico": ".ico",
    "heif": ".heic",
}


@dataclass
class Verdict:
    """Итог проверки байтов ответа.

    ``ok`` — можно сохранять файл. Иначе ``reason`` — машинная причина, а
    ``row_status`` — что писать в images: ``None`` (строку не заводим: трекер,
    иконка, пустое тело), ``skipped`` (не картинка / слишком большая) или
    ``failed`` (картинка обрезана или не декодируется).
    """

    ok: bool
    info: ImageInfo
    reason: Optional[str] = None
    row_status: Optional[str] = None
    phash: Optional[str] = None
    detail: str = ""


def _looks_like_text(body: bytes) -> bool:
    head = body[:512].lstrip().lower()
    return head.startswith((b"<", b"{", b"[")) or b"<html" in head or b"<!doctype" in head


def _dhash_of(im, size: int = 8) -> Optional[str]:
    try:
        small = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        pixels = small.tobytes()
    except Exception:  # noqa: BLE001
        return None
    bits = 0
    for row in range(size):
        base = row * (size + 1)
        for col in range(size):
            bits <<= 1
            if pixels[base + col] > pixels[base + col + 1]:
                bits |= 1
    return f"{bits:016x}"


def validate(
    body: bytes,
    *,
    min_side: int = 2,
    max_bytes: int = DEFAULT_MAX_BYTES,
    min_width: int = 0,
    min_height: int = 0,
) -> Verdict:
    """Проверить тело ответа до записи на диск.

    Порядок: пусто → размер → SVG → Pillow открывает (иначе «не картинка») →
    пиксель-трекер 1×N → меньше ``min_side`` → полное декодирование первого кадра
    (обрезанный JPEG/PNG ловится здесь). JPEG декодируется в режиме ``draft`` —
    в 8 раз меньше пикселей, но весь поток читается, так что обрыв всё равно виден.
    Заодно считается dHash: второй раз картинку декодировать не нужно.
    """
    if not body:
        return Verdict(False, ImageInfo(), "empty_body")
    if max_bytes and len(body) > max_bytes:
        return Verdict(False, ImageInfo(), "too_large", "skipped", detail=f"{len(body)} bytes")
    svg = _probe_svg(body)
    if svg is not None:
        return Verdict(False, svg, "svg")
    if not _PIL_OK:
        # без Pillow проверить нельзя — сохраняем как раньше, формат неизвестен
        return Verdict(True, ImageInfo())
    try:
        with _quiet_pillow(), Image.open(io.BytesIO(body)) as im:
            fmt = (im.format or "").lower() or None
            frames = getattr(im, "n_frames", 1)
            info = ImageInfo(
                width=im.width,
                height=im.height,
                format=fmt,
                color_mode=im.mode or None,
                frame_count=int(frames) if frames else 1,
                exif=read_exif(im),
            )
            if min(im.width, im.height) <= 1:
                return Verdict(False, info, "tracker")
            if min_side and min(im.width, im.height) < min_side:
                return Verdict(False, info, "too_small", detail=f"{im.width}x{im.height}")
            # мелкое фото (по умолчанию меньше 300 × 300, настройки min_image_width / min_image_height):
            # не сохраняется вовсе — ни файла, ни строки в базе
            if (min_width and im.width < min_width) or (min_height and im.height < min_height):
                return Verdict(False, info, "too_small",
                               detail=f"{im.width}x{im.height} < {min_width or 0}x{min_height or 0}")
            if fmt == "jpeg":
                im.draft("RGB", (max(1, im.width // 8), max(1, im.height // 8)))
            try:
                im.load()
            except Exception as exc:  # noqa: BLE001 — обрыв потока, битые данные
                return Verdict(False, info, "truncated", "failed", detail=f"{type(exc).__name__}: {exc}"[:200])
            return Verdict(True, info, phash=_dhash_of(im))
    except Image.DecompressionBombError as exc:
        return Verdict(False, ImageInfo(), "too_many_pixels", "skipped", detail=str(exc)[:200])
    except Exception:  # noqa: BLE001 — Pillow не узнал формат
        kind = "text" if _looks_like_text(body) else "binary"
        return Verdict(False, ImageInfo(), "not_an_image", "skipped", detail=kind)


def ext_for_format(fmt: Optional[str]) -> Optional[str]:
    return FORMAT_EXT.get((fmt or "").lower())


def mime_for_format(fmt: Optional[str], fallback: str = "") -> Optional[str]:
    if fmt and fmt in FORMAT_TO_MIME:
        return FORMAT_TO_MIME[fmt]
    fallback = (fallback or "").split(";")[0].strip().lower()
    return fallback or None


def dhash(body: bytes, size: int = 8) -> Optional[str]:
    """64-битный перцептивный хэш (difference hash) в hex.

    Устойчив к масштабированию, перекодированию и небольшой смене яркости —
    именно то, что нужно для «визуально та же картинка». Считается на
    уменьшенной серой копии, поэтому не требует numpy/scipy.
    """
    if not _PIL_OK or not body:
        return None
    try:
        with _quiet_pillow(), Image.open(io.BytesIO(body)) as im:
            small = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
            pixels = small.tobytes()
        bits = 0
        for row in range(size):
            base = row * (size + 1)
            for col in range(size):
                bits <<= 1
                if pixels[base + col] > pixels[base + col + 1]:
                    bits |= 1
        return f"{bits:016x}"
    except Exception:  # noqa: BLE001
        return None


def hamming_distance(left: str, right: str) -> Optional[int]:
    """Расстояние между двумя hex-хэшами: 0 — идентичны, <=10 — обычно копия."""
    try:
        return bin(int(left, 16) ^ int(right, 16)).count("1")
    except (TypeError, ValueError):
        return None
