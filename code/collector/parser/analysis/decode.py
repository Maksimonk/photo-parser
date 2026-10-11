"""Декодирование картинки для анализа: всегда RGB, всегда «как видит человек».

* EXIF-поворот применяется (``ImageOps.exif_transpose``): иначе портрет с
  телефона лежит на боку и детектор лиц его не находит.
* У анимаций (GIF/WebP/APNG) берётся первый кадр.
* CMYK / P / LA / RGBA / 16-битные режимы приводятся к RGB; прозрачность
  заливается белым (как её показывает браузер на светлой странице).
* AVIF Pillow 12 читает сам. HEIC — только если установлен ``pillow_heif``,
  иначе ``decode_error``.

Разделение ошибок: файл пропал — ``MissingFileError`` (reject missing_file);
байты не декодируются — ``DecodeError`` (reject decode_error, повтор не поможет);
прочие ``OSError`` при чтении диска — обычное исключение, задание повторится.
"""

from __future__ import annotations

import io
import warnings
from typing import Optional

from PIL import Image, ImageOps

from .. import imageinfo  # noqa: F401 — выставляет Image.MAX_IMAGE_PIXELS против «бомб»

try:  # HEIC/HEIF — опционально
    import pillow_heif  # type: ignore[import-not-found]

    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except Exception:  # noqa: BLE001
    HEIF_AVAILABLE = False


class DecodeError(Exception):
    """Байты есть, но картинку из них не получить."""


class MissingFileError(Exception):
    """Строка в БД есть, файла на диске нет."""


def read_bytes(path: str) -> bytes:
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except FileNotFoundError as exc:
        raise MissingFileError(path) from exc
    except IsADirectoryError as exc:
        raise MissingFileError(path) from exc


def decode_rgb(body: bytes) -> Image.Image:
    """Байты → RGB ``Image`` с применённым EXIF-поворотом. Ошибка — ``DecodeError``."""
    if not body:
        raise DecodeError("пустой файл")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(io.BytesIO(body)) as im:
                try:
                    im.seek(0)
                except EOFError:
                    pass
                im.load()
                return to_rgb(_oriented(im))
    except DecodeError:
        raise
    except Image.DecompressionBombError as exc:
        raise DecodeError(f"слишком большая картинка: {exc}") from exc
    except MemoryError as exc:
        raise DecodeError("не хватило памяти на декодирование") from exc
    except Exception as exc:  # noqa: BLE001 — любой сбой Pillow = файл не читается
        raise DecodeError(f"{type(exc).__name__}: {exc}") from exc


def _oriented(im: Image.Image) -> Image.Image:
    """EXIF-поворот; битый EXIF — не повод выбрасывать читаемую картинку."""
    try:
        oriented = ImageOps.exif_transpose(im)
    except Exception:  # noqa: BLE001
        return im
    return oriented if oriented is not None else im


def load_rgb(path: str) -> Image.Image:
    return decode_rgb(read_bytes(path))


def to_rgb(im: Image.Image) -> Image.Image:
    """Любой режим Pillow → RGB (копия, исходник не трогаем)."""
    mode = im.mode
    if mode == "RGB":
        return im.copy()
    if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        return _wide_to_rgb(im)
    has_alpha = mode in ("RGBA", "LA", "PA", "RGBa", "La") or (
        mode == "P" and "transparency" in im.info
    )
    if has_alpha:
        rgba = im.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return im.convert("RGB")


def _wide_to_rgb(im: Image.Image) -> Image.Image:
    """16/32-битные и float-кадры: растянуть фактический диапазон в 0..255."""
    import numpy as np

    data = np.asarray(im, dtype=np.float64)
    low = float(np.nanmin(data)) if data.size else 0.0
    high = float(np.nanmax(data)) if data.size else 0.0
    if high <= low:
        scaled = np.zeros(data.shape, dtype=np.uint8)
    else:
        scaled = np.clip((data - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    # двумерный uint8 Pillow сам открывает как режим L
    return Image.fromarray(scaled).convert("RGB")


def to_bgr(im: Image.Image):
    """RGB ``Image`` → BGR ``numpy`` (формат OpenCV)."""
    import numpy as np

    array = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(array[:, :, ::-1])


def dhash_image(im: Image.Image, size: int = 8) -> Optional[str]:
    """Тот же 64-битный dHash, что ``imageinfo.dhash``, но по уже декодированному кадру.

    Считаем по повёрнутому (EXIF) первому кадру: так телефонный портрет и его
    «правильно сохранённая» копия дают один хэш. Алгоритм бит-в-бит как в
    коллекторе: серый, LANCZOS до (size+1)×size, сравнение соседей по строке.
    """
    try:
        small = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    except Exception:  # noqa: BLE001
        return None
    pixels = small.tobytes()
    bits = 0
    for row in range(size):
        base = row * (size + 1)
        for col in range(size):
            bits <<= 1
            if pixels[base + col] > pixels[base + col + 1]:
                bits |= 1
    return f"{bits:016x}"
