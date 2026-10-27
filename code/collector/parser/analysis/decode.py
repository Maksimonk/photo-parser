"""Декодирование картинки для анализа: всегда RGB, всегда «как видит человек».

* EXIF-поворот применяется (``ImageOps.exif_transpose``): иначе портрет с
  телефона лежит на боку и детектор лиц его не находит.
* У анимаций (GIF/WebP/APNG) берётся первый кадр.
* CMYK / P / LA / RGBA / 16-битные режимы приводятся к RGB; прозрачность
  заливается нейтральным серым ``ALPHA_FILL`` (снимок с удалённым фоном): белый
  «осветлял» кадр и сбивал поправку на освещение у тона кожи, чёрный (так было в папках
  и выгрузке через OpenCV) делал снимок тёмным. Доля прозрачного — ``Decoded.alpha_share``
  (признак «фон удалён», ``analysis_images.alpha_share``).
* AVIF Pillow 12 читает сам. HEIC — только если установлен ``pillow_heif``,
  иначе ``decode_error``. Этим же чтением пользуются папки фото, zip-выгрузка и
  миниатюры дашборда — картинка везде одна и та же (OpenCV не читает AVIF/GIF/HEIC).

Разделение ошибок: файл пропал — ``MissingFileError`` (reject missing_file);
байты не декодируются — ``DecodeError`` (reject decode_error, повтор не поможет);
прочие ``OSError`` при чтении диска — обычное исключение, задание повторится.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

from PIL import Image, ImageOps

from .. import imageinfo  # noqa: F401 — выставляет Image.MAX_IMAGE_PIXELS против «бомб»

try:  # HEIC/HEIF — опционально
    import pillow_heif  # type: ignore[import-not-found]

    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except Exception:  # noqa: BLE001
    HEIF_AVAILABLE = False


T = TypeVar("T")

# чем залита прозрачность при анализе и в кропах; сменили — поменять и метку: по ней
# картинки, разобранные на старой заливке, досчитываются (``alpha.requeue_stale``)
ALPHA_FILL = (128, 128, 128)
ALPHA_FILL_TAG = "gray128"
LEGACY_FILL_TAG = "white"  # заливка анализа до 2026-10-27 (папки и выгрузка — чёрный)
TRANSPARENT_BELOW = 128  # пиксель с альфой ниже — «прозрачный» в доле alpha_share
_ALPHA_MODES = ("RGBA", "LA", "PA", "RGBa", "La")


@dataclass
class Decoded:
    """Картинка для анализа и доля прозрачного в ней."""

    rgb: Image.Image
    alpha_share: float = 0.0  # доля пикселей с альфой < TRANSPARENT_BELOW (0 — без прозрачности)
    has_alpha: bool = False  # есть хоть один не непрозрачный пиксель (заливка влияет на картинку)

    @property
    def fill_tag(self) -> Optional[str]:
        """Метка заливки для ``analysis_images.alpha_fill`` (None — заливать было нечего)."""
        return ALPHA_FILL_TAG if self.has_alpha else None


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
    return decode(body).rgb


def decode(body: bytes) -> Decoded:
    """Байты → ``Decoded`` (RGB с залитой прозрачностью + доля прозрачного)."""
    def make(frame: Image.Image) -> Decoded:
        share, has_alpha = transparency(frame)
        return Decoded(to_rgb(frame), share, has_alpha)

    return _with_frame(body, make)


def decode_rgba(body: bytes) -> Image.Image:
    """Байты → RGBA ``Image`` с EXIF-поворотом, прозрачность как есть (выгрузка «с альфой»)."""
    def make(frame: Image.Image) -> Image.Image:
        if frame.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
            return _wide_to_rgb(frame).convert("RGBA")
        return frame.convert("RGBA")

    return _with_frame(body, make)


def _with_frame(body: bytes, make: Callable[[Image.Image], T]) -> T:
    """``make`` над первым кадром (загружен, повёрнут по EXIF). Ошибка — ``DecodeError``."""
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
                return make(_oriented(im))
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


def load_bgr(path: str):
    """Файл → BGR ``numpy`` (вместо ``cv2.imread``: AVIF, GIF, EXIF, прозрачность — как в анализе)."""
    return to_bgr(load_rgb(path))


def _carries_alpha(im: Image.Image) -> bool:
    return im.mode in _ALPHA_MODES or (im.mode == "P" and "transparency" in im.info)


def transparency(im: Image.Image) -> tuple[float, bool]:
    """(доля пикселей с альфой < ``TRANSPARENT_BELOW``, есть ли не непрозрачные пиксели)."""
    if not _carries_alpha(im):
        return 0.0, False
    hist = im.convert("RGBA").getchannel("A").histogram()
    total = sum(hist) or 1
    return sum(hist[:TRANSPARENT_BELOW]) / total, any(hist[:255])


def measure_alpha(path: str) -> tuple[float, bool]:
    """Доля прозрачного по файлу (без поворота и заливки): JPEG и прочие без альфы — сразу 0.

    Ошибки чтения — ``MissingFileError`` / ``DecodeError``, как у ``decode``.
    """
    body = read_bytes(path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(io.BytesIO(body)) as im:
                if not _carries_alpha(im):
                    return 0.0, False
    except Exception as exc:  # noqa: BLE001 — любой сбой Pillow = файл не читается
        raise DecodeError(f"{type(exc).__name__}: {exc}") from exc
    return _with_frame(body, transparency)


def to_rgb(im: Image.Image, fill: tuple[int, int, int] = ALPHA_FILL) -> Image.Image:
    """Любой режим Pillow → RGB (копия, исходник не трогаем); прозрачность — на ``fill``."""
    mode = im.mode
    if mode == "RGB":
        return im.copy()
    if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        return _wide_to_rgb(im)
    if _carries_alpha(im):
        rgba = im.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (*fill, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return im.convert("RGB")


def _wide_to_rgb(im: Image.Image) -> Image.Image:
    """16/32-битные и float-кадры → 0..255 по разрядности, а не по факту.

    Растягивание фактического min..max (как было) делало тёмный 16-битный снимок
    «хорошо экспонированным» и искажало экспозицию и выгрузку (ревью). Теперь:
    I;16* — /257; I — как есть до 255, /257 до 65535, иначе min-max; F — ×255,
    если значения в [0, 1], иначе обрезка в 0..255. min-max — только крайний случай.
    """
    import numpy as np

    data = np.nan_to_num(np.asarray(im, dtype=np.float64))
    mode = im.mode or ""
    high = float(data.max()) if data.size else 0.0
    low = float(data.min()) if data.size else 0.0
    if mode.startswith("I;16"):
        scaled = data / 257.0
    elif mode == "I" and low >= 0 and high <= 255:
        scaled = data
    elif mode == "I" and low >= 0 and high <= 65535:
        scaled = data / 257.0
    elif mode == "F" and low >= 0.0 and high <= 1.0:
        scaled = data * 255.0
    elif mode == "F":
        scaled = data
    elif high > low:
        scaled = (data - low) * (255.0 / (high - low))
    else:
        scaled = np.zeros(data.shape)
    scaled = np.clip(scaled, 0, 255).astype(np.uint8)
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
