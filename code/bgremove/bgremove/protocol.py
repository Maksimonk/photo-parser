"""Обмен с сервисом (D-093): картинки — PNG / JPEG в base64 внутри JSON, маски — PNG 0/255.

Запрос ``POST /v1/remove`` (``application/json``)::

    {"image": "<base64 PNG/JPEG/WebP>",
     "points": [[x, y], ...],          # необязательно: 478 точек MediaPipe Face Mesh в пикселях снимка
     "neighbours": [[x0, y0, x1, y1]], # необязательно: рамки лиц соседей в пикселях снимка
     "outside": "<base64 PNG>",        # необязательно: маска «за краем исходного фото» (≠0 — всегда фон)
     "trim": true,                     # лишнее вне силуэта «голова + плечи» по точкам — фон
     "color": "#FFFFFF",               # цвет фона
     "return": ["mask", "image"]}      # что вернуть: mask, image, rgba

Ответ: ``{"width", "height", "mask": "<base64 PNG>", "image": "<base64 PNG>", "metrics", "engine"}``;
маска — чёрно-белый PNG того же размера (255 — человек, 0 — фон), её можно хранить и использовать снова.

Можно проще: ``POST /v1/remove`` с телом-картинкой (``Content-Type: image/*``) — ответ PNG на белом фоне;
``?out=mask`` — маска, ``?out=rgba`` — PNG с прозрачным фоном.
"""

from __future__ import annotations

import base64
import re
from typing import Any, Optional

import numpy as np

MAX_SIDE = 8000


def decode_image(data: bytes) -> np.ndarray:
    """Байты картинки → BGR uint8 (поворот по EXIF применяется, прозрачность отбрасывается)."""
    import cv2

    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("картинка не читается")
    if max(img.shape[:2]) > MAX_SIDE:
        raise ValueError(f"картинка больше {MAX_SIDE} px по стороне")
    return img


def decode_mask(data: bytes) -> np.ndarray:
    import cv2

    m = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError("маска не читается")
    return (m > 0).astype(np.uint8)


def png(image: np.ndarray) -> bytes:
    """Без потерь: пиксели человека в ответе — ровно пиксели снимка."""
    import cv2

    ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("не удалось закодировать PNG")
    return buf.tobytes()


def mask_png(mask: np.ndarray) -> bytes:
    return png((mask > 0).astype(np.uint8) * 255)


def rgba_png(bgr: np.ndarray, mask: np.ndarray) -> bytes:
    """Снимок с прозрачностью по маске (0 или 255 — граница чёткая): человек как есть, фон прозрачный."""
    return png(np.dstack([bgr[..., :3], (mask > 0).astype(np.uint8) * 255]))


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def unb64(text: str) -> bytes:
    if "," in text[:100] and text.startswith("data:"):
        text = text.split(",", 1)[1]
    return base64.b64decode(text, validate=False)


def parse_color(value: Any) -> tuple[int, int, int]:
    """``#RRGGBB`` / ``#RGB`` → BGR; иначе белый."""
    text = str(value or "").strip().lstrip("#")
    if re.fullmatch(r"[0-9a-fA-F]{3}", text):
        text = "".join(ch * 2 for ch in text)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", text):
        return 255, 255, 255
    r, g, b = int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
    return b, g, r


def parse_points(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    pts = np.asarray(value, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 455:
        raise ValueError("points: нужен список из 478 пар [x, y] (MediaPipe Face Mesh)")
    return pts[:, :2]


def parse_boxes(value: Any) -> list[tuple[float, float, float, float]]:
    out = []
    for box in value or []:
        x0, y0, x1, y1 = (float(v) for v in box)
        if x1 > x0 and y1 > y0:
            out.append((x0, y0, x1, y1))
    return out


__all__ = ["decode_image", "decode_mask", "png", "mask_png", "rgba_png", "b64", "unb64", "parse_color", "parse_points",
           "parse_boxes"]
