"""Общие заготовки тестов анализа: поддельные детектор/эмбеддер, синтетические фото.

Модели и сеть не нужны: «мир» (``FakeWorld``) знает, какие лица есть на
картинке данного размера, детектор и эмбеддер читают его. Размер кадра —
ключ, поэтому у каждой тестовой картинки он свой.
"""

from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from PIL import Image

from parser import config
from parser.analysis.detectors import Detection
from parser.db import ImageRecord, ImageRepository

EMBED_DIM = 16


class FakeClock:
    """Управляемые часы: ``now()`` для очереди и конвейера."""

    def __init__(self, start: float = 1_000_000.0):
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += float(seconds)


def template_landmarks(x: float, y: float, w: float, h: float) -> np.ndarray:
    """5 точек фронтального лица внутри рамки (пропорции как у YuNet)."""
    return np.array(
        [
            [x + 0.30 * w, y + 0.40 * h],
            [x + 0.70 * w, y + 0.40 * h],
            [x + 0.50 * w, y + 0.60 * h],
            [x + 0.35 * w, y + 0.80 * h],
            [x + 0.65 * w, y + 0.80 * h],
        ],
        dtype=np.float32,
    )


@dataclass
class FakeFace:
    box: tuple[float, float, float, float]  # доли кадра: x, y, w, h
    identity: int
    score: float = 0.95


@dataclass
class FakeWorld:
    faces: dict[tuple[int, int], list[FakeFace]] = field(default_factory=dict)
    noise: float = 0.05

    def add(self, size: tuple[int, int], faces: list[FakeFace]) -> None:
        self.faces[(int(size[0]), int(size[1]))] = list(faces)

    def lookup(self, bgr: np.ndarray) -> list[FakeFace]:
        height, width = bgr.shape[:2]
        return self.faces.get((width, height), [])

    def identity_vector(self, identity: int) -> np.ndarray:
        """Ортогональные личности: случайные 16-мерные векторы бывают похожи."""
        vector = np.zeros(EMBED_DIM, dtype=np.float32)
        vector[identity % EMBED_DIM] = 1.0
        return vector


class FakeDetector:
    name = "fake"
    version = "1"

    def __init__(self, world: FakeWorld, *, hook: Optional[Callable[[int], None]] = None):
        self.world = world
        self.calls = 0
        self.hook = hook

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        self.calls += 1
        if self.hook is not None:
            self.hook(self.calls)
        height, width = bgr.shape[:2]
        result = []
        for face in self.world.lookup(bgr):
            fx, fy, fw, fh = face.box
            x, y, w, h = fx * width, fy * height, fw * width, fh * height
            result.append(Detection(x, y, w, h, face.score, template_landmarks(x, y, w, h)))
        return result


class FakeEmbedder:
    name = "fake-emb"
    version = "1"
    dim = EMBED_DIM

    def __init__(self, world: FakeWorld):
        self.world = world
        self.calls = 0

    def embed(self, bgr: np.ndarray, detection: Detection) -> Optional[np.ndarray]:
        self.calls += 1
        height, width = bgr.shape[:2]
        cx = (detection.x + detection.w / 2) / width
        cy = (detection.y + detection.h / 2) / height
        faces = self.world.lookup(bgr)
        if not faces:
            return None
        nearest = min(
            faces,
            key=lambda f: (f.box[0] + f.box[2] / 2 - cx) ** 2 + (f.box[1] + f.box[3] / 2 - cy) ** 2,
        )
        seed = int(hashlib.sha256(f"{width}x{height}:{cx:.3f}:{cy:.3f}".encode()).hexdigest()[:8], 16)
        noise = np.random.default_rng(seed).normal(size=EMBED_DIM) * self.world.noise
        vector = self.world.identity_vector(nearest.identity) + noise
        return (vector / np.linalg.norm(vector)).astype(np.float32)


def photo_like(width: int, height: int, seed: int, *, noise: float = 10.0) -> Image.Image:
    """«Фото»: гладкое случайное поле (устойчивый dHash) + шум сенсора (резкость)."""
    rng = np.random.default_rng(seed)
    coarse = Image.fromarray(rng.integers(40, 216, size=(4, 4, 3), dtype=np.uint8))
    field_ = np.asarray(coarse.resize((width, height), Image.Resampling.BICUBIC), dtype=np.float64)
    grain = rng.normal(0.0, noise, size=(height, width, 3))
    pixels = np.clip(field_ + grain, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@dataclass
class Stored:
    image_id: int
    sha256: str
    path: str


def store_image(
    repo: ImageRepository,
    name: str,
    body: bytes,
    *,
    ext: str = "png",
    write_file: bool = True,
) -> Stored:
    """Файл в raw_all + строка images со статусом downloaded (как после сбора)."""
    raw = config.raw_all_dir()
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, f"{name}.{ext}")
    if write_file:
        with open(path, "wb") as fh:
            fh.write(body)
    sha = hashlib.sha256(body).hexdigest()
    image_id = repo.save(
        ImageRecord(
            source_url=f"https://cdn.example.com/{name}.{ext}",
            page_url=f"https://example.com/gallery/{name}",
            path=config.relative_to_dataset(path),
            sha256=sha,
            download_status="downloaded",
        )
    )
    return Stored(image_id, sha, config.relative_to_dataset(path))
