"""Признаки лица для дообучения (``probes.py``): эмбеддинг CLIP ViT-B/16 кропа лица.

Кроп — тот же, что видит zero-shot CLIP-B16 зоопарка (``ClipZeroShot.predict``):
квадрат с полем 50 % вокруг консенсусной рамки. Модель та же (OpenCLIP ViT-B/16
LAION-2B ``s34b_b88k``); в процессе анализа её уже загруженный экземпляр
переиспользуется (``ClipFaceFeatures(clip=…)``), иначе модель грузится здесь же из
кэша проекта (без сети).

Кэш — таблица ``face_clip_embeddings`` (миграция 012): одна строка на лицо, вектор
float16, L2-нормирован. ``dim = 0`` — признаков нет (лицо мельче 16 px, файла нет,
картинка не читается): такие лица не пересчитываются каждый раз. Смена модели
признаков (другая версия) — строка пересчитывается. Подсчёт — порциями с записью
после каждой: обрыв или истёкшее время — следующий вызов продолжит с места.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence

import numpy as np

from ..db.connection import Database

FEATURE_MODEL = "clip_b16"
ARCH = "ViT-B-16"
PRETRAINED = "laion2b_s34b_b88k"
CROP_MARGIN = 0.5  # как у ClipZeroShot: кроп лица с полем 50 %, квадратный
MIN_CROP_PX = 16
BATCH = 32


class FeatureExtractor(Protocol):
    name: str
    version: str

    def encode(self, crops: Sequence[np.ndarray]) -> np.ndarray: ...


def open_clip_version() -> str:
    try:
        import open_clip

        return str(open_clip.__version__)
    except ImportError:
        return "none"


def feature_version(clip_version: Optional[str] = None) -> str:
    return f"{ARCH}/{PRETRAINED}/open_clip-{clip_version or open_clip_version()}/face-m{CROP_MARGIN}sq"


class ClipFaceFeatures:
    """Эмбеддинг CLIP-B16 кропа лица (L2-нормирован).

    ``clip`` — уже загруженный ``ClipZeroShot`` зоопарка с теми же весами: тогда
    вторая копия модели (0,6 ГБ) не грузится.
    """

    name = FEATURE_MODEL

    def __init__(self, clip: Any = None):
        self.version = feature_version()
        self._clip = None
        if clip is not None and str(getattr(clip, "version", "")).startswith(
                f"{ARCH}/{PRETRAINED}/open_clip-{open_clip_version()}/") and hasattr(clip, "encode"):
            self._clip = clip
            return
        import open_clip
        import torch

        from .config import apply_cache_env

        apply_cache_env(offline=True)
        self._torch = torch
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(ARCH, pretrained=PRETRAINED)
        self._model.eval()

    def encode(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 512), np.float32)
        if self._clip is not None:
            return np.stack([np.asarray(self._clip.encode(c), np.float32) for c in crops])
        import cv2
        from PIL import Image

        batch = self._torch.stack([
            self._preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops])
        with self._torch.no_grad():
            emb = self._model.encode_image(batch).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.numpy().astype(np.float32)


def default_extractor(log: Callable[[str], None] = print) -> ClipFaceFeatures:
    """CLIP-B16 зоопарка (тот же экземпляр, что у анализа в этом процессе) или свой."""
    try:
        from .zoo import registry

        loaded = registry.load([FEATURE_MODEL], log=log, reuse=True)
        clip = loaded.instances.get(FEATURE_MODEL)
        if clip is not None:
            return ClipFaceFeatures(clip=clip)
    except Exception as exc:  # noqa: BLE001 — реестр поменялся: грузим модель сами
        log(f"[*] признаки: CLIP из зоопарка недоступен ({type(exc).__name__}: {exc}) — загружаю отдельно")
    return ClipFaceFeatures()


# --- кроп и упаковка -----------------------------------------------------------------


def face_crop(bgr: np.ndarray, x: float, y: float, w: float, h: float) -> Optional[np.ndarray]:
    """Кроп как у ``FaceContext.crop(margin=0.5, square=True)``; мелкий — None."""
    ih, iw = bgr.shape[:2]
    cx, cy = x + w / 2.0, y + h / 2.0
    half = max(w, h) * (1 + 2 * CROP_MARGIN) / 2.0
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(iw, cx + half)), int(min(ih, cy + half))
    crop = bgr[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
    if crop.size == 0 or min(crop.shape[:2]) < MIN_CROP_PX:
        return None
    return crop


def pack(vector: np.ndarray) -> bytes:
    v = np.asarray(vector, np.float32).reshape(-1)
    v = v / (float(np.linalg.norm(v)) or 1.0)
    return v.astype("<f2").tobytes()


def unpack(blob: Optional[bytes], dim: int) -> Optional[np.ndarray]:
    if not blob or not dim:
        return None
    dtype = "<f2" if len(blob) == 2 * dim else "<f4"
    return np.frombuffer(blob, dtype=dtype).astype(np.float32)


# --- кэш --------------------------------------------------------------------------------


def cached(db: Database, face_ids: Iterable[int], version: str) -> dict[int, Optional[np.ndarray]]:
    """Лицо → вектор (None — признаков нет). Лиц без строки этой версии в ответе нет."""
    ids = sorted({int(f) for f in face_ids})
    out: dict[int, Optional[np.ndarray]] = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        marks = ",".join("?" * len(chunk))
        for r in db.query_all(
                f"SELECT face_id, dim, vector FROM face_clip_embeddings WHERE model_version = ? "
                f"AND face_id IN ({marks})", (version, *chunk)):
            out[int(r["face_id"])] = unpack(r["vector"], int(r["dim"]))
    return out


def store(db: Database, face_id: int, name: str, version: str, vector: Optional[np.ndarray],
          now: float) -> None:
    if vector is None:
        dim, blob = 0, None
    else:
        dim, blob = int(np.asarray(vector).size), pack(vector)
    db.execute(
        "INSERT INTO face_clip_embeddings (face_id, model_name, model_version, dim, vector, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(face_id) DO UPDATE SET model_name = excluded.model_name, "
        "model_version = excluded.model_version, dim = excluded.dim, vector = excluded.vector, "
        "created_at = excluded.created_at",
        (int(face_id), name, version, dim, blob, now))


def _load_bgr(path: str) -> Optional[np.ndarray]:
    from .decode import DecodeError, MissingFileError, decode_rgb, read_bytes, to_bgr

    try:
        return to_bgr(decode_rgb(read_bytes(path)))
    except (MissingFileError, DecodeError, OSError):
        return None


def ensure(db: Database, face_ids: Iterable[int], *, extractor: Callable[[], FeatureExtractor] | FeatureExtractor,
           version: Optional[str] = None, data_dir: Optional[str] = None,
           images: Optional[dict[str, np.ndarray]] = None, deadline: Optional[float] = None,
           batch: int = BATCH, now: Callable[[], float] = time.time,
           log: Callable[[str], None] = print) -> tuple[dict[int, Optional[np.ndarray]], bool]:
    """Признаки лиц: из кэша, недостающие — посчитать и записать порциями.

    ``extractor`` — объект или фабрика (модель грузится, только если что-то считать).
    ``version`` — версия признаков (по умолчанию — у экстрактора). ``images`` —
    уже декодированные кадры (sha256 → BGR), иначе файлы читаются из ``data_dir``.
    Вернуть (лицо → вектор/None, всё ли посчитано до ``deadline``).
    """
    ids = sorted({int(f) for f in face_ids})
    made: Optional[FeatureExtractor] = None if callable(extractor) and not hasattr(extractor, "encode") \
        else extractor  # type: ignore[assignment]
    if version is None:
        if made is None:
            made = extractor()  # type: ignore[operator]
        version = made.version
    have = cached(db, ids, version)
    missing = [f for f in ids if f not in have]
    if not missing:
        return have, True
    if made is None:
        made = extractor()  # type: ignore[operator]
    if made.version != version:
        # модель признаков сменилась (другая версия open_clip): старые зонды к ней не подходят
        log(f"[!] признаки: модель {made.version} ≠ {version} — нужен train заново")
        return have, False
    from .. import config as base_config

    root = data_dir or base_config.data_dir()
    rows = {}
    for i in range(0, len(missing), 500):
        chunk = missing[i:i + 500]
        marks = ",".join("?" * len(chunk))
        for r in db.query_all(
                f"SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, i.path FROM faces f "
                f"LEFT JOIN analysis_images i ON i.sha256 = f.sha256 WHERE f.face_id IN ({marks})", chunk):
            rows[int(r["face_id"])] = r
    # по картинкам: одна картинка декодируется один раз на порцию
    by_image: dict[str, list[Any]] = {}
    for f in missing:
        r = rows.get(f)
        if r is not None:
            by_image.setdefault(r["sha256"], []).append(r)
    complete = True
    pending: list[tuple[int, Optional[np.ndarray]]] = []
    done = 0

    def flush() -> None:
        nonlocal done
        crops = [(fid, c) for fid, c in pending if c is not None]
        vectors = made.encode([c for _, c in crops]) if crops else np.zeros((0, 1), np.float32)
        result = {fid: vectors[k] for k, (fid, _) in enumerate(crops)}
        stamp = now()
        with db.transaction():
            for fid, _ in pending:
                store(db, fid, made.name, version, result.get(fid), stamp)
        for fid, _ in pending:
            have[fid] = result.get(fid)
        done += len(pending)
        pending.clear()

    for sha, face_rows in by_image.items():
        if deadline is not None and time.monotonic() >= deadline:
            complete = False
            break
        bgr = images.get(sha) if images else None
        if bgr is None:
            path = face_rows[0]["path"]
            bgr = _load_bgr(os.path.join(root, path)) if path else None
        for r in face_rows:
            crop = None if bgr is None else face_crop(bgr, float(r["x"] or 0), float(r["y"] or 0),
                                                      float(r["w"] or 0), float(r["h"] or 0))
            pending.append((int(r["face_id"]), crop))
        if len(pending) >= batch:
            flush()
            if len(missing) > 4 * batch:
                log(f"[*] признаки CLIP: {done} из {len(missing)} лиц")
    if pending:
        flush()
    # лица без строки faces — признаков нет (лицо удалено)
    return have, complete and all(f in have for f in ids if f in rows)


def arcface(db: Database, face_ids: Iterable[int]) -> dict[int, np.ndarray]:
    """Эмбеддинг ArcFace лица (последняя версия), если посчитан анализом."""
    ids = sorted({int(f) for f in face_ids})
    out: dict[int, np.ndarray] = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        marks = ",".join("?" * len(chunk))
        for r in db.query_all(
                f"SELECT face_id, dim, vector FROM face_embeddings WHERE model_name = 'arcface' "
                f"AND face_id IN ({marks}) ORDER BY computed_at", chunk):
            v = np.frombuffer(r["vector"], "<f4").astype(np.float32)
            out[int(r["face_id"])] = v / (float(np.linalg.norm(v)) or 1.0)
    return out
