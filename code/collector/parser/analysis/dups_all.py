"""Дубли по всей базе: ``scraper dups [--scope new|all] [--rebuild] [--chunk N]``.

Два прохода, оба возобновляемые и инкрементальные.

1. **Картинки** (``image_dup_clusters``). Связи между снимками:

   * точные копии — одно содержимое (sha256) по разным адресам и страницам коллектора
     (``images`` + ``image_occurrences``): это одна строка анализа, в ней видно, на скольких
     адресах/страницах/сайтах снимок найден;
   * dHash ≤ ``face_dup_phash`` (8 бит из 64) — пересжатие, смена размера. Поиск —
     мульти-индекс по 4 полосам (как в ``dedup.py``), но на numpy: 1 млн хэшей ≈ 30 МБ;
   * CLIP картинок ≥ ``face_dup_clip`` (0.96) — тот же снимок с подрезкой/подписью.
     k ближайших (``knn``): numpy блоками или FAISS в дочернем процессе.

   Связи сливаются в кластеры (объединение множеств). Строка — на каждую картинку:
   номер кластера (наименьший rowid), канон (самая крупная), лучшая связь, сайты
   картинки и всего кластера, ``cross_domain`` — кластер встречается больше чем на
   одном сайте.

2. **Лица** (``face_pairs``). Новые лица — против всех: k ближайших по основному
   эмбеддеру (k = 8, косинус ≥ 0.30), плюс сверка по рамке внутри кластера картинок
   (то же место на том же снимке — то же лицо, даже без эмбеддинга). Лица без персоны
   тоже сравниваются. Сохраняются только ``near_identical`` (тот же снимок) и
   ``maybe_same`` (разные/неизвестные персоны — «один ли это человек»). Пары «та же
   персона, другой снимок» не пишутся: их покрывают группы персон (``face_groups``).

Ход — ``dup_scan_state`` (водяные знаки ``last_sha_rowid`` / ``last_face_id``): каждая
порция пишет строки и знак одной транзакцией, поэтому обрыв (Ctrl+C, kill) теряет не
больше одной порции. Повторный запуск берёт только новое. Сменились параметры или
модель — полный проход. Картинка/лицо «готовы», когда по снимку нет незавершённых
заданий анализа; знак не перепрыгивает неготовое (иначе оно бы потерялось).

Решения остаются в ``face_dup_face_decisions`` (группы) — ``excluded_faces`` и выгрузка
работают как прежде. Файлы не удаляются никогда; худший из уверенных дублей скрывается
сам (``face_dup_auto_remove``, по умолчанию да; откат — одной кнопкой).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence
from urllib.parse import urlsplit

import numpy as np

from ..db.connection import Database
from . import knn
from .dedup import BAND_BITS, BAND_COUNT, band_radius, flip_masks
from .embedders import from_blob
from .face_dups import PairSettings, _clip_vectors, _hamming, _measure, _model_vectors
from .quality import NOT_REAL_FACES

ALGO_VERSION = "dups-all-v1"
METHOD_IMAGES = "images"
METHOD_FACES = "faces"
SCOPES = ("new", "all")
FALSE_FACES = tuple(sorted(NOT_REAL_FACES))
# лица, которые сверяются по рамке внутри кластера: годные и «дубликат снимка»
PAIRABLE_REJECTS = ("duplicate",)
MAX_CLUSTER_MEMBERS = 200  # сверка по рамке — не больше стольких снимков кластера
_BUSY_SQL = ("EXISTS (SELECT 1 FROM analysis_jobs j WHERE j.sha256 = a.sha256 AND "
             "(j.status IN ('pending', 'in_progress') OR (j.status = 'failed' AND j.next_retry_at IS NOT NULL)))")


@dataclass(frozen=True)
class DupSettings:
    k: int = 8  # соседей на лицо
    min_similarity: float = 0.30  # косинус основного эмбеддера
    phash: int = 8  # dHash ≤ — тот же снимок
    clip: float = 0.96  # CLIP картинок ≥ — тот же снимок
    clip_k: int = 8  # соседей на картинку по CLIP
    bbox_iou: float = 0.5  # пересечение нормированных рамок — то же лицо на копии снимка
    chunk: int = 10_000  # порция: строк на одну транзакцию
    query_block: int = 64  # numpy: запросов за раз (память query_block × base_block)
    base_block: int = 65_536
    faiss_min: int = 200_000  # с такой базы — FAISS в дочернем процессе
    faiss_batch: int = 250_000  # FAISS: запросов на один запуск дочернего процесса
    auto_remove: bool = False
    one_per_person: bool = False  # один человек — одно лицо (D-064)
    primary: str = "arcface"  # модель личности (cluster_embedder): её векторы — в face_embeddings

    @classmethod
    def from_config(cls, cfg: Any, **overrides: Any) -> "DupSettings":
        base = cls(k=cfg.face_dup_k, min_similarity=cfg.face_dup_min_similarity,
                   phash=cfg.face_dup_phash, clip=cfg.face_dup_clip,
                   auto_remove=cfg.face_dup_auto_remove,
                   one_per_person=getattr(cfg, "person_one_face", False),
                   primary=getattr(cfg, "cluster_embedder", "arcface"))
        return replace(base, **{k: v for k, v in overrides.items() if v is not None})

    def image_params(self, model: str, version: str) -> str:
        return _digest({"algo": ALGO_VERSION, "phash": self.phash, "min_bits": MIN_HASH_BITS, "clip": self.clip,
                        "clip_k": self.clip_k, "model": model, "version": version})

    def face_params(self, model: str, version: str, image_params: str) -> str:
        return _digest({"algo": ALGO_VERSION, "k": self.k, "min": self.min_similarity,
                        "iou": self.bbox_iou, "model": model, "version": version,
                        "images": image_params})

    def pair_settings(self) -> PairSettings:
        return PairSettings(k=self.k, min_similarity=self.min_similarity, near_identical_phash=self.phash,
                            near_identical_clip=self.clip, auto_remove=False)


def _digest(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def _chunks(seq: Sequence[Any], n: int = 900) -> Iterator[Sequence[Any]]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _marks(n: int) -> str:
    return ",".join("?" * n)


# --- состояние прохода ---------------------------------------------------------------


def get_state(db: Database, method: str) -> Optional[dict[str, Any]]:
    row = db.query_one("SELECT * FROM dup_scan_state WHERE method = ?", (method,))
    return dict(row) if row else None


def _start_pass(db: Database, method: str, model: str, version: str, params: str, now: float) -> None:
    db.execute(
        "INSERT INTO dup_scan_state (method, model_name, model_version, params_hash, last_face_id, "
        "last_sha_rowid, pass_started_at, pass_done, stats_json, updated_at) "
        "VALUES (?, ?, ?, ?, 0, 0, ?, 0, '{}', ?) ON CONFLICT(method) DO UPDATE SET "
        "model_name = excluded.model_name, model_version = excluded.model_version, "
        "params_hash = excluded.params_hash, last_face_id = 0, last_sha_rowid = 0, "
        "pass_started_at = excluded.pass_started_at, pass_done = 0, stats_json = '{}', "
        "updated_at = excluded.updated_at",
        (method, model, version, params, now, now))


def _need_new_pass(state: Optional[dict[str, Any]], model: str, version: str, params: str,
                   scope: str, rebuild: bool) -> Optional[str]:
    """Причина начать проход заново (или None — продолжить/догнать новое)."""
    if rebuild:
        return "--rebuild"
    if state is None:
        return "первый запуск"
    if state["params_hash"] != params or (state["model_name"] or "") != model or \
            (state["model_version"] or "") != version:
        return "сменились параметры или модель"
    if scope == "all" and state["pass_done"]:
        return "--scope all"
    return None


def _save_progress(db: Database, method: str, *, now: float, stats: dict[str, int],
                   last_face_id: Optional[int] = None, last_sha_rowid: Optional[int] = None,
                   done: Optional[bool] = None) -> None:
    sets, params = ["updated_at = ?", "stats_json = ?"], [now, json.dumps(stats, sort_keys=True)]
    if last_face_id is not None:
        sets.append("last_face_id = ?")
        params.append(int(last_face_id))
    if last_sha_rowid is not None:
        sets.append("last_sha_rowid = ?")
        params.append(int(last_sha_rowid))
    if done is not None:
        sets.append("pass_done = ?")
        params.append(int(done))
    db.execute(f"UPDATE dup_scan_state SET {', '.join(sets)} WHERE method = ?", (*params, method))


def _add_stats(total: dict[str, int], part: dict[str, int]) -> dict[str, int]:
    out = dict(total)
    for key, value in part.items():
        out[key] = int(out.get(key, 0)) + int(value)
    return out


# --- база векторов: на диск, а не в память ---------------------------------------------


class _Base:
    """Векторы базы в ``.npy`` (memmap) + отсортированные ключи (face_id / rowid).

    Пишется потоком из SQLite: в памяти — только порция строк; поиск читает файл блоками.
    """

    def __init__(self, tmpdir: str, name: str, rows: Iterable[tuple[int, bytes, int]], count: int, dim: int):
        self.path = os.path.join(tmpdir, f"{name}.npy")
        self.keys = np.zeros(count, dtype=np.int64)
        self.vectors = np.lib.format.open_memmap(self.path, mode="w+", dtype=np.float32,
                                                 shape=(max(count, 1), dim))
        n = 0
        for key, blob, vdim in rows:
            if n >= count:
                break
            vec = from_blob(blob, vdim)
            if vec is None or vec.size != dim:
                continue
            self.keys[n] = int(key)
            self.vectors[n] = vec
            n += 1
        self.vectors.flush()
        self.n = n
        self.keys = self.keys[:n]
        if n < count:  # часть строк не прочиталась — файл с точным размером
            data = np.array(self.vectors[:n])
            del self.vectors
            np.save(self.path, data if n else np.zeros((1, dim), dtype=np.float32))
            self.vectors = np.load(self.path, mmap_mode="r")
        self.dim = dim

    def __len__(self) -> int:
        return self.n

    def positions(self, keys: Sequence[int]) -> np.ndarray:
        """Позиции ключей в базе (-1 — нет)."""
        arr = np.asarray(list(keys), dtype=np.int64)
        if not self.n or not len(arr):
            return np.full(len(arr), -1, dtype=np.int64)
        pos = np.searchsorted(self.keys, arr)
        pos = np.clip(pos, 0, self.n - 1)
        return np.where(self.keys[pos] == arr, pos, -1)


class _Knn:
    """k ближайших для отрезков базы: numpy (точно, блоками) или FAISS в дочернем процессе
    сразу на ``faiss_batch`` запросов (индекс не строится заново на каждую порцию)."""

    def __init__(self, base: _Base, k: int, s: DupSettings):
        import importlib.util

        self.base, self.k = base, max(1, min(k, max(1, len(base))))
        self.s = s
        self.faiss = len(base) >= s.faiss_min and importlib.util.find_spec("faiss") is not None
        self._cache: Optional[tuple[int, np.ndarray, np.ndarray]] = None
        self.backend = "faiss-child" if self.faiss else "numpy"

    def search(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not len(positions):
            return np.zeros((0, self.k), np.float32), np.zeros((0, self.k), np.int64)
        if not self.faiss:
            queries = np.asarray(self.base.vectors[positions], dtype=np.float32)
            return knn.streaming_search(self.base.vectors[:len(self.base)], queries, self.k,
                                        query_block=self.s.query_block, base_block=self.s.base_block)
        lo, hi = int(positions.min()), int(positions.max()) + 1
        cache = self._cache
        if cache is None or lo < cache[0] or hi > cache[0] + len(cache[1]):
            end = min(len(self.base), max(hi, lo + self.s.faiss_batch))
            queries = np.asarray(self.base.vectors[lo:end], dtype=np.float32)
            try:
                sims, idx = knn.search_file_in_child(self.base.path, queries, self.k)
            except Exception:  # noqa: BLE001 — дочерний процесс не смог: медленнее, но верно
                self.faiss, self.backend = False, "numpy-fallback"
                return self.search(positions)
            self._cache = cache = (lo, sims, idx)
        start = cache[0]
        return cache[1][positions - start], cache[2][positions - start]


# --- dHash: мульти-индекс на numpy -------------------------------------------------------


class BandIndex:
    """dHash 64 бита → полосы по 16 бит, отсортированные массивы (``dedup.NearDupIndex``,
    но без словарей Python: 1 млн хэшей ≈ 30 МБ)."""

    def __init__(self, keys: np.ndarray, hashes: np.ndarray, threshold: int):
        self.keys = np.asarray(keys, dtype=np.int64)
        self.hashes = np.asarray(hashes, dtype=np.uint64)
        self.threshold = int(threshold)
        self.flips = np.asarray(flip_masks(band_radius(self.threshold)), dtype=np.uint64)
        self.sorted: list[np.ndarray] = []
        self.order: list[np.ndarray] = []
        for band in range(BAND_COUNT):
            vals = (self.hashes >> np.uint64(band * BAND_BITS)) & np.uint64(0xFFFF)
            order = np.argsort(vals, kind="stable")
            self.order.append(order)
            self.sorted.append(vals[order])

    def query(self, value: int, exclude_key: Optional[int] = None) -> list[tuple[int, int]]:
        """(ключ, расстояние) для всех хэшей в пределах порога."""
        if not len(self.hashes) or self.threshold < 0:
            return []
        v = np.uint64(value)
        parts = []
        for band in range(BAND_COUNT):
            bv = (v >> np.uint64(band * BAND_BITS)) & np.uint64(0xFFFF)
            want = np.unique(bv ^ self.flips)
            lo = np.searchsorted(self.sorted[band], want, "left")
            hi = np.searchsorted(self.sorted[band], want, "right")
            for i in np.nonzero(hi > lo)[0]:
                parts.append(self.order[band][lo[i]:hi[i]])
        if not parts:
            return []
        cand = np.unique(np.concatenate(parts))
        dist = np.bitwise_count(self.hashes[cand] ^ v)
        ok = cand[dist <= self.threshold]
        dists = dist[dist <= self.threshold]
        return [(int(self.keys[p]), int(d)) for p, d in zip(ok, dists, strict=True)
                if exclude_key is None or int(self.keys[p]) != exclude_key]


# dHash почти из одних нулей (или единиц) — однотонная картинка/плавный градиент: заглушки,
# пустые баннеры разных сайтов совпадают «до бита», хотя это разные снимки. Такой хэш
# не связь (на реальной базе — 5 заглушек iphones.ru + uefa.com в одном «кластере»).
MIN_HASH_BITS = 8


def _parse_hash(value: Optional[str]) -> Optional[int]:
    """Хэш как число; None — нет хэша или он неинформативен (однотонная картинка)."""
    if not value:
        return None
    try:
        parsed = int(value, 16)
    except (TypeError, ValueError):
        return None
    if parsed >= (1 << 64):
        return None
    bits = parsed.bit_count()
    if bits < MIN_HASH_BITS or bits > 64 - MIN_HASH_BITS:
        return None
    return parsed


# --- сайты картинки из базы коллектора ---------------------------------------------------


def _host(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return None
    return _norm_domain(host)


def _norm_domain(value: Optional[str]) -> Optional[str]:
    value = (value or "").strip().lower()
    if value.startswith("www."):
        value = value[4:]
    return value or None


class _Collector:
    """Сайты, адреса и страницы снимка (read-only). Нет базы — пустые списки."""

    def __init__(self, path: Optional[str], log: Callable[[str], None]):
        self.conn = None
        if not path:
            return
        from .source import CollectorUnavailableError, open_collector_readonly

        try:
            self.conn = open_collector_readonly(path)
        except CollectorUnavailableError as exc:
            log(f"[!] дубли: без сайтов картинок — {exc}")
            return
        self.has_occ = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'image_occurrences'").fetchone() is not None

    def info(self, shas: Sequence[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if self.conn is None:
            return out
        for part in _chunks(list(shas)):
            for r in self.conn.execute(
                    f"SELECT sha256, source_url, page_url, page_domain, domain FROM images "
                    f"WHERE sha256 IN ({_marks(len(part))})", list(part)):
                item = out.setdefault(r["sha256"], {"domains": set(), "urls": set(), "pages": set()})
                for d in (_norm_domain(r["page_domain"]) or _norm_domain(r["domain"]), _host(r["page_url"])):
                    if d:
                        item["domains"].add(d)
                if r["source_url"]:
                    item["urls"].add(r["source_url"])
                if r["page_url"]:
                    item["pages"].add(r["page_url"])
            if self.has_occ:
                for r in self.conn.execute(
                        f"SELECT i.sha256, o.page_url FROM image_occurrences o JOIN images i "
                        f"ON i.image_id = o.image_id WHERE i.sha256 IN ({_marks(len(part))})", list(part)):
                    item = out.setdefault(r["sha256"], {"domains": set(), "urls": set(), "pages": set()})
                    if r["page_url"]:
                        item["pages"].add(r["page_url"])
                        d = _host(r["page_url"])
                        if d:
                            item["domains"].add(d)
        return out

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()


# --- проход 1: картинки ------------------------------------------------------------------


class _DSU:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _clip_model(db: Database, max_rowid: int) -> tuple[str, str, int, int]:
    """CLIP картинок с наибольшим охватом: (модель, версия, размерность, векторов)."""
    row = db.query_one(
        "SELECT e.model_name, e.model_version, e.dim, COUNT(*) AS n FROM image_embeddings e "
        "JOIN analysis_images a ON a.sha256 = e.sha256 WHERE a.rowid <= ? "
        "GROUP BY e.model_name, e.model_version, e.dim ORDER BY n DESC, e.model_name, e.model_version LIMIT 1",
        (max_rowid,))
    if row is None:
        return "", "", 0, 0
    return row["model_name"], row["model_version"], int(row["dim"]), int(row["n"])


def _ready_cut(rows: list[Any], ready: Callable[[Any], bool]) -> tuple[list[Any], bool]:
    """Строки до первой неготовой (знак не перепрыгивает её). Вернуть (строки, упёрлись ли)."""
    for i, r in enumerate(rows):
        if not ready(r):
            return rows[:i], True
    return rows, False


def scan_images(db: Database, s: DupSettings, *, scope: str, rebuild: bool, now: Callable[[], float],
                collector_path: Optional[str], tmpdir: str, log: Callable[[str], None]) -> dict[str, Any]:
    top = db.query_one("SELECT COALESCE(MAX(rowid), 0) AS m FROM analysis_images")
    max_rowid = int(top["m"] or 0)  # снимок базы: что появится позже — в следующий раз
    model, version, dim, n_clip = _clip_model(db, max_rowid)
    params = s.image_params(model, version)
    state = get_state(db, METHOD_IMAGES)
    reason = _need_new_pass(state, model, version, params, scope, rebuild)
    if reason:
        with db.transaction():
            db.execute("DELETE FROM image_dup_clusters")
            _start_pass(db, METHOD_IMAGES, model, version, params, now())
        log(f"[*] дубли картинок: новый проход ({reason})")
        state = get_state(db, METHOD_IMAGES)
    assert state is not None
    start_rowid = int(state["last_sha_rowid"])
    remaining = int(db.query_one("SELECT COUNT(*) AS n FROM analysis_images WHERE rowid > ? AND rowid <= ?",
                                 (start_rowid, max_rowid))["n"])
    result: dict[str, Any] = {"new_pass": bool(reason), "model": model, "scanned": 0, "edges_dhash": 0,
                              "edges_clip": 0, "stalled": False, "backend": "numpy"}
    if remaining == 0:
        with db.transaction():
            _save_progress(db, METHOD_IMAGES, now=now(), stats=json.loads(state["stats_json"] or "{}"), done=True)
        result.update(_image_totals(db))
        return result

    # индекс dHash по всем картинкам (rowid → хэш)
    keys, hashes = [], []
    for r in db.execute("SELECT rowid AS rid, phash FROM analysis_images WHERE phash IS NOT NULL ORDER BY rowid"):
        h = _parse_hash(r["phash"])
        if h is not None:
            keys.append(int(r["rid"]))
            hashes.append(h)
    bands = BandIndex(np.asarray(keys, dtype=np.int64), np.asarray(hashes, dtype=np.uint64), s.phash)
    del keys, hashes
    clip_base = clip_knn = None
    if model and n_clip:
        rows = db.execute(
            "SELECT a.rowid AS rid, e.vector, e.dim FROM image_embeddings e JOIN analysis_images a "
            "ON a.sha256 = e.sha256 WHERE e.model_name = ? AND e.model_version = ? AND a.rowid <= ? "
            "ORDER BY a.rowid", (model, version, max_rowid))
        clip_base = _Base(tmpdir, "clip", ((r[0], r[1], r[2]) for r in rows), n_clip, dim)
        clip_knn = _Knn(clip_base, s.clip_k + 1, s)
        result["backend"] = clip_knn.backend
    collector = _Collector(collector_path, log)
    stats = json.loads(state["stats_json"] or "{}")
    last = start_rowid
    started = time.monotonic()
    done_rows = 0
    try:
        while True:
            rows = [dict(r) for r in db.query_all(
                f"SELECT a.rowid AS rid, a.sha256, a.phash, a.width, a.height, {_BUSY_SQL} AS busy "
                f"FROM analysis_images a WHERE a.rowid > ? AND a.rowid <= ? ORDER BY a.rowid LIMIT ?",
                (last, max_rowid, s.chunk))]
            if not rows:
                break
            ready, stalled = _ready_cut(rows, lambda r: not r["busy"])
            if ready:
                part = _image_chunk(db, ready, bands, clip_base, clip_knn, s, collector, now())
                cluster_rows = part.pop("_rows")
                stats = _add_stats(stats, part)
                last = int(ready[-1]["rid"])
                with db.transaction():
                    _write_clusters(db, cluster_rows, now())
                    _save_progress(db, METHOD_IMAGES, now=now(), stats=stats, last_sha_rowid=last)
                done_rows += len(ready)
                result["edges_dhash"] += part["edges_dhash"]
                result["edges_clip"] += part["edges_clip"]
                pct = 100.0 * done_rows / max(1, remaining)
                log(f"[*] дубли картинок: {done_rows}/{remaining} ({pct:.0f} %), связей dHash "
                    f"+{part['edges_dhash']}, CLIP +{part['edges_clip']}, {time.monotonic() - started:.1f} с")
            if stalled:
                result["stalled"] = True
                log("[*] дубли картинок: дальше — снимки, которые ещё анализируются; продолжу в следующий раз")
                break
        if not result["stalled"]:
            with db.transaction():
                _save_progress(db, METHOD_IMAGES, now=now(), stats=stats, done=True)
    finally:
        collector.close()
    if clip_knn is not None:
        result["backend"] = clip_knn.backend
    result["scanned"] = done_rows
    result.update(_image_totals(db))
    return result


def _image_chunk(db: Database, rows: list[dict[str, Any]], bands: BandIndex, clip_base: Optional[_Base],
                 clip_knn: Optional[_Knn], s: DupSettings, collector: _Collector, now: float) -> dict[str, Any]:
    """Связи порции картинок и пересчитанные строки затронутых кластеров (без записи)."""
    edges: list[tuple[int, int, str, float]] = []  # (rowid, rowid, вид, значение)
    for r in rows:
        h = _parse_hash(r["phash"])
        if h is None:
            continue
        for key, dist in bands.query(h, exclude_key=int(r["rid"])):
            edges.append((int(r["rid"]), key, "dhash", float(dist)))
    n_dhash = len(edges)
    if clip_base is not None and clip_knn is not None and len(clip_base):
        pos = clip_base.positions([int(r["rid"]) for r in rows])
        have = pos[pos >= 0]
        if len(have):
            sims, idx = clip_knn.search(have)
            for p, srow, irow in zip(have, sims, idx, strict=True):
                me = int(clip_base.keys[p])
                for sim, j in zip(srow, irow, strict=True):
                    if j < 0 or j == p or sim < s.clip:
                        continue
                    edges.append((me, int(clip_base.keys[j]), "clip", float(sim)))
    n_clip = len(edges) - n_dhash
    rowids = {int(r["rid"]) for r in rows} | {e[1] for e in edges}
    meta: dict[int, dict[str, Any]] = {}
    for part in _chunks(sorted(rowids)):
        for m in db.query_all(f"SELECT rowid AS rid, sha256, width, height FROM analysis_images "
                              f"WHERE rowid IN ({_marks(len(part))})", list(part)):
            meta[int(m["rid"])] = dict(m)
    sha_of = {rid: m["sha256"] for rid, m in meta.items()}
    involved = list(sha_of.values())
    existing: dict[str, dict[str, Any]] = {}
    for part in _chunks(involved):
        for c in db.query_all(f"SELECT * FROM image_dup_clusters WHERE sha256 IN ({_marks(len(part))})", list(part)):
            existing[c["sha256"]] = dict(c)
    cids = sorted({int(c["cluster_id"]) for c in existing.values() if int(c["size"]) > 1})
    for part in _chunks(cids):
        for c in db.query_all(f"SELECT * FROM image_dup_clusters WHERE cluster_id IN ({_marks(len(part))})",
                              list(part)):
            existing[c["sha256"]] = dict(c)
    known = set(sha_of.values())
    missing = [sha for sha in existing if sha not in known]
    for part in _chunks(missing):
        for m in db.query_all(f"SELECT rowid AS rid, sha256, width, height FROM analysis_images "
                              f"WHERE sha256 IN ({_marks(len(part))})", list(part)):
            meta[int(m["rid"])] = dict(m)
            sha_of[int(m["rid"])] = m["sha256"]
    rid_of = {sha: rid for rid, sha in sha_of.items()}
    dsu = _DSU()
    by_cluster: dict[int, list[str]] = {}
    for sha, c in existing.items():
        by_cluster.setdefault(int(c["cluster_id"]), []).append(sha)
    for members in by_cluster.values():
        for other in members[1:]:
            dsu.union(members[0], other)
    evidence: dict[str, dict[str, Any]] = {sha: json.loads(c["evidence"] or "{}") for sha, c in existing.items()}
    best_dist: dict[str, Optional[int]] = {sha: c["best_dist"] for sha, c in existing.items()}
    for a, b, kind, value in edges:
        sa, sb = sha_of.get(a), sha_of.get(b)
        if not sa or not sb or sa == sb:
            continue
        dsu.union(sa, sb)
        for sha in (sa, sb):
            ev = evidence.setdefault(sha, {})
            if kind == "dhash":
                ev["dhash"] = int(min(value, ev.get("dhash", 99)))
                best_dist[sha] = int(value) if best_dist.get(sha) is None else min(int(best_dist[sha]), int(value))
            else:
                ev["clip"] = round(max(value, ev.get("clip", -1.0)), 4)
    for r in rows:
        dsu.find(r["sha256"])
    groups: dict[str, list[str]] = {}
    for sha in set(dsu.parent):
        groups.setdefault(dsu.find(sha), []).append(sha)
    # сайты: у прежних строк — из базы, у новых — из коллектора
    need_info = [sha for members in groups.values() for sha in members if sha not in existing]
    info = collector.info(need_info)
    own: dict[str, list[str]] = {sha: json.loads(c["own_domains_json"] or "[]") for sha, c in existing.items()}
    for sha in need_info:
        item = info.get(sha) or {"domains": set(), "urls": set(), "pages": set()}
        own[sha] = sorted(item["domains"])
        ev = evidence.setdefault(sha, {})
        ev["copies"] = len(item["urls"])
        ev["pages"] = len(item["pages"])
    out_rows = []
    multi = 0
    for members in groups.values():
        rids = {sha: rid_of.get(sha, 1 << 62) for sha in members}
        cluster_id = min(rids.values())

        def area(sha: str, rids: dict[str, int] = rids) -> int:
            m = meta.get(rids[sha]) or {}
            return int(m.get("width") or 0) * int(m.get("height") or 0)

        canonical = max(members, key=lambda sha: (area(sha), -rids[sha]))  # noqa: B023 — вызывается сразу
        domains = sorted({d for sha in members for d in own.get(sha, [])})
        multi += int(len(members) > 1)
        for sha in members:
            out_rows.append((sha, cluster_id, canonical, json.dumps(evidence.get(sha, {}), sort_keys=True),
                             best_dist.get(sha), len(members), json.dumps(own.get(sha, [])),
                             json.dumps(domains), int(len(domains) > 1)))
    return {"_rows": out_rows, "edges_dhash": n_dhash, "edges_clip": n_clip, "images": len(rows),
            "touched_clusters": multi}


def _write_clusters(db: Database, rows: list[tuple[Any, ...]], now: float) -> None:
    for r in rows:
        db.execute(
            "INSERT INTO image_dup_clusters (sha256, cluster_id, canonical_sha, evidence, best_dist, size, "
            "own_domains_json, domains_json, cross_domain, computed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(sha256) DO UPDATE SET cluster_id = excluded.cluster_id, "
            "canonical_sha = excluded.canonical_sha, evidence = excluded.evidence, "
            "best_dist = excluded.best_dist, size = excluded.size, "
            "own_domains_json = excluded.own_domains_json, domains_json = excluded.domains_json, "
            "cross_domain = excluded.cross_domain, computed_at = excluded.computed_at",
            (*r, now))


def _image_totals(db: Database) -> dict[str, int]:
    row = db.query_one(
        "SELECT COUNT(*) AS images, COUNT(DISTINCT CASE WHEN size > 1 THEN cluster_id END) AS clusters, "
        "SUM(CASE WHEN size > 1 THEN 1 ELSE 0 END) AS in_clusters, "
        "COUNT(DISTINCT CASE WHEN cross_domain = 1 THEN cluster_id END) AS cross_domain_clusters, "
        "SUM(CASE WHEN json_extract(evidence, '$.copies') > 1 THEN 1 ELSE 0 END) AS exact_copies "
        "FROM image_dup_clusters")
    return {k: int(row[k] or 0) for k in ("images", "clusters", "in_clusters", "cross_domain_clusters",
                                          "exact_copies")} if row else {}


# --- проход 2: лица ----------------------------------------------------------------------


def _primary(db: Database, max_face: int, preferred: Optional[str] = None) -> tuple[str, str, int, int]:
    """Модель личности (face_embeddings, D-064/D-067): имя, новейшая версия, самая частая
    размерность её векторов и сколько их."""
    from .cluster import primary_model

    model = primary_model(db, preferred)
    row = db.query_one(
        "SELECT model_version AS version, dim, COUNT(*) AS n FROM face_embeddings "
        "WHERE model_name = ? AND face_id <= ? GROUP BY model_version, dim ORDER BY n DESC LIMIT 1",
        (model, max_face))
    if row is None:
        return "", "", 0, 0
    return model, row["version"] or "", int(row["dim"]), int(row["n"])


def _face_meta_sql(marks: str) -> str:
    from .cluster import PRIMARY_VECTOR_COLS, PRIMARY_VECTOR_JOIN

    # вектор модели личности — LEFT: лицо без вектора тоже сверяется по рамке (копия снимка)
    join = PRIMARY_VECTOR_JOIN.replace("JOIN face_embeddings", "LEFT JOIN face_embeddings", 1)
    return f"""
    SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, {PRIMARY_VECTOR_COLS}, pe.model_name AS embedder,
           f.reject_reason, fp.person_id, q.total AS quality, q.inter_eye_px, a.phash,
           a.width AS img_w, a.height AS img_h
      FROM faces f
      {join}
      JOIN analysis_images a ON a.sha256 = f.sha256
      LEFT JOIN face_person fp ON fp.face_id = f.face_id
      LEFT JOIN face_quality q ON q.face_id = f.face_id
     WHERE f.face_id IN ({marks})
"""


def _pairable(face: dict[str, Any]) -> bool:
    return face["reject_reason"] is None or face["reject_reason"] in PAIRABLE_REJECTS


def _norm_box(face: dict[str, Any]) -> Optional[tuple[float, float, float, float, float]]:
    w, h = face.get("img_w"), face.get("img_h")
    if not w or not h or face.get("w") is None:
        return None
    x0, y0 = float(face["x"]) / w, float(face["y"]) / h
    return x0, y0, x0 + float(face["w"]) / w, y0 + float(face["h"]) / h, float(w) / float(h)


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> Optional[float]:
    """Пересечение нормированных рамок; None — снимки разной пропорции (подрезка), сравнивать нельзя."""
    if abs(a[4] - b[4]) > 0.02 * max(a[4], b[4]):
        return None
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def scan_faces(db: Database, s: DupSettings, *, scope: str, rebuild: bool, now: Callable[[], float],
               image_params: str, tmpdir: str, log: Callable[[str], None]) -> dict[str, Any]:
    max_face = int(db.query_one("SELECT COALESCE(MAX(face_id), 0) AS m FROM faces")["m"])
    model, version, dim, n_vec = _primary(db, max_face, s.primary)
    params = s.face_params(model, version, image_params)
    state = get_state(db, METHOD_FACES)
    reason = _need_new_pass(state, model, version, params, scope, rebuild)
    if reason:
        with db.transaction():
            _start_pass(db, METHOD_FACES, model, version, params, now())
        log(f"[*] дубли лиц: новый проход ({reason})")
        state = get_state(db, METHOD_FACES)
    assert state is not None
    img_state = get_state(db, METHOD_IMAGES)
    img_mark = int(img_state["last_sha_rowid"]) if img_state else 0
    start_id = int(state["last_face_id"])
    remaining = int(db.query_one("SELECT COUNT(*) AS n FROM faces WHERE face_id > ? AND face_id <= ?",
                                 (start_id, max_face))["n"])
    result: dict[str, Any] = {"new_pass": bool(reason), "model": model, "scanned": 0, "near_identical": 0,
                              "maybe_same": 0, "skipped_same_person": 0, "stalled": False, "backend": "numpy"}
    if remaining == 0:
        with db.transaction():
            _save_progress(db, METHOD_FACES, now=now(), stats=json.loads(state["stats_json"] or "{}"), done=True)
        return result
    base = fknn = None
    if n_vec:
        rows = db.execute("SELECT face_id, vector, dim FROM face_embeddings WHERE model_name = ? "
                          "AND model_version = ? AND dim = ? AND face_id <= ? ORDER BY face_id",
                          (model, version, dim, max_face))
        base = _Base(tmpdir, "faces", ((r[0], r[1], r[2]) for r in rows), n_vec, dim)
        fknn = _Knn(base, s.k + 1, s)
        result["backend"] = fknn.backend
    pair_settings = s.pair_settings()
    stats = json.loads(state["stats_json"] or "{}")
    last = start_id
    started = time.monotonic()
    done_rows = 0
    while True:
        rows = [dict(r) for r in db.query_all(
            f"SELECT f.face_id, f.sha256, a.rowid AS rid, {_BUSY_SQL} AS busy FROM faces f "
            f"JOIN analysis_images a ON a.sha256 = f.sha256 WHERE f.face_id > ? AND f.face_id <= ? "
            f"ORDER BY f.face_id LIMIT ?", (last, max_face, s.chunk))]
        if not rows:
            # лица без картинки анализа (не бывает, но знак не должен застрять)
            break
        ready, stalled = _ready_cut(rows, lambda r: not r["busy"] and int(r["rid"]) <= img_mark)
        if ready:
            pairs, part = _face_chunk(db, [int(r["face_id"]) for r in ready], base, fknn, pair_settings, s,
                                      model or s.primary)
            stats = _add_stats(stats, part)
            last = int(ready[-1]["face_id"])
            t = now()
            with db.transaction():
                _upsert_pairs(db, pairs, t)
                _save_progress(db, METHOD_FACES, now=t, stats=stats, last_face_id=last)
            done_rows += len(ready)
            for key in ("near_identical", "maybe_same", "skipped_same_person"):
                result[key] += part[key]
            pct = 100.0 * done_rows / max(1, remaining)
            log(f"[*] дубли лиц: {done_rows}/{remaining} ({pct:.0f} %), тот же снимок +{part['near_identical']}, "
                f"«один ли человек» +{part['maybe_same']}, {time.monotonic() - started:.1f} с")
        if stalled:
            result["stalled"] = True
            log("[*] дубли лиц: дальше — лица на снимках, которые ещё анализируются; продолжу в следующий раз")
            break
    if not result["stalled"]:
        with db.transaction():
            _save_progress(db, METHOD_FACES, now=now(), stats=stats, done=True)
    if fknn is not None:
        result["backend"] = fknn.backend
    result["scanned"] = done_rows
    return result


def _face_chunk(db: Database, face_ids: list[int], base: Optional[_Base], fknn: Optional[_Knn],
                ps: PairSettings, s: DupSettings, primary: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    candidates: dict[tuple[int, int], Optional[float]] = {}  # пара → IoU рамок (None — нашёл k-NN)
    if base is not None and fknn is not None and len(base):
        pos = base.positions(face_ids)
        have = pos[pos >= 0]
        if len(have):
            sims, idx = fknn.search(have)
            for p, srow, irow in zip(have, sims, idx, strict=True):
                me = int(base.keys[p])
                for sim, j in zip(srow, irow, strict=True):
                    if j < 0 or j == p or sim < s.min_similarity:
                        continue
                    other = int(base.keys[j])
                    candidates.setdefault((min(me, other), max(me, other)), None)
    meta = _face_meta(db, face_ids, primary)
    # кластеры картинок: снимки порции и их «копии»
    shas = sorted({m["sha256"] for m in meta.values()})
    cluster_of: dict[str, int] = {}
    for part in _chunks(shas):
        for r in db.query_all(f"SELECT sha256, cluster_id FROM image_dup_clusters WHERE size > 1 AND "
                              f"sha256 IN ({_marks(len(part))})", list(part)):
            cluster_of[r["sha256"]] = int(r["cluster_id"])
    members: dict[int, list[str]] = {}
    for part in _chunks(sorted(set(cluster_of.values()))):
        for r in db.query_all(f"SELECT sha256, cluster_id FROM image_dup_clusters WHERE cluster_id IN "
                              f"({_marks(len(part))}) ORDER BY rowid", list(part)):
            lst = members.setdefault(int(r["cluster_id"]), [])
            if len(lst) < MAX_CLUSTER_MEMBERS:
                lst.append(r["sha256"])
            cluster_of[r["sha256"]] = int(r["cluster_id"])
    other_shas = sorted({sha for lst in members.values() for sha in lst})
    faces_on: dict[str, list[int]] = {}
    for part in _chunks(other_shas):
        for r in db.query_all(f"SELECT face_id, sha256 FROM faces WHERE sha256 IN ({_marks(len(part))}) AND "
                              f"(reject_reason IS NULL OR reject_reason IN ({_marks(len(PAIRABLE_REJECTS))}))",
                              (*part, *PAIRABLE_REJECTS)):
            faces_on.setdefault(r["sha256"], []).append(int(r["face_id"]))
    extra = sorted({f for lst in faces_on.values() for f in lst} - set(meta))
    meta.update(_face_meta(db, extra, primary))
    for fid in face_ids:
        fa = meta.get(fid)
        if fa is None or not _pairable(fa) or fa["sha256"] not in cluster_of:
            continue
        box_a = _norm_box(fa)
        if box_a is None:
            continue
        for sha in members.get(cluster_of[fa["sha256"]], []):
            if sha == fa["sha256"]:
                continue
            for gid in faces_on.get(sha, []):
                box_b = _norm_box(meta[gid]) if gid in meta else None
                iou = _iou(box_a, box_b) if box_b else None
                if iou is not None and iou >= s.bbox_iou:
                    candidates[(min(fid, gid), max(fid, gid))] = iou
    meta.update(_face_meta(db, sorted({f for pair in candidates for f in pair} - set(meta)), primary))
    ids = sorted({f for pair in candidates for f in pair})
    other_models = [m["model_name"] for m in db.query_all("SELECT DISTINCT model_name FROM face_embeddings")]
    per_model = {m: _model_vectors(db, m, ids) for m in other_models}
    clip = _clip_vectors(db, {meta[f]["sha256"] for f in ids if f in meta})
    out: list[dict[str, Any]] = []
    counts = {"near_identical": 0, "maybe_same": 0, "skipped_same_person": 0, "faces": len(face_ids)}
    for (a, b), iou in sorted(candidates.items()):
        fa, fb = meta.get(a), meta.get(b)
        if fa is None or fb is None or fa["sha256"] == fb["sha256"]:
            continue  # два лица одного снимка — разные люди
        same_cluster = fa["sha256"] in cluster_of and cluster_of.get(fa["sha256"]) == cluster_of.get(fb["sha256"])
        if iou is None and same_cluster:
            ba, bb = _norm_box(fa), _norm_box(fb)
            overlap = _iou(ba, bb) if ba and bb else None
            if overlap is not None and overlap < 0.1:
                continue  # тот же снимок, другое место — другой человек на нём
        pair = _classify(fa, fb, iou, same_cluster, per_model, clip, ps, primary)
        if pair is None:
            continue
        if pair["kind"] == "same_person":
            counts["skipped_same_person"] += 1
            continue
        counts[pair["kind"]] += 1
        out.append(pair)
    return out, counts


def _face_meta(db: Database, ids: Sequence[int], model: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for part in _chunks(list(ids)):
        for r in db.query_all(_face_meta_sql(_marks(len(part))), (model, *part)):
            out[int(r["face_id"])] = dict(r)
    return out


def _classify(fa: dict[str, Any], fb: dict[str, Any], iou: Optional[float], same_cluster: bool,
              per_model: dict[str, dict[int, np.ndarray]], clip: dict[tuple[str, str], np.ndarray],
              ps: PairSettings, primary: str) -> Optional[dict[str, Any]]:
    va = from_blob(fa["embedding"], fa["embedding_dim"]) if fa["embedding"] is not None else None
    vb = from_blob(fb["embedding"], fb["embedding_dim"]) if fb["embedding"] is not None else None
    # без персоны — «неизвестно», а не «та же» (None == None)
    # неинформативный dHash (однотонная картинка) — не довод «тот же снимок»
    fa = dict(fa, phash=fa["phash"] if _parse_hash(fa["phash"]) is not None else None)
    fb = dict(fb, phash=fb["phash"] if _parse_hash(fb["phash"]) is not None else None)
    pa = dict(fa, person_id=fa["person_id"] if fa["person_id"] is not None else -int(fa["face_id"]))
    pb = dict(fb, person_id=fb["person_id"] if fb["person_id"] is not None else -int(fb["face_id"]))
    if va is not None and vb is not None and va.size == vb.size:
        m = _measure(pa, pb, va, vb, primary, per_model, clip, ps, same_shot_hint=same_cluster)
        if iou is not None and same_cluster:
            # то же место на копии снимка — то же лицо, даже если модели засомневались
            m["kind"] = "near_identical"
            m["sims"]["bbox_iou"] = round(iou, 4)
            if m["suggestion"] == "keep_both" and pa["person_id"] != pb["person_id"]:
                m["suggestion"] = _suggest(fa, fb)
            m["confident"] = bool(m["agree"]) and m["suggestion"] != "keep_both"
        similarity = m["similarity"]
    elif iou is not None and same_cluster:
        m = {"kind": "near_identical", "sims": {"bbox_iou": round(iou, 4)}, "agree": False,
             "phash": _hamming(fa["phash"], fb["phash"]), "clip": None, "suggestion": _suggest(fa, fb),
             "confidence": 0.6, "confident": False}
        similarity = round(iou, 4)
    else:
        return None
    return {"face_a": int(fa["face_id"]), "face_b": int(fb["face_id"]), "person_a": fa["person_id"],
            "person_b": fb["person_id"], "kind": m["kind"], "similarity": similarity,
            "sims_json": json.dumps(m["sims"]), "models_agree": int(bool(m["agree"])), "phash_dist": m["phash"],
            "clip_image_sim": m["clip"], "quality_a": fa["quality"], "quality_b": fb["quality"],
            "suggestion": m["suggestion"], "confidence": m["confidence"], "confident": int(bool(m["confident"]))}


def _suggest(fa: dict[str, Any], fb: dict[str, Any]) -> str:
    qa, qb = fa["quality"], fb["quality"]
    if qa is None or qb is None:
        return "keep_both"
    if abs(qa - qb) < 0.02:
        return "keep_a" if (fa["inter_eye_px"] or 0) >= (fb["inter_eye_px"] or 0) else "keep_b"
    return "keep_a" if qa > qb else "keep_b"


def _upsert_pairs(db: Database, pairs: list[dict[str, Any]], now: float) -> None:
    """Пары в face_pairs (решения по ним не трогаются)."""
    for p in pairs:
        db.execute(
            """
            INSERT INTO face_pairs (face_a, face_b, kind, similarity, sims_json,
                models_agree, phash_dist, clip_image_sim, quality_a, quality_b, suggestion, confidence,
                confident, computed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(face_a, face_b) DO UPDATE SET
                kind = excluded.kind,
                similarity = excluded.similarity, sims_json = excluded.sims_json,
                models_agree = excluded.models_agree, phash_dist = excluded.phash_dist,
                clip_image_sim = excluded.clip_image_sim, quality_a = excluded.quality_a,
                quality_b = excluded.quality_b, suggestion = excluded.suggestion,
                confidence = excluded.confidence, confident = excluded.confident,
                computed_at = excluded.computed_at
            """,
            (p["face_a"], p["face_b"], p["kind"], p["similarity"],
             p["sims_json"], p["models_agree"], p["phash_dist"], p["clip_image_sim"], p["quality_a"],
             p["quality_b"], p["suggestion"], p["confidence"], p["confident"], now))


# --- точка входа ---------------------------------------------------------------------------


def run(db: Database, s: Optional[DupSettings] = None, *, scope: str = "new", rebuild: bool = False,
        collector_path: Optional[str] = None, now: Callable[[], float] = time.time,
        log: Callable[[str], None] = print) -> dict[str, Any]:
    """Оба прохода + пересборка групп дублей (сайты групп, уверенные дубли)."""
    if scope not in SCOPES:
        raise ValueError(f"--scope: {' | '.join(SCOPES)}")
    s = s or DupSettings()
    started = time.monotonic()
    tmpdir = tempfile.mkdtemp(prefix="photo-parser-dups-")
    try:
        images = scan_images(db, s, scope=scope, rebuild=rebuild, now=now, collector_path=collector_path,
                             tmpdir=tmpdir, log=log)
        img_state = get_state(db, METHOD_IMAGES) or {}
        # новый проход картинок (другие кластеры) — новый проход лиц: в ключе и начало прохода
        image_key = f"{img_state.get('params_hash') or ''}@{img_state.get('pass_started_at') or ''}"
        faces = scan_faces(db, s, scope=scope, rebuild=rebuild, now=now, image_params=image_key,
                           tmpdir=tmpdir, log=log)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    from .face_groups import rebuild as rebuild_groups

    groups = rebuild_groups(db, now=now(), auto_remove=s.auto_remove, one_per_person=s.one_per_person)
    totals = pair_totals(db)
    summary = {"images": images, "faces": faces, "groups": groups, "pairs": totals,
               "seconds": round(time.monotonic() - started, 2), "settings": asdict(s)}
    log(f"[+] дубли: картинок просмотрено {images['scanned']}, кластеров одинаковых снимков "
        f"{images.get('clusters', 0)} (на разных сайтах {images.get('cross_domain_clusters', 0)}, "
        f"точных копий по нескольким адресам {images.get('exact_copies', 0)}); лиц просмотрено "
        f"{faces['scanned']}, пар «тот же снимок» +{faces['near_identical']}, «один ли человек» "
        f"+{faces['maybe_same']}; групп {groups.get('groups', 0)}; {summary['seconds']} с")
    return summary


def pair_totals(db: Database) -> dict[str, int]:
    return {r["kind"]: int(r["n"]) for r in db.query_all("SELECT kind, COUNT(*) AS n FROM face_pairs GROUP BY kind")}


def list_image_clusters(db: Database, *, cross_domain: Optional[bool] = None, min_size: int = 2,
                        after: Optional[int] = None, limit: int = 50) -> list[dict[str, Any]]:
    """Кластеры одинаковых снимков для страницы (keyset по cluster_id).

    ``cross_domain=True`` — только встреченные на нескольких сайтах (одиночка с копиями
    на двух сайтах тоже подходит при ``min_size=1``).
    """
    where, params = ["c.size >= ?"], [int(min_size)]
    if cross_domain is not None:
        where.append("c.cross_domain = ?")
        params.append(int(bool(cross_domain)))
    if after is not None:
        where.append("c.cluster_id > ?")
        params.append(int(after))
    ids = [int(r["cluster_id"]) for r in db.query_all(
        f"SELECT DISTINCT c.cluster_id FROM image_dup_clusters c WHERE {' AND '.join(where)} "
        f"ORDER BY c.cluster_id LIMIT ?", (*params, int(limit)))]
    out = []
    for cid in ids:
        members = [dict(r) for r in db.query_all(
            "SELECT c.*, a.width, a.height, a.image_id FROM image_dup_clusters c "
            "LEFT JOIN analysis_images a ON a.sha256 = c.sha256 WHERE c.cluster_id = ? ORDER BY c.sha256", (cid,))]
        for m in members:
            m["evidence"] = json.loads(m["evidence"] or "{}")
            m["own_domains"] = json.loads(m.pop("own_domains_json") or "[]")
            m["domains"] = json.loads(m.pop("domains_json") or "[]")
        first = members[0]
        out.append({"cluster_id": cid, "canonical_sha": first["canonical_sha"], "size": first["size"],
                    "domains": first["domains"], "cross_domain": bool(first["cross_domain"]), "members": members})
    return out
