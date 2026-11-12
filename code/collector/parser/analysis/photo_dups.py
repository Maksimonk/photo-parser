"""Полные дубли фото — склейка без человека (D-076): лучшая копия остаётся, остальные — в карантин.

Владелец: «дубли фотографий (полные дубли) нужно автоматически удалять, оставляя фото в лучшем
качестве; дальнейшая работа ведётся с ним». Повторные проходы сайтов приносят тот же снимок другим
адресом: другой размер (imgproxy ``?props=rs:fit:1800``, ``-300x200``), формат (avif/webp/jpg),
сжатие, миниатюра-заглушка, подрезка. Одинаковые байты сбор и так хранит одним файлом
(``images.duplicate_of``); здесь — один и тот же снимок в разных файлах.

**Поиск пар-кандидатов** (дёшево, с запасом): dHash ≤ ``phash`` (10 из 64 бит, мульти-индекс
``dedup.NearDupIndex``); один адрес картинки без параметров и размера в имени (тот же сайт);
CLIP картинки ≥ ``clip`` (0.92, ближайшие ``clip_k``). Кандидат — ещё не дубль.

**Проверка пары** (``compare``) — по пикселям, в цвете. dHash серый и грубый: на копии рабочей базы
он «склеивал» флаги Франции и Румынии, Люксембурга и Нидерландов (расстояние 0–6) — серый градиент
у них одинаковый. Поэтому:

* одно соотношение сторон (|ln| < 0.03): оба кадра — к меньшему размеру (≤ 512 px), лёгкое
  размытие, разница цветов ΔE (Lab) по каждому пикселю, среднее по блокам ~1/24 стороны, 99.5-й
  процентиль блоков — «самое непохожее место». Тот же снимок (пересжатие, другой размер) —
  ≤ ``same_max`` = 22. Замер на копии (833 пары dHash ≤ 12 одной формы): тот же снимок — 0…19.2
  (миниатюры 64–158 px рядом с оригиналом — 8–19), дальше пусто до 25.6, первые разные кадры —
  31.8 (флаги с одинаковой яркостью полос); кадры одной фотосессии, где люди сдвинулись, —
  от 33 и выше. Порог — середина пустого промежутка. Крупные пары (общая копия от 250 px)
  проверяются ещё мелкой мерой (блоки 1/64, 99.9 %): баннер с другой надписью на том же фоне
  крупная мера пропускала (12.1), мелкая — 38; у настоящих дублей мелкая ≤ 14.6, порог — 26;
* «заглушка» (lazy-load: размытая миниатюра ~160 px вместо снимка): у меньшего нет мелких деталей
  (дисперсия лапласиана яркости на 256 px < 1; у настоящих снимков — от 2), а при сильном размытии
  обоих разница ≤ 12. На копии таких 5 пар (25.6–29.4 по обычной мере);
* подрезка/другое кадрирование: точки ORB → подобие (RANSAC); меньший целиком внутри большего
  (≥ 97 % площади), ≥ 40 согласных точек, остаток в пересечении ≤ 12 (на копии подрезки — 1.9–9.9,
  тот же кадр с наложенной плашкой «Наука МФТИ» — 66–96: это уже другой файл-публикация, не склеиваем),
  и большой хранит не меньше деталей (масштаб ≥ 0.95: в его пикселях подрезка не крупнее). Если
  подрезка детальнее оригинала (увеличенный фрагмент) — не склеиваем: у каждой своё.

**Лучшая копия** группы: больше пикселей (w×h); почти равные (≥ 98 %) — резче (дисперсия
лапласиана), затем больший файл, затем формат (png > webp/avif > jpg > gif); у подрезки и заглушки
лучшая всегда та, что вмещает другую. Каждая убираемая копия проверяется против лучшей напрямую
(цепочки A~B~C не склеивают A с C без проверки).

**Склейка** (только когда сбор не идёт — ``collector.lock``; иначе в следующий проход):
файлы худших копий — в карантин ``collector/deleted/<время>/`` со списком ``manifest.json`` (что,
откуда, с какой копией склеено, мера сходства); строки сбора — ``deleted`` + ``duplicate_of`` =
номер лучшей + ``metadata_json.merged``; страницы, где встречались копии, — вхождениями
(``image_occurrences``) лучшей. В анализе худшая копия — ``rejected / merged`` с ``near_dup_of`` =
лучшая, её лица выходят из персон. Ручные метки, решения и лица человека на худшей копии
переносятся на соответствующие лица лучшей (рамки — пересчётом масштаба/подрезки, IoU ≥ 0.5),
строки ручных таблиц не удаляются; перенести нельзя — копия не склеивается, причина — в журнале
``photo_merges``. Лучшая ещё не разобрана анализом — склейка в следующий проход.

Ничего не стирается: карантин можно вернуть руками (файл — на место из manifest, строки — статус).
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
import shutil
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional
from urllib.parse import urlsplit

import numpy as np

from ..db.connection import Database

ALGO_VERSION = "photo-dups-v3"
STATE_KEY = "photo_dups"
REASON_MERGED = "merged"
KIND_RU = {"same": "тот же снимок", "crop": "подрезка того же снимка", "placeholder": "размытая заглушка снимка"}
QUARANTINE_REASON = "полный дубль фото — склеено с лучшей копией (D-076)"
FORMAT_RANK = {"png": 4, "tiff": 4, "bmp": 3, "webp": 2, "avif": 2, "heic": 2, "jpeg": 1, "jpg": 1, "mpo": 1,
               "gif": 0}
# отказы картинки, при которых она не участвует (файла нет / не читается / уже склеена)
_DEAD = ("missing_file", "decode_error", "source_deleted", REASON_MERGED)
# ручные таблицы с лицами: что переносится с худшей копии на лучшую
MANUAL_FACE_TABLES = ("manual_labels", "manual_faces", "manual_best_face", "manual_person_assignments",
                      "manual_face_constraints", "face_dup_decisions", "face_dup_face_decisions")


@dataclass(frozen=True)
class Settings:
    phash: int = 10  # dHash ≤ — кандидат
    clip: float = 0.92  # CLIP картинок ≥ — кандидат
    clip_k: int = 8
    same_max: float = 22.0  # ΔE, 99.5 % блоков — тот же снимок
    fine_min_side: int = 250  # общая копия не мельче — ещё и мелкая мера (текст, мелкие детали)
    fine_max: float = 26.0  # ΔE, 99.9 % блоков 1/64 стороны
    aspect_tol: float = 0.03  # |ln(отношение сторон)| — «та же форма»
    placeholder_hf: float = 1.0  # у заглушки деталей меньше
    placeholder_max: float = 12.0
    crop_max: float = 12.0
    crop_inliers: int = 40
    crop_inside: float = 0.97
    crop_scale_min: float = 0.95
    face_iou: float = 0.5  # рамка лица на худшей ↔ на лучшей
    side: int = 512

    def params(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# --- проверка пары по пикселям ------------------------------------------------------------------


@dataclass
class Prepared:
    """Картинка для сравнения: размер исходника и уменьшенная копия в Lab."""

    w: int
    h: int
    k: float  # масштаб уменьшенной копии к исходнику
    lab: np.ndarray

    @property
    def area(self) -> int:
        return int(self.w) * int(self.h)


def prepare(im: Any, side: int = 512) -> Prepared:
    import cv2

    rgb = im.convert("RGB")
    w, h = rgb.size
    k = min(1.0, side / float(max(w, h)))
    if k < 1.0:
        rgb = rgb.resize((max(1, round(w * k)), max(1, round(h * k))), resample=4)  # BOX: честное усреднение
    lab = cv2.cvtColor(np.asarray(rgb, dtype=np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    return Prepared(w=w, h=h, k=k, lab=lab)


def _common(a: np.ndarray, b: np.ndarray, side: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    if side and max(h, w) > side:
        f = side / float(max(h, w))
        h, w = max(1, round(h * f)), max(1, round(w * f))
    return (cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA),
            cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA))


def _block_p995(diff: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """99.5-й процентиль средней разницы по блокам ~1/24 меньшей стороны (в пределах маски)."""
    import cv2

    bs = max(4, min(diff.shape[:2]) // 24)
    if mask is None:
        k = cv2.blur(diff, (bs, bs))
        return float(np.percentile(k, 99.5))
    m = mask.astype(np.float32)
    k = cv2.blur(diff * m, (bs, bs)) / np.maximum(cv2.blur(m, (bs, bs)), 1e-3)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((bs, bs), np.uint8)) > 0
    vals = k[inner]
    return float(np.percentile(vals, 99.5)) if vals.size else float("inf")


def _delta_e(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(((a - b) ** 2).sum(axis=2))


def residual(a: Prepared, b: Prepared) -> float:
    """Самое непохожее место двух кадров одной формы (ΔE)."""
    import cv2

    A, B = _common(a.lab, b.lab)
    A, B = cv2.GaussianBlur(A, (0, 0), 1.0), cv2.GaussianBlur(B, (0, 0), 1.0)
    return _block_p995(_delta_e(A, B))


def fine_residual(a: Prepared, b: Prepared) -> tuple[float, int]:
    """Мелкая мера: блоки 1/64 стороны, 99.9-й процентиль — другая надпись на том же фоне (баннеры).
    Возвращает (мера, меньшая сторона общей копии)."""
    import cv2

    A, B = _common(a.lab, b.lab)
    D = _delta_e(cv2.GaussianBlur(A, (0, 0), 0.7), cv2.GaussianBlur(B, (0, 0), 0.7))
    bs = max(3, min(D.shape) // 64)
    return float(np.percentile(cv2.blur(D, (bs, bs)), 99.9)), int(min(D.shape))


def detail(p: Prepared) -> float:
    """Мелкие детали: дисперсия лапласиана яркости на копии 256 px (у размытой заглушки ≈ 0)."""
    import cv2

    L = p.lab[..., 0]
    f = 256.0 / max(L.shape)  # к одной шкале: мелкую — увеличить, крупную — уменьшить
    size = (max(1, round(L.shape[1] * f)), max(1, round(L.shape[0] * f)))
    L = cv2.resize(L, size, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    return float(cv2.Laplacian(L, cv2.CV_32F).var())


def heavy_residual(a: Prepared, b: Prepared) -> float:
    """Разница при сильном размытии обоих (заглушка против снимка)."""
    import cv2

    A, B = _common(a.lab, b.lab, 256)
    sigma = 0.06 * min(A.shape[:2])
    return float(np.percentile(_delta_e(cv2.GaussianBlur(A, (0, 0), sigma), cv2.GaussianBlur(B, (0, 0), sigma)), 99.5))


def crop_fit(small: Prepared, big: Prepared) -> dict[str, Any]:
    """Меньший — подрезка большего? ORB + подобие (RANSAC): точки, масштаб, доля внутри, остаток."""
    import cv2

    out: dict[str, Any] = {"inliers": 0}
    orb = cv2.ORB_create(1500)
    ga = np.clip(small.lab[..., 0] * 2.55, 0, 255).astype(np.uint8)
    gb = np.clip(big.lab[..., 0] * 2.55, 0, 255).astype(np.uint8)
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return out
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(matches) < 10:
        return out
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inl is None:
        return out
    out["inliers"] = int(inl.sum())
    s = float(np.hypot(M[0, 0], M[1, 0]))
    hs, ws = small.lab.shape[:2]
    corners = np.float32([[0, 0], [ws, 0], [ws, hs], [0, hs]])
    warped = corners @ M[:, :2].T + M[:, 2]
    hb, wb = big.lab.shape[:2]
    # доля площади меньшего, попавшая внутрь большего (по сетке точек)
    ys, xs = np.mgrid[0:hs:4, 0:ws:4]
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) @ M[:, :2].T + M[:, 2]
    inside = float(((pts[:, 0] >= -1) & (pts[:, 0] <= wb + 1) & (pts[:, 1] >= -1) & (pts[:, 1] <= hb + 1)).mean())
    W = cv2.warpAffine(small.lab, M, (wb, hb), flags=cv2.INTER_AREA)
    mask = cv2.warpAffine(np.ones((hs, ws), np.float32), M, (wb, hb)) > 0.99
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    res = float("inf")
    if mask.sum() >= 1000:
        A, B = cv2.GaussianBlur(W, (0, 0), 1.0), cv2.GaussianBlur(big.lab, (0, 0), 1.0)
        res = _block_p995(_delta_e(A, B), mask)
    # масштаб в пикселях исходников: px меньшего → px большего
    real = s * small.k / big.k
    # преобразование px меньшего → px большего (для переноса рамок лиц)
    T = np.array(M, dtype=np.float64)
    T[:, :2] *= small.k / big.k
    T[:, 2] /= big.k
    out.update({"scale": round(real, 4), "inside": round(inside, 4), "residual": round(res, 3),
                "transform": [[round(float(v), 6) for v in row] for row in T], "corners": warped.tolist()})
    return out


@dataclass
class Verdict:
    kind: Optional[str]  # same | crop | placeholder | None
    container: Optional[str] = None  # у подрезки и заглушки — 'a' или 'b': кто вмещает другую
    metrics: dict[str, Any] = field(default_factory=dict)

    def keeper_ok(self, keeper_side: str) -> bool:
        """Может ли сторона ``keeper_side`` остаться, а другая уйти."""
        return self.kind == "same" or (self.kind in ("crop", "placeholder") and self.container == keeper_side)


def compare(a: Prepared, b: Prepared, s: Settings = Settings()) -> Verdict:
    """Один ли это снимок (см. описание модуля)."""
    m: dict[str, Any] = {"aspect": round(abs(math.log((a.w / a.h) / (b.w / b.h))), 4)}
    big_side = "a" if a.area >= b.area else "b"
    small, big = (b, a) if big_side == "a" else (a, b)
    if m["aspect"] < s.aspect_tol:
        r = residual(a, b)
        m["residual"] = round(r, 3)
        if r <= s.same_max:
            fine, side = fine_residual(a, b)
            if side < s.fine_min_side:
                return Verdict("same", None, m)
            m["fine"] = round(fine, 3)
            if fine <= s.fine_max:
                return Verdict("same", None, m)
            m["note"] = "мелкие различия (другая надпись) — разные снимки"
            return Verdict(None, None, m)
        hf = detail(small)
        m["detail_small"] = round(hf, 3)
        if hf < s.placeholder_hf:
            heavy = heavy_residual(a, b)
            m["heavy"] = round(heavy, 3)
            if heavy <= s.placeholder_max:
                return Verdict("placeholder", big_side, m)
    fit = crop_fit(small, big)
    m["crop"] = {k: v for k, v in fit.items() if k != "corners"}
    if (fit.get("inliers", 0) >= s.crop_inliers and fit.get("inside", 0) >= s.crop_inside
            and fit.get("residual", float("inf")) <= s.crop_max):
        if fit["scale"] >= s.crop_scale_min:
            return Verdict("crop", big_side, m)
        m["note"] = "подрезка детальнее оригинала — у каждой своё"
    return Verdict(None, None, m)


def map_box(box: tuple[float, float, float, float], verdict: Verdict, src: Prepared, dst: Prepared,
            src_side: str) -> tuple[float, float, float, float]:
    """Рамка лица (x, y, w, h) с копии ``src`` на копию ``dst``."""
    x, y, w, h = box
    crop = (verdict.metrics.get("crop") or {}) if verdict.kind == "crop" else {}
    T = crop.get("transform")
    if T is not None:
        T = np.array(T, dtype=np.float64)
        contained = "b" if verdict.container == "a" else "a"
        if src_side != contained:  # рамка с большего на меньший — обратное преобразование
            A = np.vstack([T, [0, 0, 1]])
            T = np.linalg.inv(A)[:2]
        pts = np.array([[x, y], [x + w, y + h]], dtype=np.float64) @ T[:, :2].T + T[:, 2]
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        return float(x0), float(y0), float(x1 - x0), float(y1 - y0)
    sx, sy = dst.w / float(src.w), dst.h / float(src.h)
    return x * sx, y * sy, w * sx, h * sy


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax1, bx1) - max(a[0], b[0])), max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# --- кэш проверок ---------------------------------------------------------------------------------


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def cached_verdict(db: Database, a: str, b: str) -> Optional[Verdict]:
    lo, hi = _pair(a, b)
    row = db.query_one("SELECT kind, container, metrics_json FROM photo_pair_checks WHERE sha_a = ? AND sha_b = ? "
                       "AND algo = ?", (lo, hi, ALGO_VERSION))
    if row is None:
        return None
    container = row["container"]
    if container and lo != a:  # в кэше стороны по порядку sha — перевернуть
        container = "a" if container == "b" else "b"
    return Verdict(row["kind"], container, json.loads(row["metrics_json"] or "{}"))


def store_verdict(db: Database, a: str, b: str, v: Verdict, now: float) -> None:
    lo, hi = _pair(a, b)
    container = v.container
    if container and lo != a:
        container = "a" if container == "b" else "b"
    db.execute("INSERT INTO photo_pair_checks (sha_a, sha_b, algo, kind, container, metrics_json, checked_at) "
               "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(sha_a, sha_b) DO UPDATE SET algo = excluded.algo, "
               "kind = excluded.kind, container = excluded.container, metrics_json = excluded.metrics_json, "
               "checked_at = excluded.checked_at",
               (lo, hi, ALGO_VERSION, v.kind, container, json.dumps(v.metrics, ensure_ascii=False), now))


class Checker:
    """Проверка пар с кэшем в базе и картинками в памяти (последние ``keep``)."""

    def __init__(self, db: Database, data_dir: str, s: Settings, now: Callable[[], float], keep: int = 48):
        self.db, self.data_dir, self.s, self.now, self.keep = db, data_dir, s, now, keep
        self._images: OrderedDict[str, Optional[Prepared]] = OrderedDict()
        self.paths: dict[str, str] = {}
        self.checked = 0

    def put(self, sha: str, prepared: Prepared) -> None:
        self._images[sha] = prepared
        self._images.move_to_end(sha)

    def image(self, sha: str) -> Optional[Prepared]:
        if sha in self._images:
            self._images.move_to_end(sha)
            return self._images[sha]
        from .decode import load_rgb

        path = self.paths.get(sha)
        if path is None:
            row = self.db.query_one("SELECT path FROM analysis_images WHERE sha256 = ?", (sha,))
            path = row["path"] if row else None
        prepared = None
        if path:
            try:
                prepared = prepare(load_rgb(os.path.join(self.data_dir, path)), self.s.side)
            except Exception:  # noqa: BLE001 — нет файла / не читается: пара не проверяется
                prepared = None
        self._images[sha] = prepared
        while len(self._images) > self.keep:
            self._images.popitem(last=False)
        return prepared

    def verdict(self, a: str, b: str) -> Optional[Verdict]:
        """Вердикт пары (из кэша или посчитанный); картинку не прочесть — None (не кэшируется)."""
        found = cached_verdict(self.db, a, b)
        if found is not None:
            return found
        pa, pb = self.image(a), self.image(b)
        if pa is None or pb is None:
            return None
        v = compare(pa, pb, self.s)
        with self.db.transaction():
            store_verdict(self.db, a, b, v, self.now())
        self.checked += 1
        return v


def verified_matches(db: Database, sha: str, image: Any, matches: Iterable[Any], *, data_dir: str,
                     area: int, s: Settings = Settings(), now: Callable[[], float]) -> list[Any]:
    """Этап prefilter: из совпадений dHash оставить только проверенные по пикселям (тот же снимок;
    у подрезки/заглушки — только если вмещающая копия крупнее, канон ведь самая крупная)."""
    matches = list(matches)
    if not matches:
        return []
    checker = Checker(db, data_dir, s, now, keep=8)
    checker.put(sha, prepare(image, s.side))
    out = []
    for m in matches:
        v = checker.verdict(sha, m.key)
        if v is None or v.kind is None:
            continue
        if v.kind != "same":
            # вмещающая копия должна быть и крупнее: тогда канон (крупнейшая) — она
            big_side = "a" if area >= m.area else "b"
            if v.container != big_side:
                continue
        out.append(m)
    return out


# --- кандидаты ------------------------------------------------------------------------------------

_SIZE_SUFFIX = re.compile(r"[-_](\d{2,5})x(\d{2,5})(?=\.[a-z0-9]+$)", re.I)
_EXT_CHAIN = re.compile(r"(\.(jpe?g|png|webp|avif|gif|heic|bmp|tiff?))+$", re.I)


def url_stem(url: Optional[str]) -> Optional[tuple[str, str]]:
    """Адрес картинки без параметров, суффикса размера и цепочки расширений: (сайт, путь)."""
    if not url:
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    path = _SIZE_SUFFIX.sub("", parts.path or "")
    path = _EXT_CHAIN.sub("", path).lower()
    if not host or len(path) < 4:
        return None
    return host, path


@dataclass
class Item:
    sha: str
    rowid: int
    w: int
    h: int
    phash: Optional[str]
    path: str
    status: str
    reject_reason: Optional[str]
    near_dup_of: Optional[str]
    rows: list[dict[str, Any]] = field(default_factory=list)  # строки сбора (живые)

    @property
    def area(self) -> int:
        return int(self.w or 0) * int(self.h or 0)

    @property
    def file_size(self) -> int:
        return max((int(r["file_size"] or 0) for r in self.rows), default=0)

    @property
    def format(self) -> str:
        return str(next((r["format"] for r in self.rows if r["format"]), "") or "").lower()


def load_items(adb: Database, collector_path: str) -> dict[str, Item]:
    """Картинки (не кадры видео), которые читаются, и их живые строки сбора."""
    marks = ", ".join("?" * len(_DEAD))
    items = {str(r["sha256"]): Item(str(r["sha256"]), int(r["rid"]), int(r["width"] or 0), int(r["height"] or 0),
                                     r["phash"], r["path"], r["status"], r["reject_reason"], r["near_dup_of"])
             for r in adb.query_all(
                 f"SELECT rowid AS rid, sha256, width, height, phash, path, status, reject_reason, near_dup_of "
                 f"FROM analysis_images WHERE source_kind = 'image' AND decoded = 1 AND width > 0 AND height > 0 "
                 f"AND path IS NOT NULL AND (reject_reason IS NULL OR reject_reason NOT IN ({marks}))", _DEAD)}
    import sqlite3

    con = sqlite3.connect(f"file:{collector_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        for r in con.execute("SELECT image_id, sha256, source_url, page_url, domain, path, download_status, "
                             "file_size, format, run_id FROM images WHERE sha256 IS NOT NULL AND path IS NOT NULL "
                             "AND download_status IN ('downloaded', 'duplicate')"):
            it = items.get(r["sha256"])
            if it is not None:
                it.rows.append(dict(r))
    finally:
        con.close()
    return {k: v for k, v in items.items() if v.rows}


def candidates(items: dict[str, Item], adb: Database, s: Settings, *, since_rowid: int = 0) -> set[tuple[str, str]]:
    """Пары-кандидаты, где хотя бы одна картинка новее ``since_rowid`` (первый проход — все)."""
    from .dedup import NearDupIndex

    fresh = [it for it in items.values() if it.rowid > since_rowid]
    out: set[tuple[str, str]] = set()
    if not fresh:
        return out
    index = NearDupIndex(s.phash)
    for it in items.values():
        if it.phash:
            index.add(it.sha, it.phash, it.area)
    for it in fresh:
        if it.phash:
            for m in index.query(it.phash, exclude=it.sha):
                out.add(_pair(it.sha, m.key))
    # один адрес без параметров/размера (imgproxy, -300x200, .jpg.webp)
    stems: dict[tuple[str, str], set[str]] = defaultdict(set)
    for it in items.values():
        for r in it.rows:
            key = url_stem(r["source_url"])
            if key:
                stems[key].add(it.sha)
    fresh_set = {it.sha for it in fresh}
    for shas in stems.values():
        if 1 < len(shas) <= 50 and shas & fresh_set:
            ordered = sorted(shas)
            for i, a in enumerate(ordered):
                for b in ordered[i + 1:]:
                    out.add(_pair(a, b))
    out |= _clip_candidates(items, adb, s, fresh_set)
    return out


def _clip_candidates(items: dict[str, Item], adb: Database, s: Settings, fresh: set[str]) -> set[tuple[str, str]]:
    from . import knn

    row = adb.query_one("SELECT model_name, COUNT(*) AS n FROM image_embeddings GROUP BY model_name "
                        "ORDER BY (model_name = 'clip_b32') DESC, n DESC LIMIT 1")
    if row is None:
        return set()
    vecs: dict[str, np.ndarray] = {}
    for r in adb.query_all("SELECT sha256, vector FROM image_embeddings WHERE model_name = ? "
                           "ORDER BY computed_at", (row["model_name"],)):
        if r["sha256"] in items:
            v = np.frombuffer(r["vector"], dtype="<f4").astype(np.float32)
            n = float(np.linalg.norm(v))
            if n > 0:
                vecs[str(r["sha256"])] = v / n  # новейшая версия перекрывает
    keys = sorted(vecs)
    queries = [k for k in keys if k in fresh]
    if len(keys) < 2 or not queries:
        return set()
    dims = {vecs[k].size for k in keys}
    if len(dims) != 1:
        return set()
    base = np.stack([vecs[k] for k in keys])
    sims, idx = knn.numpy_search(base, np.stack([vecs[k] for k in queries]), min(s.clip_k + 1, len(keys)))
    out = set()
    for qi, q in enumerate(queries):
        for sim, j in zip(sims[qi], idx[qi], strict=True):
            if j >= 0 and keys[j] != q and float(sim) >= s.clip:
                out.add(_pair(q, keys[j]))
    return out


# --- группы и выбор лучшей ------------------------------------------------------------------------


@dataclass
class Merge:
    keeper: str
    loser: str
    verdict: Verdict  # стороны: a — лучшая, b — худшая


def _sharpness(checker: Checker, sha: str) -> float:
    import cv2

    p = checker.image(sha)
    if p is None:
        return 0.0
    return float(cv2.Laplacian(p.lab[..., 0], cv2.CV_32F).var())


def best_of(shas: Iterable[str], items: dict[str, Item], checker: Checker, manual: set[str]) -> str:
    """Лучшая копия: больше пикселей; почти равные (≥ 98 %) — резче, больше файл, лучше формат."""
    shas = sorted(shas)
    top = max(items[s].area for s in shas)
    tied = [s for s in shas if items[s].area >= 0.98 * top]
    if len(tied) == 1:
        return tied[0]
    sharp = {s: _sharpness(checker, s) for s in tied}
    best_sharp = max(sharp.values())
    tied = [s for s in tied if sharp[s] >= 0.95 * best_sharp]  # резче — заметно (5 %)
    return max(tied, key=lambda s: (s in manual, items[s].file_size, FORMAT_RANK.get(items[s].format, 1),
                                    items[s].near_dup_of is None, -items[s].rowid))


def plan(adb: Database, items: dict[str, Item], checker: Checker, pairs: Iterable[tuple[str, str]],
         log: Callable[[str], None] = lambda _m: None) -> list[Merge]:
    """Проверить пары, собрать группы, в каждой — лучшая и проверенные против неё худшие."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = sorted(pairs)
    for n, (a, b) in enumerate(pairs, 1):
        if a not in items or b not in items:
            continue
        v = checker.verdict(a, b)
        if v is not None and v.kind:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        if n % 500 == 0:
            log(f"[*] дубли фото: проверено пар {n} из {len(pairs)}")
    # связи, найденные прошлыми проходами (кэш) — тоже в группы: новая копия могла прийти к старой
    groups: dict[str, set[str]] = defaultdict(set)
    for x in list(parent):
        groups[find(x)].add(x)
    manual = _shas_with_manual(adb)
    out: list[Merge] = []
    for members in groups.values():
        remaining = set(members)
        while len(remaining) >= 2:
            keeper = best_of(remaining, items, checker, manual)
            taken = []
            for other in sorted(remaining - {keeper}):
                v = checker.verdict(keeper, other)
                if v is not None and v.keeper_ok("a"):
                    taken.append(Merge(keeper, other, v))
            remaining -= {keeper, *(m.loser for m in taken)}
            out.extend(taken)
    return out


def _shas_with_manual(adb: Database) -> set[str]:
    out: set[str] = set()
    for table, col in (("manual_labels", "face_id"), ("manual_faces", "face_id"), ("manual_best_face", "face_id"),
                       ("manual_person_assignments", "face_id")):
        try:
            out |= {str(r["sha256"]) for r in adb.query_all(
                f"SELECT DISTINCT f.sha256 FROM {table} t JOIN faces f ON f.face_id = t.{col}")}
        except Exception:  # noqa: BLE001 — старая схема
            continue
    return out


# --- перенос ручного ------------------------------------------------------------------------------


class NotTransferable(Exception):
    """Ручное на худшей копии не перенести — копию не склеивать."""


def _face_map(adb: Database, merge: Merge, keeper_p: Prepared, loser_p: Prepared, s: Settings) -> dict[int, int]:
    """Лица худшей копии → лица лучшей (IoU рамок после пересчёта)."""
    kfaces = [dict(r) for r in adb.query_all("SELECT face_id, x, y, w, h FROM faces WHERE sha256 = ?", (merge.keeper,))]
    out = {}
    for r in adb.query_all("SELECT face_id, x, y, w, h FROM faces WHERE sha256 = ?", (merge.loser,)):
        box = map_box((r["x"], r["y"], r["w"], r["h"]), merge.verdict, loser_p, keeper_p, "b")
        best = max(kfaces, key=lambda k: iou(box, (k["x"], k["y"], k["w"], k["h"])), default=None)
        if best is not None and iou(box, (best["x"], best["y"], best["w"], best["h"])) >= s.face_iou:
            out[int(r["face_id"])] = int(best["face_id"])
    return out


def _manual_on(adb: Database, faces: list[int]) -> dict[str, list[dict[str, Any]]]:
    """Текущие ручные строки, касающиеся лиц ``faces``."""
    if not faces:
        return {}
    q = ",".join("?" * len(faces))
    found: dict[str, list[dict[str, Any]]] = {}
    specs = {
        "manual_labels": f"SELECT * FROM manual_labels WHERE superseded_by IS NULL AND face_id IN ({q})",
        "manual_faces": f"SELECT * FROM manual_faces WHERE removed_at IS NULL AND face_id IN ({q})",
        "manual_best_face": f"SELECT * FROM manual_best_face WHERE superseded_by IS NULL AND face_id IN ({q})",
        "manual_person_assignments": f"SELECT * FROM manual_person_assignments WHERE superseded_by IS NULL "
                                     f"AND face_id IN ({q})",
        "manual_face_constraints": f"SELECT * FROM manual_face_constraints WHERE superseded_by IS NULL "
                                   f"AND (face_a IN ({q}) OR face_b IN ({q}))",
        "face_dup_decisions": f"SELECT * FROM face_dup_decisions WHERE superseded_by IS NULL AND source = 'manual' "
                              f"AND decision != 'undone' AND (face_a IN ({q}) OR face_b IN ({q}))",
        "face_dup_face_decisions": f"SELECT * FROM face_dup_face_decisions WHERE superseded_by IS NULL "
                                   f"AND source = 'manual' AND decision != 'undone' AND face_id IN ({q})",
    }
    for table, sql in specs.items():
        n = sql.count("?") // len(faces)
        try:
            rows = [dict(r) for r in adb.query_all(sql, faces * n)]
        except Exception:  # noqa: BLE001 — таблицы нет (старая схема)
            rows = []
        if rows:
            found[table] = rows
    return found


def transfer_plan(adb: Database, merge: Merge, fmap: dict[int, int]) -> list[tuple[str, dict, dict]]:
    """Что дописать в ручные таблицы для лиц лучшей копии: [(таблица, ключ, значения)].

    Нельзя перенести — ``NotTransferable`` с причиной."""
    loser_faces = [int(r["face_id"]) for r in adb.query_all("SELECT face_id FROM faces WHERE sha256 = ?",
                                                            (merge.loser,))]
    manual = _manual_on(adb, loser_faces)
    keeper_faces = {int(r["face_id"]) for r in adb.query_all("SELECT face_id FROM faces WHERE sha256 = ?",
                                                             (merge.keeper,))}
    group = set(loser_faces) | keeper_faces
    ops: list[tuple[str, dict, dict]] = []

    def target(face: int, what: str) -> int:
        if face not in fmap:
            raise NotTransferable(f"{what}: у лица {face} нет пары на лучшей копии")
        return fmap[face]

    for r in manual.get("manual_labels", []):
        k = target(int(r["face_id"]), f"метка «{r['attribute']}»")
        cur = adb.query_one("SELECT value FROM manual_labels WHERE face_id = ? AND attribute = ? "
                            "AND superseded_by IS NULL", (k, r["attribute"]))
        if cur is not None:
            if cur["value"] != r["value"]:
                raise NotTransferable(f"метка «{r['attribute']}»: на лучшей копии у лица {k} другая "
                                      f"({cur['value']} ≠ {r['value']})")
            continue
        ops.append(("manual_labels", {"face_id": k, "attribute": r["attribute"]},
                    {"value": r["value"], "reviewer": r["reviewer"],
                     "note": f"перенесено с копии {merge.loser[:12]} лицо {r['face_id']} (D-076)"}))
    for r in manual.get("manual_faces", []):
        target(int(r["face_id"]), "лицо, добавленное вручную")  # само лицо — уже есть на лучшей
    for r in manual.get("manual_best_face", []):
        k = target(int(r["face_id"]), "лучший кадр человека")
        ops.append(("manual_best_face", {"person_id": int(r["person_id"])}, {"face_id": k, "reviewer": r["reviewer"]}))
    for r in manual.get("manual_person_assignments", []):
        k = target(int(r["face_id"]), "ручной перенос к человеку")
        ops.append(("manual_person_assignments", {"face_id": k},
                    {"person_id": int(r["person_id"]), "reviewer": r["reviewer"]}))
    for r in manual.get("manual_face_constraints", []):
        a, b = int(r["face_a"]), int(r["face_b"])
        a2, b2 = fmap.get(a, a), fmap.get(b, b)
        if (a in fmap or a not in loser_faces) and (b in fmap or b not in loser_faces):
            if a2 != b2:
                ops.append(("+manual_face_constraints", {}, {"face_a": a2, "face_b": b2, "kind": r["kind"],
                                                            "reviewer": r["reviewer"]}))
        else:
            raise NotTransferable("ручное «тот же / другой человек»: лица нет на лучшей копии")
    for r in manual.get("face_dup_decisions", []):
        a, b = int(r["face_a"]), int(r["face_b"])
        if {a, b} <= group or fmap.get(a) == b or fmap.get(b) == a:
            continue  # решение о паре «эта копия ↔ та» — теряет смысл после склейки
        raise NotTransferable("ручное решение по паре лиц с другим снимком")
    for r in manual.get("face_dup_face_decisions", []):
        k = target(int(r["face_id"]), "ручное «выгружать / не выгружать»")
        ops.append(("face_dup_face_decisions", {"face_id": k},
                    {"group_key": r["group_key"], "decision": r["decision"], "source": "manual",
                     "reviewer": r["reviewer"]}))
    return ops


def _apply_ops(adb: Database, ops: list[tuple[str, dict, dict]], now: float) -> list[dict[str, Any]]:
    from .history import append_current

    done = []
    for table, key, values in ops:
        if table.startswith("+"):
            table = table[1:]
            cols = {**values, "created_at": now}
            adb.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                        tuple(cols.values()))
        else:
            append_current(adb, table, key, {**values, "created_at": now})
            if table == "manual_person_assignments":
                adb.execute("UPDATE face_person SET person_id = ?, is_best = 0 WHERE face_id = ?",
                            (values["person_id"], key["face_id"]))
        done.append({"table": table, **key, **{k: v for k, v in values.items() if k != "reviewer"}})
    return done


# --- склейка --------------------------------------------------------------------------------------


@dataclass
class Result:
    dry_run: bool
    candidates: int = 0
    checked: int = 0
    groups: int = 0
    merged: int = 0
    files: int = 0
    rows: int = 0
    skipped: list[dict[str, Any]] = field(default_factory=list)
    waiting: int = 0
    promoted: int = 0
    revived: int = 0
    returned: int = 0
    labels_moved: int = 0
    quarantine: Optional[str] = None
    collector_busy: bool = False
    plan: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "plan"}
        out["skipped"] = self.skipped[:50]
        return out


def _quarantine_dir(root: str, now: float) -> str:
    stamp = _dt.datetime.fromtimestamp(now).strftime("%Y%m%d-%H%M%S")
    path = os.path.join(root, stamp)
    n = 1
    while os.path.exists(path):
        n += 1
        path = os.path.join(root, f"{stamp}-{n}")
    return path


def _representative(rows: list[dict[str, Any]]) -> int:
    """Строка сбора, которую показывает «База фото» (D-074: первая запись этого файла)."""
    return min(int(r["image_id"]) for r in rows)


def _state(adb: Database) -> dict[str, Any]:
    row = adb.query_one("SELECT value_json FROM analysis_state WHERE key = ?", (STATE_KEY,))
    return json.loads(row["value_json"]) if row else {}


def _save_state(adb: Database, value: dict[str, Any], now: float) -> None:
    adb.execute("INSERT INTO analysis_state (key, value_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
                (STATE_KEY, json.dumps(value, ensure_ascii=False), now))


def recheck_links(adb: Database, *, data_dir: str, s: Settings = Settings(), now: Callable[[], float],
                  dry_run: bool = False, queue: Any = None, log: Callable[[str], None] = lambda _m: None) -> int:
    """Почти-дубли прежнего этапа prefilter (только dHash), которые по пикселям — разные снимки:
    вернуть в анализ (на копии — разные флаги с одинаковой яркостью полос). Возвращает число оживших."""
    rows = adb.query_all("SELECT sha256, near_dup_of FROM analysis_images WHERE near_dup_of IS NOT NULL "
                         "AND reject_reason = 'duplicate' AND source_kind = 'image'")
    if not rows:
        return 0
    checker = Checker(adb, data_dir, s, now)
    sizes = {str(r["sha256"]): int(r["a"] or 0) for r in adb.query_all(
        "SELECT sha256, COALESCE(width, 0) * COALESCE(height, 0) AS a FROM analysis_images "
        "WHERE near_dup_of IS NOT NULL OR sha256 IN (SELECT near_dup_of FROM analysis_images)")}
    wrong = []
    for r in rows:
        sha, canon = str(r["sha256"]), str(r["near_dup_of"])
        v = checker.verdict(canon, sha)
        if v is None:
            continue  # файла нет — не решаем
        # канон крупнее (так выбирает prefilter); у подрезки и заглушки канон должен её вмещать
        if v.kind == "same" or (v.kind and v.container == "a" and sizes.get(canon, 0) >= sizes.get(sha, 0)):
            continue
        wrong.append(sha)
    if wrong and not dry_run:
        from .jobs import JobQueue

        q = queue or JobQueue(adb, now=now)
        with adb.transaction():
            for sha in wrong:
                adb.execute("UPDATE analysis_images SET near_dup_of = NULL, status = 'pending', reject_reason = NULL "
                            "WHERE sha256 = ?", (sha,))
                adb.execute("UPDATE faces SET reject_reason = NULL WHERE sha256 = ? AND reject_reason = 'duplicate'",
                            (sha,))
                q.reset_image(sha)
    if wrong:
        verb = "вернутся" if dry_run else "возвращены"
        log(f"[*] дубли фото: {len(wrong)} «почти-дублей» по dHash — разные снимки, {verb} в анализ")
    return len(wrong)


def run(adb: Database, collector_path: str, *, data_dir: str, s: Settings = Settings(), dry_run: bool = False,
        now: Callable[[], float], quarantine_root: Optional[str] = None, queue: Any = None,
        collector_locked: Optional[Callable[[], bool]] = None,
        log: Callable[[str], None] = lambda _m: None) -> Result:
    """Найти и склеить полные дубли фото (см. описание модуля). ``dry_run`` — только план."""
    from .. import config as base_config

    res = Result(dry_run=dry_run)
    if collector_locked is None:
        from ..locks import is_locked

        def collector_locked() -> bool:
            return is_locked(base_config.collector_lock_path())

    if not os.path.isfile(collector_path):
        return res
    state = _state(adb)
    if state.get("algo") != ALGO_VERSION or state.get("params") != s.params():
        state = {"algo": ALGO_VERSION, "params": s.params(), "scanned_rowid": 0}
    items = load_items(adb, collector_path)
    checker = Checker(adb, data_dir, s, now)
    checker.paths = {k: v.path for k, v in items.items()}
    pairs = candidates(items, adb, s, since_rowid=int(state.get("scanned_rowid", 0)))
    # связи из кэша прошлых проходов: группы собираются целиком
    for r in adb.query_all("SELECT sha_a, sha_b FROM photo_pair_checks WHERE algo = ? AND kind IS NOT NULL",
                           (ALGO_VERSION,)):
        if r["sha_a"] in items and r["sha_b"] in items:
            pairs.add((str(r["sha_a"]), str(r["sha_b"])))
    res.candidates = len(pairs)
    merges = plan(adb, items, checker, pairs, log=log)
    res.checked = checker.checked
    res.groups = len({m.keeper for m in merges})
    res.plan = [{"keeper": m.keeper, "loser": m.loser, "kind": m.verdict.kind,
                 "residual": m.verdict.metrics.get("residual"), "metrics": m.verdict.metrics} for m in merges]
    if not dry_run:
        with adb.transaction():
            _save_state(adb, {**state, "scanned_rowid": max((it.rowid for it in items.values()), default=0)}, now())
    if dry_run:
        res.merged = len(merges)
        return res
    if collector_locked():
        res.collector_busy = True
        log("[*] дубли фото: идёт сбор — склейка в следующий проход")
        return res
    root = quarantine_root or os.path.join(base_config.collector_dir(), "deleted")
    quarantine = _quarantine_dir(root, now())
    manifest: dict[str, Any] = {"deleted_at": now(), "reason": QUARANTINE_REASON, "groups": []}
    from .jobs import JobQueue

    q = queue or JobQueue(adb, now=now)
    for m in merges:
        keeper, loser = items[m.keeper], items[m.loser]
        if keeper.near_dup_of is not None or keeper.status == "pending":
            # лучшая ещё не разобрана анализом (или была почти-дублем другой) — сначала разобрать
            if keeper.near_dup_of is not None:
                _promote(adb, q, keeper.sha, [x.loser for x in merges if x.keeper == m.keeper])
                keeper.near_dup_of, keeper.status = None, "pending"
                res.promoted += 1
            res.waiting += 1
            continue
        if not os.path.isfile(os.path.join(data_dir, keeper.path)):
            res.waiting += 1
            continue
        try:
            entry = _merge_one(adb, collector_path, m, keeper, loser, checker, s, data_dir=data_dir,
                               quarantine=quarantine, now=now())
        except NotTransferable as exc:
            res.skipped.append({"keeper": m.keeper, "loser": m.loser, "reason": str(exc)})
            _journal_skip(adb, m, str(exc), now())
            continue
        manifest["groups"].append(entry)
        res.merged += 1
        res.files += len(entry["files"])
        res.rows += len(entry["images"])
        res.labels_moved += len(entry["labels_moved"])
        os.makedirs(quarantine, exist_ok=True)
        with open(os.path.join(quarantine, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=1)
    res.returned = _remerge_returned(adb, collector_path, data_dir=data_dir, quarantine=quarantine,
                                     manifest=manifest, now=now())
    if manifest["groups"]:
        res.quarantine = quarantine
    if res.merged or res.returned:
        log(f"[+] дубли фото: склеено {res.merged} копий в {res.groups} снимках, файлов в карантин {res.files} "
            f"({quarantine})")
    return res


def _promote(adb: Database, queue: Any, sha: str, losers: list[str]) -> None:
    """Лучшая копия была почти-дублем другой (равный размер — prefilter берёт раньшую): сделать её каноном,
    худшие — её почти-дублями (как ``Pipeline._demote``), иначе prefilter снова выбрал бы прежнюю."""
    from .cluster import detach_faces

    now = queue.now()
    with adb.transaction():
        adb.execute("UPDATE analysis_images SET near_dup_of = NULL, status = 'pending', reject_reason = NULL "
                    "WHERE sha256 = ?", (sha,))
        adb.execute("UPDATE faces SET reject_reason = NULL WHERE sha256 = ? AND reject_reason = 'duplicate'", (sha,))
        queue.reset_image(sha)
        for loser in losers:
            adb.execute("UPDATE analysis_images SET near_dup_of = ? WHERE near_dup_of = ? AND sha256 != ?",
                        (sha, loser, sha))
            adb.execute("UPDATE analysis_images SET near_dup_of = ?, status = 'rejected', reject_reason = 'duplicate', "
                        "analyzed_at = ? WHERE sha256 = ?", (sha, now, loser))
            adb.execute("UPDATE analysis_jobs SET status = 'skipped', last_error = ?, next_retry_at = NULL, "
                        "updated_at = ? WHERE sha256 = ? AND stage != 'prefilter' AND status IN ('pending', 'failed')",
                        (f"duplicate of {sha}", now, loser))
            faces = [int(r["face_id"]) for r in adb.query_all("SELECT face_id FROM faces WHERE sha256 = ?", (loser,))]
            if faces:
                adb.execute("UPDATE faces SET reject_reason = 'duplicate' WHERE sha256 = ?", (loser,))
                detach_faces(adb, faces, now)


def _journal_skip(adb: Database, m: Merge, reason: str, now: float) -> None:
    with adb.transaction():
        same = adb.query_one("SELECT id FROM photo_merges WHERE merged_sha = ? AND kept_sha = ? AND status = 'skipped' "
                             "AND note = ?", (m.loser, m.keeper, reason))
        if same is None:
            adb.execute("INSERT INTO photo_merges (merged_sha, kept_sha, kind, metrics_json, status, note, merged_at) "
                        "VALUES (?, ?, ?, ?, 'skipped', ?, ?)",
                        (m.loser, m.keeper, m.verdict.kind, json.dumps(m.verdict.metrics, ensure_ascii=False),
                         reason, now))


def _move_files(paths: Iterable[str], data_dir: str, quarantine: str) -> list[dict[str, Any]]:
    moved = []
    for path in sorted(set(paths)):
        src, dest = os.path.join(data_dir, path), os.path.join(quarantine, path)
        ok = False
        if os.path.isfile(src) and not os.path.exists(dest):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.move(src, dest)
            ok = True
        moved.append({"path": path, "moved": ok})
    return moved


def _restore_files(moved: list[dict[str, Any]], data_dir: str, quarantine: str) -> None:
    for f in moved:
        if f["moved"]:
            shutil.move(os.path.join(quarantine, f["path"]), os.path.join(data_dir, f["path"]))


def _mark_collector(collector_path: str, loser_sha: str, keeper_rep: int, info: dict[str, Any]) -> list[dict[str, Any]]:
    """Строки сбора худшей копии → deleted + duplicate_of + metadata_json.merged; страницы → к лучшей."""
    from ..db import ImageRepository
    from ..db.models import utcnow

    cdb = Database(collector_path)
    try:
        rows = [dict(r) for r in cdb.query_all(
            "SELECT image_id, source_url, page_url, run_id, path, download_status FROM images WHERE sha256 = ? "
            "AND download_status IN ('downloaded', 'duplicate')", (loser_sha,))]
        if not rows:
            return []
        ids = [int(r["image_id"]) for r in rows]
        marks = ",".join("?" * len(ids))
        repo = ImageRepository(cdb)
        with cdb.transaction():
            cdb.execute(
                f"INSERT OR IGNORE INTO image_occurrences (image_id, page_key, page_url, run_id, first_seen_at) "
                f"SELECT ?, page_key, page_url, run_id, first_seen_at FROM image_occurrences WHERE image_id IN ({marks})",
                (keeper_rep, *ids))
            for r in rows:
                repo.add_occurrence(keeper_rep, r["page_url"], r["run_id"])
            cdb.execute(
                f"UPDATE images SET download_status = 'deleted', duplicate_of = ?, updated_at = ?, "
                f"metadata_json = json_set(COALESCE(metadata_json, '{{}}'), '$.merged', json(?)) "
                f"WHERE image_id IN ({marks})",
                (keeper_rep, utcnow(), json.dumps({**info, "status_before": None}, ensure_ascii=False), *ids))
            for r in rows:  # прежний статус — в каждой строке (вернуть руками)
                cdb.execute("UPDATE images SET metadata_json = json_set(metadata_json, '$.merged.status_before', ?) "
                            "WHERE image_id = ?", (r["download_status"], r["image_id"]))
        return rows
    finally:
        cdb.close()


def _unmark_collector(collector_path: str, rows: list[dict[str, Any]]) -> None:
    cdb = Database(collector_path)
    try:
        with cdb.transaction():
            for r in rows:
                cdb.execute("UPDATE images SET download_status = ?, duplicate_of = NULL, "
                            "metadata_json = json_remove(metadata_json, '$.merged') WHERE image_id = ?",
                            (r["download_status"], r["image_id"]))
    finally:
        cdb.close()


def _merge_one(adb: Database, collector_path: str, m: Merge, keeper: Item, loser: Item, checker: Checker,
               s: Settings, *, data_dir: str, quarantine: str, now: float) -> dict[str, Any]:
    from .cluster import detach_faces

    kp, lp = checker.image(m.keeper), checker.image(m.loser)
    if kp is None or lp is None:
        raise NotTransferable("файл копии не читается")
    fmap = _face_map(adb, m, kp, lp, s)
    ops = transfer_plan(adb, m, fmap)  # NotTransferable — до любых изменений
    keeper_rep = _representative(keeper.rows)
    info = {"into": keeper_rep, "into_sha": m.keeper, "kind": m.verdict.kind, "at": now,
            "quarantine": os.path.relpath(quarantine, data_dir) if quarantine.startswith(data_dir) else quarantine}
    moved = _move_files((r["path"] for r in loser.rows), data_dir, quarantine)
    try:
        rows = _mark_collector(collector_path, m.loser, keeper_rep, info)
    except Exception:
        _restore_files(moved, data_dir, quarantine)
        raise
    try:
        with adb.transaction():
            adb.execute("UPDATE analysis_images SET near_dup_of = ? WHERE near_dup_of = ?", (m.keeper, m.loser))
            adb.execute("UPDATE analysis_images SET near_dup_of = ?, status = 'rejected', reject_reason = ?, "
                        "analyzed_at = ? WHERE sha256 = ?", (m.keeper, REASON_MERGED, now, m.loser))
            adb.execute("UPDATE analysis_jobs SET status = 'skipped', last_error = ?, next_retry_at = NULL, "
                        "lease_owner = NULL, lease_expires_at = NULL, updated_at = ? "
                        "WHERE sha256 = ? AND status IN ('pending', 'failed')",
                        (f"merged into {m.keeper}", now, m.loser))
            faces = [int(r["face_id"]) for r in adb.query_all("SELECT face_id FROM faces WHERE sha256 = ?", (m.loser,))]
            if faces:
                adb.execute("UPDATE faces SET reject_reason = 'duplicate' WHERE sha256 = ? AND reject_reason IS NULL",
                            (m.loser,))
                detach_faces(adb, faces, now)
            done = _apply_ops(adb, ops, now)
            adb.execute(
                "INSERT INTO photo_merges (merged_sha, kept_sha, kind, metrics_json, kept_image_id, merged_image_ids_json, "
                "files_json, pages_json, quarantine, labels_moved_json, status, note, merged_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'merged', ?, ?)",
                (m.loser, m.keeper, m.verdict.kind, json.dumps(m.verdict.metrics, ensure_ascii=False), keeper_rep,
                 json.dumps([int(r["image_id"]) for r in rows]), json.dumps(moved, ensure_ascii=False),
                 json.dumps(sorted({r["page_url"] for r in rows if r["page_url"]}), ensure_ascii=False),
                 quarantine, json.dumps(done, ensure_ascii=False),
                 f"{KIND_RU.get(m.verdict.kind, m.verdict.kind)}: {loser.w}×{loser.h} → {keeper.w}×{keeper.h}", now))
    except Exception:
        _unmark_collector(collector_path, rows)
        _restore_files(moved, data_dir, quarantine)
        raise
    return {"kept": {"sha256": m.keeper, "image_id": keeper_rep, "path": keeper.path, "w": keeper.w, "h": keeper.h},
            "merged": {"sha256": m.loser, "path": loser.path, "w": loser.w, "h": loser.h, "format": loser.format,
                       "file_size": loser.file_size},
            "kind": m.verdict.kind, "metrics": m.verdict.metrics, "files": [f for f in moved if f["moved"]],
            "images": [{"image_id": int(r["image_id"]), "source_url": r["source_url"], "page_url": r["page_url"]}
                       for r in rows],
            "labels_moved": done}


def _remerge_returned(adb: Database, collector_path: str, *, data_dir: str, quarantine: str,
                      manifest: dict[str, Any], now: float) -> int:
    """Уже склеенный снимок пришёл снова (тот же файл новым адресом): сразу к лучшей копии."""
    merged = {str(r["merged_sha"]): (str(r["kept_sha"]), int(r["kept_image_id"]))
              for r in adb.query_all("SELECT merged_sha, kept_sha, kept_image_id FROM photo_merges "
                                     "WHERE status = 'merged' AND kept_image_id IS NOT NULL")}
    if not merged:
        return 0
    import sqlite3

    con = sqlite3.connect(f"file:{collector_path}?mode=ro", uri=True)
    try:
        back = sorted({r[0] for r in con.execute(
            "SELECT DISTINCT sha256 FROM images WHERE download_status IN ('downloaded', 'duplicate') "
            "AND sha256 IS NOT NULL") if r[0] in merged})
        paths = {sha: [r[0] for r in con.execute(
            "SELECT DISTINCT path FROM images WHERE sha256 = ? AND path IS NOT NULL "
            "AND download_status IN ('downloaded', 'duplicate')", (sha,))] for sha in back}
    finally:
        con.close()
    for sha in back:
        kept_sha, rep = merged[sha]
        moved = _move_files(paths[sha], data_dir, quarantine)
        rows = _mark_collector(collector_path, sha, rep, {"into": rep, "into_sha": kept_sha, "kind": "returned",
                                                          "at": now})
        manifest["groups"].append({"kept": {"sha256": kept_sha, "image_id": rep}, "merged": {"sha256": sha},
                                   "kind": "returned", "files": [f for f in moved if f["moved"]],
                                   "images": [{"image_id": int(r["image_id"]), "source_url": r["source_url"],
                                               "page_url": r["page_url"]} for r in rows]})
        os.makedirs(quarantine, exist_ok=True)
        with open(os.path.join(quarantine, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=1)
    return len(back)


# --- показ ------------------------------------------------------------------------------------------


def merges_for(adb: Database, sha: str) -> list[dict[str, Any]]:
    """Что склеено с этим снимком (окно фото): копии, адреса, страницы, файлы в карантине."""
    out = []
    for r in adb.query_all("SELECT * FROM photo_merges WHERE kept_sha = ? AND status = 'merged' ORDER BY merged_at",
                           (sha,)):
        d = dict(r)
        for k in ("metrics_json", "merged_image_ids_json", "files_json", "pages_json", "labels_moved_json"):
            d[k[:-5]] = json.loads(d.pop(k) or "null")
        d["kind_ru"] = KIND_RU.get(d["kind"], d["kind"])
        out.append(d)
    return out


def summary(adb: Database, *, since: Optional[float] = None) -> dict[str, Any]:
    where, params = "status = 'merged'", []
    if since is not None:
        where += " AND merged_at >= ?"
        params.append(float(since))
    row = adb.query_one(f"SELECT COUNT(*) AS n, COUNT(DISTINCT kept_sha) AS k FROM photo_merges WHERE {where}", params)
    skipped = adb.query_one("SELECT COUNT(DISTINCT merged_sha) AS n FROM photo_merges WHERE status = 'skipped' "
                            "AND merged_sha NOT IN (SELECT merged_sha FROM photo_merges WHERE status = 'merged')")
    return {"merged": int(row["n"]) if row else 0, "kept": int(row["k"]) if row else 0,
            "skipped": int(skipped["n"]) if skipped else 0}


def photo_copies(adb: Database, collector_path: Optional[str], sha: str) -> dict[str, Any]:
    """Окно фото: повторы того же файла (другие адреса) и склеенные худшие копии с их адресами и страницами."""
    out: dict[str, Any] = {"merges": merges_for(adb, sha), "copies": []}
    if collector_path and os.path.isfile(collector_path):
        import sqlite3

        con = sqlite3.connect(f"file:{collector_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            out["copies"] = [dict(r) for r in con.execute(
                "SELECT image_id, source_url, page_url, domain, download_status, created_at FROM images "
                "WHERE sha256 = ? ORDER BY image_id", (sha,))]
            ids = sorted({int(i) for m in out["merges"] for i in (m.get("merged_image_ids") or [])})
            rows = {}
            for start in range(0, len(ids), 900):
                chunk = ids[start:start + 900]
                for r in con.execute(f"SELECT image_id, source_url, page_url, width, height, format, file_size "
                                     f"FROM images WHERE image_id IN ({','.join('?' * len(chunk))})", chunk):
                    rows[int(r["image_id"])] = dict(r)
            for m in out["merges"]:
                m["images"] = [rows[i] for i in (m.get("merged_image_ids") or []) if i in rows]
        finally:
            con.close()
    return out
