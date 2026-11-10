"""Этническая группа по внешности: модели и их сведение по открытым наборам (D-058) — как возраст и пол.

Задача владельца (2026-11-10): равномерный по полу, возрасту, этнической группе и тону кожи
датасет; группа нужна, чтобы понять, каких лиц мало, и направить сбор на другие сайты. Это
**оценка по внешности** (как FairFace размечал лица по виду), а не факт о человеке.

Наборы и части (на отложенных частях ничего не подбирается):

* FairFace, обучающая часть (1-й файл из 2, 43 тыс. лиц) — ``train``: обучение линейных голов
  по эмбеддингам (ArcFace, CLIP); сама сеть FairFace училась на ней же, поэтому здесь её ответы
  не смотрятся;
* FairFace, валидация — половины по хэшу (как в ``agegender_bench``): ``guard`` — выбор (состав,
  отражение, сила регуляризации голов), ``test`` — отложенная проверка;
* UTKFace (часть ``test``, как в ``agegender_bench``) — независимая проверка с другой разметкой:
  4 группы (White, Black, Asian, Indian; «Others» не читается — это смесь латиноамериканцев,
  ближневосточных и прочих).

Кандидаты: сеть FairFace (7 классов) и головы по эмбеддингам ArcFace / CLIP B16 / CLIP B32;
каждый — прямо и по среднему с зеркальным отражением. Сведение — среднее лог-вероятностей
участников (без весов: их подбор на 3 тыс. лиц — переобучение). Итог для баланса — крупные
группы (``COARSE``): восточная и юго-восточная Азия сведены в одну — их путают и люди.

Лицо находит тот же детектор, что в анализе. Без LLM.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from .agegender_bench import _bucket, _parquet_rows, _prepare, mirrored, sample, utk_split
from .demographics import COARSE, ETHNICITY, GROUPS, Head, log_softmax as _log_softmax

FF_RACE = {"White": "white", "Black": "black", "Latino_Hispanic": "latino_hispanic", "East Asian": "east_asian",
           "Southeast Asian": "southeast_asian", "Indian": "indian", "Middle Eastern": "middle_eastern"}
UTK_RACE = {"0": "white", "1": "black", "2": "asian", "3": "indian"}  # 4 — «Others», не читается
UTK_GROUPS = ("white", "black", "asian", "indian")
EMBEDDERS = ("arcface", "clip_b16", "clip_b32")
CLIP_MARGIN = 0.5  # кроп для CLIP — как у ClipZeroShot.predict
HEAD_C = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)  # сила регуляризации голов (обратная): выбор на guard
TIE = 0.005  # доля: разница сбалансированной точности меньше — шум (≈ стандартной ошибки на 3 тыс.)
THRESHOLDS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)
# части замера: (набор, часть, лиц)
PARTS: dict[str, tuple[str, Optional[str], Optional[int]]] = {
    "ff-train": ("fairface_train", None, 12000),
    "ff-val": ("fairface", None, 7000),
    "utk": ("utkface", "test", 2500),
}


@dataclass
class Item:
    source: str
    sid: str
    load: Callable[[], bytes]
    race: str  # 7 классов FairFace или крупная группа UTKFace
    split: str = "test"
    gender: Optional[str] = None
    age: Optional[str] = None  # интервал FairFace или «лет» UTKFace


def _ff_items(path: str, source: str) -> Iterator[Item]:
    import pyarrow.parquet as pq

    meta = json.loads(pq.ParquetFile(path).schema_arrow.metadata[b"huggingface"])["info"]["features"]
    races, genders, ages = meta["race"]["names"], meta["gender"]["names"], meta["age"]["names"]
    for i, row in enumerate(_parquet_rows(path, ["image", "race", "gender", "age"])):
        sid = f"{source}:{(row.get('image') or {}).get('path') or i}"
        data = row["image"]["bytes"]
        yield Item(source, sid, lambda d=data: d, FF_RACE[races[row["race"]]], gender=genders[row["gender"]].lower(),
                   age=ages[row["age"]])


def fairface_val_items(folder: str) -> Iterator[Item]:
    """Валидация FairFace с метками этнической группы (по решению владельца, D-058); половины — по хэшу."""
    for it in _ff_items(os.path.join(folder, "validation.parquet"), "fairface"):
        it.split = "guard" if _bucket(it.sid) % 2 == 0 else "test"
        yield it


def fairface_train_items(folder: str) -> Iterator[Item]:
    for it in _ff_items(os.path.join(folder, "train.parquet"), "fairface_train"):
        it.split = "train"
        yield it


def utkface_items(folder: str) -> Iterator[Item]:
    """UTKFace: ``возраст_пол_раса_дата`` (раса 0 White, 1 Black, 2 Asian, 3 Indian, 4 Others — не читается)."""
    root = os.path.join(folder, "UTKFace")
    for name in sorted(os.listdir(root)):
        parts = name.split("_")
        if len(parts) < 4 or not parts[0].isdigit() or parts[2] not in UTK_RACE:
            continue
        path = os.path.join(root, name)
        yield Item("utkface", f"utkface:{name}", lambda p=path: open(p, "rb").read(), UTK_RACE[parts[2]],
                   split=utk_split(name), gender={"0": "male", "1": "female"}.get(parts[1]), age=parts[0])


_READERS = {"fairface_train": fairface_train_items, "fairface": fairface_val_items, "utkface": utkface_items}


# --- признаки: прогон моделей ------------------------------------------------------------------

class Extractor:
    """Сеть FairFace и эмбеддеры, как в анализе; каждый — прямо и в зеркальном отражении."""

    def __init__(self, *, threads: int = 3, log: Callable[[str], None] = print):
        import cv2
        import onnxruntime as ort
        import torch
        from insightface.model_zoo.arcface_onnx import ArcFaceONNX

        from . import models as weights
        from .pose.benchmark import Detector
        from .zoo.attributes import ClipZeroShot, FairFace

        cv2.setNumThreads(threads)
        torch.set_num_threads(threads)
        self.detector = Detector(log=log)
        self.fairface = FairFace(weights.model_path("fairface"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.log_severity_level = 3
        path = weights.model_path("arcface")
        self._arcface = ArcFaceONNX(model_file=path, session=ort.InferenceSession(
            path, opts, providers=["CPUExecutionProvider"]))
        self.clip = {"clip_b16": ClipZeroShot("clip_b16", "ViT-B-16", "laion2b_s34b_b88k", prompts={}),
                     "clip_b32": ClipZeroShot("clip_b32", "ViT-B-32-quickgelu", "openai", prompts={})}
        torch.set_num_threads(threads)
        self.tag = self.detector.tag

    def arcface(self, bgr: np.ndarray, det: Any) -> Optional[np.ndarray]:
        from .embedders import l2_normalize
        from .zoo.faces import align_crop

        if not det.has_full_landmarks():
            return None
        aligned = align_crop(bgr, det.landmarks, 112)
        if aligned is None:
            return None
        return l2_normalize(np.asarray(self._arcface.get_feat(aligned), dtype=np.float32).reshape(-1))

    def features(self, it: Item, with_fairface: bool) -> Optional[dict[str, Any]]:
        from .zoo.base import FaceContext

        try:
            bgr = _prepare(it)  # type: ignore[arg-type]
            found = self.detector.detect(bgr)
        except Exception:  # noqa: BLE001 — битая картинка: лицо пропускается
            return None
        if not found:
            return None
        h, w = bgr.shape[:2]
        det = min(found, key=lambda d: (d.x + d.w / 2 - w / 2) ** 2 + (d.y + d.h / 2 - h / 2) ** 2)
        fbgr, fdet = mirrored(bgr, det)
        out: dict[str, Any] = {"fairface": np.full((2, 7), np.nan, np.float32),
                               **{e: np.full((2, 512), np.nan, np.float32) for e in EMBEDDERS}}
        for k, (img, d) in enumerate(((bgr, det), (fbgr, fdet))):
            ctx = FaceContext(img, d, face_count=1)
            if with_fairface:
                logits = self.fairface.logits(ctx)
                if logits is not None:
                    out["fairface"][k] = logits[:7]
            emb = self.arcface(img, d)
            if emb is not None:
                out["arcface"][k] = emb
            crop, _ = ctx.crop(margin=CLIP_MARGIN, square=True)
            if crop.size and min(crop.shape[:2]) >= 16:
                for name, model in self.clip.items():
                    out[name][k] = model.encode(crop)
        return out


@dataclass
class Features:
    """Признаки части: ``index[sid]`` → строка массивов (NaN — модель не ответила)."""

    index: dict[str, int]
    arrays: dict[str, np.ndarray]

    def rows(self, sids: Sequence[str]) -> np.ndarray:
        return np.array([self.index[s] for s in sids], dtype=int)


def _chunk_paths(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, n) for n in os.listdir(folder) if n.startswith("chunk-") and n.endswith(".npz"))


def load_features(folder: str) -> Features:
    sids: list[str] = []
    parts: dict[str, list[np.ndarray]] = {}
    for path in _chunk_paths(folder):
        with np.load(path, allow_pickle=False) as data:
            sids += [str(s) for s in data["sids"]]
            for k in data.files:
                if k != "sids":
                    parts.setdefault(k, []).append(data[k].astype(np.float32))
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    return Features({s: i for i, s in enumerate(sids)}, arrays)


def extract(items: Sequence[Item], extractor: Extractor, folder: str, *, with_fairface: bool,
            chunk: int = 250, log: Callable[[str], None] = print) -> Features:
    """Признаки всех лиц части; досчитывается только недостающее (кусками ``chunk-*.npz``)."""
    have = load_features(folder)
    todo = [it for it in items if it.sid not in have.index]
    if todo:
        log(f"[*] этническая группа: признаки {len(todo)} лиц ({os.path.basename(folder)})")
    os.makedirs(folder, exist_ok=True)
    n0 = len(_chunk_paths(folder))
    for start in range(0, len(todo), chunk):
        batch = todo[start:start + chunk]
        got: dict[str, list[np.ndarray]] = {k: [] for k in ("fairface", *EMBEDDERS, "found")}
        for it in batch:
            f = extractor.features(it, with_fairface)
            got["found"].append(np.array([f is not None], np.float32))
            for k in ("fairface", *EMBEDDERS):
                shape = (2, 7) if k == "fairface" else (2, 512)
                got[k].append(f[k] if f is not None else np.full(shape, np.nan, np.float32))
        path = os.path.join(folder, f"chunk-{n0 + start // chunk:05d}.npz")
        np.savez(path + ".tmp.npz", sids=np.array([it.sid for it in batch]),
                 found=np.concatenate(got["found"]), fairface=np.stack(got["fairface"]).astype(np.float32),
                 **{k: np.stack(got[k]).astype(np.float16) for k in EMBEDDERS})
        os.replace(path + ".tmp.npz", path)
        log(f"[*] этническая группа: {min(start + chunk, len(todo))}/{len(todo)} ({os.path.basename(folder)})")
    return load_features(folder)


def bench_dir() -> str:
    from .config import cache_dir

    return os.path.join(cache_dir(), "demographics_bench")


def collect(*, log: Callable[[str], None] = print, parts: Optional[Sequence[str]] = None,
            extractor: Optional[Extractor] = None) -> tuple[dict[str, list[Item]], dict[str, Features], str]:
    """Лица всех частей и их признаки (кэш на диске): ({часть: лица}, {часть: признаки}, метка детектора)."""
    from .datasets import dataset_dir, is_ready

    need = [PARTS[p][0] for p in (parts or PARTS)]
    missing = [d for d in need if not is_ready(d)]
    if missing:
        raise RuntimeError(f"нет наборов {', '.join(missing)}: python -m scraper datasets download {' '.join(missing)}")
    extractor = extractor or Extractor(log=log)
    stem = f"feat@{hashlib.sha1(extractor.tag.encode()).hexdigest()[:10]}"
    items: dict[str, list[Item]] = {}
    feats: dict[str, Features] = {}
    for part in parts or PARTS:
        dataset, split, limit = PARTS[part]
        items[part] = sample(_READERS[dataset](dataset_dir(dataset)), limit, split)  # type: ignore[arg-type]
        feats[part] = extract(items[part], extractor, os.path.join(bench_dir(), f"{stem}-{part}"),
                              with_fairface=part != "ff-train", log=log)
    return items, feats, extractor.tag


# --- головы по эмбеддингам и сведение ----------------------------------------------------------

def coarse_proba(p7: np.ndarray) -> np.ndarray:
    """Вероятности 7 классов (…, 7) → крупных групп (…, len(GROUPS))."""
    out = np.zeros((*p7.shape[:-1], len(GROUPS)))
    for j, cls in enumerate(ETHNICITY):
        out[..., GROUPS.index(COARSE[cls])] += p7[..., j]
    return out


def fit_head(embedder: str, X: np.ndarray, y: Sequence[str], C: float) -> Head:
    """Мультиномиальная логистическая регрессия (sklearn) на стандартизованном эмбеддинге."""
    from sklearn.linear_model import LogisticRegression

    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-8] = 1.0
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit((X - mean) / scale, list(y))
    order = [str(c) for c in clf.classes_]
    idx = [order.index(c) for c in ETHNICITY]
    return Head(embedder, mean, scale, np.asarray(clf.coef_)[idx], np.asarray(clf.intercept_)[idx], C)


def member_log_proba(name: str, variant: str, arrays: dict[str, np.ndarray], rows: np.ndarray,
                     heads: dict[str, Head]) -> np.ndarray:
    """Лог-вероятности 7 классов участника по строкам: ``p`` — прямо, ``pf`` — среднее с отражением
    (среднее логитов сети / эмбеддингов). Нет ответа — NaN."""
    key = "fairface" if name == "fairface" else heads[name].embedder
    X = arrays[key][rows].astype(np.float64)  # (n, 2, d)
    X = X[:, 0, :] if variant == "p" else X.mean(axis=1)
    bad = ~np.all(np.isfinite(X), axis=1)
    X = np.nan_to_num(X)
    out = _log_softmax(X) if name == "fairface" else heads[name].log_proba(X)
    out[bad] = np.nan
    return out


def combine_log_proba(parts: Sequence[np.ndarray]) -> np.ndarray:
    """Среднее лог-вероятностей участников (без ответа — не голосует) → вероятности 7 классов (NaN — никто)."""
    stack = np.stack(parts)
    ok = np.isfinite(stack[..., 0])  # (m, n)
    total = np.where(ok[..., None], stack, 0.0).sum(axis=0)
    n = ok.sum(axis=0)
    out = np.full(total.shape, np.nan)
    has = n > 0
    out[has] = np.exp(_log_softmax(total[has] / n[has, None]))
    return out


def metrics(truth: Sequence[str], p7: np.ndarray, *, coarse_only: Sequence[str] = ()) -> dict[str, Any]:
    """Точность 7 классов и крупных групп; лицо без ответа — ошибка. ``coarse_only`` — набор с
    крупными метками (UTKFace): 7 классов не считаются, ответ вне этих групп — ошибка; ``restricted`` —
    выбор только среди них."""
    answered = np.all(np.isfinite(p7), axis=1)
    p7 = np.nan_to_num(p7, nan=0.0)
    p6 = coarse_proba(p7)
    t = np.array(truth)
    out: dict[str, Any] = {"n": len(truth), "answered": round(float(answered.mean()), 4)}
    if not coarse_only:
        ok7 = (np.array(ETHNICITY)[p7.argmax(axis=1)] == t) & answered
        out["acc7"] = round(float(ok7.mean()), 4)
        out["bal7"] = round(float(np.mean([ok7[t == c].mean() for c in ETHNICITY if (t == c).any()])), 4)
        out["recall7"] = {c: round(float(ok7[t == c].mean()), 4) for c in ETHNICITY if (t == c).any()}
        t6 = np.array([COARSE[x] for x in truth])
        labels: Sequence[str] = GROUPS
    else:
        t6 = t
        labels = tuple(coarse_only)
    pred6 = np.where(answered, np.array(GROUPS)[p6.argmax(axis=1)], "")
    ok6 = pred6 == t6
    out["acc"] = round(float(ok6.mean()), 4)
    out["bal"] = round(float(np.mean([ok6[t6 == c].mean() for c in labels if (t6 == c).any()])), 4)
    out["recall"] = {c: round(float(ok6[t6 == c].mean()), 4) for c in labels if (t6 == c).any()}
    # куда уходят лица каждой группы (строка — метка набора, столбец — ответ)
    out["confusion"] = {c: {g: int(((t6 == c) & (pred6 == g)).sum()) for g in GROUPS
                            if ((t6 == c) & (pred6 == g)).any()} for c in labels}
    # точность ответа «группа X» (доля верных среди названных X) — важна для подсчёта баланса
    out["precision"] = {g: round(float(ok6[pred6 == g].mean()), 4) for g in GROUPS
                        if (pred6 == g).sum() >= 20 and (not coarse_only or g in labels)}
    if coarse_only:
        sub = p6[:, [GROUPS.index(c) for c in labels]]
        rok = (np.array(labels)[sub.argmax(axis=1)] == t6) & answered
        out["restricted_acc"] = round(float(rok.mean()), 4)
        out["restricted_bal"] = round(float(np.mean([rok[t6 == c].mean() for c in labels if (t6 == c).any()])), 4)
    conf = p6.max(axis=1)
    out["by_threshold"] = {}
    for thr in THRESHOLDS:
        sel = answered & (conf >= thr)
        out["by_threshold"][f"{thr:g}"] = {"coverage": round(float(sel.mean()), 4),
                                           "acc": round(float(ok6[sel].mean()), 4) if sel.any() else None}
    return out


def _variants(members: Sequence[str]) -> Iterator[dict[str, str]]:
    from itertools import product

    for combo in product(("p", "pf"), repeat=len(members)):
        yield dict(zip(members, combo, strict=True))


def _complexity(members: Sequence[str], variants: dict[str, str]) -> tuple[int, int]:
    return len(members), sum(v == "pf" for v in variants.values())


def train_heads(train: list[Item], feats: Features, guard: list[Item], gfeats: Features, *,
                log: Callable[[str], None] = print) -> tuple[dict[str, Head], dict[str, Any]]:
    """Голова каждого эмбеддинга: обучение на train (прямо и в отражении — вдвое больше примеров),
    сила регуляризации — по лог-потере на guard."""
    rows = feats.rows([it.sid for it in train])
    y = np.array([it.race for it in train])
    grows = gfeats.rows([it.sid for it in guard])
    gy = np.array([ETHNICITY.index(it.race) for it in guard])
    heads: dict[str, Head] = {}
    report: dict[str, Any] = {}
    for emb in EMBEDDERS:
        X = feats.arrays[emb][rows].astype(np.float64)  # (n, 2, d)
        ok = np.all(np.isfinite(X), axis=(1, 2))
        Xa = np.concatenate([X[ok, 0], X[ok, 1]])
        ya = np.concatenate([y[ok], y[ok]])
        best: Optional[tuple[float, Head]] = None
        report[emb] = {"train_faces": int(ok.sum())}
        for C in HEAD_C:
            head = fit_head(emb, Xa, ya, C)
            lp = member_log_proba(emb, "pf", gfeats.arrays, grows, {emb: head})
            good = np.all(np.isfinite(lp), axis=1)
            nll = float(-np.mean(lp[good][np.arange(int(good.sum())), gy[good]]))
            acc = float(np.mean(lp[good].argmax(axis=1) == gy[good]))
            report[emb][f"C={C:g}"] = {"guard_nll": round(nll, 4), "guard_acc7": round(acc, 4)}
            log(f"[*] голова {emb}, C={C:g}: guard лог-потеря {nll:.4f}, точность 7 классов {acc:.1%}")
            if best is None or nll < best[0]:
                best = (nll, head)
        assert best is not None
        heads[emb] = best[1]
        report[emb]["chosen_C"] = best[1].C
    return heads, report


def search(guard: list[Item], gfeats: Features, heads: dict[str, Head], *,
           flips: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Все составы (и, с ``flips``, варианты отражения) на guard; выбор — лучшая сбалансированная
    точность крупных групп; из равных в пределах ``TIE`` — самый простой (меньше моделей, меньше
    отражений). Анализ смотрит лицо без отражения; что дало бы отражение — в отчёте (``…/pf``)."""
    rows = gfeats.rows([it.sid for it in guard])
    truth = [it.race for it in guard]
    names = ("fairface", *heads)
    cache = {(m, v): member_log_proba(m, v, gfeats.arrays, rows, heads) for m in names for v in ("p", "pf")}
    cands = []
    for k in range(1, len(names) + 1):
        for members in combinations(names, k):
            for variants in (_variants(members) if flips else [dict.fromkeys(members, "p")]):
                met = metrics(truth, combine_log_proba([cache[(m, variants[m])] for m in members]))
                cands.append({"members": list(members), "variants": variants, "bal": met["bal"], "acc": met["acc"],
                              "bal7": met["bal7"], "acc7": met["acc7"]})
    cands.sort(key=lambda c: -c["bal"])
    top = cands[0]["bal"]
    pool = [c for c in cands if c["bal"] >= top - TIE]
    chosen = min(pool, key=lambda c: (*_complexity(c["members"], c["variants"]), -c["bal"]))
    return cands, chosen


def _age_band(it: Item) -> Optional[str]:
    if it.age is None:
        return None
    a = int(it.age) if it.age.isdigit() else int(it.age.split("-")[0]) if it.age[0].isdigit() else 70
    return "0-19" if a < 20 else "20-39" if a < 40 else "40-59" if a < 60 else "60+"


def evaluate(items: list[Item], feats: Features, heads: dict[str, Head], rules: dict[str, dict[str, Any]], *,
             coarse_only: Sequence[str] = ()) -> dict[str, Any]:
    """Правила ``{имя: {"members", "variants"}}`` на лицах части; плюс точность по полу и возрасту."""
    rows = feats.rows([it.sid for it in items])
    truth = [it.race for it in items]
    t6 = np.array([t if coarse_only else COARSE[t] for t in truth])
    out: dict[str, Any] = {"faces": len(items)}
    for name, rule in rules.items():
        p7 = combine_log_proba([member_log_proba(m, rule["variants"][m], feats.arrays, rows, heads)
                                for m in rule["members"]])
        met = metrics(truth, p7, coarse_only=coarse_only)
        pred = np.array(GROUPS)[coarse_proba(np.nan_to_num(p7, nan=0.0)).argmax(axis=1)]
        by: dict[str, Any] = {}
        for key, values in (("gender", [it.gender for it in items]), ("age", [_age_band(it) for it in items])):
            vals = np.array([str(v) for v in values])
            by[key] = {v: round(float(np.mean(pred[vals == v] == t6[vals == v])), 4)
                       for v in sorted(set(vals)) if v != "None" and (vals == v).sum() >= 30}
        met["by"] = by
        out[name] = met
    return out


# --- весь замер --------------------------------------------------------------------------------

def selection_path() -> str:
    from .config import project_root

    return os.environ.get("PHOTO_PARSER_DEMOGRAPHICS") or os.path.join(project_root(), "configs",
                                                                      "demographics_selected.yaml")


def run(*, log: Callable[[str], None] = print) -> tuple[dict[str, Any], dict[str, Head]]:
    """Признаки (кэш), головы на train, выбор на guard, проверка на test и UTKFace."""
    items, feats, tag = collect(log=log)
    vf = feats["ff-val"]

    def found(its: list[Item], f: Features) -> list[Item]:
        return [it for it in its if it.sid in f.index and f.arrays["found"][f.index[it.sid]] > 0]

    guard = found([it for it in items["ff-val"] if it.split == "guard"], vf)
    test = found([it for it in items["ff-val"] if it.split == "test"], vf)
    utk = found(items["utk"], feats["utk"])
    train = found(items["ff-train"], feats["ff-train"])
    heads, head_report = train_heads(train, feats["ff-train"], guard, vf, log=log)
    cands, chosen = search(guard, vf, heads)
    log("[+] выбрано: " + " + ".join(f"{m}/{chosen['variants'][m]}" for m in chosen["members"])
        + f" — guard: крупные группы {chosen['bal']:.1%} (сбаланс.), 7 классов {chosen['bal7']:.1%}")
    rules = {"сейчас (FairFace)": {"members": ["fairface"], "variants": {"fairface": "p"}},
             "fairface/pf": {"members": ["fairface"], "variants": {"fairface": "pf"}},
             **{f"{m}/p": {"members": [m], "variants": {m: "p"}} for m in heads},
             "выбрано": {"members": chosen["members"], "variants": chosen["variants"]},
             "выбрано/pf": {"members": chosen["members"], "variants": dict.fromkeys(chosen["members"], "pf")}}
    tests = {"fairface-test": evaluate(test, vf, heads, rules),
             "utkface": evaluate(utk, feats["utk"], heads, rules, coarse_only=UTK_GROUPS)}
    for source, res in tests.items():
        for name in ("сейчас (FairFace)", "выбрано"):
            m = res[name]
            log(f"[+] {source}, {name}: крупные группы {m['acc']:.1%} (сбаланс. {m['bal']:.1%})"
                + (f", 7 классов {m['acc7']:.1%}" if "acc7" in m else f", выбор среди 4 групп {m['restricted_acc']:.1%}"))
    doc = {
        "version": 1, "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "detector": tag,
        "datasets": {"ff-train": len(train), "ff-guard": len(guard), "ff-test": len(test), "utk-test": len(utk)},
        "ethnicity": {"members": chosen["members"], "variants": chosen["variants"],
                      "heads": {m: f"ethnicity_heads/{m}.npz" for m in chosen["members"] if m in heads}},
        "groups": {"names": list(GROUPS), "from": dict(COARSE)},
        "heads": head_report,
        "select": {"guard_faces": len(guard), "candidates": cands[:15]},
        "test": tests,
    }
    return doc, {m: heads[m] for m in chosen["members"] if m in heads}


def write_selection(doc: dict[str, Any], heads: dict[str, Head], path: Optional[str] = None) -> str:
    import yaml

    path = path or selection_path()
    folder = os.path.join(os.path.dirname(path), "ethnicity_heads")
    for name, head in heads.items():
        head.save(os.path.join(folder, f"{name}.npz"))
    note = ("# Этническая группа по внешности (оценка модели, не факт): правило, выбранное на открытых\n"
            "# наборах (FairFace train — головы, FairFace guard — выбор, FairFace test и UTKFace — проверка).\n"
            "# Пишет `python -m scraper demographics select`.\n")
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(note)
        yaml.safe_dump(json.loads(json.dumps(doc, default=float)), fh, allow_unicode=True, sort_keys=False, width=120)
    os.replace(tmp, path)
    return path
