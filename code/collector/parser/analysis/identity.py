"""Порог «тот же человек» у эмбеддеров — по парам LFW, а не на глаз и не ручными решениями.

Раньше пороги были из документации моделей (SFace 0.363 — порог OpenCV, ArcFace 0.30,
FaceNet 0.50) и на данных не проверялись. Здесь — стандартный протокол LFW (View 2:
6000 пар, 10 частей по 300 «тот же» + 300 «разные»): лицо на снимке находит тот же
детектор, что в анализе (ближайшее к центру), эмбеддинг — та же модель; порог — с
наибольшей точностью на 9 частях, точность — на оставшейся (перекрёстная проверка), итоговый
порог — по всем частям. Ещё пишется порог с долей ложных «тот же» 1 % (для строгих решений).

Итог — ``configs/identity_thresholds.yaml``; его читают проверка «тот же ли человек» в анализе
(флаги identity) и дубли лиц (``face_dups``). Файла нет — прежние значения. Команда:
``python -m scraper identity select`` (набор: ``python -m scraper datasets download lfw``).
"""

from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

DEFAULT_THRESHOLDS = {"sface": 0.363, "arcface": 0.30, "facenet": 0.50}
FALLBACK = 0.4  # модель без порога
FOLDS = 10
TARGET_FAR = 0.01
VERSION = 1


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    same: bool
    fold: int


def selection_path() -> str:
    from .config import project_root

    return os.environ.get("PHOTO_PARSER_IDENTITY_THRESHOLDS") or os.path.join(
        project_root(), "configs", "identity_thresholds.yaml")


def load_pairs(root: str) -> list[Pair]:
    """Пары LFW View 2 (``pairs.txt``): в каждой части сначала 300 «тот же», потом 300 «разные»."""
    with open(os.path.join(root, "pairs.txt"), encoding="utf-8") as fh:
        lines = [ln.split() for ln in fh if ln.strip()]
    folds, per = int(lines[0][0]), int(lines[0][1])

    def path(name: str, number: str) -> str:
        return os.path.join(root, "lfw", name, f"{name}_{int(number):04d}.jpg")

    out = []
    rows = lines[1:]
    for fold in range(folds):
        chunk = rows[fold * 2 * per:(fold + 1) * 2 * per]
        for row in chunk[:per]:
            out.append(Pair(path(row[0], row[1]), path(row[0], row[2]), True, fold))
        for row in chunk[per:]:
            out.append(Pair(path(row[0], row[1]), path(row[2], row[3]), False, fold))
    return out


def _central(detections: Sequence, width: int, height: int):
    """Лицо LFW — в центре снимка: ближайшее к центру из найденных."""
    if not detections:
        return None
    cx, cy = width / 2.0, height / 2.0
    return min(detections, key=lambda d: (d.x + d.w / 2 - cx) ** 2 + (d.y + d.h / 2 - cy) ** 2)


def embed_images(paths: Sequence[str], embedders: dict[str, Any], detector, cache_path: str, *,
                 log: Callable[[str], None] = print) -> dict[str, dict[str, np.ndarray]]:
    """Эмбеддинги снимков: ``{модель: {путь: вектор}}`` (кэш — npz; досчитывается недостающее)."""
    import cv2

    vectors: dict[str, dict[str, np.ndarray]] = {m: {} for m in embedders}
    if os.path.isfile(cache_path):
        with np.load(cache_path, allow_pickle=False) as data:
            for m in embedders:
                if f"{m}__keys" in data:
                    vectors[m] = dict(zip(data[f"{m}__keys"].tolist(), data[f"{m}__vecs"], strict=True))
    todo = [p for p in paths if any(p not in vectors[m] for m in embedders)]
    if todo:
        log(f"[*] тот же человек: эмбеддинги {len(todo)} снимков LFW ({', '.join(embedders)})")
    for i, path in enumerate(todo, 1):
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        det = _central(detector.detect(bgr), bgr.shape[1], bgr.shape[0]) if bgr is not None else None
        for name, model in embedders.items():
            if path in vectors[name]:
                continue
            vec = None
            if det is not None:
                try:
                    vec = model.embed(bgr, det)
                except Exception:  # noqa: BLE001 — одна модель не роняет замер
                    vec = None
            vectors[name][path] = np.zeros(1, np.float32) if vec is None else np.asarray(vec, np.float32)
        if i % 1000 == 0:
            log(f"[*] тот же человек: {i}/{len(todo)}")
            _save(cache_path, vectors)
    if todo:
        _save(cache_path, vectors)
    return vectors


def _save(path: str, vectors: dict[str, dict[str, np.ndarray]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {}
    for m, by_path in vectors.items():
        keys = sorted(by_path)
        dim = max((v.size for v in by_path.values()), default=1)
        arrays[f"{m}__keys"] = np.asarray(keys)
        arrays[f"{m}__vecs"] = np.stack([v if v.size == dim else np.zeros(dim, np.float32) for v in
                                         (by_path[k] for k in keys)]) if keys else np.zeros((0, dim), np.float32)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _best_threshold(sims: np.ndarray, same: np.ndarray) -> float:
    """Порог с наибольшей точностью (середина между соседними значениями)."""
    order = np.sort(np.unique(sims))
    cands = np.concatenate([[order[0] - 1e-6], (order[:-1] + order[1:]) / 2, [order[-1] + 1e-6]])
    acc = [float(np.mean((sims >= t) == same)) for t in cands]
    return float(cands[int(np.argmax(acc))])


def calibrate(pairs: Sequence[Pair], vectors: dict[str, np.ndarray]) -> Optional[dict[str, Any]]:
    """Порог одной модели по парам: перекрёстная проверка по частям, итоговый порог, FAR 1 %."""
    rows = []
    for p in pairs:
        va, vb = vectors.get(p.a), vectors.get(p.b)
        if va is None or vb is None or va.size < 2 or vb.size != va.size or not np.any(va) or not np.any(vb):
            continue
        rows.append((float(va @ vb), p.same, p.fold))
    if len(rows) < 100:
        return None
    sims = np.array([r[0] for r in rows])
    same = np.array([r[1] for r in rows])
    fold = np.array([r[2] for r in rows])
    accs = []
    for k in sorted(set(fold.tolist())):
        train, test = fold != k, fold == k
        if not test.any() or not train.any():
            continue
        t = _best_threshold(sims[train], same[train])
        accs.append(float(np.mean((sims[test] >= t) == same[test])))
    thr = _best_threshold(sims, same)
    neg = np.sort(sims[~same])
    thr_far = float(neg[int(np.ceil((1 - TARGET_FAR) * len(neg))) - 1]) if len(neg) else thr
    accept = sims >= thr
    return {"threshold": round(thr, 4), "accuracy_cv": round(float(np.mean(accs)), 4),
            "accuracy_cv_std": round(float(np.std(accs)), 4),
            "far": round(float(np.mean(accept[~same])), 4), "frr": round(float(np.mean(~accept[same])), 4),
            "threshold_far1": round(thr_far, 4), "tar_at_far1": round(float(np.mean(sims[same] > thr_far)), 4),
            "pairs": len(rows), "missing": len(pairs) - len(rows)}


def run(root: str, *, names: Optional[Sequence[str]] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Замер по LFW: эмбеддеры профиля (или ``names``), детектор — как в анализе. Вернуть документ выбора."""
    import hashlib

    from .config import cache_dir, load_config
    from .pose.benchmark import Detector
    from .zoo import registry

    cfg = load_config(warn=lambda _m: None)
    wanted = list(names) if names else registry.select(cfg.profile, task="embed", enable=cfg.enable_models,
                                                       disable=cfg.disable_models)
    loaded = registry.load(wanted, log=log, reuse=True)
    embedders = dict(loaded.instances)
    if not embedders:
        raise RuntimeError("нет ни одного эмбеддера (python -m scraper models download)")
    detector = Detector(log=log)
    pairs = load_pairs(root)
    paths = sorted({p.a for p in pairs} | {p.b for p in pairs})
    tag = hashlib.sha1((detector.tag + "|" + "|".join(f"{m}={getattr(e, 'version', '')}"
                                                       for m, e in sorted(embedders.items()))).encode()).hexdigest()[:10]
    vectors = embed_images(paths, embedders, detector, os.path.join(cache_dir(), "identity_bench", f"lfw@{tag}.npz"),
                           log=log)
    models_doc = {}
    for name in embedders:
        res = calibrate(pairs, vectors[name])
        if res is None:
            log(f"[!] тот же человек: {name} — мало пар с эмбеддингами, пропущен")
            continue
        res["version"] = str(getattr(embedders[name], "version", ""))
        models_doc[name] = res
        log(f"[+] {name}: порог {res['threshold']:.3f} (было {DEFAULT_THRESHOLDS.get(name, FALLBACK)}), точность "
            f"{res['accuracy_cv']:.3f} ± {res['accuracy_cv_std']:.3f}; ложных «тот же» {res['far']:.1%}, "
            f"пропусков {res['frr']:.1%}; при 1 % ложных — порог {res['threshold_far1']:.3f}")
    return {"version": VERSION, "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dataset": {"name": "LFW View 2", "pairs": len(pairs), "folds": FOLDS, "detector": detector.tag},
            "models": models_doc}


def write_selection(doc: dict[str, Any], path: Optional[str] = None) -> str:
    import yaml

    path = path or selection_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("# Порог «тот же человек» по эмбеддерам — пишет `python -m scraper identity select` (LFW).\n")
        yaml.safe_dump(doc, fh, allow_unicode=True, sort_keys=False, width=120)
    os.replace(tmp, path)
    _cache.clear()
    return path


_cache: dict[str, Any] = {}


def thresholds(path: Optional[str] = None) -> dict[str, float]:
    """Пороги «тот же человек»: из выбора по LFW, иначе прежние значения (перечитываются при смене файла)."""
    path = path or selection_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return dict(DEFAULT_THRESHOLDS)
    if _cache.get("key") != (path, mtime):
        out = dict(DEFAULT_THRESHOLDS)
        try:
            import yaml

            with open(path, encoding="utf-8") as fh:
                doc = yaml.safe_load(fh) or {}
            for name, row in (doc.get("models") or {}).items():
                if isinstance(row, dict) and row.get("threshold") is not None:
                    out[name] = float(row["threshold"])
        except Exception:  # noqa: BLE001 — битый файл выбора: прежние значения, анализ не падает
            pass
        _cache.update(key=(path, mtime), value=out)
    return dict(_cache["value"])


def threshold(model: str) -> float:
    return thresholds().get(model, FALLBACK)
