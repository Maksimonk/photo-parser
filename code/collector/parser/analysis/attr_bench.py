"""Признаки по открытым наборам: точность каждой модели против разметки CelebA и FairFace — вместо ручных меток.

``calibrate`` подстраивает веса моделей по вашим ручным меткам — их мало, и набираются они
вручную. Здесь то же — по размеченным открытым наборам: модели атрибутов профиля смотрят на
лица CelebA (пол, очки, головной убор, растительность на лице, макияж, открытый рот, улыбка)
и FairFace (пол, возраст интервалами); лицо находит тот же детектор, что в анализе.

* Части: ``calibration`` — по ней считаются веса; ``test`` — только проверка (CelebA — свой
  файл ``test``, FairFace — вторая половина по хэшу имени): ансамбль с прежними весами
  против ансамбля с новыми, на одних и тех же лицах.
* Да/нет-признаки сравниваются как «есть / нет» (очки: обычные или тёмные — «есть»;
  CelebA не различает), точность — сбалансированная (среднее долей верных среди «есть» и
  «нет»: иначе модель «никогда нет» на редкой шапке получила бы 95 %).
* Вес модели по признаку: сбалансированная точность 0.5 (наугад) — 0.05, 0.75 — 1, 1.0 — 2
  (как ``calibrate``); возраст — по средней ошибке до интервала FairFace (как числа в
  ``calibrate``). Нужны ≥ ``MIN_FACES`` лиц и ≥ ``MIN_CLASS`` в каждом классе.
* Итог — ``configs/attribute_weights.yaml``; ансамбль берёт эти веса по умолчанию для всех баз
  (ваша ручная калибровка, если есть, — сильнее). Сменился файл — ансамбль пересчитается сам.
* Порог «размыто» (``blur_min_sharpness``) — по человеческой метке Blurry CelebA: резкость
  лица считается тем же кодом, что в анализе (``quality.sharpness_value``, исходный размер
  без увеличения), порог — с наибольшей сбалансированной точностью на калибровочной части;
  на тестовой — текущий порог против подобранного. В отчёт; менять ли порог по умолчанию —
  решение по цифрам (README).

Без LLM: модели те же, что в анализе; здесь только счёт совпадений с разметкой.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

VERSION = 1
MIN_FACES = 50
MIN_CLASS = 10
CELEBA_SCALE = 2.0  # выровненные лица CelebA мелкие (178 px): ×2 — глаза ~70 px, как на обычном портрете
PAD = 0.3  # поле вокруг кропа (доля стороны): детекторам нужно лицо не впритык к краю
PROBE = 20  # лиц пробного прогона всеми моделями

AGE_BINS = {"0-2": (0, 2), "3-9": (3, 9), "10-19": (10, 19), "20-29": (20, 29), "30-39": (30, 39),
            "40-49": (40, 49), "50-59": (50, 59), "60-69": (60, 69), "more than 70": (70, 100)}
AGE_GROUPS = {"0-12": (0, 12), "13-17": (13, 17), "18-25": (18, 25), "26-35": (26, 35), "36-50": (36, 50),
              "51-65": (51, 65), "65+": (65, 100)}

# признак → (ответ модели → «есть»); правда — bool
BINARY: dict[str, Callable[[Optional[str]], bool]] = {
    "glasses": lambda v: v in ("eyeglasses", "sunglasses"),
    "headwear": lambda v: v not in (None, "none"),
    "facial_hair": lambda v: v not in (None, "none"),
    "heavy_makeup_or_filter": lambda v: v == "yes",
    "mouth": lambda v: v == "open",
    "expression": lambda v: v == "smile",
}
ATTRIBUTES = (*BINARY, "gender", "age_estimate", "age_group")


def selection_path() -> str:
    from .config import project_root

    return os.environ.get("PHOTO_PARSER_ATTRIBUTE_WEIGHTS") or os.path.join(
        project_root(), "configs", "attribute_weights.yaml")


@dataclass
class Item:
    source: str
    sid: str
    image: bytes
    truth: dict[str, Any]  # bool (да/нет), "male"/"female", (lo, hi) — возраст
    split: str = "calibration"


def _half(sid: str) -> str:
    return "calibration" if int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


def celeba_items(folder: str, *, limit: int) -> Iterator[Item]:
    """CelebA: ``valid.parquet`` — калибровка, ``test.parquet`` — проверка (по ``limit`` каждой)."""
    import pyarrow.parquet as pq

    for split, name in (("calibration", "valid.parquet"), ("test", "test.parquet")):
        f = pq.ParquetFile(os.path.join(folder, name))
        taken = 0
        for g in range(f.num_row_groups):
            for row in f.read_row_group(g).to_pylist():
                if taken >= limit:
                    break
                path = (row.get("image") or {}).get("path") or f"{split}-{taken}"
                truth = {
                    "gender": "male" if row["Male"] else "female",
                    "glasses": bool(row["Eyeglasses"]),
                    "headwear": bool(row["Wearing_Hat"]),
                    "facial_hair": (not row["No_Beard"]) or bool(row["Mustache"] or row["Goatee"]
                                                                 or row["5_o_Clock_Shadow"]),
                    "blurry": bool(row["Blurry"]),
                    "heavy_makeup_or_filter": bool(row["Heavy_Makeup"]),
                    "mouth": bool(row["Mouth_Slightly_Open"]),
                    "expression": bool(row["Smiling"]),
                }
                yield Item("celeba", f"celeba:{path}", row["image"]["bytes"], truth, split)
                taken += 1
            if taken >= limit:
                break


def fairface_items(folder: str, *, limit: int) -> Iterator[Item]:
    """FairFace (валидация): половины по хэшу — калибровка и проверка; метки этничности не читаются."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(os.path.join(folder, "validation.parquet"))
    meta = json.loads(f.schema_arrow.metadata[b"huggingface"])["info"]["features"]
    ages, genders = meta["age"]["names"], meta["gender"]["names"]
    counts = {"calibration": 0, "test": 0}
    for g in range(f.num_row_groups):
        for row in f.read_row_group(g, columns=["image", "age", "gender"]).to_pylist():
            sid = f"fairface:{(row.get('image') or {}).get('path') or sum(counts.values())}"
            split = _half(sid)
            if counts[split] >= limit:
                continue
            counts[split] += 1
            truth = {"gender": genders[row["gender"]].lower(), "age": AGE_BINS[ages[row["age"]]]}
            yield Item("fairface", sid, row["image"]["bytes"], truth, split)
        if all(v >= limit for v in counts.values()):
            break


def _prepare(item: Item) -> np.ndarray:
    """Байты картинки → BGR с полем вокруг (и ×2 для мелких лиц CelebA)."""
    import cv2

    from .decode import decode, to_bgr

    bgr = to_bgr(decode(item.image).rgb)
    if item.source == "celeba":
        bgr = cv2.resize(bgr, None, fx=CELEBA_SCALE, fy=CELEBA_SCALE, interpolation=cv2.INTER_CUBIC)
    h, w = bgr.shape[:2]
    p = int(round(PAD * max(h, w)))
    return cv2.copyMakeBorder(bgr, p, p, p, p, cv2.BORDER_CONSTANT, value=(128, 128, 128))


@dataclass
class Bench:
    """Ответы моделей на лицах наборов: ``answers[sid]["модель@версия"] = [предсказания]`` (кэш JSONL)."""

    items: list[Item]
    answers: dict[str, dict[str, list[dict]]] = field(default_factory=dict)
    geometry: dict[str, dict] = field(default_factory=dict)  # sid → {inter_eye}
    current: dict[str, str] = field(default_factory=dict)  # модель → её ключ (модель@версия)

    def of(self, sid: str) -> dict[str, list[dict]]:
        """Ответы текущих версий моделей по лицу: модель → предсказания."""
        got = self.answers.get(sid, {})
        return {m: got[k] for m, k in self.current.items() if k in got}


def _key(name: str, model: Any) -> str:
    return f"{name}@{getattr(model, 'version', '')}"


def run_models(items: Sequence[Item], models: dict[str, Any], detector, cache_path: str, *,
               log: Callable[[str], None] = print) -> Bench:
    """Модели атрибутов на каждом лице (досчитывается недостающее; кэш — по версиям моделей)."""
    import math

    from .zoo.base import FaceContext

    bench = Bench(list(items), current={name: _key(name, m) for name, m in models.items()})
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                bench.answers.setdefault(row["sid"], {}).update(row["answers"])
                if row.get("geometry"):
                    bench.geometry[row["sid"]] = row["geometry"]
    todo = [it for it in items if any(bench.current[m] not in bench.answers.get(it.sid, {}) for m in models)]
    if todo:
        log(f"[*] признаки: {len(todo)} лиц × {len(models)} моделей")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as fh:
        for i, it in enumerate(todo, 1):
            got: dict[str, list[dict]] = {}
            geometry: dict[str, Any] = {}
            try:
                bgr = _prepare(it)
                found = detector.detect(bgr)
            except Exception:  # noqa: BLE001 — битая картинка: лицо пропускается
                bgr, found = None, []
            if found:
                h, w = bgr.shape[:2]
                det = min(found, key=lambda d: (d.x + d.w / 2 - w / 2) ** 2 + (d.y + d.h / 2 - h / 2) ** 2)
                lm = det.landmarks
                if lm is not None:
                    geometry["inter_eye"] = float(math.hypot(*(np.asarray(lm[1]) - np.asarray(lm[0]))))
                ctx = FaceContext(bgr, det, face_count=1)
                for name, model in models.items():
                    if bench.current[name] in bench.answers.get(it.sid, {}):
                        continue
                    try:
                        preds = model.predict(ctx)
                    except Exception:  # noqa: BLE001 — одна модель не роняет замер
                        preds = []
                    got[bench.current[name]] = [{"attribute": p.attribute, "value": p.value, "value_num": p.value_num,
                                  "confidence": p.confidence, "scores": p.scores, "null_reason": p.null_reason}
                                 for p in preds]
            else:
                got = {bench.current[name]: [] for name in models}
            bench.answers.setdefault(it.sid, {}).update(got)
            if geometry:
                bench.geometry[it.sid] = geometry
            fh.write(json.dumps({"sid": it.sid, "answers": got, "geometry": geometry}, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                fh.flush()
                log(f"[*] признаки: {i}/{len(todo)}")
    return bench


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _distance(value: float, interval: tuple[float, float]) -> float:
    lo, hi = interval
    return 0.0 if lo <= value <= hi + 0.999 else (lo - value if value < lo else value - hi - 0.999)


def _score(pairs: list[tuple[Any, Any]], attribute: str) -> Optional[dict[str, Any]]:
    """Метрика одного источника ответов (модели или ансамбля) по признаку; мало лиц — None."""
    if attribute in BINARY or attribute == "gender":
        positive = (lambda t: t) if attribute in BINARY else (lambda t: t == "male")
        pred_pos = BINARY.get(attribute, lambda v: v == "male")
        rows = [(positive(t), pred_pos(v)) for t, v in pairs if v is not None]
        pos = [p for t, p in rows if t]
        neg = [p for t, p in rows if not t]
        if len(rows) < MIN_FACES or len(pos) < MIN_CLASS or len(neg) < MIN_CLASS:
            return None
        tpr, tnr = sum(pos) / len(pos), 1 - sum(neg) / len(neg)
        return {"n": len(rows), "positives": len(pos), "balanced_accuracy": round((tpr + tnr) / 2, 4),
                "tpr": round(tpr, 4), "tnr": round(tnr, 4)}
    if attribute == "age_estimate":
        errs = [_distance(float(v), t) for t, v in pairs if v is not None]
        if len(errs) < MIN_FACES:
            return None
        return {"n": len(errs), "mae_to_bin": round(float(np.mean(errs)), 3),
                "inside": round(float(np.mean([e == 0 for e in errs])), 4)}
    if attribute == "age_group":
        hits = [_overlap(AGE_GROUPS[v], t) for t, v in pairs if v in AGE_GROUPS]
        if len(hits) < MIN_FACES:
            return None
        return {"n": len(hits), "accuracy": round(float(np.mean(hits)), 4)}
    return None


def _truth_of(item: Item, attribute: str) -> Any:
    return item.truth.get("age") if attribute in ("age_estimate", "age_group") else item.truth.get(attribute)


def _value(pred: dict, attribute: str) -> Any:
    return pred["value_num"] if attribute == "age_estimate" else pred["value"]


def model_metrics(bench: Bench, split: str) -> dict[str, dict[str, dict[str, Any]]]:
    """``{признак: {модель: метрика}}`` по ответам самих моделей (без ансамбля)."""
    by: dict[str, dict[str, list]] = {}
    for it in bench.items:
        if it.split != split:
            continue
        for model, preds in bench.of(it.sid).items():
            for p in preds:
                attr = p["attribute"]
                truth = _truth_of(it, attr)
                if isinstance(p["value"], str) and p["value"].startswith("~"):
                    continue  # «грубый» голос («не нейтрально»): ансамбль сводит его особо, вес не трогаем
                if attr in ATTRIBUTES and truth is not None:
                    by.setdefault(attr, {}).setdefault(model, []).append((truth, _value(p, attr)))
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for attr, models in by.items():
        for model, pairs in models.items():
            score = _score(pairs, attr)
            if score is not None:
                out.setdefault(attr, {})[model] = score
    return out


def weights_from(metrics: dict[str, dict[str, dict[str, Any]]]) -> dict[str, dict[str, float]]:
    """Метрики → веса (как ``calibrate``): сбалансированная точность или ошибка возраста."""
    out: dict[str, dict[str, float]] = {}
    for attr, models in metrics.items():
        for model, m in models.items():
            if "balanced_accuracy" in m:
                w = (m["balanced_accuracy"] - 0.5) * 4
            elif "accuracy" in m:
                w = (m["accuracy"] - 0.5) * 4
            else:
                w = 10.0 / (2 * max(m["mae_to_bin"], 1e-6))  # допуск возраста 10 лет
            out.setdefault(attr, {})[model] = round(min(2.0, max(0.05, w)), 3)
    return out


def ensemble_metrics(bench: Bench, split: str, rules) -> dict[str, dict[str, Any]]:
    """Ансамбль по правилам ``rules`` (как в анализе: семьи, мелкие лица) против разметки."""
    from .ensemble import FaceGeometry, ModelVote, combine
    from .zoo.base import Prediction

    pairs: dict[str, list] = {}
    for it in bench.items:
        if it.split != split:
            continue
        votes: dict[str, list] = {}
        for model, preds in bench.of(it.sid).items():
            for p in preds:
                votes.setdefault(p["attribute"], []).append(ModelVote(model, "", Prediction(
                    p["attribute"], value=p["value"], confidence=float(p["confidence"] or 0.0),
                    scores=p.get("scores") or {}, value_num=p["value_num"], null_reason=p.get("null_reason"))))
        geometry = FaceGeometry(inter_eye=(bench.geometry.get(it.sid) or {}).get("inter_eye"), yaw=None)
        for attr in ATTRIBUTES:
            truth = _truth_of(it, attr)
            if truth is None or attr not in votes:
                continue
            res = combine(attr, votes[attr], rules, geometry)
            if res is None:
                continue
            value = res.value_num if attr == "age_estimate" else res.value
            if value in (None, "unable_to_identify"):
                continue
            pairs.setdefault(attr, []).append((truth, value))
    return {attr: s for attr, p in pairs.items() if (s := _score(p, attr)) is not None}


def run(*, limit: int = 1500, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Замер на CelebA и FairFace: веса по калибровочной части, проверка на тестовой."""
    from .config import cache_dir, load_config
    from .datasets import dataset_dir, is_ready
    from .pose.benchmark import Detector
    from .taxonomy import EnsembleRules
    from .zoo import registry

    items: list[Item] = []
    used = {}
    if is_ready("celeba"):
        items += list(celeba_items(dataset_dir("celeba"), limit=limit))
        used["celeba"] = "CelebA (valid → калибровка, test → проверка)"
    if is_ready("fairface"):
        items += list(fairface_items(dataset_dir("fairface"), limit=limit))
        used["fairface"] = "FairFace валидация (половины по хэшу)"
    if not items:
        raise RuntimeError("нет наборов CelebA/FairFace: python -m scraper datasets download celeba fairface")
    cfg = load_config(warn=lambda _m: None)
    names = registry.select(cfg.profile, task="attributes", enable=cfg.enable_models, disable=cfg.disable_models)
    models = dict(registry.load(names, log=log, reuse=True).instances)
    detector = Detector(log=log)
    cache = os.path.join(cache_dir(), "attr_bench", f"answers@{hashlib.sha1(detector.tag.encode()).hexdigest()[:10]}.jsonl")
    # пробный прогон: какие модели вообще отвечают по сравниваемым признакам — дальше только они
    probe = run_models(items[:PROBE], models, detector, cache, log=log)
    useful = sorted({m for it in items[:PROBE] for m, preds in probe.of(it.sid).items()
                     if any(p["attribute"] in ATTRIBUTES for p in preds)})
    log(f"[*] признаки: по сравниваемым признакам отвечают {len(useful)} из {len(models)} моделей: {', '.join(useful)}")
    bench = run_models(items, {m: models[m] for m in useful}, detector, cache, log=log)
    calib = model_metrics(bench, "calibration")
    weights = weights_from(calib)
    test_models = model_metrics(bench, "test")
    before = ensemble_metrics(bench, "test", EnsembleRules(use_public_weights=False))
    after = ensemble_metrics(bench, "test", EnsembleRules(public_override=weights))  # как в анализе: аудит выше
    for attr in sorted(set(before) | set(after)):
        b, a = before.get(attr, {}), after.get(attr, {})
        key = next((k for k in ("balanced_accuracy", "accuracy", "mae_to_bin") if k in (a or b)), None)
        if key:
            log(f"[+] {attr}: ансамбль на проверке {key} {b.get(key)} → {a.get(key)} (лиц {a.get('n', b.get('n'))})")
    blur = None
    celeba = [it for it in items if it.source == "celeba"]
    if celeba:
        sharp = sharpness_of(celeba, detector, os.path.join(cache_dir(), "attr_bench",
                                                            f"sharpness@{hashlib.sha1(detector.tag.encode()).hexdigest()[:10]}.jsonl"),
                             log=log)
        blur = blur_threshold(celeba, sharp, float(cfg.blur_min_sharpness))
        if blur:
            c, s = blur["current"], blur["selected"]
            log(f"[+] размытие: порог {c['threshold']:g} → {s['threshold']:g}; сбалансированная точность на проверке "
                f"{c['test_balanced_accuracy']} → {s['test_balanced_accuracy']}; размытых поймано "
                f"{c['test_caught_blurry']:.0%} → {s['test_caught_blurry']:.0%}, резких отброшено "
                f"{c['test_flagged_sharp']:.1%} → {s['test_flagged_sharp']:.1%}")
    counts = {s: sum(1 for it in items if it.split == s) for s in ("calibration", "test")}
    return {"version": VERSION, "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "datasets": used, "faces": counts, "detector": detector.tag, "profile": cfg.profile,
            "weights": weights, "calibration": calib, "test_models": test_models,
            "test_ensemble": {"before": before, "after": after}, "blur": blur}


def sharpness_of(items: Sequence[Item], detector, cache_path: str, *,
                 log: Callable[[str], None] = print) -> dict[str, Optional[float]]:
    """Резкость лица (как в анализе) по исходной картинке без увеличения; кэш JSONL."""
    import cv2

    from .quality import _crop, clip_box, sharpness_value

    out: dict[str, Optional[float]] = {}
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                    out[row["sid"]] = row["sharpness"]
                except (ValueError, KeyError):
                    continue
    todo = [it for it in items if it.sid not in out]
    if todo:
        log(f"[*] размытие: резкость {len(todo)} лиц CelebA")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as fh:
        for i, it in enumerate(todo, 1):
            value = None
            try:
                from .decode import decode, to_bgr

                bgr = to_bgr(decode(it.image).rgb)
                h, w = bgr.shape[:2]
                p = int(round(PAD * max(h, w)))
                bgr = cv2.copyMakeBorder(bgr, p, p, p, p, cv2.BORDER_CONSTANT, value=(128, 128, 128))
                found = detector.detect(bgr)
                if found:
                    H, W = bgr.shape[:2]
                    det = min(found, key=lambda d: (d.x + d.w / 2 - W / 2) ** 2 + (d.y + d.h / 2 - H / 2) ** 2)
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    value = float(sharpness_value(_crop(gray, clip_box(det, W, H))))
            except Exception:  # noqa: BLE001 — битая картинка: лицо пропускается
                value = None
            out[it.sid] = value
            fh.write(json.dumps({"sid": it.sid, "sharpness": value}) + "\n")
            if i % 500 == 0:
                fh.flush()
                log(f"[*] размытие: {i}/{len(todo)}")
    return out


def blur_threshold(items: Sequence[Item], sharpness: dict[str, Optional[float]], current: float) -> Optional[dict]:
    """Порог «размыто» по метке Blurry: подбор на калибровочной части, проверка на тестовой."""
    def rows(split: str) -> tuple[np.ndarray, np.ndarray]:
        pairs = [(sharpness[it.sid], it.truth["blurry"]) for it in items
                 if it.split == split and "blurry" in it.truth and sharpness.get(it.sid) is not None]
        return np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], bool)

    def bacc(values: np.ndarray, blurry: np.ndarray, thr: float) -> float:
        flagged = values < thr
        return float((np.mean(flagged[blurry]) + np.mean(~flagged[~blurry])) / 2)

    cal_v, cal_b = rows("calibration")
    test_v, test_b = rows("test")
    if min(cal_b.sum(), (~cal_b).sum(), test_b.sum(), (~test_b).sum()) < MIN_CLASS:
        return None
    candidates = np.unique(np.round(cal_v, 1))
    best = float(max(candidates, key=lambda thr: bacc(cal_v, cal_b, thr)))
    return {"labelled_blurry": {"calibration": int(cal_b.sum()), "test": int(test_b.sum())},
            "faces": {"calibration": int(len(cal_v)), "test": int(len(test_v))},
            "current": {"threshold": current, "test_balanced_accuracy": round(bacc(test_v, test_b, current), 4),
                        "test_flagged_sharp": round(float(np.mean(test_v[~test_b] < current)), 4),
                        "test_caught_blurry": round(float(np.mean(test_v[test_b] < current)), 4)},
            "selected": {"threshold": round(best, 1), "test_balanced_accuracy": round(bacc(test_v, test_b, best), 4),
                         "test_flagged_sharp": round(float(np.mean(test_v[~test_b] < best)), 4),
                         "test_caught_blurry": round(float(np.mean(test_v[test_b] < best)), 4)}}


def write_selection(doc: dict[str, Any], path: Optional[str] = None) -> str:
    import yaml

    path = path or selection_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("# Веса моделей атрибутов по открытым наборам (CelebA, FairFace) — пишет\n"
                 "# `python -m scraper attributes select`. Сильнее — ручная калибровка (calibrate) и решения\n"
                 "# аудита по вашим данным (taxonomy.DEFAULT_ATTRIBUTE_WEIGHTS).\n")
        yaml.safe_dump(doc, fh, allow_unicode=True, sort_keys=False, width=120)
    os.replace(tmp, path)
    return path
