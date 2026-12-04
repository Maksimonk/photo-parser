"""Порог «непригодно» по обученной оценке качества лица — на синтетических порчах, без ручных меток.

Обученная оценка качества (CR-FIQA S/L, MagFace — ансамбль ``face_quality``, шкала OFIQ 0–100)
низкая у лиц, которые фильтры по отдельности пропускают: маска, балаклава, икона, сильное
размытие. Порог для неё подбирается без ручной разметки: чистые лица в анфас из открытых наборов
(LFW — новостные фото, как на ваших сайтах; FairFace — разный возраст и внешность) портятся так,
как не годится для фото «как на документы» (ICAO 9303: не в фокусе, артефакты сжатия, лицо
закрыто, тёмные очки): размытие, JPEG, шум, медицинская маска, тёмные очки, ладонь. Метка
известна по построению: исходное — годно, испорченное — нет; лёгкие порчи (слабое размытие,
умеренное сжатие) — нейтральные, в счёт не идут.

Порог — наибольший, при котором чистых лиц отсекается не больше ``MAX_FRR`` (калибровочная
часть; годных лиц мало, терять их дорого); проверка — на отдельной части (LFW делится по людям,
FairFace — по хэшу). Отчёт: доля отсечённых чистых по полу и возрасту (FairFace) — порог не
должен бить по одной группе; что ловит нынешнее правило «размыто» по резкости.

Итог — ``configs/quality_thresholds.yaml`` (его читает этап качества: лицо ниже порога —
``low_quality``); настройка ``min_face_quality`` переопределяет, 0 — выключить.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from .attr_bench import Item, _half, _prepare, fairface_items

VERSION = 1
DEGRADE_VERSION = 1  # меняется вместе с порчами — кэш ответов пересчитывается
MAX_FRR = 0.03  # чистых лиц в анфас отсекается не больше (калибровочная часть)
FIQA_MODELS = ("crfiqa_l", "crfiqa_s", "magface")
OK, MILD, BAD = "ok", "mild", "bad"

# порча: (имя, метка, описание); параметры — в _degrade
VARIANTS = (
    ("clean", OK, "исходное"),
    ("blur_1", MILD, "лёгкое размытие (σ = 2 % расстояния между глазами)"),
    ("blur_2", BAD, "размытие (σ = 4.5 %)"),
    ("blur_3", BAD, "сильное размытие (σ = 8 %)"),
    ("jpeg_30", MILD, "JPEG, качество 30"),
    ("jpeg_6", BAD, "JPEG, качество 6 (квадраты)"),
    ("noise", BAD, "шум (σ = 28 из 255)"),
    ("mask", BAD, "медицинская маска"),
    ("sunglasses", BAD, "тёмные очки"),
    ("hand", BAD, "ладонь закрывает треть лица"),
)


def selection_path() -> str:
    from .config import project_root

    return os.environ.get("PHOTO_PARSER_QUALITY_THRESHOLDS") or os.path.join(
        project_root(), "configs", "quality_thresholds.yaml")


# --- лица -------------------------------------------------------------------------------------


def lfw_items(folder: str, *, limit: int) -> Iterator[Item]:
    """LFW: по ``limit`` снимков на часть; части — по людям (один человек — в одной части)."""
    root = os.path.join(folder, "lfw")
    paths = []
    for person in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        pdir = os.path.join(root, person)
        if os.path.isdir(pdir):
            paths += [(person, os.path.join(pdir, f)) for f in sorted(os.listdir(pdir)) if f.endswith(".jpg")]
    paths.sort(key=lambda p: hashlib.sha1(p[1].encode()).hexdigest())  # разнообразие без порядка по алфавиту
    counts = {"calibration": 0, "test": 0}
    for person, path in paths:
        split = _half(f"lfw-person:{person}")
        if counts[split] >= limit:
            continue
        counts[split] += 1
        with open(path, "rb") as fh:
            yield Item("lfw", f"lfw:{os.path.relpath(path, root)}", fh.read(), {}, split)
        if all(v >= limit for v in counts.values()):
            break


# --- порчи ------------------------------------------------------------------------------------


def _points(det) -> Optional[np.ndarray]:
    lm = getattr(det, "landmarks", None)
    if lm is None:
        return None
    pts = np.asarray(lm, np.float64).reshape(-1, 2)
    return pts if len(pts) >= 5 and np.isfinite(pts[:5]).all() else None


def _degrade(name: str, bgr: np.ndarray, det, rng: np.random.Generator) -> np.ndarray:
    """Испорченная копия кадра; геометрия лица — по пяти точкам детектора (глаза, нос, рот)."""
    import cv2

    pts = _points(det)
    if name == "clean" or pts is None:
        return bgr
    eye_l, eye_r, nose, mouth_l, mouth_r = pts[:5]
    ied = float(np.hypot(*(eye_r - eye_l)))
    img = bgr.copy()
    if name.startswith("blur_"):
        sigma = {"blur_1": 0.02, "blur_2": 0.045, "blur_3": 0.08}[name] * ied
        return cv2.GaussianBlur(img, (0, 0), max(0.3, sigma))
    if name.startswith("jpeg_"):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(name.split("_")[1])])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img
    if name == "noise":
        return np.clip(img.astype(np.float32) + rng.normal(0, 28, img.shape), 0, 255).astype(np.uint8)
    cx = float(nose[0])
    mouth_y = float((mouth_l[1] + mouth_r[1]) / 2)
    if name == "mask":
        top = float(nose[1]) - 0.35 * ied
        bottom = min(det.y + det.h * 1.03, mouth_y + 1.0 * ied)
        mid = (top + bottom) / 2
        hw_top, hw_bottom = 1.0 * ied, 0.7 * ied
        poly = np.array([(cx - hw_top, top), (cx + hw_top, top), (cx + hw_top * 1.05, mid),
                         (cx + hw_bottom, bottom), (cx - hw_bottom, bottom), (cx - hw_top * 1.05, mid)], np.int32)
        color = (225, 205, 170)  # голубая медицинская (BGR)
        cv2.fillPoly(img, [poly], color, lineType=cv2.LINE_AA)
        for k in (0.3, 0.5, 0.7):  # складки
            y = int(top + (bottom - top) * k)
            cv2.line(img, (int(cx - hw_top * 0.95), y), (int(cx + hw_top * 0.95), y), (200, 180, 150), 1, cv2.LINE_AA)
        for side in (-1, 1):  # резинки к ушам
            cv2.line(img, (int(cx + side * hw_top), int(top + 2)), (int(cx + side * 1.45 * ied), int(nose[1] - 0.2 * ied)),
                     (235, 230, 225), max(1, int(ied * 0.04)), cv2.LINE_AA)
        return img
    if name == "sunglasses":
        axes = (int(0.46 * ied), int(0.32 * ied))
        for eye in (eye_l, eye_r):
            cv2.ellipse(img, (int(eye[0]), int(eye[1])), axes, 0, 0, 360, (22, 22, 22), -1, cv2.LINE_AA)
        cv2.line(img, (int(eye_l[0] + axes[0]), int(eye_l[1])), (int(eye_r[0] - axes[0]), int(eye_r[1])),
                 (22, 22, 22), max(1, int(ied * 0.06)), cv2.LINE_AA)
        return img
    if name == "hand":
        side = eye_l if rng.random() < 0.5 else eye_r
        center = (int(side[0]), int((side[1] + mouth_y) / 2))
        axes = (int(0.62 * ied), int(0.95 * ied))
        tone = tuple(int(c) for c in rng.integers((90, 120, 160), (140, 170, 215)))  # тон кожи (BGR)
        cv2.ellipse(img, center, axes, float(rng.uniform(-20, 20)), 0, 360, tone, -1, cv2.LINE_AA)
        return img
    raise ValueError(f"нет такой порчи: {name}")


# --- прогон ------------------------------------------------------------------------------------


@dataclass
class Row:
    sid: str
    source: str
    split: str
    truth: dict
    cone: Optional[float]  # поза исходного лица (выбранный фильтр)
    frontal: bool
    inter_eye: Optional[float]
    scores: dict[str, dict[str, Any]]  # порча → {fiqa, models{}, sharpness}


def _ensemble(values: dict[str, float], inter_eye: Optional[float]) -> Optional[float]:
    """Итог ``face_quality`` как в анализе: ансамбль числовых голосов моделей."""
    from .ensemble import FaceGeometry, ModelVote, combine_numeric
    from .taxonomy import EnsembleRules
    from .zoo.base import Prediction

    votes = [ModelVote(m, "bench", Prediction.numeric("face_quality", v, 0.8)) for m, v in values.items()
             if v is not None and math.isfinite(v)]
    if not votes:
        return None
    return combine_numeric("face_quality", votes, EnsembleRules(), FaceGeometry(inter_eye=inter_eye)).value_num


def run_rows(items: Sequence[Item], models: dict[str, Any], detector, pose_filter, cache_path: str, *,
             log: Callable[[str], None] = print) -> list[Row]:
    """Лицо → поза (исходное) → порчи → оценки моделей и резкость (кэш JSONL по версиям)."""
    import cv2

    from .pose.types import PoseInput
    from .quality import _crop, clip_box, sharpness_value
    from .zoo.base import FaceContext

    tag = "|".join(f"{n}@{getattr(m, 'version', '')}" for n, m in sorted(models.items()))
    rows: dict[str, Row] = {}
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("tag") == tag:
                    rows[d["sid"]] = Row(**{k: d[k] for k in Row.__dataclass_fields__})
    todo = [it for it in items if it.sid not in rows]
    if todo:
        log(f"[*] качество: {len(todo)} лиц × {len(VARIANTS)} вариантов × {len(models)} моделей")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as fh:
        for i, it in enumerate(todo, 1):
            row = Row(it.sid, it.source, it.split, it.truth, None, False, None, {})
            try:
                bgr = _prepare(it)
                found = detector.detect(bgr)
            except Exception:  # noqa: BLE001 — битая картинка: лицо пропускается
                bgr, found = None, []
            det = None
            if found:
                h, w = bgr.shape[:2]
                det = min(found, key=lambda d: (d.x + d.w / 2 - w / 2) ** 2 + (d.y + d.h / 2 - h / 2) ** 2)
            pts = _points(det) if det is not None else None
            if pts is not None:
                row.inter_eye = float(np.hypot(*(pts[1] - pts[0])))
                outcome = pose_filter.evaluate(PoseInput(bgr, (det.x, det.y, det.w, det.h), det.landmarks, det.score))
                row.cone = outcome.final.cone if outcome.final.ok else None
                row.frontal = outcome.decision.decision == "keep"
            if pts is not None and row.frontal:  # порчи — только лицам в анфас: остальные фильтр и так отсеет
                rng = np.random.default_rng(int(hashlib.sha1(it.sid.encode()).hexdigest()[:8], 16))
                H, W = bgr.shape[:2]
                box = clip_box(det, W, H)
                for name, _label, _text in VARIANTS:
                    img = _degrade(name, bgr, det, rng)
                    ctx = FaceContext(img, det, face_count=1)
                    values: dict[str, Optional[float]] = {}
                    for mname, model in models.items():
                        try:
                            preds = model.predict(ctx)
                        except Exception:  # noqa: BLE001 — одна модель не роняет замер
                            preds = []
                        values[mname] = next((p.value_num for p in preds if p.attribute == "face_quality"), None)
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    row.scores[name] = {"fiqa": _ensemble(values, row.inter_eye), "models": values,
                                        "sharpness": float(sharpness_value(_crop(gray, box)))}
            rows[it.sid] = row
            fh.write(json.dumps({**row.__dict__, "tag": tag}, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                fh.flush()
                log(f"[*] качество: {i}/{len(todo)}")
    return [rows[it.sid] for it in items if it.sid in rows]


# --- порог ------------------------------------------------------------------------------------


def _values(rows: Sequence[Row], split: str, variant: str, key: str = "fiqa") -> np.ndarray:
    return np.array([r.scores[variant][key] for r in rows if r.frontal and r.split == split
                     and variant in r.scores and r.scores[variant].get(key) is not None], float)


def _rates(rows: Sequence[Row], split: str, threshold: float, key: str = "fiqa", below: bool = True) -> dict[str, Any]:
    clean = _values(rows, split, "clean", key)
    out: dict[str, Any] = {"clean_faces": int(len(clean)),
                           "clean_rejected": round(float(np.mean(clean < threshold)), 4) if len(clean) else None}
    caught = {}
    for name, label, _ in VARIANTS:
        if label == OK:
            continue
        vals = _values(rows, split, name, key)
        if len(vals):
            caught[name] = round(float(np.mean(vals < threshold)), 4)
    out["caught"] = caught
    bad = [caught[n] for n, label, _ in VARIANTS if label == BAD and n in caught]
    out["caught_bad_mean"] = round(float(np.mean(bad)), 4) if bad else None
    return out


def choose(rows: Sequence[Row], *, max_frr: float = MAX_FRR, key: str = "fiqa") -> Optional[dict[str, Any]]:
    """Наибольший порог, при котором чистых лиц (калибровка) отсекается не больше ``max_frr``."""
    clean = _values(rows, "calibration", "clean", key)
    if len(clean) < 50:
        return None
    best = 0.0
    for t in np.arange(0.0, 100.5, 0.5) if key == "fiqa" else np.arange(0.0, 60.5, 0.5):
        if float(np.mean(clean < t)) <= max_frr:
            best = float(t)
    return {"threshold": best, "calibration": _rates(rows, "calibration", best, key),
            "test": _rates(rows, "test", best, key)}


def _groups(rows: Sequence[Row], threshold: float) -> dict[str, Any]:
    """Доля отсечённых чистых лиц (проверка) по набору, полу и возрасту — порог не должен бить по группе."""
    out: dict[str, dict[str, Any]] = {"dataset": {}, "gender": {}, "age": {}}
    for r in rows:
        if not r.frontal or r.split != "test" or r.scores.get("clean", {}).get("fiqa") is None:
            continue
        cut = r.scores["clean"]["fiqa"] < threshold
        keys = [("dataset", r.source)]
        if r.truth.get("gender"):
            keys.append(("gender", r.truth["gender"]))
        if r.truth.get("age"):
            lo, hi = r.truth["age"]
            keys.append(("age", f"{lo}-{hi}"))
        for group, value in keys:
            cell = out[group].setdefault(str(value), [0, 0])
            cell[0] += int(cut)
            cell[1] += 1
    return {g: {k: {"rejected": round(c / n, 4), "faces": n} for k, (c, n) in sorted(v.items())}
            for g, v in out.items()}


def run(*, limit: int = 600, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Замер на LFW и FairFace: порог по калибровочной части, проверка на тестовой."""
    from .config import cache_dir, load_config
    from .datasets import dataset_dir, is_ready
    from .pose.benchmark import Detector
    from .pose.runtime import PoseFilter
    from .zoo import registry

    items: list[Item] = []
    used = {}
    if is_ready("lfw"):
        items += list(lfw_items(dataset_dir("lfw"), limit=limit))
        used["lfw"] = "LFW (части — по людям)"
    if is_ready("fairface"):
        items += list(fairface_items(dataset_dir("fairface"), limit=limit))
        used["fairface"] = "FairFace валидация (половины по хэшу)"
    if not items:
        raise RuntimeError("нет наборов LFW/FairFace: python -m scraper datasets download lfw fairface")
    cfg = load_config(warn=lambda _m: None)
    loaded = registry.load(list(FIQA_MODELS), log=log, reuse=True)
    models = dict(loaded.instances)
    if not models:
        raise RuntimeError("нет моделей качества (crfiqa_l, crfiqa_s, magface): python -m scraper models download")
    detector = Detector(log=log)
    pose_filter = PoseFilter.from_config(cfg, log=log)
    tag = hashlib.sha1(f"{detector.tag}|{pose_filter.decision_key()}|d{DEGRADE_VERSION}".encode()).hexdigest()[:10]
    rows = run_rows(items, models, detector, pose_filter,
                    os.path.join(cache_dir(), "quality_bench", f"rows@{tag}.jsonl"), log=log)
    frontal = sum(1 for r in rows if r.frontal)
    log(f"[*] качество: лиц {len(rows)}, в анфас (фильтр 15°) {frontal}")
    chosen = choose(rows)
    if chosen is None:
        raise RuntimeError("мало лиц в анфас для подбора порога")
    t = chosen["threshold"]
    test = chosen["test"]
    log(f"[+] порог качества {t:g} из 100: чистых в анфас отсекается {test['clean_rejected']:.1%} "
        f"(проверка, {test['clean_faces']} лиц); испорченных ловится в среднем {test['caught_bad_mean']:.0%}")
    for name, rate in test["caught"].items():
        label = next(lb for n, lb, _ in VARIANTS if n == name)
        log(f"    {name:<11} {'нейтр.' if label == MILD else 'плохо '} ловится {rate:.0%}")
    current_blur = float(cfg.blur_min_sharpness)
    blur = {"current": {"threshold": current_blur, "test": _rates(rows, "test", current_blur, key="sharpness")},
            "same_frr": choose(rows, key="sharpness")}
    log(f"[*] правило «размыто» (резкость < {current_blur:g}): чистых отсекает "
        f"{blur['current']['test']['clean_rejected']:.1%}, размытие σ 4.5 % ловит "
        f"{blur['current']['test']['caught'].get('blur_2', 0):.0%}, σ 8 % — {blur['current']['test']['caught'].get('blur_3', 0):.0%}")
    per_model = {}  # для отчёта: каждая модель одна при том же пороге
    for m in models:
        for r in rows:
            for v in r.scores.values():
                v[f"m_{m}"] = (v.get("models") or {}).get(m)
        vals = _values(rows, "test", "clean", f"m_{m}")
        alone = _rates(rows, "test", t, key=f"m_{m}")
        per_model[m] = {"clean_median": round(float(np.median(vals)), 1) if len(vals) else None,
                        "clean_rejected": alone["clean_rejected"], "caught_bad_mean": alone["caught_bad_mean"]}
    return {"version": VERSION, "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "datasets": used, "faces": {"all": len(rows), "frontal": frontal},
            "detector": detector.tag, "pose_filter": pose_filter.name,
            "policy": {"max_clean_rejected": MAX_FRR, "variants": {n: {"label": lb, "text": tx} for n, lb, tx in VARIANTS}},
            "face_quality_min": t, "selection": chosen, "groups": _groups(rows, t), "blur_rule": blur,
            "models": per_model}


def write_selection(doc: dict[str, Any], path: Optional[str] = None) -> str:
    import yaml

    path = path or selection_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("# Порог качества лица (face_quality, 0–100) — пишет `python -m scraper quality select` "
                 "(LFW, FairFace, синтетические порчи).\n")
        yaml.safe_dump(doc, fh, allow_unicode=True, sort_keys=False, width=120)
    os.replace(tmp, path)
    _cache.clear()
    return path


_cache: dict[str, Any] = {}


def selected_threshold(path: Optional[str] = None) -> Optional[float]:
    """Порог из выбора (перечитывается при смене файла); нет файла или битый — None (без порога)."""
    path = path or selection_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    if _cache.get("key") != (path, mtime):
        value = None
        try:
            import yaml

            with open(path, encoding="utf-8") as fh:
                doc = yaml.safe_load(fh) or {}
            if doc.get("face_quality_min") is not None:
                value = float(doc["face_quality_min"])
        except Exception:  # noqa: BLE001 — битый файл: без порога, анализ не падает
            value = None
        _cache.update(key=(path, mtime), value=value)
    return _cache["value"]


def threshold(cfg) -> Optional[float]:
    """Действующий порог: настройка ``min_face_quality`` (0 — выключено), иначе выбор по наборам."""
    value = getattr(cfg, "min_face_quality", None)
    if value is not None:
        return float(value) if float(value) > 0 else None
    return selected_threshold()
