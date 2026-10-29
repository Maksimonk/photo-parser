"""Возраст и пол: модели и их сведение по открытым размеченным наборам — как выбор фильтра поворота.

Задача владельца (2026-10-29): высокое качество оценки возраста и пола; лицо при этом не
отбраковывается никогда — это не фильтр, а лучшая оценка.

Наборы и части (на отложенных частях ничего не подбирается):

* UTKFace — точный возраст 0–116 и пол; части по хэшу имени файла: ``train`` (40 %) — обучение
  голов по эмбеддингам, ``select`` (20 %) — выбор моделей, поправок и правила сведения,
  ``test`` (40 %) — отложенная проверка;
* FairFace (валидация) — пол и возраст интервалами; половины по хэшу: ``guard`` — второй голос
  выбора (правило, подобранное на UTKFace, не должно ухудшать другое распределение возрастов и
  лиц), ``test`` — проверка (валидацию FairFace не видела ни одна модель);
* CACD (выборка 8000 фото знаменитостей, возраст 14–20) — проверка у границы «подросток / взрослый»;
* CelebA (test) — пол; только проверка (genderage InsightFace обучен на CelebA — его цифра здесь
  завышена).

Лицо находит тот же детектор, что в анализе; каждая модель смотрит лицо и его зеркальное
отражение (``plain`` / ``flip``) — оба ответа в кэше, сведение решает, нужно ли отражение.
Без LLM: модели те же, что в анализе; здесь только счёт совпадений с разметкой.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

PAD = 0.3  # поле вокруг выровненного кропа набора: детекторам нужно лицо не впритык к краю
CELEBA_SCALE = 2.0
FAIRFACE_BINS = {"0-2": (0, 2), "3-9": (3, 9), "10-19": (10, 19), "20-29": (20, 29), "30-39": (30, 39),
                 "40-49": (40, 49), "50-59": (50, 59), "60-69": (60, 69), "more than 70": (70, 100)}
# возрастные полосы отчёта: где ошибается каждая модель
BANDS = ((0, 12), (13, 17), (18, 25), (26, 35), (36, 50), (51, 65), (66, 120))
MIVOLO_MARGINS = (0.0, 0.2, 0.4)
# разница меньше — в пределах шума (≈ одна стандартная ошибка на 2400 лицах): из равных
# кандидатов берётся самый простой — меньше моделей, без отражения
AGE_TIE = 0.05  # года (ошибка UTKFace) и 0.05 года до интервала FairFace
GENDER_TIE = 0.003  # доля (сбалансированная точность на обоих наборах)


@dataclass
class Item:
    source: str
    sid: str
    load: Callable[[], bytes]
    age: Optional[float] = None  # точный возраст
    age_bin: Optional[tuple[int, int]] = None  # интервал (FairFace)
    gender: Optional[str] = None  # male | female
    split: str = "test"


def _bucket(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 100


def utk_split(name: str) -> str:
    b = _bucket(name)
    return "train" if b < 40 else "select" if b < 60 else "test"


def utkface_items(folder: str) -> Iterator[Item]:
    """Имя файла UTKFace: ``возраст_пол_раса_дата.jpg.chip.jpg`` (пол 0 — мужчина); раса не читается."""
    root = os.path.join(folder, "UTKFace")
    for name in sorted(os.listdir(root)):
        parts = name.split("_")
        if len(parts) < 3 or not parts[0].isdigit() or parts[1] not in ("0", "1"):
            continue  # у нескольких файлов авторов в имени нет пола
        path = os.path.join(root, name)
        yield Item("utkface", f"utkface:{name}", lambda p=path: open(p, "rb").read(), age=float(parts[0]),
                   gender="male" if parts[1] == "0" else "female", split=utk_split(name))


def _parquet_rows(path: str, columns: list[str]) -> Iterator[dict]:
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    for g in range(f.num_row_groups):
        yield from f.read_row_group(g, columns=columns).to_pylist()


def cacd_items(folder: str) -> Iterator[Item]:
    """CACD: возраст — в начале имени файла (``14_Adelaide_Kane_0006.jpg``); пола нет."""
    for row in _parquet_rows(os.path.join(folder, "data.parquet"), ["image", "filename"]):
        name = row["filename"]
        data = row["image"]
        yield Item("cacd", f"cacd:{name}", lambda d=data: d, age=float(name.split("_")[0]))


def fairface_items(folder: str) -> Iterator[Item]:
    import pyarrow.parquet as pq

    path = os.path.join(folder, "validation.parquet")
    meta = json.loads(pq.ParquetFile(path).schema_arrow.metadata[b"huggingface"])["info"]["features"]
    ages, genders = meta["age"]["names"], meta["gender"]["names"]
    for i, row in enumerate(_parquet_rows(path, ["image", "age", "gender"])):
        sid = f"fairface:{(row.get('image') or {}).get('path') or i}"
        data = row["image"]["bytes"]
        yield Item("fairface", sid, lambda d=data: d, age_bin=FAIRFACE_BINS[ages[row["age"]]],
                   gender=genders[row["gender"]].lower())


def celeba_items(folder: str) -> Iterator[Item]:
    for i, row in enumerate(_parquet_rows(os.path.join(folder, "test.parquet"), ["image", "Male"])):
        sid = f"celeba:{(row.get('image') or {}).get('path') or i}"
        data = row["image"]["bytes"]
        yield Item("celeba", sid, lambda d=data: d, gender="male" if row["Male"] else "female")


def sample(items: Iterator[Item], limit: Optional[int], split: Optional[str] = None) -> list[Item]:
    """Устойчивая выборка: ``limit`` лиц с наименьшим хэшем (та же при каждом запуске)."""
    got = [it for it in items if split is None or it.split == split]
    got.sort(key=lambda it: hashlib.sha1(it.sid.encode()).hexdigest())
    return got if limit is None else got[:limit]


# --- прогон моделей --------------------------------------------------------------------------

def _prepare(item: Item) -> np.ndarray:
    import cv2

    from .decode import decode, to_bgr

    bgr = to_bgr(decode(item.load()).rgb)
    if item.source == "celeba":
        bgr = cv2.resize(bgr, None, fx=CELEBA_SCALE, fy=CELEBA_SCALE, interpolation=cv2.INTER_CUBIC)
    h, w = bgr.shape[:2]
    p = int(round(PAD * max(h, w)))
    return cv2.copyMakeBorder(bgr, p, p, p, p, cv2.BORDER_CONSTANT, value=(128, 128, 128))


def mirrored(bgr: np.ndarray, det: Any) -> tuple[np.ndarray, Any]:
    """Зеркальный кадр и та же рамка в нём; точки — с переменой сторон (глаза, углы рта)."""
    from .detectors import Detection

    w = bgr.shape[1]
    lm = None
    if det.landmarks is not None:
        pts = np.asarray(det.landmarks, dtype=np.float32).copy()
        pts[:, 0] = w - pts[:, 0]
        lm = pts[[1, 0, 2, 4, 3]] if len(pts) == 5 else pts
    return np.ascontiguousarray(bgr[:, ::-1]), Detection(w - det.x - det.w, det.y, det.w, det.h, det.score, lm)


def answer(preds: Sequence[Any]) -> Optional[list[float]]:
    """Предсказания модели → [доля «мужчина», возраст, уверенность в возрасте] (нет ответа — None)."""
    male = age = conf = None
    for p in preds:
        if p.attribute == "gender" and p.scores:
            total = sum(p.scores.values()) or 1.0
            male = float(p.scores.get("male", 0.0)) / total
        elif p.attribute == "age_estimate" and p.value_num is not None and math.isfinite(p.value_num):
            age, conf = float(p.value_num), float(p.confidence or 0.0)
    if male is None and age is None:
        return None
    return [male if male is not None else float("nan"), age if age is not None else float("nan"),
            conf if conf is not None else 0.0]


@dataclass
class Answers:
    """``got[sid][модель] = {"p": ответ, "f": ответ по отражению}``; ``geometry[sid]`` — размер лица."""

    got: dict[str, dict[str, dict[str, Optional[list[float]]]]] = field(default_factory=dict)
    geometry: dict[str, dict[str, float]] = field(default_factory=dict)


def run_models(items: Sequence[Item], models: dict[str, Any], detector: Any, cache_path: str, *,
               log: Callable[[str], None] = print) -> Answers:
    """Модели на каждом лице, прямо и в отражении; досчитывается только недостающее (кэш JSONL)."""
    from .zoo.base import FaceContext

    ans = Answers()
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                ans.got.setdefault(row["sid"], {}).update(row["res"])
                if row.get("geo"):
                    ans.geometry[row["sid"]] = row["geo"]
    todo = [it for it in items if any(m not in ans.got.get(it.sid, {}) for m in models)]
    if todo:
        log(f"[*] возраст и пол: {len(todo)} лиц × {len(models)} моделей (прямо и в отражении)")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as fh:
        for i, it in enumerate(todo, 1):
            res: dict[str, dict[str, Optional[list[float]]]] = {}
            geo: dict[str, float] = {}
            try:
                bgr = _prepare(it)
                found = detector.detect(bgr)
            except Exception:  # noqa: BLE001 — битая картинка: лицо пропускается
                bgr, found = None, []
            if found:
                h, w = bgr.shape[:2]
                det = min(found, key=lambda d: (d.x + d.w / 2 - w / 2) ** 2 + (d.y + d.h / 2 - h / 2) ** 2)
                geo = {"face_h": float(det.h)}
                if det.landmarks is not None:
                    lm = np.asarray(det.landmarks, dtype=np.float64)
                    geo["inter_eye"] = float(np.hypot(*(lm[1] - lm[0])))
                fbgr, fdet = mirrored(bgr, det)
                ctx, fctx = FaceContext(bgr, det, face_count=1), FaceContext(fbgr, fdet, face_count=1)
                for name, model in models.items():
                    if name in ans.got.get(it.sid, {}):
                        continue
                    out: dict[str, Optional[list[float]]] = {}
                    for tag, c in (("p", ctx), ("f", fctx)):
                        try:
                            out[tag] = answer(model.predict(c))
                        except Exception:  # noqa: BLE001 — одна модель не роняет замер
                            out[tag] = None
                    res[name] = out
            else:
                res = {name: {"p": None, "f": None} for name in models}
            ans.got.setdefault(it.sid, {}).update(res)
            if geo:
                ans.geometry[it.sid] = geo
            fh.write(json.dumps({"sid": it.sid, "res": res, "geo": geo}) + "\n")
            if i % 50 == 0:
                fh.flush()
                log(f"[*] возраст и пол: {i}/{len(todo)}")
    return ans


# --- метрики ---------------------------------------------------------------------------------

def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def value(res: Optional[dict[str, Optional[list[float]]]], variant: str) -> Optional[tuple[float, float]]:
    """(логит «мужчина», возраст) варианта ``p`` (прямо), ``f`` (отражение) или ``pf`` (среднее обоих)."""
    if not res:
        return None
    rows = [res.get(t) for t in (("p", "f") if variant == "pf" else (variant,))]
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    male = [_logit(r[0]) for r in rows if r[0] == r[0]]
    age = [r[1] for r in rows if r[1] == r[1]]
    return (float(np.mean(male)) if male else float("nan"), float(np.mean(age)) if age else float("nan"))


def inside(age: float, interval: tuple[int, int]) -> bool:
    return interval[0] <= age <= interval[1] + 0.999


def to_bin(age: float, interval: tuple[int, int]) -> float:
    lo, hi = interval
    return 0.0 if inside(age, interval) else (lo - age if age < lo else age - hi - 0.999)


def age_metrics(truth: Sequence[Any], pred: Sequence[float]) -> dict[str, Any]:
    """Точный возраст — MAE, медиана, доля в ±5 лет, смещение, MAE по полосам; интервалы — попадание.
    Лица без ответа в ошибку не входят — их доля в ``answered``."""
    known = [(t, p) for t, p in zip(truth, pred, strict=True) if t is not None]
    pairs = [(t, p) for t, p in known if p == p]
    if not pairs:
        return {"n": 0}
    answered = round(len(pairs) / len(known), 4)
    if isinstance(pairs[0][0], tuple):
        d = np.array([to_bin(p, t) for t, p in pairs])
        out = {"n": len(pairs), "inside": round(float(np.mean(d == 0)), 4), "mae_to_bin": round(float(d.mean()), 3)}
        if answered < 1:
            out["answered"] = answered
        return out
    t = np.array([a for a, _ in pairs], dtype=float)
    p = np.array([b for _, b in pairs], dtype=float)
    err = p - t
    out = {"n": len(pairs), **({"answered": answered} if answered < 1 else {}),
           "mae": round(float(np.abs(err).mean()), 3),
           "median_ae": round(float(np.median(np.abs(err))), 3),
           "cs5": round(float(np.mean(np.abs(err) <= 5)), 4), "bias": round(float(err.mean()), 3)}
    bands = {}
    for lo, hi in BANDS:
        m = (t >= lo) & (t <= hi)
        if m.sum() >= 20:
            bands[f"{lo}-{hi}"] = {"n": int(m.sum()), "mae": round(float(np.abs(err[m]).mean()), 2),
                                   "bias": round(float(err[m].mean()), 2)}
    out["bands"] = bands
    # граница «несовершеннолетний / взрослый»: доля верно названных сторон
    minor = t < 18
    if minor.sum() >= 20 and (~minor).sum() >= 20:
        out["minor_adult_balanced"] = round(float((np.mean(p[minor] < 18) + np.mean(p[~minor] >= 18)) / 2), 4)
    return out


def gender_metrics(truth: Sequence[Optional[str]], logits: Sequence[float],
                   ages: Optional[Sequence[Optional[float]]] = None) -> dict[str, Any]:
    """Точность по полу; нет ответа («не определить», NaN) — ошибка: сведение, которое молчит на
    трудных лицах, не должно выглядеть точнее того, что отвечает всегда (``answered`` — доля ответов)."""
    rows = [(t == "male", (lg > 0) == (t == "male") if lg == lg else False, a, lg == lg)
            for t, lg, a in zip(truth, logits, ages or [None] * len(truth), strict=True) if t is not None]
    if not rows:
        return {"n": 0}
    pos = [ok for t, ok, _, _ in rows if t]
    neg = [ok for t, ok, _, _ in rows if not t]
    acc = float(np.mean([ok for _, ok, _, _ in rows]))
    out = {"n": len(rows), "answered": round(float(np.mean([a for _, _, _, a in rows])), 4), "accuracy": round(acc, 4),
           "balanced_accuracy": round(float((np.mean(pos) + np.mean(neg)) / 2), 4) if pos and neg else None}
    if ages is not None:
        bands = {}
        for lo, hi in BANDS:
            sel = [ok for _, ok, a, _ in rows if a is not None and lo <= a <= hi]
            if len(sel) >= 20:
                bands[f"{lo}-{hi}"] = {"n": len(sel), "accuracy": round(float(np.mean(sel)), 4)}
        out["bands"] = bands
    return out


# --- сведение ----------------------------------------------------------------------------------

@dataclass
class AgeRule:
    """Возраст: поправка каждой модели (a·x + b) и сведение поправленных ответов."""

    members: list[str]
    variants: dict[str, str]  # модель → p | f | pf
    calib: dict[str, tuple[float, float]]  # модель → (a, b)
    mode: str  # mean | median | stack
    weights: dict[str, float]
    intercept: float = 0.0

    def apply(self, row: dict[str, Any]) -> float:
        xs, ws = [], []
        for m in self.members:
            v = value(row.get(m), self.variants[m])
            if v is None or v[1] != v[1]:
                continue
            a, b = self.calib.get(m, (1.0, 0.0))
            xs.append(a * v[1] + b)
            ws.append(self.weights.get(m, 1.0))
        if not xs:
            return float("nan")
        if self.mode == "median":
            from .ensemble import weighted_median

            return float(weighted_median(xs, ws))
        if self.mode == "stack" and len(xs) == len(self.members):
            return float(self.intercept + sum(w * x for w, x in zip(ws, xs, strict=True)))
        return float(sum(w * x for w, x in zip(ws, xs, strict=True)) / (sum(ws) or 1.0))

    def as_dict(self) -> dict[str, Any]:
        return {"members": self.members, "variants": self.variants, "mode": self.mode,
                "calibration": {m: [round(a, 5), round(b, 4)] for m, (a, b) in self.calib.items()},
                "weights": {m: round(w, 5) for m, w in self.weights.items()}, "intercept": round(self.intercept, 4)}


@dataclass
class GenderRule:
    """Пол: взвешенная сумма логитов «мужчина» моделей + сдвиг; > 0 — мужчина."""

    members: list[str]
    variants: dict[str, str]
    weights: dict[str, float]
    bias: float = 0.0

    def apply(self, row: dict[str, Any]) -> float:
        total, used = self.bias, 0
        for m in self.members:
            v = value(row.get(m), self.variants[m])
            if v is None or v[0] != v[0]:
                continue
            total += self.weights.get(m, 1.0) * v[0]
            used += 1
        return total if used else float("nan")

    def as_dict(self) -> dict[str, Any]:
        return {"members": self.members, "variants": self.variants,
                "weights": {m: round(w, 5) for m, w in self.weights.items()}, "bias": round(self.bias, 5)}


def _folds(sids: Sequence[str], k: int = 5) -> list[int]:
    return [int(hashlib.sha1(("fold:" + s).encode()).hexdigest()[:8], 16) % k for s in sids]


def _fit_linear(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Поправка возраста: Хьюбер-подобная — МНК, затем повтор без 2 % худших остатков (ошибки разметки)."""
    a, b = np.polyfit(x, y, 1)
    r = np.abs(a * x + b - y)
    keep = r <= np.quantile(r, 0.98)
    a, b = np.polyfit(x[keep], y[keep], 1)
    return float(a), float(b)


def fit_age(rows: Sequence[dict[str, Any]], truth: np.ndarray, members: Sequence[str], variants: dict[str, str],
            mode: str, calibrate: bool) -> AgeRule:
    """Правило возраста по обучающим строкам: поправки (если ``calibrate``), веса по ошибке или МНК."""
    cols = {m: np.array([(value(r.get(m), variants[m]) or (float("nan"),) * 2)[1] for r in rows]) for m in members}
    ok = np.all([np.isfinite(c) for c in cols.values()], axis=0) & np.isfinite(truth)
    calib = {m: (_fit_linear(cols[m][ok], truth[ok]) if calibrate else (1.0, 0.0)) for m in members}
    fixed = {m: calib[m][0] * cols[m] + calib[m][1] for m in members}
    if mode == "stack":
        x = np.column_stack([fixed[m][ok] for m in members] + [np.ones(ok.sum())])
        coef, *_ = np.linalg.lstsq(x, truth[ok], rcond=None)
        coef = np.maximum(coef[:-1], 0.0)  # отрицательный вес — переобучение на коррелированных моделях
        coef = coef / (coef.sum() or 1.0)
        pred = np.column_stack([fixed[m][ok] for m in members]) @ coef
        intercept = float(np.mean(truth[ok] - pred))
        return AgeRule(list(members), dict(variants), calib, "stack", dict(zip(members, coef.tolist(), strict=True)),
                       intercept)
    weights = {m: 1.0 / max(1.0, float(np.mean((fixed[m][ok] - truth[ok]) ** 2))) for m in members}
    s = sum(weights.values())
    return AgeRule(list(members), dict(variants), calib, mode, {m: w / s for m, w in weights.items()})


def fit_gender(rows: Sequence[dict[str, Any]], truth: Sequence[Optional[str]], members: Sequence[str],
               variants: dict[str, str], mode: str) -> GenderRule:
    """Пол: ``vote`` — равные веса; ``logistic`` — логистическая регрессия по логитам моделей."""
    if mode == "vote":
        return GenderRule(list(members), dict(variants), {m: 1.0 / len(members) for m in members})
    x = np.array([[(value(r.get(m), variants[m]) or (float("nan"),) * 2)[0] for m in members] for r in rows])
    y = np.array([1.0 if t == "male" else 0.0 for t in truth])
    ok = np.all(np.isfinite(x), axis=1) & np.array([t is not None for t in truth])
    x, y = np.clip(x[ok], -9, 9), y[ok]
    w, b = np.zeros(len(members)), 0.0
    # балансировка классов и слабая L2 — веса устойчивы на 2000 лицах
    cw = np.where(y > 0, 0.5 / max(y.mean(), 1e-6), 0.5 / max(1 - y.mean(), 1e-6))
    for _ in range(500):
        p = 1 / (1 + np.exp(-(x @ w + b)))
        g = (p - y) * cw
        w -= 0.1 * (x.T @ g / len(y) + 1e-3 * w)
        b -= 0.1 * g.mean()
    return GenderRule(list(members), dict(variants), dict(zip(members, w.tolist(), strict=True)), float(b))


def _cv_age(rows: list[dict[str, Any]], truth: np.ndarray, folds: list[int], **kw: Any) -> float:
    pred = np.full(len(rows), np.nan)
    f = np.array(folds)
    for k in sorted(set(folds)):
        tr = [r for r, fi in zip(rows, folds, strict=True) if fi != k]
        rule = fit_age(tr, truth[f != k], **kw)
        for i in np.where(f == k)[0]:
            pred[i] = rule.apply(rows[i])
    ok = np.isfinite(pred)
    return float(np.mean(np.abs(pred[ok] - truth[ok]))) if ok.any() else float("inf")


def _cv_gender(rows: list[dict[str, Any]], truth: list[Optional[str]], folds: list[int], **kw: Any) -> float:
    logits = [float("nan")] * len(rows)
    for k in sorted(set(folds)):
        idx = [i for i, fi in enumerate(folds) if fi != k]
        rule = fit_gender([rows[i] for i in idx], [truth[i] for i in idx], **kw)
        for i, fi in enumerate(folds):
            if fi == k:
                logits[i] = rule.apply(rows[i])
    return gender_metrics(truth, logits).get("balanced_accuracy") or 0.0


def _subsets(names: Sequence[str]) -> Iterator[tuple[str, ...]]:
    from itertools import combinations

    for k in range(1, len(names) + 1):
        yield from combinations(names, k)


def _guard_scores(rule: Any, guard: Sequence[Item], ans: Answers) -> tuple[Optional[float], Optional[float]]:
    """Правило, подобранное на UTKFace, на половине FairFace: (ошибка до интервала, точность по полу)."""
    if not guard:
        return None, None
    rows = [ans.got[it.sid] for it in guard]
    if isinstance(rule, AgeRule):
        return age_metrics([it.age_bin for it in guard], [rule.apply(r) for r in rows]).get("mae_to_bin"), None
    return None, gender_metrics([it.gender for it in guard], [rule.apply(r) for r in rows]).get("balanced_accuracy")


def search(items: Sequence[Item], ans: Answers, models: Sequence[str], *,
           log: Callable[[str], None] = print) -> dict[str, Any]:
    """Перебор: модели, отражение, поправки, сведение.

    Подбор — на части ``select`` UTKFace (5 слоёв перекрёстной проверки); второй голос — половина
    FairFace (``guard``): итог кандидата — сумма его ошибок на обоих наборах, каждая в долях
    лучшей (так правило не подгоняется под распределение возрастов одного набора).
    """
    sel = [it for it in items if it.split == "select" and it.sid in ans.got]
    guard = [it for it in items if it.split == "guard" and it.sid in ans.got]
    rows = [ans.got[it.sid] for it in sel]
    age = np.array([it.age if it.age is not None else np.nan for it in sel], dtype=float)
    gender = [it.gender for it in sel]
    folds = _folds([it.sid for it in sel])
    # вариант каждой модели (прямо / с отражением) — по её собственной ошибке
    variants, single = {}, {}
    for m in models:
        best = None
        for v in ("p", "pf"):
            pred = [(value(r.get(m), v) or (float("nan"),) * 2) for r in rows]
            am = age_metrics(age.tolist(), [p[1] for p in pred]).get("mae", float("inf"))
            gm = gender_metrics(gender, [p[0] for p in pred]).get("balanced_accuracy") or 0.0
            single[f"{m}/{v}"] = {"age_mae": am, "gender_balanced_accuracy": gm}
            if best is None or am < best[0]:
                best = (am, v)
        variants[m] = best[1]
    log("[*] возраст и пол, модели по отдельности (select): " + "; ".join(
        f"{k}: возраст {v['age_mae']:.2f}, пол {v['gender_balanced_accuracy']:.3f}" for k, v in single.items()))
    age_cands, gender_cands = [], []
    for subset in _subsets(models):
        var = {m: variants[m] for m in subset}
        for mode in (("mean",) if len(subset) == 1 else ("mean", "median", "stack")):
            for calibrate in (False, True):
                mae = _cv_age(rows, age, folds, members=subset, variants=var, mode=mode, calibrate=calibrate)
                age_cands.append({"members": list(subset), "mode": mode, "calibrate": calibrate, "cv_mae": round(mae, 4)})
        for mode in (("vote",) if len(subset) == 1 else ("vote", "logistic")):
            ba = _cv_gender(rows, gender, folds, members=subset, variants=var, mode=mode)
            gender_cands.append({"members": list(subset), "mode": mode, "cv_balanced_accuracy": round(ba, 4)})
    for c in age_cands:
        rule = fit_age(rows, age, members=c["members"], variants={m: variants[m] for m in c["members"]},
                       mode=c["mode"], calibrate=c["calibrate"])
        c["guard_mae_to_bin"] = _guard_scores(rule, guard, ans)[0]
    for c in gender_cands:
        rule = fit_gender(rows, gender, members=c["members"], variants={m: variants[m] for m in c["members"]},
                          mode=c["mode"])
        c["guard_balanced_accuracy"] = _guard_scores(rule, guard, ans)[1]
    best_mae = min(c["cv_mae"] for c in age_cands)
    best_bin = min((c["guard_mae_to_bin"] for c in age_cands if c["guard_mae_to_bin"] is not None), default=None)
    for c in age_cands:
        c["score"] = round(c["cv_mae"] / max(best_mae, 1e-6) + (
            c["guard_mae_to_bin"] / max(best_bin, 1e-6) if best_bin and c["guard_mae_to_bin"] is not None else 1.0), 4)
    best_err = min(1 - c["cv_balanced_accuracy"] for c in gender_cands)
    guard_errs = [1 - c["guard_balanced_accuracy"] for c in gender_cands if c["guard_balanced_accuracy"] is not None]
    best_gerr = min(guard_errs, default=None)
    for c in gender_cands:
        c["score"] = round((1 - c["cv_balanced_accuracy"]) / max(best_err, 1e-4) + (
            (1 - c["guard_balanced_accuracy"]) / max(best_gerr, 1e-4)
            if best_gerr is not None and c["guard_balanced_accuracy"] is not None else 1.0), 4)
    age_cands.sort(key=lambda c: (c["score"], len(c["members"])))
    gender_cands.sort(key=lambda c: (c["score"], len(c["members"])))

    def flips(c: dict[str, Any]) -> int:
        return sum(variants[m] != "p" for m in c["members"])

    # равные в пределах шума лучшему по итогу — самый простой из них
    top = age_cands[0]
    a = min((c for c in age_cands if c["cv_mae"] <= top["cv_mae"] + AGE_TIE and (
        c["guard_mae_to_bin"] is None or top["guard_mae_to_bin"] is None
        or c["guard_mae_to_bin"] <= top["guard_mae_to_bin"] + AGE_TIE)),
        key=lambda c: (len(c["members"]), flips(c), c["mode"] != "mean", c["calibrate"], c["score"]))
    top = gender_cands[0]
    g = min((c for c in gender_cands if c["cv_balanced_accuracy"] >= top["cv_balanced_accuracy"] - GENDER_TIE and (
        c["guard_balanced_accuracy"] is None or top["guard_balanced_accuracy"] is None
        or c["guard_balanced_accuracy"] >= top["guard_balanced_accuracy"] - GENDER_TIE)),
        key=lambda c: (len(c["members"]), flips(c), c["mode"] != "vote", c["score"]))
    age_rule = fit_age(rows, age, members=a["members"], variants={m: variants[m] for m in a["members"]},
                       mode=a["mode"], calibrate=a["calibrate"])
    gender_rule = fit_gender(rows, gender, members=g["members"], variants={m: variants[m] for m in g["members"]},
                             mode=g["mode"])
    log(f"[+] возраст: {' + '.join(a['members'])} ({a['mode']}{', поправки' if a['calibrate'] else ''}) — "
        f"ошибка {a['cv_mae']:.2f} года на UTKFace (перекрёстная проверка), до интервала FairFace "
        f"{a['guard_mae_to_bin']}")
    log(f"[+] пол: {' + '.join(g['members'])} ({g['mode']}) — сбалансированная точность {g['cv_balanced_accuracy']:.4f} "
        f"на UTKFace, {g['guard_balanced_accuracy']} на FairFace")
    return {"faces": len(sel), "guard_faces": len(guard), "variants": variants, "single": single,
            "age_candidates": age_cands[:20], "gender_candidates": gender_cands[:20],
            "age_rule": age_rule, "gender_rule": gender_rule}


def production(row: dict[str, Any], rules: Any = None) -> tuple[float, float]:
    """Как сводил анализ до замера (ensemble.combine по моделям, что в нём были, только прямые ответы):
    (логит «мужчина» — NaN, если ответ «не определить», возраст)."""
    from .ensemble import ModelVote, combine
    from .zoo.base import Prediction

    gv, av = [], []
    for model, res in row.items():
        if model not in BASE_MODELS or not res or not res.get("p"):
            continue
        male, age, conf = res["p"]
        if male == male:
            gv.append(ModelVote(model, "", Prediction("gender", value="male" if male >= 0.5 else "female",
                                                      confidence=max(male, 1 - male),
                                                      scores={"male": male, "female": 1 - male})))
        if age == age:
            av.append(ModelVote(model, "", Prediction("age_estimate", value_num=age, confidence=conf)))
    g = combine("gender", gv, rules) if gv else None
    a = combine("age_estimate", av, rules) if av else None
    lg = float("nan")
    if g is not None and g.value in ("male", "female"):
        conf = min(max(g.confidence, 0.5), 1 - 1e-4)
        lg = _logit(conf) if g.value == "male" else -_logit(conf)
    return lg, (a.value_num if a is not None and a.value_num is not None else float("nan"))


def evaluate(items: Sequence[Item], ans: Answers, models: Sequence[str], variants: dict[str, str],
             age_rule: AgeRule, gender_rule: GenderRule) -> dict[str, Any]:
    """Отложенные части: каждая модель отдельно, сведение как сейчас и выбранное — на одних и тех же лицах."""
    out: dict[str, Any] = {}
    by_source: dict[str, list[Item]] = {}
    for it in items:
        if it.split == "test" and it.sid in ans.got and any((ans.got[it.sid].get(m) or {}).get("p") for m in models):
            by_source.setdefault(it.source, []).append(it)
    for source, its in sorted(by_source.items()):
        rows = [ans.got[it.sid] for it in its]
        truth_age = [it.age if it.age is not None else it.age_bin for it in its]
        ages = [it.age for it in its]
        gtruth = [it.gender for it in its]
        res: dict[str, Any] = {"faces": len(its)}
        cands: dict[str, tuple[list[float], list[float]]] = {}
        for m in models:
            for v in ("p", variants.get(m, "p")):
                vals = [(value(r.get(m), v) or (float("nan"),) * 2) for r in rows]
                cands[f"{m}/{v}"] = ([x[0] for x in vals], [x[1] for x in vals])
        prod = [production(r) for r in rows]
        cands["сейчас"] = ([p[0] for p in prod], [p[1] for p in prod])
        cands["выбрано"] = ([gender_rule.apply(r) for r in rows], [age_rule.apply(r) for r in rows])
        for name, (lg, ag) in cands.items():
            entry = {}
            if any(t is not None for t in truth_age):
                entry["age"] = age_metrics(truth_age, ag)
            if any(t is not None for t in gtruth):
                entry["gender"] = gender_metrics(gtruth, lg, ages if any(a is not None for a in ages) else None)
            res[name] = entry
        out[source] = res
    return out


# --- весь замер ------------------------------------------------------------------------------

# часть → (набор, часть набора, лиц); выбор — только на utk-select, остальное — проверка
PARTS: dict[str, tuple[str, Optional[str], int]] = {
    "utk-select": ("utkface", "select", 2400), "utk-test": ("utkface", "test", 2500),
    "fairface": ("fairface", None, 2500), "cacd": ("cacd", None, 1200), "celeba": ("celeba", None, 1200)}
BASE_MODELS = ("genderage", "fairface", "clip_b16", "clip_b32")
_READERS = {"utkface": utkface_items, "fairface": fairface_items, "cacd": cacd_items, "celeba": celeba_items}


def selection_path() -> str:
    from .agegender import selection_path as path

    return path()


def run(*, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Весь замер: кандидаты на выборочной части, выбор правила, проверка на отложенных частях."""
    import datetime as _dt

    from . import models as weights
    from .config import cache_dir
    from .datasets import dataset_dir, is_ready
    from .pose.benchmark import Detector
    from .zoo import registry
    from .zoo.mivolo import MiVolo

    missing = [d for d in ("utkface", "fairface", "cacd", "celeba") if not is_ready(d)]
    if "utkface" in missing:
        raise RuntimeError("нет набора UTKFace: python -m scraper datasets download utkface fairface cacd celeba")
    base = dict(registry.load(BASE_MODELS, log=log, reuse=True, flip=False).instances)
    mivolo = {f"mivolo@m{m:g}": MiVolo(weights.model_path("mivolo"), margin=m) for m in MIVOLO_MARGINS} \
        if weights.is_available("mivolo") else {}
    detector = Detector(log=log)
    root = os.path.join(cache_dir(), "agegender_bench")
    stem = f"answers@{hashlib.sha1(detector.tag.encode()).hexdigest()[:10]}"
    items: dict[str, list[Item]] = {}
    for part, (dataset, split, limit) in PARTS.items():
        if dataset not in missing:
            items[part] = sample(_READERS[dataset](dataset_dir(dataset)), limit, split)
    for it in items["utk-select"]:
        it.split = "select"
    for it in items.get("fairface", []):  # половина FairFace — второй голос выбора, половина — проверка
        it.split = "guard" if _bucket(it.sid) % 2 == 0 else "test"
    ans = run_models(items["utk-select"], {**base, **mivolo}, detector, os.path.join(root, f"{stem}-utk-select.jsonl"),
                     log=log)
    # поле вокруг рамки для MiVOLO — по её ошибке возраста на выборочной части
    margin = None
    if mivolo:
        sel = items["utk-select"]
        truth = [it.age for it in sel]
        maes = {m: age_metrics(truth, [(value(ans.got.get(it.sid, {}).get(k), "pf") or (0, float("nan")))[1]
                                       for it in sel]).get("mae", float("inf"))
                for m, k in zip(MIVOLO_MARGINS, mivolo, strict=True)}
        margin = min(maes, key=maes.get)
        log("[*] MiVOLO, поле вокруг рамки: " + ", ".join(f"{m:g} → {e:.2f} года" for m, e in maes.items()))
    chosen = {"mivolo": MiVolo(weights.model_path("mivolo"), margin=margin)} if margin is not None else {}
    tested = dict(base)
    if chosen:
        tested[f"mivolo@m{margin:g}"] = chosen["mivolo"]
    for part, its in items.items():
        if part == "utk-select":
            continue
        got = run_models(its, tested, detector, os.path.join(root, f"{stem}-{part}.jsonl"), log=log)
        ans.got.update(got.got)
        ans.geometry.update(got.geometry)
    for row in ans.got.values():  # в правиле MiVOLO — под своим именем в анализе
        if margin is not None and f"mivolo@m{margin:g}" in row:
            row["mivolo"] = row[f"mivolo@m{margin:g}"]
    names = [*BASE_MODELS, *(["mivolo"] if chosen else [])]
    every = [it for its in items.values() for it in its]
    found = search(every, ans, names, log=log)
    tests = evaluate(every, ans, names, found["variants"], found["age_rule"], found["gender_rule"])
    for source, res in tests.items():
        for name in ("сейчас", "выбрано"):
            entry = res.get(name, {})
            a, g = entry.get("age", {}), entry.get("gender", {})
            log(f"[+] {source}, {name}: " + "; ".join(x for x in (
                f"возраст MAE {a['mae']:.2f}" if "mae" in a else f"возраст в интервале {a['inside']:.1%}" if "inside" in a else "",
                f"пол {g['balanced_accuracy']:.2%}" if g.get("balanced_accuracy") else "") if x))
    age_rule, gender_rule = found["age_rule"], found["gender_rule"]
    flip = sorted({m for m in age_rule.members + gender_rule.members
                   if {**age_rule.variants, **gender_rule.variants}.get(m) == "pf"})
    return {
        "version": 1, "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "detector": detector.tag,
        "datasets": {p: {"faces": len(v), "dataset": PARTS[p][0], "part": PARTS[p][1] or "all"} for p, v in items.items()},
        "mivolo": {"margin": margin} if margin is not None else {},
        "flip": flip,
        "age": age_rule.as_dict(), "gender": gender_rule.as_dict(),
        "select": {"faces": found["faces"], "single": found["single"], "age_candidates": found["age_candidates"],
                   "gender_candidates": found["gender_candidates"]},
        "test": tests,
    }


def write_selection(doc: dict[str, Any], path: Optional[str] = None) -> str:
    import yaml

    path = path or selection_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    head = ("# Возраст и пол: правило, выбранное на открытых наборах (UTKFace — выбор; UTKFace-тест,\n"
            "# FairFace, CACD, CelebA — проверка). Пишет `python -m scraper agegender select`.\n")
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(head)
        yaml.safe_dump(json.loads(json.dumps(doc, default=float)), fh, allow_unicode=True, sort_keys=False, width=120)
    os.replace(tmp, path)
    return path
