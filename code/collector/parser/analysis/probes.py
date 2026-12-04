"""Дообучение на ручной разметке: линейные «зонды» поверх эмбеддинга CLIP лица.

Команда ``python -m scraper train`` (и автозапуск в фоне, когда накопились новые
метки) для каждого атрибута с достаточной ручной разметкой:

1. берёт действующие ручные метки (последняя строка лица и атрибута; снятая метка —
   ``value IS NULL`` — и «не определить» не учитываются; отбракованные лица — тоже);
2. считает (и кэширует) признаки лиц — эмбеддинг CLIP-B16 кропа (``probe_features``);
   по желанию добавляет эмбеддинг ArcFace — только если на кросс-проверке это заметно
   лучше;
3. обучает: категории — многоклассовая логистическая регрессия с весами классов,
   числа (возраст, качество) — гребневая регрессия; признаки стандартизуются;
4. проверяет честно: кросс-проверка со стратификацией (k = 5; при малых выборках —
   «по одному»), **по группам**: лица одного человека (компонента личности, ``split``:
   персона и связанные с ней) целиком в обучении или целиком в проверке — иначе зонд
   «узнаёт» человека, а не признак, и точность завышена; вероятности калибруются
   температурой на ответах вне обучения;
   сравнивает с ансамблем моделей на тех же лицах (ансамбль считается без голосов
   самих зондов — иначе зонд сравнивался бы сам с собой);
5. внедряет зонд, только если он лучше ансамбля с запасом и не хуже минимума;
   иначе хранит его как «обучен, не внедрён» с метриками. Все версии остаются в
   ``probe_models``; внедрена не больше одной на атрибут;
6. внедрённый зонд пишет ответы в ``face_attribute_predictions`` как любая модель
   (``probe_clip_b16``, версия = версия зонда) — на лицах из обучения пишется ответ
   кросс-проверки, а не «выученный»: метрики ``compare-models``/``calibrate`` остаются
   честными. Затем ансамбль этих лиц пересчитывается.

Новые лица получают ответы зондов через ``predict_for_faces`` (этап атрибутов) и
``predict_pending`` (фон, порциями, с ограничением по времени). Без LLM: только
линейные модели scikit-learn поверх готовых эмбеддингов.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from ..db.connection import Database
from . import probe_features as pf
from .taxonomy import ATTRIBUTES, UNABLE

PROBE_MODEL = "probe_clip_b16"
PROBE_PREFIX = "probe_"
# какой вес дать зонду в ансамбле (EnsembleRules) там, где он внедрён
PROBE_WEIGHT = 2.0

MIN_PER_CLASS = 8  # примеров класса, чтобы класс учился
MIN_TOTAL = 20  # всего обучающих примеров атрибута
MIN_SCORE = 0.70  # минимум сбалансированной точности (категории) на кросс-проверке
MARGIN = 0.03  # насколько зонд должен быть лучше ансамбля
MIN_WITHIN_TOL = 0.60  # числа: доля ответов в пределах допуска атрибута
NUM_MARGIN = 0.10  # числа: средняя ошибка меньше ансамблевой на 10 % допуска
LOO_BELOW = 30  # меньше примеров — проверка «по одному»
FOLDS = 5
ARCFACE_GAIN = 0.02  # ArcFace добавляется к признакам, только если даёт столько сверху
HYPER = {"C": 1.0, "class_weight": "balanced", "ridge_alpha": 10.0, "standardize": True,
         "temperature": "cv-nll", "min_per_class": MIN_PER_CLASS, "algo": "v2-group-cv"}

# автозапуск (фон анализа): настройки analysis_settings.json, здесь — значения по умолчанию
AUTO_MIN_NEW_LABELS = 30
AUTO_MIN_INTERVAL_MINUTES = 60.0
AUTO_TIME_BUDGET_SECONDS = 600.0
PREDICT_BATCH = 256
RECOMPUTE_BATCH = 500

_TABLES = ("face_clip_embeddings", "probe_models", "probe_runs")


def ensure_tables(db: Database) -> None:
    """Таблицы миграции 012 (на случай, если миграции идут не по порядку номеров)."""
    row = db.query_one(f"SELECT COUNT(*) AS n FROM sqlite_master WHERE type = 'table' "
                       f"AND name IN ({','.join('?' * len(_TABLES))})", _TABLES)
    if row and int(row["n"]) == len(_TABLES):
        return
    from ..analysis_db import _PROBES_SCHEMA

    with db.transaction():
        for statement in _PROBES_SCHEMA:
            db.execute(statement)


# --- ручные метки ------------------------------------------------------------------------


def label_watermark(db: Database) -> int:
    row = db.query_one("SELECT COALESCE(MAX(id), 0) AS n FROM manual_labels")
    return int(row["n"]) if row else 0


def current_labels(db: Database, attributes: Optional[Iterable[str]] = None) -> dict[str, dict[int, str]]:
    """Атрибут → лицо → действующая ручная метка (без снятых, «не определить» и отбраковки)."""
    wanted = set(attributes) if attributes else None
    out: dict[str, dict[int, str]] = {}
    for r in db.query_all(
            "SELECT m.face_id, m.attribute, m.value FROM manual_labels m "
            "JOIN faces f ON f.face_id = m.face_id "
            "WHERE m.superseded_by IS NULL AND m.value IS NOT NULL AND m.value != ? "
            "AND f.reject_reason IS NULL ORDER BY m.id", (UNABLE,)):
        attr = r["attribute"]
        if wanted is not None and attr not in wanted:
            continue
        out.setdefault(attr, {})[int(r["face_id"])] = r["value"]
    return out


def last_done_watermark(db: Database) -> int:
    ensure_tables(db)
    row = db.query_one("SELECT COALESCE(MAX(label_watermark), 0) AS n FROM probe_runs WHERE status = 'done'")
    return int(row["n"]) if row else 0


def new_labels_since(db: Database, watermark: int) -> int:
    """Действующих меток, добавленных после водораздела (id > watermark)."""
    row = db.query_one(
        "SELECT COUNT(*) AS n FROM manual_labels WHERE id > ? AND superseded_by IS NULL "
        "AND value IS NOT NULL", (int(watermark),))
    return int(row["n"]) if row else 0


# --- план: что можно учить -----------------------------------------------------------------


@dataclass
class Plan:
    attribute: str
    kind: str  # categorical | numeric | skip
    labels: dict[int, Any]  # лицо → метка (категории — после слияния редких)
    raw_counts: dict[str, int] = field(default_factory=dict)
    classes: list[str] = field(default_factory=list)  # чему учится зонд
    eligible: bool = False
    reason: str = ""

    @property
    def n(self) -> int:
        return len(self.labels)

    def train_faces(self) -> list[int]:
        if self.kind == "numeric":
            return sorted(self.labels)
        return sorted(f for f, v in self.labels.items() if v in self.classes)


def plan_attribute(attribute: str, labels: dict[int, str], *, min_per_class: int = MIN_PER_CLASS,
                   min_total: int = MIN_TOTAL) -> Plan:
    spec = ATTRIBUTES.get(attribute)
    if spec is None:
        return Plan(attribute, "skip", {}, reason="атрибута нет в таксономии")
    if spec.kind == "numeric":
        values: dict[int, float] = {}
        for face, raw in labels.items():
            try:
                x = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(x):
                values[face] = x
        plan = Plan(attribute, "numeric", values)
        if len(values) < min_total:
            plan.reason = f"меток {len(values)} < {min_total}"
        elif len(set(values.values())) < 2:
            plan.reason = "все метки одинаковые"
        else:
            plan.eligible = True
        return plan
    if spec.kind != "categorical":
        return Plan(attribute, "skip", {}, reason="атрибут без ансамбля (шкала модели)")
    allowed = set(spec.values)
    clean = {f: v for f, v in labels.items() if v in allowed}
    raw = Counter(clean.values())
    mapping = {v: v for v in raw}
    if "other" in allowed:
        # редкие классы — в «другое», если такой класс есть в таксономии
        for v, n in raw.items():
            if n < min_per_class and v != "other":
                mapping[v] = "other"
    mapped = {f: mapping[v] for f, v in clean.items()}
    counts = Counter(mapped.values())
    classes = sorted(c for c, n in counts.items() if n >= min_per_class)
    plan = Plan(attribute, "categorical", mapped, dict(sorted(raw.items())), classes)
    total = sum(counts[c] for c in classes)
    if len(classes) < 2:
        plan.reason = (f"классов с ≥ {min_per_class} метками: {len(classes)} (нужно 2): "
                       + ", ".join(f"{k} {v}" for k, v in sorted(raw.items())))
    elif total < min_total:
        plan.reason = f"обучающих меток {total} < {min_total}"
    else:
        plan.eligible = True
    return plan


def make_plans(db: Database, attributes: Optional[Iterable[str]] = None, **kw: Any) -> list[Plan]:
    labels = current_labels(db, attributes)
    names = sorted(set(labels) | set(attributes or ()))
    return [plan_attribute(a, labels.get(a, {}), **kw) for a in names]


# --- обучение (чистые функции над матрицами) ------------------------------------------------


@dataclass
class Linear:
    """Стандартизация + линейная модель; для категорий — с температурой."""

    kind: str
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray  # (k, d) или (d,)
    intercept: np.ndarray
    classes: list[str] = field(default_factory=list)
    temperature: float = 1.0

    def logits(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.scale
        return Z @ self.coef.T + self.intercept

    def proba(self, X: np.ndarray) -> np.ndarray:
        z = self.logits(X)
        if z.ndim == 1 or z.shape[1] == 1:  # бинарный случай sklearn: одна разделяющая функция
            z = z.reshape(-1)
            z = np.stack([np.zeros_like(z), z], axis=1)
        return softmax(z / self.temperature)

    def predict_num(self, X: np.ndarray) -> np.ndarray:
        return self.logits(X).reshape(-1)

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez(buf, mean=self.mean, scale=self.scale, coef=self.coef, intercept=self.intercept,
                 temperature=np.array([self.temperature]))
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, blob: bytes, kind: str, classes: list[str]) -> "Linear":
        with np.load(io.BytesIO(blob), allow_pickle=False) as data:
            return cls(kind, data["mean"], data["scale"], data["coef"], data["intercept"], list(classes),
                       float(data["temperature"][0]))


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return mean, scale


def fit_linear(kind: str, X: np.ndarray, y: Sequence[Any], classes: Sequence[str] = (),
               hyper: Optional[dict] = None) -> Linear:
    hyper = hyper or HYPER
    mean, scale = _standardize(X)
    Z = (X - mean) / scale
    if kind == "numeric":
        from sklearn.linear_model import Ridge

        reg = Ridge(alpha=float(hyper["ridge_alpha"])).fit(Z, np.asarray(y, float))
        return Linear(kind, mean, scale, np.asarray(reg.coef_, float), np.atleast_1d(float(reg.intercept_)))
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=float(hyper["C"]), class_weight=hyper["class_weight"], max_iter=5000)
    clf.fit(Z, list(y))
    order = [str(c) for c in clf.classes_]
    return Linear(kind, mean, scale, np.asarray(clf.coef_, float), np.asarray(clf.intercept_, float), order)


def folds(y: Sequence[Any], kind: str, seed: int = 0, groups: Optional[Sequence[Any]] = None
          ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Разбиения кросс-проверки. ``groups`` — группа каждого примера (человек): группа целиком в одной части.

    Групп меньше ``LOO_BELOW`` — «по одной группе» (без групп — «по одному»)."""
    n = len(y)
    idx = np.arange(n)
    g = None if groups is None else np.asarray([str(x) for x in groups])
    n_groups = n if g is None else len(set(g.tolist()))
    if n_groups < LOO_BELOW:
        if g is None:
            return [(np.delete(idx, i), np.array([i])) for i in range(n)]
        return [(idx[g != u], idx[g == u]) for u in sorted(set(g.tolist()))]
    if kind == "numeric":
        if g is None:
            from sklearn.model_selection import KFold

            return list(KFold(FOLDS, shuffle=True, random_state=seed).split(np.zeros(n)))
        from sklearn.model_selection import GroupKFold

        return list(GroupKFold(min(FOLDS, n_groups)).split(np.zeros(n), groups=g))
    k = max(2, min(FOLDS, min(Counter(y).values())))
    if g is None:
        from sklearn.model_selection import StratifiedKFold

        return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(n), list(y)))
    import warnings

    from sklearn.model_selection import StratifiedGroupKFold

    with warnings.catch_warnings():  # класс у меньшего числа людей, чем частей, — допустимо
        warnings.simplefilter("ignore", UserWarning)
        return list(StratifiedGroupKFold(min(k, n_groups), shuffle=True, random_state=seed)
                    .split(np.zeros(n), list(y), g))


def fit_temperature(logp: np.ndarray, y_idx: np.ndarray) -> float:
    """Температура по ответам вне обучения: минимум средней кросс-энтропии (сетка)."""
    best_t, best = 1.0, float("inf")
    for t in np.exp(np.linspace(math.log(0.2), math.log(20.0), 80)):
        p = softmax(logp / t)
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))
        if nll < best - 1e-9:
            best_t, best = float(t), nll
    return best_t


def cross_validate(kind: str, X: np.ndarray, y: Sequence[Any], hyper: Optional[dict] = None,
                   groups: Optional[Sequence[Any]] = None) -> dict[str, Any]:
    """Ответы вне обучения для каждого примера. Категории: (лог-вероятности, классы).

    ``groups`` — человек каждого примера: его лица не бывают одновременно в обучении и в проверке."""
    y = list(y)
    splits = folds(y, kind, groups=groups)
    n_groups = len(y) if groups is None else len({str(x) for x in groups})
    if groups is None:
        validation = "loo" if len(y) < LOO_BELOW else f"{len(splits)}-fold"
    else:
        validation = "leave-one-person-out" if n_groups < LOO_BELOW else f"person-{len(splits)}-fold"
    if kind == "numeric":
        oof = np.zeros(len(y))
        for train, test in splits:
            model = fit_linear(kind, X[train], [y[i] for i in train], hyper=hyper)
            oof[test] = model.predict_num(X[test])
        return {"pred": oof, "validation": validation}
    classes = sorted(set(y))
    logp = np.zeros((len(y), len(classes)))
    for train, test in splits:
        y_train = [y[i] for i in train]
        if len(set(y_train)) < 2:  # все лица класса — у одного человека: в этой части учить не на чем
            logp[test] = np.log(1.0 / len(classes))
            continue
        model = fit_linear(kind, X[train], y_train, hyper=hyper)
        p = model.proba(X[test])
        full = np.full((len(test), len(classes)), 1e-12)
        for j, c in enumerate(model.classes):
            full[:, classes.index(c)] = p[:, j]
        logp[test] = np.log(np.clip(full, 1e-12, 1.0))
    y_idx = np.array([classes.index(v) for v in y])
    temperature = fit_temperature(logp, y_idx)
    return {"classes": classes, "proba": softmax(logp / temperature), "temperature": temperature,
            "validation": "stratified-" + validation if "fold" in validation else validation}


def categorical_metrics(truth: Sequence[str], pred: Sequence[Optional[str]]) -> dict[str, Any]:
    """Точность, сбалансированная точность (среднее полноты по классам меток), матрица ошибок.

    Ответ ``None`` / «не определить» — не попал (без ответа автоматически).
    """
    n = len(truth)
    if n == 0:
        return {"n": 0, "accuracy": None, "balanced_accuracy": None, "recall": {}, "confusion": {}, "answered": 0}
    hits = [t == p for t, p in zip(truth, pred, strict=True)]
    recall: dict[str, float] = {}
    confusion: dict[str, dict[str, int]] = {}
    for c in sorted(set(truth)):
        rows = [i for i, t in enumerate(truth) if t == c]
        recall[c] = sum(hits[i] for i in rows) / len(rows)
        confusion[c] = dict(Counter(str(pred[i]) for i in rows))
    return {"n": n, "accuracy": sum(hits) / n, "balanced_accuracy": float(np.mean(list(recall.values()))),
            "recall": recall, "confusion": confusion,
            "answered": sum(1 for p in pred if p is not None and p != UNABLE)}


def numeric_metrics(truth: Sequence[float], pred: Sequence[Optional[float]], tol: float) -> dict[str, Any]:
    pairs = [(t, p) for t, p in zip(truth, pred, strict=True) if p is not None and math.isfinite(p)]
    if not pairs:
        return {"n": len(truth), "mae": None, "within_tol": None, "answered": 0}
    errors = [abs(t - p) for t, p in pairs]
    within = sum(e <= tol for e in errors) / len(truth)  # без ответа — не в допуске
    return {"n": len(truth), "mae": float(np.mean(errors)), "within_tol": within, "answered": len(pairs)}


# --- ансамбль без зондов: с чем сравнивать -------------------------------------------------


def baseline_values(db: Database, attribute: str, face_ids: Iterable[int], rules: Any = None) -> dict[int, Any]:
    """Ответ ансамбля по правилам из базы, но без голосов зондов (значение или число)."""
    from . import multimodel
    from .ensemble import combine

    rules = rules or multimodel.load_rules(db)
    out: dict[int, Any] = {}
    for face in face_ids:
        votes = [v for v in multimodel.load_votes(db, int(face)).get(attribute, [])
                 if not v.model.startswith(PROBE_PREFIX)]
        if not votes:
            continue
        result = combine(attribute, votes, rules)
        if result is None:
            continue
        out[int(face)] = result.value_num if ATTRIBUTES[attribute].kind == "numeric" else result.value
    return out


# --- обучение атрибута -------------------------------------------------------------------


@dataclass
class TrainResult:
    attribute: str
    plan: Plan
    status: str  # deployed | trained | skipped | unchanged | no_features
    reason: str = ""
    version: Optional[str] = None
    metrics: dict[str, Any] = field(default_factory=dict)
    feature_set: str = "clip"
    probe_id: Optional[int] = None


def _features_matrix(faces: Sequence[int], clip: dict[int, Optional[np.ndarray]],
                     arc: Optional[dict[int, np.ndarray]], arc_fill: Optional[np.ndarray] = None) -> np.ndarray:
    rows = []
    for f in faces:
        v = clip[f]
        if arc is not None:
            a = arc.get(f)
            if a is None:
                a = arc_fill if arc_fill is not None else np.zeros(512, np.float32)
            v = np.concatenate([v, a])
        rows.append(v)
    return np.asarray(rows, dtype=np.float64)


def _labels_digest(labels: dict[int, Any]) -> str:
    return hashlib.sha256(json.dumps(sorted((int(f), str(v)) for f, v in labels.items())).encode()).hexdigest()


def probe_version(attribute: str, labels: dict[int, Any], feature_version: str, feature_set: str) -> str:
    """Версия зонда: хэш меток атрибута + модели признаков + набора признаков + гиперпараметров."""
    payload = json.dumps({"attribute": attribute, "labels": _labels_digest(labels), "features": feature_version,
                          "feature_set": feature_set, "hyper": HYPER}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def evaluate_categorical(plan: Plan, X_eval: np.ndarray, eval_faces: list[int], train_mask: np.ndarray,
                         hyper: Optional[dict] = None, groups: Optional[dict[int, Any]] = None
                         ) -> tuple[dict[str, Any], Linear, dict[int, dict[str, float]]]:
    """Кросс-проверка на обучающих лицах; лица редких классов — ответом полной модели.

    Вернуть (метрики, полная модель, лицо → вероятности вне обучения).
    """
    truth = [plan.labels[f] for f in eval_faces]
    train_idx = np.flatnonzero(train_mask)
    y_train = [truth[i] for i in train_idx]
    cv = cross_validate("categorical", X_eval[train_idx], y_train, hyper,
                        groups=None if groups is None else [groups.get(eval_faces[i], eval_faces[i]) for i in train_idx])
    model = fit_linear("categorical", X_eval[train_idx], y_train, hyper=hyper)
    model.temperature = cv["temperature"]
    oof: dict[int, dict[str, float]] = {}
    for k, i in enumerate(train_idx):
        oof[eval_faces[i]] = {c: float(p) for c, p in zip(cv["classes"], cv["proba"][k], strict=True)}
    others = np.flatnonzero(~train_mask)
    if len(others):
        p = model.proba(X_eval[others])
        for k, i in enumerate(others):
            oof[eval_faces[i]] = {c: float(x) for c, x in zip(model.classes, p[k], strict=True)}
    pred = [max(oof[f], key=oof[f].get) for f in eval_faces]
    metrics = categorical_metrics(truth, pred)
    metrics["temperature"] = round(cv["temperature"], 4)
    metrics["validation"] = cv["validation"]
    return metrics, model, oof


def evaluate_numeric(plan: Plan, X: np.ndarray, faces: list[int], tol: float,
                     hyper: Optional[dict] = None, groups: Optional[dict[int, Any]] = None
                     ) -> tuple[dict[str, Any], Linear, dict[int, float]]:
    truth = [float(plan.labels[f]) for f in faces]
    cv = cross_validate("numeric", X, truth, hyper,
                        groups=None if groups is None else [groups.get(f, f) for f in faces])
    model = fit_linear("numeric", X, truth, hyper=hyper)
    oof = {f: float(v) for f, v in zip(faces, cv["pred"], strict=True)}
    metrics = numeric_metrics(truth, [oof[f] for f in faces], tol)
    metrics["validation"] = cv["validation"]
    return metrics, model, oof


def decide(kind: str, probe: dict[str, Any], base: dict[str, Any]) -> tuple[bool, str]:
    """Внедрять ли: лучше ансамбля с запасом и не хуже минимума. Вернуть (да/нет, почему)."""
    if kind == "numeric":
        within, mae = probe.get("within_tol"), probe.get("mae")
        if within is None or mae is None:
            return False, "нет ответов на проверке"
        if within < MIN_WITHIN_TOL:
            return False, f"в допуске {within:.0%} < {MIN_WITHIN_TOL:.0%}"
        bmae = base.get("mae")
        tol = base.get("tolerance") or 10.0
        if bmae is not None and mae > bmae - NUM_MARGIN * tol:
            return False, f"ошибка {mae:.1f} не меньше ансамбля {bmae:.1f} на {NUM_MARGIN * tol:.1f}"
        return True, (f"ошибка {mae:.1f} против {bmae:.1f} у ансамбля" if bmae is not None
                      else f"ошибка {mae:.1f}; у ансамбля ответов нет")
    score = probe.get("balanced_accuracy")
    if score is None:
        return False, "нет ответов на проверке"
    if score < MIN_SCORE:
        return False, f"точность {score:.0%} < минимума {MIN_SCORE:.0%}"
    bscore = base.get("balanced_accuracy")
    if bscore is not None and score < bscore + MARGIN:
        return False, f"не лучше ансамбля: {score:.0%} против {bscore:.0%} (нужно +{MARGIN:.0%})"
    return True, (f"лучше ансамбля: {score:.0%} против {bscore:.0%}" if bscore is not None
                  else f"точность {score:.0%}; у ансамбля ответов нет")


def train_attribute(db: Database, plan: Plan, clip: dict[int, Optional[np.ndarray]], *,
                    feature_version: str, watermark: int, force: bool = False,
                    now: Optional[float] = None, use_arcface: bool = True) -> TrainResult:
    """Обучить, проверить и сохранить зонд одного атрибута (внедрить — если заслужил)."""
    now = now or time.time()
    spec = ATTRIBUTES[plan.attribute]
    faces = sorted(f for f in plan.labels if clip.get(f) is not None)
    lacking = len(plan.labels) - len(faces)
    if plan.kind == "categorical":
        train_mask = np.array([plan.labels[f] in plan.classes for f in faces], bool)
        counts = Counter(plan.labels[f] for f in faces if plan.labels[f] in plan.classes)
        if len(counts) < 2 or min(counts.values()) < MIN_PER_CLASS or int(train_mask.sum()) < MIN_TOTAL:
            return TrainResult(plan.attribute, plan, "no_features",
                               f"без признаков {lacking} лиц: обучающих примеров не хватает")
    else:
        if len(faces) < MIN_TOTAL:
            return TrainResult(plan.attribute, plan, "no_features",
                               f"без признаков {lacking} лиц: меток с признаками {len(faces)} < {MIN_TOTAL}")
    base_raw = baseline_values(db, plan.attribute, faces)
    tol = float(spec.tolerance or 10.0)
    if plan.kind == "categorical":
        base = categorical_metrics([plan.labels[f] for f in faces], [base_raw.get(f) for f in faces])
    else:
        base = numeric_metrics([float(plan.labels[f]) for f in faces], [base_raw.get(f) for f in faces], tol)
        base["tolerance"] = tol
    candidates: dict[str, tuple[dict, Linear, dict, Optional[np.ndarray]]] = {}
    from .split import face_groups

    groups = face_groups(db, faces)  # лицо → компонента личности: один человек — в одной части проверки
    sets = ["clip"]
    arc = pf.arcface(db, faces) if use_arcface else {}
    if use_arcface and arc and all(f in arc for f in faces):
        sets.append("clip+arcface")
    for fs in sets:
        arc_part = arc if fs == "clip+arcface" else None
        X = _features_matrix(faces, clip, arc_part)
        if plan.kind == "categorical":
            metrics, model, oof = evaluate_categorical(plan, X, faces, train_mask, groups=groups)
        else:
            metrics, model, oof = evaluate_numeric(plan, X, faces, tol, groups=groups)
        fill = np.mean([arc[f] for f in faces], axis=0) if arc_part is not None else None
        candidates[fs] = (metrics, model, oof, fill)

    def score(m: dict) -> float:
        if plan.kind == "numeric":
            return -(m.get("mae") or float("inf"))
        return m.get("balanced_accuracy") or 0.0

    chosen = "clip"
    if "clip+arcface" in candidates:
        gain = score(candidates["clip+arcface"][0]) - score(candidates["clip"][0])
        need = ARCFACE_GAIN if plan.kind == "categorical" else ARCFACE_GAIN * tol
        if gain >= need:
            chosen = "clip+arcface"
    metrics, model, oof, fill = candidates[chosen]
    version = probe_version(plan.attribute, plan.labels, feature_version, chosen)
    result = TrainResult(plan.attribute, plan, "trained", version=version, feature_set=chosen)
    existing = db.query_one("SELECT id, deployed, reason FROM probe_models WHERE attribute = ? AND version = ?",
                            (plan.attribute, version))
    if existing is not None and not force:
        result.status = "unchanged"
        result.reason = ("без изменений меток; " + (existing["reason"] or "")).strip("; ")
        result.probe_id = int(existing["id"])
        row = db.query_one("SELECT metrics_json, deployed FROM probe_models WHERE id = ?", (existing["id"],))
        result.metrics = json.loads(row["metrics_json"])
        result.metrics["deployed"] = bool(row["deployed"])
        return result
    deploy, why = decide(plan.kind, metrics, base)
    full = {"probe": metrics, "baseline": base, "feature_set": chosen,
            "alternatives": {fs: c[0] for fs, c in candidates.items() if fs != chosen},
            "train_classes": plan.classes, "raw_counts": plan.raw_counts,
            "faces_without_features": lacking, "hyper": HYPER, "deployed": deploy}
    result.metrics, result.reason = full, why
    weights = model.to_bytes()
    extra = {"oof": {str(f): v for f, v in oof.items()}}
    if fill is not None:
        extra["arc_fill"] = [round(float(x), 6) for x in fill]
    with db.transaction():
        if existing is not None:
            db.execute("DELETE FROM probe_models WHERE id = ?", (existing["id"],))
        # внедрённой остаётся не больше одной версии; свежая проверка не в пользу зонда —
        # прежний тоже снимается (его ответы убирает withdraw)
        db.execute("UPDATE probe_models SET deployed = 0 WHERE attribute = ? AND deployed = 1", (plan.attribute,))
        cur = db.execute(
            "INSERT INTO probe_models (attribute, model_name, version, kind, feature_set, feature_version, "
            "n_labels, classes_json, metrics_json, weights, deployed, reason, trained_at, label_watermark) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (plan.attribute, PROBE_MODEL, version, plan.kind, chosen, feature_version, len(faces),
             json.dumps(model.classes), json.dumps({**full, **extra}, ensure_ascii=False, default=float),
             weights, 1 if deploy else 0, why, now, int(watermark)))
        result.probe_id = int(cur.lastrowid)
    result.status = "deployed" if deploy else "trained"
    return result


# --- внедрённые зонды: ответы лицам ------------------------------------------------------------


@dataclass
class Deployed:
    id: int
    attribute: str
    version: str
    kind: str
    feature_set: str
    feature_version: str
    model: Linear
    oof: dict[int, Any]
    arc_fill: Optional[np.ndarray]
    confidence: float  # для чисел: доля «в допуске» на проверке


def deployed_probes(db: Database) -> list[Deployed]:
    ensure_tables(db)
    out = []
    for r in db.query_all("SELECT * FROM probe_models WHERE deployed = 1 ORDER BY attribute"):
        meta = json.loads(r["metrics_json"])
        classes = json.loads(r["classes_json"] or "[]")
        model = Linear.from_bytes(r["weights"], r["kind"], classes)
        conf = float((meta.get("probe") or {}).get("within_tol") or 0.5)
        fill = np.asarray(meta["arc_fill"], np.float32) if meta.get("arc_fill") else None
        out.append(Deployed(int(r["id"]), r["attribute"], r["version"], r["kind"], r["feature_set"],
                            r["feature_version"], model, {int(k): v for k, v in (meta.get("oof") or {}).items()},
                            fill, conf))
    return out


def _prediction(probe: Deployed, face: int, x: np.ndarray):
    from .zoo.base import Prediction

    spec = ATTRIBUTES[probe.attribute]
    if probe.kind == "numeric":
        value = probe.oof.get(face)
        if value is None:
            value = float(probe.model.predict_num(x[None])[0])
        if spec.value_range:
            value = min(max(value, spec.value_range[0]), spec.value_range[1])
        return Prediction.numeric(probe.attribute, value, probe.confidence)
    scores = probe.oof.get(face)
    if scores is None:
        p = probe.model.proba(x[None])[0]
        scores = {c: float(v) for c, v in zip(probe.model.classes, p, strict=True)}
    return Prediction.categorical(probe.attribute, scores)


def _write(db: Database, probes: Sequence[Deployed], clip: dict[int, Optional[np.ndarray]],
           faces: Sequence[int], now: float) -> int:
    """Записать ответы зондов лицам (одна транзакция снаружи). Вернуть число ответов."""
    from . import multimodel
    from .zoo.base import Prediction

    arc_need = [p for p in probes if p.feature_set == "clip+arcface"]
    arc = pf.arcface(db, faces) if arc_need else {}
    n = 0
    for probe in probes:
        for face in faces:
            vec = clip.get(face)
            if vec is None:
                pred = Prediction(probe.attribute, null_reason="no_features")
            else:
                x = vec
                if probe.feature_set == "clip+arcface":
                    a = arc.get(face)
                    x = np.concatenate([vec, a if a is not None else probe.arc_fill])
                pred = _prediction(probe, face, np.asarray(x, np.float64))
            n += multimodel.store_predictions(db, face, PROBE_MODEL, probe.version, [pred], now)
            # прежние версии зонда этого атрибута у лица — убрать: голосует только действующая
            db.execute("DELETE FROM face_attribute_predictions WHERE face_id = ? AND attribute = ? "
                       "AND model_name = ? AND model_version != ?", (face, probe.attribute, PROBE_MODEL, probe.version))
    return n


def recompute(db: Database, face_ids: Iterable[int], now: Optional[float] = None) -> int:
    """Пересчитать ансамбль (и флаги) лиц порциями — так же, как этап атрибутов."""
    from . import multimodel

    ids = sorted({int(f) for f in face_ids})
    if not ids:
        return 0
    rules = multimodel.load_rules(db)
    now = now or time.time()
    for i in range(0, len(ids), RECOMPUTE_BATCH):
        with db.transaction():
            for face in ids[i:i + RECOMPUTE_BATCH]:
                multimodel.recompute_ensemble(db, face, rules, now)
    return len(ids)


def withdraw(db: Database, attribute: str, now: Optional[float] = None) -> int:
    """Снять ответы зонда атрибута (зонд больше не внедрён) и пересчитать ансамбль этих лиц."""
    faces = [int(r["face_id"]) for r in db.query_all(
        "SELECT DISTINCT face_id FROM face_attribute_predictions WHERE model_name = ? AND attribute = ?",
        (PROBE_MODEL, attribute))]
    if not faces:
        return 0
    with db.transaction():
        db.execute("DELETE FROM face_attribute_predictions WHERE model_name = ? AND attribute = ?",
                   (PROBE_MODEL, attribute))
    return recompute(db, faces, now)


def predict_for_faces(db: Database, face_ids: Iterable[int], *, clip_model: Any = None,
                      images: Optional[dict[str, np.ndarray]] = None,
                      extractor: Any = None, data_dir: Optional[str] = None,
                      now: Optional[float] = None, log: Callable[[str], None] = print) -> int:
    """Ответы внедрённых зондов для этих лиц + пересчёт их ансамбля. Вернуть число ответов.

    Для этапа атрибутов: ``clip_model`` — уже загруженный CLIP-B16 зоопарка,
    ``images`` — уже декодированный кадр (sha256 → BGR), тогда ничего не читается
    с диска и вторая модель не грузится. Нет внедрённых зондов — ничего не делает.
    """
    probes = deployed_probes(db)
    ids = sorted({int(f) for f in face_ids})
    if not probes or not ids:
        return 0
    now = now or time.time()
    version = probes[0].feature_version
    probes = [p for p in probes if p.feature_version == version]
    factory = extractor if extractor is not None else (lambda: pf.ClipFaceFeatures(clip=clip_model)
                                                       if clip_model is not None else pf.default_extractor(log))
    clip, _ = pf.ensure(db, ids, extractor=factory, version=version, data_dir=data_dir, images=images,
                        now=lambda: now, log=log)
    with db.transaction():
        n = _write(db, probes, clip, ids, now)
    recompute(db, ids, now)
    return n


def pending_faces(db: Database, probes: Sequence[Deployed], limit: int) -> list[int]:
    """Годные лица без ответа действующей версии какого-нибудь зонда."""
    out: set[int] = set()
    for p in probes:
        rows = db.query_all(
            "SELECT f.face_id FROM faces f JOIN analysis_images i ON i.sha256 = f.sha256 "
            "WHERE f.reject_reason IS NULL AND i.status != 'rejected' AND NOT EXISTS ("
            "SELECT 1 FROM face_attribute_predictions p WHERE p.face_id = f.face_id AND p.attribute = ? "
            "AND p.model_name = ? AND p.model_version = ?) ORDER BY f.face_id LIMIT ?",
            (p.attribute, PROBE_MODEL, p.version, limit))
        out.update(int(r["face_id"]) for r in rows)
        if len(out) >= limit:
            break
    return sorted(out)[:limit]


def predict_pending(db: Database, *, extractor: Any = None, data_dir: Optional[str] = None,
                    deadline: Optional[float] = None, batch: int = PREDICT_BATCH,
                    now: Callable[[], float] = time.time, log: Callable[[str], None] = print) -> dict[str, int]:
    """Догнать ответы внедрённых зондов на всех годных лицах — порциями, до ``deadline``.

    Возобновляемо: каждая порция — признаки (кэш) и ответы записаны сразу.
    """
    probes = deployed_probes(db)
    stats = {"faces": 0, "predictions": 0, "complete": 1}
    if not probes:
        return stats
    version = probes[0].feature_version
    probes = [p for p in probes if p.feature_version == version]
    factory = extractor if extractor is not None else (lambda: pf.default_extractor(log))
    made: list[Any] = []

    def lazy():
        if not made:
            made.append(factory() if callable(factory) and not hasattr(factory, "encode") else factory)
        return made[0]

    while True:
        if deadline is not None and time.monotonic() >= deadline:
            stats["complete"] = 0
            break
        faces = pending_faces(db, probes, batch)
        if not faces:
            break
        clip, complete = pf.ensure(db, faces, extractor=lazy, version=version, data_dir=data_dir,
                                   deadline=deadline, now=now, log=log)
        ready = [f for f in faces if f in clip]
        if ready:
            stamp = now()
            with db.transaction():
                stats["predictions"] += _write(db, probes, clip, ready, stamp)
            recompute(db, ready, stamp)
            stats["faces"] += len(ready)
        if not complete:
            stats["complete"] = 0
            break
        if not ready:
            break
        if stats["faces"] and stats["faces"] % (batch * 4) == 0:
            log(f"[*] зонды: ответы на {stats['faces']} лицах")
    return stats


# --- обучение целиком ----------------------------------------------------------------------


@dataclass
class TrainReport:
    results: list[TrainResult]
    watermark: int
    new_labels: int
    status: str = "done"  # done | partial | dry-run | skipped
    message: str = ""
    predictions: dict[str, int] = field(default_factory=dict)


def train(db: Database, *, attributes: Optional[Sequence[str]] = None, force: bool = False,
          dry_run: bool = False, min_new: int = 0, extractor: Any = None, data_dir: Optional[str] = None,
          deadline: Optional[float] = None, source: str = "manual", predict: bool = True,
          now: Callable[[], float] = time.time, log: Callable[[str], None] = print) -> TrainReport:
    """Обучить зонды по всем атрибутам с ручной разметкой (или только ``attributes``)."""
    ensure_tables(db)
    watermark = label_watermark(db)
    new = new_labels_since(db, last_done_watermark(db))
    plans = make_plans(db, attributes)
    report = TrainReport([], watermark, new)
    if dry_run:
        report.status = "dry-run"
        report.results = [TrainResult(p.attribute, p, "would_train" if p.eligible else "skipped", p.reason)
                          for p in plans]
        return report
    if min_new and new < min_new and not force:
        report.status = "skipped"
        report.message = f"новых меток {new} < {min_new}: обучение не нужно"
        report.results = [TrainResult(p.attribute, p, "skipped", p.reason) for p in plans]
        return report
    started = now()
    cur = db.execute("INSERT INTO probe_runs (source, started_at, label_watermark, status) VALUES (?, ?, ?, 'running')",
                     (source, started, watermark))
    run_id = int(cur.lastrowid)
    status = "done"
    try:
        eligible = [p for p in plans if p.eligible]
        need = sorted({f for p in eligible for f in p.labels})
        clip: dict[int, Optional[np.ndarray]] = {}
        fversion = pf.feature_version()
        if need:
            factory = extractor if extractor is not None else (lambda: pf.default_extractor(log))
            if extractor is not None and hasattr(extractor, "version"):
                fversion = extractor.version
            log(f"[*] признаки CLIP для {len(need)} размеченных лиц (что уже посчитано — из кэша)")
            clip, complete = pf.ensure(db, need, extractor=factory, version=fversion, data_dir=data_dir,
                                       deadline=deadline, now=now, log=log)
            if not complete:
                status = "partial"
                report.message = "время вышло на подсчёте признаков — продолжу в следующий раз"
        for p in plans:
            if not p.eligible:
                report.results.append(TrainResult(p.attribute, p, "skipped", p.reason))
                continue
            if status == "partial":
                report.results.append(TrainResult(p.attribute, p, "skipped", "признаки ещё считаются"))
                continue
            was = db.query_one("SELECT version FROM probe_models WHERE attribute = ? AND deployed = 1", (p.attribute,))
            result = train_attribute(db, p, clip, feature_version=fversion, watermark=watermark, force=force,
                                     now=now())
            report.results.append(result)
            if result.status == "trained" and was is not None:
                withdraw(db, p.attribute, now())
        if predict and status == "done":
            report.predictions = predict_pending(db, extractor=extractor, data_dir=data_dir, deadline=deadline,
                                                 now=now, log=log)
    except BaseException:
        db.execute("UPDATE probe_runs SET status = 'failed', finished_at = ? WHERE id = ?", (now(), run_id))
        raise
    report.status = status
    summary = {r.attribute: {"status": r.status, "version": r.version, "reason": r.reason}
               for r in report.results if r.status not in ("skipped",)}
    db.execute("UPDATE probe_runs SET status = ?, finished_at = ?, summary_json = ? WHERE id = ?",
               (status, now(), json.dumps({"results": summary, "predictions": report.predictions},
                                          ensure_ascii=False), run_id))
    return report


# --- автозапуск ----------------------------------------------------------------------------


def _settings(cfg: Any = None) -> dict[str, Any]:
    """Настройки автозапуска: поля конфига, иначе ключи analysis_settings.json, иначе по умолчанию."""
    defaults = {"probe_auto": True, "probe_auto_min_new_labels": AUTO_MIN_NEW_LABELS,
                "probe_auto_min_interval_minutes": AUTO_MIN_INTERVAL_MINUTES,
                "probe_auto_time_budget_seconds": AUTO_TIME_BUDGET_SECONDS}
    raw: dict[str, Any] = {}
    try:
        from .config import settings_path

        path = settings_path()
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                raw = data
    except (OSError, ValueError):
        raw = {}
    out = {}
    for key, default in defaults.items():
        value = getattr(cfg, key, None) if cfg is not None else None
        if value is None:
            value = raw.get(key, default)
        try:
            if isinstance(default, bool):
                value = value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")
            else:
                value = type(default)(value)
        except (TypeError, ValueError):
            value = default
        out[key] = value
    return out


def auto_due(db: Database, settings: dict[str, Any], now: float) -> tuple[bool, str]:
    """Пора ли обучать в фоне: включено, хватает новых меток, прошёл интервал."""
    ensure_tables(db)
    if not settings["probe_auto"]:
        return False, "автообучение выключено (probe_auto)"
    new = new_labels_since(db, last_done_watermark(db))
    need = max(1, int(settings["probe_auto_min_new_labels"]))
    if new < need:
        return False, f"новых меток {new} < {need}"
    row = db.query_one("SELECT MAX(started_at) AS t FROM probe_runs")
    if row and row["t"] is not None:
        wait = float(settings["probe_auto_min_interval_minutes"]) * 60.0 - (now - float(row["t"]))
        if wait > 0:
            return False, f"прошлое обучение недавно: ещё {wait / 60:.0f} мин"
    return True, f"новых меток {new}"


def auto_train_if_due(db: Database, cfg: Any = None, *, extractor: Any = None, data_dir: Optional[str] = None,
                      analysis_path: str = "", now: Callable[[], float] = time.time,
                      log: Callable[[str], None] = print) -> Optional[TrainReport]:
    """Фон: обучить, если пора (в пределах бюджета времени); иначе — догнать ответы зондов."""
    from ..activity import log as activity_log

    settings = _settings(cfg)
    budget = float(settings["probe_auto_time_budget_seconds"])
    deadline = time.monotonic() + budget
    due, why = auto_due(db, settings, now())
    if not due:
        stats = predict_pending(db, extractor=extractor, data_dir=data_dir, deadline=deadline, now=now, log=log)
        if stats["faces"]:
            log(f"[*] зонды: ответы на {stats['faces']} новых лицах")
        return None
    lock = acquire_lock(analysis_path)
    if lock is None:
        return None
    try:
        log(f"[*] дообучение на ручной разметке: {why}")
        activity_log("probes_train_start", analysis_path, why)
        report = train(db, extractor=extractor, data_dir=data_dir, deadline=deadline, source="auto",
                       now=now, log=log)
    finally:
        lock.release()
    text = render_summary(report)
    log(f"[+] {text}")
    activity_log("probes_train", analysis_path, text, level="ok" if report.status == "done" else "info")
    return report


def acquire_lock(analysis_path: str):
    """Одно обучение за раз (команда и фон): замок рядом с analysis.sqlite."""
    from ..locks import LockBusy, ProcessLock

    folder = os.path.dirname(os.path.abspath(analysis_path)) if analysis_path else None
    if not folder:
        from .. import config as base_config

        folder = os.path.dirname(os.path.abspath(base_config.analysis_db_path()))
    try:
        return ProcessLock(os.path.join(folder, "run", "probes.lock"), purpose="probes train").acquire()
    except LockBusy:
        return None


# --- отчёт -------------------------------------------------------------------------------

STATUS_TEXT = {"deployed": "да", "trained": "нет", "unchanged": "—", "skipped": "—",
               "no_features": "—", "would_train": "будет обучен"}


def _pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{x * 100:.0f} %"


def result_row(r: TrainResult) -> list[str]:
    plan = r.plan
    if plan.kind == "numeric":
        classes = "число"
    else:
        classes = ", ".join(f"{k} {v}" for k, v in plan.raw_counts.items()) or "—"
    probe = (r.metrics or {}).get("probe") or {}
    base = (r.metrics or {}).get("baseline") or {}
    if plan.kind == "numeric":
        cv = "—" if probe.get("mae") is None else f"±{probe['mae']:.1f} ({_pct(probe.get('within_tol'))})"
        ens = "—" if base.get("mae") is None else f"±{base['mae']:.1f} ({_pct(base.get('within_tol'))})"
    else:
        cv = _pct(probe.get("balanced_accuracy"))
        ens = _pct(base.get("balanced_accuracy"))
    deployed = STATUS_TEXT.get(r.status, r.status)
    if r.status == "unchanged":
        deployed = "да" if (r.metrics or {}).get("deployed") else "нет"
    feats = f" [{r.feature_set}]" if r.version and r.feature_set != "clip" else ""
    return [plan.attribute, str(plan.n), classes, cv, ens, deployed, (r.reason or "") + feats]


def render_table(report: TrainReport) -> str:
    head = ["атрибут", "меток", "классы", "проверка", "ансамбль", "внедрён", "почему"]
    rows = [head] + [result_row(r) for r in report.results]
    widths = [max(len(row[i]) for row in rows) for i in range(len(head) - 1)]
    lines = []
    for k, row in enumerate(rows):
        lines.append("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=False)) + "  " + row[-1])
        if k == 0:
            lines.append("  ".join("-" * w for w in widths) + "  " + "-" * 10)
    return "\n".join(lines)


def render_summary(report: TrainReport) -> str:
    counts = Counter(r.status for r in report.results)
    parts = [f"зонды: внедрено {counts.get('deployed', 0)}, обучено без внедрения {counts.get('trained', 0)}, "
             f"без изменений {counts.get('unchanged', 0)}, пропущено {counts.get('skipped', 0) + counts.get('no_features', 0)}"]
    if report.predictions.get("faces"):
        parts.append(f"ответы на {report.predictions['faces']} лицах")
    if report.message:
        parts.append(report.message)
    return "; ".join(parts)
