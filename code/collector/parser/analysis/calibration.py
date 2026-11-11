"""Сравнение моделей (``compare-models``) и калибровка ансамбля (``calibrate``).

``compare-models`` пишет MODEL_COMPARISON.md: попарное согласие моделей по каждому
атрибуту (доля совпадений, каппа Коэна), для чисел — корреляция и средняя
разница, флаги по причинам; при ручных метках — точность каждой модели и
ансамбля, матрицы ошибок, рекомендуемый порог.

``calibrate`` подбирает веса моделей и пороги по ручным меткам — только для
атрибутов, где меток не меньше ``min_labels`` (по умолчанию 50, у да/нет — 25); остальные
остаются по умолчанию (и это сказано в отчёте). Правила — новая версия в
``ensemble_rules``; ансамбль пересчитывается. Ответы моделей и ручные метки не
меняются никогда.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from typing import Any, Optional

from ..db.connection import Database
from . import multimodel
from .taxonomy import ATTRIBUTES, LOGIC_VERSION, UNABLE, EnsembleRules, public_weights

MIN_LABELS = 50
# да/нет (глаза, пирсинг, татуировка…) — классов два, точность модели видна по меньшему
# числу меток; иначе калибровка не наступала месяцами (план улучшений, этап 1)
MIN_LABELS_BINARY = 25
TARGET_PRECISION = 0.9  # порог ансамбля: при уверенности выше — точность не ниже этого


def min_labels_for(attribute: str, min_labels: int = MIN_LABELS) -> int:
    """Сколько ручных меток нужно атрибуту для калибровки (бинарному — меньше)."""
    spec = ATTRIBUTES.get(attribute)
    if spec is not None and spec.kind == "categorical" and len(spec.values) == 2:
        return min(min_labels, MIN_LABELS_BINARY)
    return min_labels


def _latest_predictions(db: Database) -> dict[tuple[int, str], dict[str, Any]]:
    """(лицо, атрибут) → модель → последняя версия ответа."""
    out: dict[tuple[int, str], dict[str, Any]] = defaultdict(dict)
    for r in db.query_all("SELECT face_id, attribute, model_name, value, value_num, confidence "
                          "FROM face_attribute_predictions ORDER BY computed_at"):
        out[(int(r["face_id"]), r["attribute"])][r["model_name"]] = r
    return out


def _labels(db: Database) -> dict[tuple[int, str], str]:
    return {(int(r["face_id"]), r["attribute"]): r["value"] for r in db.query_all(
        "SELECT face_id, attribute, value FROM manual_labels WHERE superseded_by IS NULL "
        "AND value IS NOT NULL AND value != ?", (UNABLE,))}


def cohen_kappa(a: list[str], b: list[str]) -> Optional[float]:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else None
    return (po - pe) / (1 - pe)


def _pearson(x: list[float], y: list[float]) -> Optional[float]:
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((v - mx) ** 2 for v in x))
    sy = math.sqrt(sum((v - my) ** 2 for v in y))
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / (sx * sy)


def compare_models(db: Database) -> dict[str, Any]:
    preds = _latest_predictions(db)
    labels = _labels(db)
    by_attr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (face, attr), models in preds.items():
        by_attr[attr].append({"face": face, "models": models})
    result: dict[str, Any] = {"attributes": {}, "flags": [], "labels": len(labels)}
    for attr, rows in sorted(by_attr.items()):
        spec = ATTRIBUTES.get(attr)
        if spec is None:
            continue
        models = sorted({m for r in rows for m in r["models"]})
        pairs = []
        for i, ma in enumerate(models):
            for mb in models[i + 1:]:
                if spec.kind == "categorical":
                    a, b = [], []
                    for r in rows:
                        va, vb = r["models"].get(ma), r["models"].get(mb)
                        if va is not None and vb is not None and va["value"] and vb["value"]:
                            a.append(va["value"])
                            b.append(vb["value"])
                    if a:
                        agree = sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
                        pairs.append({"a": ma, "b": mb, "n": len(a), "agreement": agree,
                                      "kappa": cohen_kappa(a, b)})
                else:
                    a, b = [], []
                    for r in rows:
                        va, vb = r["models"].get(ma), r["models"].get(mb)
                        if va is not None and vb is not None and va["value_num"] is not None \
                                and vb["value_num"] is not None:
                            x, y = va["value_num"], vb["value_num"]
                            if spec.magnitude:
                                x, y = abs(x), abs(y)
                            a.append(x)
                            b.append(y)
                    if a:
                        mae = sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)
                        pairs.append({"a": ma, "b": mb, "n": len(a), "mae": mae, "corr": _pearson(a, b)})
        entry: dict[str, Any] = {"kind": spec.kind, "models": models, "pairs": pairs,
                                 "faces": len(rows), "single_model": len(models) == 1}
        if spec.kind == "categorical":
            entry["accuracy"] = _accuracy(db, attr, rows, labels)
        result["attributes"][attr] = entry
    result["flags"] = [dict(r) for r in db.query_all(
        "SELECT attribute_or_check, reason, status, COUNT(*) AS n FROM review_flags "
        "GROUP BY 1, 2, 3 ORDER BY 4 DESC")]
    return result


def _accuracy(db: Database, attr: str, rows: list[dict[str, Any]],
              labels: dict[tuple[int, str], str]) -> dict[str, Any]:
    labeled = [(r, labels[(r["face"], attr)]) for r in rows if (r["face"], attr) in labels]
    if not labeled:
        return {"labels": 0}
    per_model: dict[str, list[bool]] = defaultdict(list)
    for r, truth in labeled:
        for m, p in r["models"].items():
            if p["value"]:
                per_model[m].append(p["value"] == truth)
    ensemble = {int(e["face_id"]): e for e in db.query_all(
        "SELECT face_id, value, confidence FROM face_attribute_ensemble WHERE attribute = ?", (attr,))}
    confusion: dict[str, Counter] = defaultdict(Counter)
    scored: list[tuple[float, bool]] = []
    for r, truth in labeled:
        e = ensemble.get(r["face"])
        if e is None:
            continue
        confusion[truth][e["value"]] += 1
        if e["value"] != UNABLE:
            scored.append((float(e["confidence"] or 0), e["value"] == truth))
    ens_ok = [ok for _, ok in scored]
    return {
        "labels": len(labeled),
        "models": {m: {"n": len(v), "accuracy": sum(v) / len(v)} for m, v in per_model.items()},
        "ensemble": {"n": len(ens_ok), "accuracy": (sum(ens_ok) / len(ens_ok)) if ens_ok else None,
                     "unable": sum(1 for r, _ in labeled if ensemble.get(r["face"], {}) and
                                   ensemble[r["face"]]["value"] == UNABLE)},
        "confusion": {t: dict(c) for t, c in confusion.items()},
        "recommended_threshold": _threshold(scored),
    }


def _threshold(scored: list[tuple[float, bool]]) -> Optional[float]:
    """Наименьшая уверенность, выше которой точность ансамбля ≥ TARGET_PRECISION."""
    if len(scored) < 10:
        return None
    for t in [x / 100 for x in range(30, 96, 5)]:
        above = [ok for c, ok in scored if c >= t]
        if len(above) >= 5 and sum(above) / len(above) >= TARGET_PRECISION:
            return t
    return None


def render_markdown(report: dict[str, Any], *, generated: Optional[str] = None) -> str:
    fmt = lambda v, d=2: "—" if v is None else f"{v:.{d}f}"  # noqa: E731
    lines = ["# MODEL_COMPARISON — сравнение моделей анализа лиц", "",
             f"_Сгенерировано: {generated or time.strftime('%Y-%m-%d %H:%M')}; "
             f"ручных меток: {report['labels']}. Команда: `python -m scraper compare-models`._", ""]
    for attr, e in report["attributes"].items():
        single = " **(одна модель)**" if e["single_model"] else ""
        lines += [f"## {attr}{single}", "", f"Лиц: {e['faces']}; модели: {', '.join(e['models'])}.", ""]
        if e["pairs"]:
            if e["kind"] == "categorical":
                lines += ["| модель A | модель B | лиц | совпадение | каппа Коэна |", "|---|---|---:|---:|---:|"]
                lines += [f"| {p['a']} | {p['b']} | {p['n']} | {fmt(p['agreement'])} | {fmt(p['kappa'])} |"
                          for p in e["pairs"]]
            else:
                lines += ["| модель A | модель B | лиц | средняя разница | корреляция |", "|---|---|---:|---:|---:|"]
                lines += [f"| {p['a']} | {p['b']} | {p['n']} | {fmt(p['mae'], 1)} | {fmt(p['corr'])} |"
                          for p in e["pairs"]]
            lines.append("")
        acc = e.get("accuracy") or {}
        if acc.get("labels"):
            lines += [f"Точность против ручных меток ({acc['labels']}):", "",
                      "| модель | меток | точность |", "|---|---:|---:|"]
            lines += [f"| {m} | {v['n']} | {fmt(v['accuracy'])} |" for m, v in sorted(acc["models"].items())]
            ens = acc["ensemble"]
            lines += [f"| **ансамбль** | {ens['n']} | {fmt(ens['accuracy'])} |", "",
                      f"Ансамбль ответил «не определить» на {ens['unable']}; рекомендуемый порог: "
                      f"{fmt(acc['recommended_threshold'])}.", ""]
            if acc["confusion"]:
                cols = sorted({v for c in acc["confusion"].values() for v in c})
                lines += ["Матрица ошибок (строки — ручная метка, столбцы — ансамбль):", "",
                          "| | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
                lines += [f"| {t} | " + " | ".join(str(c.get(v, 0)) for v in cols) + " |"
                          for t, c in sorted(acc["confusion"].items())]
                lines.append("")
    lines += ["## Флаги ручной проверки", "", "| проверка | причина | статус | сколько |", "|---|---|---|---:|"]
    lines += [f"| {f['attribute_or_check']} | {f['reason']} | {f['status']} | {f['n']} |" for f in report["flags"]]
    return "\n".join(lines) + "\n"


RECOMPUTE_BATCH = 500  # лиц на транзакцию: сайт и анализ не ждут весь пересчёт


def _numeric_labels(db: Database, attr: str) -> dict[int, float]:
    out = {}
    for r in db.query_all("SELECT face_id, value FROM manual_labels WHERE attribute = ? "
                          "AND superseded_by IS NULL AND value IS NOT NULL AND value != ?", (attr, UNABLE)):
        try:
            out[int(r["face_id"])] = float(r["value"])
        except (TypeError, ValueError):
            continue
    return out


def _numeric_weights(db: Database, attr: str, preds: dict, min_labels: int) -> tuple[int, dict[str, float]]:
    """Числа (возраст, качество): вес модели по средней ошибке против ручных меток.

    Ошибка в половину допуска атрибута — вес 1; вдвое меньше — 2; равна допуску — 0.5.
    """
    labels = _numeric_labels(db, attr)
    spec = ATTRIBUTES[attr]
    errors: dict[str, list[float]] = defaultdict(list)
    for face, truth in labels.items():
        for m, p in preds.get((face, attr), {}).items():
            if p["value_num"] is not None:
                errors[m].append(abs(float(p["value_num"]) - truth))
    weights = {}
    tol = spec.tolerance or 10.0
    for m, errs in errors.items():
        if len(errs) >= max(1, min_labels // 2):
            mae = sum(errs) / len(errs)
            weights[m] = round(min(2.0, max(0.05, tol / (2 * max(mae, 1e-6)))), 3)
    return len(labels), weights


def calibrate(db: Database, *, min_labels: int = MIN_LABELS, now: Optional[float] = None,
              source: str = "calibrate") -> dict[str, Any]:
    """Веса и пороги по ручным меткам → новая версия правил; ансамбль пересчитан.

    ``source`` — ``calibrate`` (команда) или ``auto`` (автокалибровка); пишется в
    ``ensemble_rules`` вместе с числом меток на момент калибровки.
    """
    now = now or time.time()
    report = compare_models(db)
    base = multimodel.load_rules(db)
    rules = EnsembleRules.from_dict(base.to_dict())
    calibrated, skipped = {}, {}
    preds = None
    for attr, e in report["attributes"].items():
        if e["kind"] == "numeric":
            if preds is None:
                preds = _latest_predictions(db)
            n, weights = _numeric_weights(db, attr, preds, min_labels)
            if n < min_labels:
                if n:
                    skipped[attr] = f"меток {n} < {min_labels}: правила по умолчанию"
                continue
            if weights:
                rules.attribute_weights[attr] = weights
                calibrated[attr] = {"labels": n, "weights": weights, "threshold": None}
            continue
        acc = e.get("accuracy") or {}
        n = acc.get("labels", 0)
        if e["kind"] != "categorical":
            continue
        need = min_labels_for(attr, min_labels)
        if n < need:
            if n:
                skipped[attr] = f"меток {n} < {need}: правила по умолчанию"
            continue
        weights = {}
        for m, v in acc["models"].items():
            if v["n"] >= need // 2:
                # точность → вес: 0.5 и ниже почти не голосует, 1.0 — двойной вес
                weights[m] = round(max(0.05, (v["accuracy"] - 0.5) * 4), 3)
        if weights:
            rules.attribute_weights[attr] = weights
        if acc.get("recommended_threshold") is not None:
            rules.thresholds[attr] = acc["recommended_threshold"]
        calibrated[attr] = {"labels": n, "weights": weights, "threshold": rules.thresholds.get(attr)}
    if not calibrated:
        return {"calibrated": {}, "skipped": skipped, "rule_version": base.version,
                "message": f"нет атрибутов с ≥ {min_labels} ручными метками — правила не менялись"}
    prefix = "auto" if source == "auto" else "calibrated"
    rules.version = f"{prefix}-{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}"
    rules.version += f"+{LOGIC_VERSION}"  # версия логики кода — в имени правил
    from . import agegender, demographics

    for tag in (public_weights()[0], agegender.tag(), demographics.tag()):
        if tag:
            rules.version += f"+{tag}"  # веса по открытым наборам и правило возраста/пола — как в load_rules
    labels_now = db.query_one("SELECT COUNT(*) AS n FROM manual_labels WHERE superseded_by IS NULL "
                              "AND value IS NOT NULL")
    with db.transaction():
        db.execute("INSERT OR REPLACE INTO ensemble_rules (rule_version, rules_json, source, created_at, "
                   "labels_at) VALUES (?, ?, ?, ?, ?)",
                   (rules.version, json.dumps(rules.to_dict()), source, now,
                    int(labels_now["n"]) if labels_now else 0))
    recomputed = finish_recompute(db, rules=rules, now=now)
    return {"calibrated": calibrated, "skipped": skipped, "rule_version": rules.version,
            "faces_recomputed": recomputed, "source": source}


def stale_ensemble_faces(db: Database, version: str, limit: Optional[int] = None) -> list[int]:
    """Лица, чей ансамбль посчитан не по этой версии правил (общий выбор пересчёта и проверки полноты)."""
    sql = "SELECT DISTINCT face_id FROM face_attribute_ensemble WHERE rule_version != ?"
    params: tuple = (version,)
    if limit is not None:
        sql, params = sql + " LIMIT ?", (version, int(limit))
    return [int(r["face_id"]) for r in db.query_all(sql, params)]


def finish_recompute(db: Database, *, rules: Optional[EnsembleRules] = None,
                     now: Optional[float] = None) -> int:
    """Пересчитать ансамбль лиц, посчитанных не по последней версии правил.

    Версия меняется после калибровки и при смене логики сведения в коде
    (``EnsembleRules.version``). Порциями по ``RECOMPUTE_BATCH`` лиц: обрыв посреди —
    следующий вызов доделает.
    """
    if rules is None:
        # без сохранённых правил — правила по умолчанию текущей версии кода
        rules = multimodel.load_rules(db)
    now = now or time.time()
    with db.transaction():
        # флаги отбракованных лиц (ложные, мелкие, дубли) — решать по ним нечего
        multimodel.close_rejected_flags(db, now)
    total = 0
    while True:
        faces = stale_ensemble_faces(db, rules.version, RECOMPUTE_BATCH)
        if not faces:
            return total
        shas = {r["sha256"] for r in db.query_all(
            f"SELECT DISTINCT sha256 FROM faces WHERE face_id IN ({','.join('?' * len(faces))})", faces)}
        with db.transaction():
            for face_id in faces:
                multimodel.recompute_ensemble(db, face_id, rules, now)
                # атрибуты без ответов моделей (устаревшие строки) — пометить версией, чтобы не крутиться
                db.execute("UPDATE face_attribute_ensemble SET rule_version = ? WHERE face_id = ?",
                           (rules.version, face_id))
            # правила флагов детекции тоже из кода: пересчитать по сохранённым рамкам
            for sha in sorted(shas):
                multimodel.recompute_detection_flags(db, sha, now)
        total += len(faces)
