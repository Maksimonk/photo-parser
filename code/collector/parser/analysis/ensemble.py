"""Ансамбль: свести ответы моделей по одному атрибуту и решить, нужен ли человек.

Категориальный атрибут — взвешенное голосование по вероятностям моделей:
уверенность ансамбля = итоговая вероятность победителя, согласие
(``agreement``) = доля веса моделей, чей собственный ответ совпал с победителем.
«Грубые» модели (ключ ``~none``: «что угодно, кроме none») сравниваются на
уровне «none / не none», а их масса делится между классами по мнению «тонких».

Флаг ручной проверки (``FlagSpec``) ставится, когда:

* две модели уверены (≥ ``confident``) в разных ответах — ``models_disagree``;
  обе ≥ ``strong`` — сильный конфликт: значение ``unable_to_identify``;
* согласие ниже ``min_agreement`` — ``low_agreement``;
* модель одна, атрибут влияет на «паспортность»/релевантность, а её уверенность
  ниже порога — ``single_model_low_conf``;
* у чисел разброс моделей больше допуска — ``numeric_spread``; при трёх мнениях и
  больше итог — взвешенная медиана, а разброс считается без одного самого далёкого
  (одиночный выброс против согласного большинства флага не даёт).

Модуль без БД и без моделей — чистые функции (тесты в test_ensemble.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .taxonomy import ATTRIBUTES, UNABLE, EnsembleRules
from .zoo.attributes import COARSE_NOT_NONE
from .zoo.base import Prediction


@dataclass
class ModelVote:
    model: str
    version: str
    prediction: Prediction


@dataclass
class FlagSpec:
    reason: str
    severity: float
    text: str


@dataclass
class EnsembleResult:
    attribute: str
    value: Optional[str] = None
    value_num: Optional[float] = None
    confidence: float = 0.0
    agreement: float = 0.0
    n_models: int = 0
    contributing: list[dict] = field(default_factory=list)
    flags: list[FlagSpec] = field(default_factory=list)


def _coarse(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return "none" if value == "none" else COARSE_NOT_NONE


def _verdict(pred: Prediction, coarse: bool) -> tuple[Optional[str], float]:
    """Собственный ответ модели и его вероятность (на грубом уровне, если надо)."""
    if not pred.scores:
        return pred.value, pred.confidence
    if not coarse:
        best = max(pred.scores, key=pred.scores.get)
        return best, pred.scores[best]
    p_none = pred.scores.get("none", 0.0)
    rest = 1.0 - p_none
    return ("none", p_none) if p_none >= rest else (COARSE_NOT_NONE, rest)


def _fmt(model: str, value: Optional[str], conf: float) -> str:
    return f"{model}: {value if value != COARSE_NOT_NONE else 'есть (тип не различает)'} {conf:.2f}"


def combine_categorical(attribute: str, votes: Sequence[ModelVote],
                        rules: Optional[EnsembleRules] = None) -> EnsembleResult:
    rules = rules or EnsembleRules()
    spec = ATTRIBUTES[attribute]
    result = EnsembleResult(attribute)
    valid = [v for v in votes if v.prediction.value is not None and v.prediction.scores]
    result.contributing = [
        {"model": v.model, "version": v.version, "value": v.prediction.value,
         "confidence": round(v.prediction.confidence, 4), "null_reason": v.prediction.null_reason}
        for v in votes
    ]
    result.n_models = len(valid)
    if not valid:
        result.value = UNABLE if spec.has_unable else None
        return result
    classes = list(spec.values)
    fine = [v for v in valid if COARSE_NOT_NONE not in v.prediction.scores]
    # распределение «тонких» моделей по классам, кроме none — для разноса массы ~none
    cond = {c: 0.0 for c in classes if c != "none"}
    for v in fine:
        for c in cond:
            cond[c] += v.prediction.scores.get(c, 0.0)
    total_cond = sum(cond.values())
    cond = ({c: x / total_cond for c, x in cond.items()} if total_cond > 0
            else {c: 1.0 / max(1, len(cond)) for c in cond})
    combined = {c: 0.0 for c in classes}
    weight_sum = 0.0
    for v in valid:
        w = rules.weight(attribute, v.model)
        if w <= 0:
            continue
        weight_sum += w
        scores = v.prediction.scores
        for c in classes:
            combined[c] += w * scores.get(c, 0.0)
        mass = scores.get(COARSE_NOT_NONE, 0.0)
        for c, share in cond.items():
            combined[c] += w * mass * share
    if weight_sum <= 0:
        result.value = UNABLE if spec.has_unable else None
        return result
    total = sum(combined.values()) or 1.0
    combined = {c: x / total for c, x in combined.items()}
    winner = max(combined, key=combined.get)
    result.confidence = combined[winner]
    any_coarse = len(fine) < len(valid)

    verdicts = [(v, *_verdict(v.prediction, any_coarse)) for v in valid]
    target = _coarse(winner) if any_coarse else winner
    agree_w = sum(rules.weight(attribute, v.model) for v, val, _ in verdicts if val == target)
    result.agreement = agree_w / weight_sum

    strong = moderate = None
    for i in range(len(verdicts)):
        for j in range(i + 1, len(verdicts)):
            (va, a_val, a_p), (vb, b_val, b_p) = verdicts[i], verdicts[j]
            if a_val == b_val or min(a_p, b_p) < rules.confident:
                continue
            pair = (va, a_val, a_p, vb, b_val, b_p)
            if min(a_p, b_p) >= rules.strong:
                strong = strong or pair
            else:
                moderate = moderate or pair
    result.value = winner
    conflict = strong or moderate
    if conflict:
        va, a_val, a_p, vb, b_val, b_p = conflict
        severity = min(1.0, 0.5 + (min(a_p, b_p) - rules.confident) / (1 - rules.confident) * 0.5)
        # одиночное возражение против согласного большинства — ниже в очереди, чем спор 1:1
        severity *= min(1.0, 1.34 - result.agreement)
        result.flags.append(FlagSpec(
            "models_disagree", round(severity, 3),
            f"{_fmt(va.model, a_val, a_p)}; {_fmt(vb.model, b_val, b_p)}"))
        if strong and spec.has_unable:
            result.value = UNABLE
    elif len(valid) >= 2 and result.agreement < rules.min_agreement:
        result.flags.append(FlagSpec(
            "low_agreement", round(1.0 - result.agreement, 3),
            "; ".join(_fmt(v.model, val, p) for v, val, p in verdicts)))
    threshold = rules.threshold(attribute)
    if result.value != UNABLE and result.confidence < threshold and spec.has_unable:
        result.value = UNABLE
    if len(valid) == 1 and spec.critical and result.confidence < threshold:
        v, val, p = verdicts[0]
        result.flags.append(FlagSpec(
            "single_model_low_conf", round(min(1.0, threshold - result.confidence + 0.3), 3),
            f"только {_fmt(v.model, val, p)} < порога {threshold:.2f}"))
    return result


def combine_numeric(attribute: str, votes: Sequence[ModelVote],
                    rules: Optional[EnsembleRules] = None) -> EnsembleResult:
    rules = rules or EnsembleRules()
    spec = ATTRIBUTES[attribute]
    result = EnsembleResult(attribute)
    result.contributing = [
        {"model": v.model, "version": v.version, "value_num": v.prediction.value_num,
         "confidence": round(v.prediction.confidence, 4), "null_reason": v.prediction.null_reason}
        for v in votes
    ]
    valid = [v for v in votes if v.prediction.value_num is not None
             and math.isfinite(v.prediction.value_num)]
    result.n_models = len(valid)
    if not valid:
        return result
    values = [abs(v.prediction.value_num) if spec.magnitude else v.prediction.value_num for v in valid]
    weights = [rules.weight(attribute, v.model) * max(0.05, v.prediction.confidence) for v in valid]
    wsum = sum(weights) or 1.0
    if len(valid) >= 3:
        # три мнения и больше — взвешенная медиана: одна модель-выброс (genderage
        # «старит» старые фото на 20+ лет) не тянет итог за собой
        result.value_num = weighted_median(values, weights)
    else:
        result.value_num = sum(w * x for w, x in zip(weights, values, strict=True)) / wsum
    result.confidence = min(1.0, sum(weights) / max(1.0, len(valid)))
    tol = spec.tolerance
    # разброс — по «ядру»: при трёх и более мнениях без самого далёкого от итога.
    # Один несогласный против согласного большинства — не повод звать человека
    # (иначе флаг стоял на 31 лице из 32: живая проверка, DECISIONS D-024)
    core = list(zip(valid, values, strict=True))
    outlier = None
    if len(core) >= 3:
        outlier = max(core, key=lambda vx: abs(vx[1] - result.value_num))
        core = [vx for vx in core if vx is not outlier]
    core_values = [x for _, x in core]
    spread = max(core_values) - min(core_values)
    result.agreement = 1.0 if not tol else max(0.0, 1.0 - spread / (2 * tol))
    if tol and len(core) >= 2 and spread > tol:
        parts = "; ".join(f"{v.model}: {x:.1f}" for v, x in zip(valid, values, strict=True))
        result.flags.append(FlagSpec("numeric_spread", round(min(1.0, 0.5 + (spread - tol) / (2 * tol)), 3),
                                     f"разброс {spread:.1f} > допуска {tol:g} ({parts})"))
    return result


def weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    """Взвешенная медиана; на ровной половине — среднее двух соседних значений."""
    pairs = sorted(zip(values, weights, strict=True))
    total = sum(w for _, w in pairs)
    acc = 0.0
    for i, (x, w) in enumerate(pairs):
        acc += w
        if acc > total / 2 + 1e-12:
            return float(x)
        if abs(acc - total / 2) <= 1e-12:
            return float((x + pairs[i + 1][0]) / 2)
    return float(pairs[-1][0])


def combine(attribute: str, votes: Sequence[ModelVote],
            rules: Optional[EnsembleRules] = None) -> Optional[EnsembleResult]:
    kind = ATTRIBUTES[attribute].kind
    if kind == "categorical":
        return combine_categorical(attribute, votes, rules)
    if kind == "numeric":
        return combine_numeric(attribute, votes, rules)
    return None  # per_model — только ответы моделей
