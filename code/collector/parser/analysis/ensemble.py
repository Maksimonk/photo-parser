"""Ансамбль: свести ответы моделей по одному атрибуту и решить, нужен ли человек.

Категориальный атрибут — взвешенное голосование по вероятностям. Голосует не каждая
модель, а «голос» (``Voter``): похожие модели одной семьи (``EnsembleRules.families``:
два CLIP, два разбора лица) сводятся в один голос — их вероятности усредняются с
весами моделей. Уверенность ансамбля = итоговая вероятность победителя, согласие
(``agreement``) = доля веса голосов, чей собственный ответ совпал с победителем.
«Грубые» модели (ключ ``~none``: «что угодно, кроме none»; ``~neutral`` — «не
нейтральное») сравниваются на уровне «база / не база», а их масса делится между
классами по мнению «тонких».

До голосования (``FaceGeometry``): на лице мельче ``min_inter_eye`` атрибута и при
повороте больше ``max_abs_yaw`` ответ модели заменяется «не смогла» (``too_small`` /
``pose``) — мелкое лицо не голосует шумом. Модель, вытесненная «старшей»
(``SUPERSEDED_BY``: поза по 5 точкам при 3D-модели), не голосует.

Флаг ручной проверки (``FlagSpec``) ставится, когда:

* два голоса уверены (≥ ``confident``) в разных ответах — ``models_disagree``;
  оба ≥ ``strong`` — сильный конфликт: значение ``unable_to_identify``;
* согласие ниже ``min_agreement`` — ``low_agreement``;
* голос один, атрибут влияет на «паспортность»/релевантность, а уверенность
  ниже порога — ``single_model_low_conf``;
* у чисел разброс голосов больше допуска — ``numeric_spread``; при трёх мнениях и
  больше итог — взвешенная медиана, а разброс считается без одного самого далёкого
  (одиночный выброс против согласного большинства флага не даёт).

Голос с весом ниже ``ADVISORY_WEIGHT`` — совещательный: в итог входит, спора не
поднимает. Некритичный атрибут, который в итоге «не определить», флага не даёт:
человеку нечего решать там, где и модели, и правила согласны «не знаем».

Модуль без БД и без моделей — чистые функции (тесты в test_ensemble.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .taxonomy import ADVISORY_WEIGHT, ATTRIBUTES, UNABLE, EnsembleRules
from .zoo.attributes import COARSE_NOT_NONE
from .zoo.base import Prediction

NULL_TOO_SMALL = "too_small"
NULL_POSE = "pose"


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
class FaceGeometry:
    """Что известно о лице до голосования: размер (px между глазами) и поворот (градусы)."""

    inter_eye: Optional[float] = None
    yaw: Optional[float] = None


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


@dataclass
class Voter:
    """Один голос: модель или семья похожих моделей."""

    name: str
    members: list[str]
    weight: float
    scores: dict[str, float] = field(default_factory=dict)
    value_num: Optional[float] = None

    @property
    def label(self) -> str:
        if len(self.members) == 1:
            return self.members[0]
        return f"{self.name} ({'+'.join(self.members)})"


def gate(attribute: str, votes: Sequence[ModelVote], geometry: Optional[FaceGeometry]) -> list[ModelVote]:
    """Ответы моделей, которым на этом лице голосовать нельзя, — в «не смогла»."""
    spec = ATTRIBUTES[attribute]
    if geometry is None:
        return list(votes)
    reason = None
    if spec.min_inter_eye and geometry.inter_eye is not None and geometry.inter_eye < spec.min_inter_eye:
        reason = NULL_TOO_SMALL
    elif spec.max_abs_yaw and geometry.yaw is not None and abs(geometry.yaw) > spec.max_abs_yaw:
        reason = NULL_POSE
    if reason is None:
        return list(votes)
    return [ModelVote(v.model, v.version, Prediction(attribute, null_reason=reason)) for v in votes]


def _coarse_base(scores: dict[str, float]) -> Optional[str]:
    for key in scores:
        if key.startswith("~"):
            return key[1:]
    return None


def _coarse(value: Optional[str], base: str) -> Optional[str]:
    if value is None:
        return None
    return base if value == base else f"~{base}"


def _verdict(scores: dict[str, float], base: Optional[str]) -> tuple[Optional[str], float]:
    """Собственный ответ голоса и его вероятность (на грубом уровне, если надо)."""
    if not scores:
        return None, 0.0
    if base is None:
        best = max(scores, key=scores.get)
        return best, scores[best]
    p_base = scores.get(base, 0.0)
    rest = 1.0 - p_base
    return (base, p_base) if p_base >= rest else (f"~{base}", rest)


def _fmt(label: str, value: Optional[str], conf: float) -> str:
    shown = value
    if value is not None and value.startswith("~"):
        shown = "есть (тип не различает)" if value == COARSE_NOT_NONE else f"не {value[1:]}"
    return f"{label}: {shown} {conf:.2f}"


def _family_weight(weights: Sequence[float]) -> float:
    """Вес семьи: Σw²/Σw — равные веса дают тот же вес, нулевой член не разбавляет."""
    total = sum(weights)
    return sum(w * w for w in weights) / total if total > 0 else 0.0


def _contributing(votes: Sequence[ModelVote], rules: EnsembleRules, attribute: str,
                  numeric: bool) -> list[dict]:
    out = []
    for v in votes:
        row = {"model": v.model, "version": v.version,
               "confidence": round(v.prediction.confidence, 4), "null_reason": v.prediction.null_reason,
               "weight": round(rules.weight(attribute, v.model), 3)}
        if numeric:
            row["value_num"] = v.prediction.value_num
        else:
            row["value"] = v.prediction.value
        family = rules.family(v.model)
        if family != v.model:
            row["family"] = family
        out.append(row)
    return out


def _active(attribute: str, valid: Sequence[ModelVote], rules: EnsembleRules) -> list[ModelVote]:
    """Голосующие ответы: вес > 0 и модель не вытеснена «старшей»."""
    present = {v.model for v in valid}
    return [v for v in valid if rules.weight(attribute, v.model) > 0
            and not rules.superseded(attribute, v.model, present)]


def _categorical_voters(attribute: str, votes: Sequence[ModelVote], rules: EnsembleRules) -> list[Voter]:
    groups: dict[str, list[ModelVote]] = {}
    for v in votes:
        groups.setdefault(rules.family(v.model), []).append(v)
    voters = []
    for name, members in groups.items():
        weights = [rules.weight(attribute, v.model) for v in members]
        total = sum(weights)
        scores: dict[str, float] = {}
        for v, w in zip(members, weights, strict=True):
            for k, p in v.prediction.scores.items():
                scores[k] = scores.get(k, 0.0) + w * p / total
        voters.append(Voter(name, [v.model for v in members], _family_weight(weights), scores))
    return voters


def combine_categorical(attribute: str, votes: Sequence[ModelVote],
                        rules: Optional[EnsembleRules] = None,
                        geometry: Optional[FaceGeometry] = None) -> EnsembleResult:
    rules = rules or EnsembleRules()
    spec = ATTRIBUTES[attribute]
    result = EnsembleResult(attribute)
    votes = gate(attribute, votes, geometry)
    result.contributing = _contributing(votes, rules, attribute, numeric=False)
    valid = [v for v in votes if v.prediction.value is not None and v.prediction.scores]
    active = _active(attribute, valid, rules)
    result.n_models = len(active)
    voters = _categorical_voters(attribute, active, rules)
    if not voters:
        result.value = UNABLE if spec.has_unable else None
        return result
    classes = list(spec.values)
    base = next((b for b in (_coarse_base(v.scores) for v in voters) if b), None)
    coarse_key = f"~{base}" if base else None
    fine = [v for v in voters if coarse_key is None or coarse_key not in v.scores]
    # распределение «тонких» голосов по классам, кроме базового, — для разноса массы ~база
    cond = {c: 0.0 for c in classes if c != base}
    for v in fine:
        for c in cond:
            cond[c] += v.scores.get(c, 0.0)
    total_cond = sum(cond.values())
    cond = ({c: x / total_cond for c, x in cond.items()} if total_cond > 0
            else {c: 1.0 / max(1, len(cond)) for c in cond})
    combined = {c: 0.0 for c in classes}
    weight_sum = 0.0
    for v in voters:
        weight_sum += v.weight
        for c in classes:
            combined[c] += v.weight * v.scores.get(c, 0.0)
        if coarse_key:
            mass = v.scores.get(coarse_key, 0.0)
            for c, share in cond.items():
                combined[c] += v.weight * mass * share
    if weight_sum <= 0:
        result.value = UNABLE if spec.has_unable else None
        return result
    total = sum(combined.values()) or 1.0
    combined = {c: x / total for c, x in combined.items()}
    winner = max(combined, key=combined.get)
    result.confidence = combined[winner]
    any_coarse = len(fine) < len(voters)
    level = base if any_coarse else None

    verdicts = [(v, *_verdict(v.scores, level)) for v in voters]
    target = _coarse(winner, base) if any_coarse else winner
    agree_w = sum(v.weight for v, val, _ in verdicts if val == target)
    result.agreement = agree_w / weight_sum

    # спорят только полноправные голоса: совещательный (тай-брейк) флага не поднимает
    deciding = [x for x in verdicts if x[0].weight >= ADVISORY_WEIGHT]
    strong = moderate = None
    for i in range(len(deciding)):
        for j in range(i + 1, len(deciding)):
            (va, a_val, a_p), (vb, b_val, b_p) = deciding[i], deciding[j]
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
            f"{_fmt(va.label, a_val, a_p)}; {_fmt(vb.label, b_val, b_p)}"))
        if strong and spec.has_unable:
            result.value = UNABLE
    elif len(deciding) >= 2 and result.agreement < rules.min_agreement:
        result.flags.append(FlagSpec(
            "low_agreement", round(1.0 - result.agreement, 3),
            "; ".join(_fmt(v.label, val, p) for v, val, p in verdicts)))
    threshold = rules.threshold(attribute)
    if result.value != UNABLE and result.confidence < threshold and spec.has_unable:
        result.value = UNABLE
    # голос один и это одна модель (семья, чьи члены разошлись, — это спор CLIP с CLIP: не флаг)
    if len(voters) == 1 and len(voters[0].members) == 1 and spec.critical and result.confidence < threshold:
        v, val, p = verdicts[0]
        result.flags.append(FlagSpec(
            "single_model_low_conf", round(min(1.0, threshold - result.confidence + 0.3), 3),
            f"только {_fmt(v.label, val, p)} < порога {threshold:.2f}"))
    if result.value == UNABLE and not spec.critical:
        # «не определить» на некритичном атрибуте — честный ответ, не задача для человека
        result.flags = []
    return result


def combine_numeric(attribute: str, votes: Sequence[ModelVote],
                    rules: Optional[EnsembleRules] = None,
                    geometry: Optional[FaceGeometry] = None) -> EnsembleResult:
    rules = rules or EnsembleRules()
    spec = ATTRIBUTES[attribute]
    result = EnsembleResult(attribute)
    votes = gate(attribute, votes, geometry)
    result.contributing = _contributing(votes, rules, attribute, numeric=True)
    valid = [v for v in votes if v.prediction.value_num is not None
             and math.isfinite(v.prediction.value_num)]
    active = _active(attribute, valid, rules)
    result.n_models = len(active)
    if not active:
        return result
    # семья — один голос: среднее членов с весом (вес правил × уверенность)
    groups: dict[str, list[ModelVote]] = {}
    for v in active:
        groups.setdefault(rules.family(v.model), []).append(v)
    voters: list[tuple[Voter, float]] = []  # (голос, вес в итоге)
    for name, members in groups.items():
        rule_w = [rules.weight(attribute, v.model) for v in members]
        eff = [w * max(0.05, v.prediction.confidence) for w, v in zip(rule_w, members, strict=True)]
        xs = [abs(v.prediction.value_num) if spec.magnitude else v.prediction.value_num for v in members]
        value = sum(e * x for e, x in zip(eff, xs, strict=True)) / sum(eff)
        voters.append((Voter(name, [v.model for v in members], _family_weight(rule_w), value_num=value),
                       _family_weight(eff)))
    values = [v.value_num for v, _ in voters]
    weights = [w for _, w in voters]
    wsum = sum(weights) or 1.0
    if len(voters) >= 3:
        # три мнения и больше — взвешенная медиана: одна модель-выброс (genderage
        # «старит» старые фото на 20+ лет) не тянет итог за собой
        result.value_num = weighted_median(values, weights)
    else:
        result.value_num = sum(w * x for w, x in zip(weights, values, strict=True)) / wsum
    result.confidence = min(1.0, sum(weights) / max(1.0, len(voters)))
    tol = spec.tolerance
    # разброс — по «ядру» полноправных голосов: при трёх и более — без самого далёкого
    # от итога. Один несогласный против согласного большинства — не повод звать человека
    # (иначе флаг стоял на 31 лице из 32: живая проверка, DECISIONS D-024)
    core = [v for v, _ in voters if v.weight >= ADVISORY_WEIGHT]
    if len(core) >= 3:
        outlier = max(core, key=lambda v: abs(v.value_num - result.value_num))
        core = [v for v in core if v is not outlier]
    core_values = [v.value_num for v in core] or [result.value_num]
    spread = max(core_values) - min(core_values)
    result.agreement = 1.0 if not tol else max(0.0, 1.0 - spread / (2 * tol))
    if tol and len(core) >= 2 and spread > tol:
        parts = "; ".join(f"{v.label}: {v.value_num:.1f}" for v, _ in voters)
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
            rules: Optional[EnsembleRules] = None,
            geometry: Optional[FaceGeometry] = None) -> Optional[EnsembleResult]:
    spec = ATTRIBUTES[attribute]
    if spec.kind == "categorical":
        result = combine_categorical(attribute, votes, rules, geometry)
    elif spec.kind == "numeric":
        result = combine_numeric(attribute, votes, rules, geometry)
    else:
        return None  # per_model — только ответы моделей
    if spec.sensitive:
        # тон кожи, цвет глаз, этническая принадлежность: человека не зовём никогда —
        # разметить их можно вручную, но очередь проверки ими не засоряется
        result.flags = []
    return result
