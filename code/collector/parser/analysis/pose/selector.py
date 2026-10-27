"""Автовыбор оценки позы: замер всех оценщиков и ансамблей на валидации → лучший вариант.

1. Каждый оценщик прогоняется на валидации (кэш ``benchmark``); соглашение его осей
   (перестановка yaw/pitch, знаки) подбирается по наименьшей ошибке — модели
   обучены в разных системах координат.
2. Кандидаты: каждый оценщик (с полосой неуверенности у границы конуса и без),
   ансамбли «медиана» / «взвешенное» (веса — обратные MSE на валидации) / «согласие»
   (порог расхождения и полоса у границы — перебором) по разным составам.
3. Цель (настраивается): Fβ решения keep/reject по конусу (β < 1 — точность важнее:
   ложное «годно» хуже пропуска) минус штраф за долю ``uncertain`` (это ручная работа);
   при равенстве — меньше MAE конуса, затем быстрее.
4. Итог — ``configs/pose_selected.yaml``: выбор, рейтинг, соглашения осей, запасные
   оценщики. Отложенный тест здесь не используется никогда (только ``report``).
"""

from __future__ import annotations

import datetime as _dt
import itertools
import math
import os
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .benchmark import Metrics, Record, Sample, counts_score, evaluate, outcomes
from .cone import ConeRules
from .ensemble import AGREEMENT, MEDIAN, WEIGHTED, EnsembleSpec, combine, inverse_mse_weights
from .types import IDENTITY, Convention, PoseEstimate

SELECTION_VERSION = 1


@dataclass(frozen=True)
class Objective:
    beta: float = 0.5  # Fβ: β < 1 — точность (не пропустить «не анфас» в годные) важнее полноты
    uncertain_penalty: float = 0.2  # штраф за долю uncertain (ручная проверка)
    failure_penalty: float = 0.1  # штраф за долю лиц без ответа

    def score(self, m: Metrics) -> float:
        # Fβ со взвешенными ложными «годно» (профиль среди «анфас» хуже лица на 16°)
        return m.f_beta_w - self.uncertain_penalty * m.uncertain - self.failure_penalty * (m.failures / max(1, m.n))

    def to_dict(self) -> dict:
        return {"beta": self.beta, "uncertain_penalty": self.uncertain_penalty,
                "failure_penalty": self.failure_penalty}

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "Objective":
        data = data or {}
        return cls(float(data.get("beta", 0.5)), float(data.get("uncertain_penalty", 0.2)),
                   float(data.get("failure_penalty", 0.1)))


@dataclass
class Candidate:
    name: str
    kind: str  # single | ensemble
    backend: Optional[str]
    ensemble: Optional[EnsembleSpec]
    rules: ConeRules
    metrics: Metrics
    score: float
    outcome: Optional[np.ndarray] = None  # исходы по лицам валидации (для бутстрепа)
    guard: Optional[str] = None  # оценщик-страховка (порог — rules.guard_max)
    se_gap: Optional[float] = None  # (лучший − этот) / SE разницы по бутстрепу; ≤ 1 — неотличим

    @property
    def members(self) -> int:
        return (1 if self.kind == "single" else len(self.ensemble.members)) + (1 if self.guard else 0)

    def sort_key(self) -> tuple:
        mae = self.metrics.mae_cone if math.isfinite(self.metrics.mae_cone) else 1e9
        return (-round(self.score, 4), round(mae, 2), self.metrics.ms_mean)

    def row(self) -> dict:
        m = self.metrics
        return {"name": self.name, "kind": self.kind, "score": round(self.score, 4),
                "f_beta": round(m.f_beta, 4), "f_beta_w": round(m.f_beta_w, 4), "f1": round(m.f1, 4),
                "precision": round(m.precision, 4), "fp_severe": m.fp_severe,
                "recall": round(m.recall, 4), "uncertain": round(m.uncertain, 4),
                "failures": m.failures, "mae_yaw": _r(m.mae_yaw), "mae_pitch": _r(m.mae_pitch),
                "mae_roll": _r(m.mae_roll), "mae_cone": _r(m.mae_cone), "ms": round(m.ms_mean, 2),
                "margin": self.rules.margin, "max_spread": self.rules.max_spread,
                "guard": f"{self.guard}>{self.rules.guard_max:g}" if self.guard else None,
                "se_gap": None if self.se_gap is None or not math.isfinite(self.se_gap) else round(self.se_gap, 2)}


def _r(v: float) -> Optional[float]:
    return round(v, 2) if math.isfinite(v) else None


# --- соглашение осей -----------------------------------------------------------------------------


def fit_convention(samples: Sequence[Sample], records: dict[str, Record]) -> Convention:
    """Вариант осей (16 штук) с наименьшей суммарной MAE yaw+pitch+roll на валидации."""
    rows = [(s, records[s.sample_id]) for s in samples
            if s.sample_id in records and records[s.sample_id].error is None and records[s.sample_id].yaw is not None]
    if len(rows) < 10:
        return IDENTITY
    best, best_err = IDENTITY, float("inf")
    for conv in Convention.all():
        total = 0.0
        for s, r in rows:
            y, p, ro = conv.apply(r.yaw, r.pitch, r.roll if r.roll is not None else 0.0)
            total += abs(y - s.yaw) + abs(p - s.pitch) + (abs(ro - s.roll) if r.roll is not None else 0.0)
        if total < best_err:
            best, best_err = conv, total
    return best


AFFINE_MIN_GAIN = 0.10  # линейная поправка оси — только если MAE на валидации падает хотя бы на 10 %


def fit_affine(samples: Sequence[Sample], records: dict[str, Record], conv: Convention) -> Convention:
    """Линейная поправка по каждой оси (наименьшие квадраты на валидации), если заметно помогает."""
    from dataclasses import replace as _replace

    rows = []
    for s in samples:
        r = records.get(s.sample_id)
        if r is None or r.error is not None or r.yaw is None:
            continue
        rows.append((conv.apply(r.yaw, r.pitch, r.roll if r.roll is not None else 0.0), (s.yaw, s.pitch, s.roll)))
    if len(rows) < 50:
        return conv
    pred = np.array([p for p, _ in rows], dtype=np.float64)
    gt = np.array([g for _, g in rows], dtype=np.float64)
    scale, offset = list(conv.scale), list(conv.offset)
    for axis in range(3):
        a = np.vstack([pred[:, axis], np.ones(len(pred))]).T
        (k, b), *_ = np.linalg.lstsq(a, gt[:, axis], rcond=None)
        before = float(np.mean(np.abs(pred[:, axis] - gt[:, axis])))
        after = float(np.mean(np.abs(pred[:, axis] * k + b - gt[:, axis])))
        if 0.2 < k < 5 and after < before * (1 - AFFINE_MIN_GAIN):
            # поправка — поверх текущей: x·s0+o0 → (x·s0+o0)·k+b
            scale[axis], offset[axis] = scale[axis] * k, offset[axis] * k + b
    return _replace(conv, scale=tuple(scale), offset=tuple(offset))


def errors_of(samples: Sequence[Sample], estimates: Sequence[PoseEstimate]) -> np.ndarray:
    rows = []
    for s, e in zip(samples, estimates, strict=True):
        if e.ok:
            rows.append([e.yaw - s.yaw, e.pitch - s.pitch,
                         (e.roll - s.roll) if e.roll is not None else np.nan])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3)


# --- выбор ---------------------------------------------------------------------------------------


@dataclass
class SelectionResult:
    best: Candidate
    ranking: list[Candidate]
    conventions: dict[str, Convention]
    fallback: list[str]
    singles: dict[str, Metrics] = field(default_factory=dict)


def select(samples: Sequence[Sample], records: dict[str, dict[str, Record]], *, rules: ConeRules,
           objective: Objective = Objective(), margins: Sequence[float] = (0.0, 1.5, 3.0),
           spreads: Sequence[float] = (6.0, 8.0, 10.0, 12.0, 15.0), max_members: int = 5,
           one_se: bool = True, guards: Sequence[float] = (25.0, 30.0, 40.0),
           log: Callable[[str], None] = print) -> SelectionResult:
    """Выбрать лучший вариант по валидации. ``records[backend][sample_id]`` — ответы (сырые оси)."""
    val = [s for s in samples]
    conventions: dict[str, Convention] = {}
    estimates: dict[str, list[PoseEstimate]] = {}
    base0 = replace(rules, margin=0.0, max_spread=None)

    def ests_of(name: str, recs: dict[str, Record], conv: Convention) -> list[PoseEstimate]:
        return [recs[s.sample_id].estimate(conv) if s.sample_id in recs
                else PoseEstimate.failed(name, "not_run") for s in val]

    for name, recs in records.items():
        conv = fit_convention(val, recs)
        ests = ests_of(name, recs, conv)
        tuned = fit_affine(val, recs, conv)
        if tuned != conv:
            # линейная поправка — только если не ухудшает цель (MAE она снижает почти всегда,
            # а решение у границы конуса может испортить: цикл 2, insight3d68)
            ests_t = ests_of(name, recs, tuned)
            if objective.score(evaluate(val, ests_t, base0, beta=objective.beta)) > \
                    objective.score(evaluate(val, ests, base0, beta=objective.beta)):
                conv, ests = tuned, ests_t
        conventions[name] = conv
        estimates[name] = ests
    candidates: list[Candidate] = []
    base = replace(rules, margin=0.0, max_spread=None)
    singles: dict[str, Metrics] = {}
    # одиночные оценщики
    for name, ests in estimates.items():
        for m in margins:
            r = replace(base, margin=m)
            met = evaluate(val, ests, r, beta=objective.beta)
            if m == 0.0:
                singles[name] = met
            if met.failures >= len(val):
                continue
            candidates.append(Candidate(name if m == 0 else f"{name}@margin{m:g}", "single", name, None, r,
                                        met, objective.score(met), outcomes(val, ests, r)))
    # составы ансамблей: годные одиночки (отвечают ≥ 80 %), лучшие по MAE конуса
    usable = [n for n, met in singles.items() if met.failures <= 0.2 * len(val) and math.isfinite(met.mae_cone)]
    usable.sort(key=lambda n: singles[n].mae_cone)
    teams: list[tuple[str, ...]] = []
    for k in range(2, min(max_members, len(usable)) + 1):
        teams.append(tuple(usable[:k]))
    # и все тройки из лучших пяти (разнообразие семейств может обыграть «лучших подряд»)
    for team in itertools.combinations(usable[:5], 3):
        if team not in teams:
            teams.append(team)
    per_sample = [{n: estimates[n][i] for n in estimates} for i in range(len(val))]
    for team in teams:
        weights = inverse_mse_weights({n: errors_of(val, estimates[n]) for n in team})
        for mode in (MEDIAN, WEIGHTED):
            spec = EnsembleSpec(mode, team, weights if mode == WEIGHTED else {})
            ests = [combine(spec, row) for row in per_sample]
            for m in margins:
                r = replace(base, margin=m)
                met = evaluate(val, ests, r, beta=objective.beta)
                candidates.append(Candidate(spec.name + (f"@margin{m:g}" if m else ""), "ensemble", None, spec, r,
                                            met, objective.score(met), outcomes(val, ests, r)))
            # «согласие»: те же ответы, но спорящие участники → uncertain
            agree = EnsembleSpec(AGREEMENT, team, spec.weights, combine=mode)
            ests_a = [replace(e, backend=agree.name) for e in ests]
            for sp in spreads:
                for m in margins:
                    r = replace(base, margin=m, max_spread=sp)
                    met = evaluate(val, ests_a, r, beta=objective.beta)
                    candidates.append(Candidate(f"{agree.name}@spread{sp:g}@margin{m:g}", "ensemble", None, agree,
                                                r, met, objective.score(met), outcomes(val, ests_a, r)))
    candidates.sort(key=Candidate.sort_key)
    candidates += _guarded(candidates, estimates, usable, val, objective, guards=guards)
    candidates.sort(key=Candidate.sort_key)
    best = one_se_choice(candidates, objective, log=log) if one_se else candidates[0]
    candidates.remove(best)
    candidates.insert(0, best)  # рейтинг: выбранный — первым, дальше по цели
    fallback = [n for n in sorted(singles, key=lambda n: (-objective.score(singles[n]), singles[n].mae_cone))
                if singles[n].failures < len(val)]
    if best.kind == "single" and best.backend in fallback:
        fallback.remove(best.backend)
    log(f"[+] поза: выбран {best.name} (цель {best.score:.4f}, Fβ {best.metrics.f_beta:.3f}, "
        f"точность {best.metrics.precision:.3f}, полнота {best.metrics.recall:.3f}, "
        f"uncertain {best.metrics.uncertain:.1%})")
    return SelectionResult(best, candidates, conventions, fallback, singles)


def _variant_estimates(c: Candidate, estimates: dict[str, list[PoseEstimate]], n: int) -> list[PoseEstimate]:
    if c.kind == "single":
        return estimates[c.backend]
    return [combine(c.ensemble, {m: estimates[m][i] for m in c.ensemble.members}) for i in range(n)]


def _guarded(candidates: list[Candidate], estimates: dict[str, list[PoseEstimate]], usable: Sequence[str],
             val: Sequence[Sample], objective: Objective, *, guards: Sequence[float], top: int = 10) -> list[Candidate]:
    """Лучшие варианты + страховка: независимый оценщик видит конус > порога, а итог «годно» → uncertain."""
    out: list[Candidate] = []
    seen: set[str] = set()
    for c in candidates:
        if len(seen) >= top:
            break
        if c.name in seen:
            continue
        seen.add(c.name)
        ests = _variant_estimates(c, estimates, len(val))
        members = {c.backend} if c.kind == "single" else set(c.ensemble.members)
        for g in usable:
            if g in members:
                continue
            for thr in guards:
                guarded = [replace(e, guard_cone=estimates[g][i].cone) for i, e in enumerate(ests)]
                r = replace(c.rules, guard_max=thr)
                met = evaluate(val, guarded, r, beta=objective.beta)
                met.ms_mean += float(np.mean([e.runtime_ms for e in estimates[g]]))
                out.append(Candidate(f"{c.name}+guard:{g}>{thr:g}", c.kind, c.backend, c.ensemble, r, met,
                                     objective.score(met), outcomes(val, guarded, r), guard=g))
    return out


BOOTSTRAP = 300
BOOTSTRAP_SEED = 20261027


def one_se_choice(candidates: list[Candidate], objective: Objective, *, top: int = 150,
                  log: Callable[[str], None] = print) -> Candidate:
    """Правило одной стандартной ошибки: среди неотличимых от лучшего — самый простой и быстрый.

    Парный бутстреп по лицам валидации: для кандидата c — разница целей (лучший − c) на
    ``BOOTSTRAP`` выборках с возвращением; c «неотличим», если средняя разница ≤ её SE.
    Из неотличимых: одиночный оценщик лучше ансамбля, меньше участников, без полосы
    uncertain лучше (меньше ручной работы), затем быстрее, затем выше цель.
    """
    pool = [c for c in candidates[:top] if c.outcome is not None]
    if len(pool) < 2:
        return candidates[0]
    n = pool[0].outcome.shape[0]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(BOOTSTRAP)]).astype(np.float64)
    o = np.stack([c.outcome for c in pool]).astype(np.float64)  # k × n × 4
    pos, acc, unc, fail, fpw = (o[:, :, j] for j in range(5))
    sums = lambda m: w @ m.T  # noqa: E731 — B × k
    nn = w.sum(axis=1, keepdims=True)
    scores = counts_score(sums(pos * acc), sums(fpw), sums(pos), sums(unc), sums(fail), nn,
                          beta=objective.beta, uncertain_penalty=objective.uncertain_penalty,
                          failure_penalty=objective.failure_penalty)  # B × k
    diff = scores[:, :1] - scores
    mean, se = diff.mean(axis=0), diff.std(axis=0)
    for c, m, e in zip(pool, mean, se, strict=True):
        c.se_gap = float(m / e) if e > 1e-12 else (0.0 if abs(m) < 1e-12 else float("inf"))
    eligible = [c for c in pool if c.se_gap is not None and c.se_gap <= 1.0]

    def simplicity(c: Candidate) -> tuple:
        no_manual = c.rules.margin > 0 or c.rules.max_spread is not None or c.rules.guard_max is not None
        return (c.members, no_manual, round(c.metrics.ms_mean, 1), -c.score)

    chosen = min(eligible, key=simplicity) if eligible else pool[0]
    if chosen is not pool[0]:
        log(f"[*] поза: лучший по валидации {pool[0].name} ({pool[0].score:.4f}); неотличимых по бутстрепу "
            f"(1 SE): {len(eligible)} — берём проще и быстрее: {chosen.name} ({chosen.score:.4f})")
    return chosen


# --- файл выбора ---------------------------------------------------------------------------------


def selection_path() -> str:
    from ..config import project_root

    return os.path.join(project_root(), "configs", "pose_selected.yaml")


def to_document(result: SelectionResult, *, rules: ConeRules, objective: Objective, dataset: dict,
                top: int = 40) -> dict[str, Any]:
    best = result.best
    choice: dict[str, Any] = {"kind": best.kind, "name": best.name,
                              "rules": {"margin": best.rules.margin, "max_spread": best.rules.max_spread}}
    if best.guard:
        choice["guard"] = {"backend": best.guard, "max_cone": best.rules.guard_max}
    if best.kind == "single":
        choice["backend"] = best.backend
    else:
        choice["ensemble"] = best.ensemble.to_dict()
    # по одному лучшему кандидату на «вид» (без вариаций полос) — читаемый рейтинг
    seen, ranking = set(), []
    for c in result.ranking:
        key = c.name.split("@")[0]
        if key in seen:
            continue
        seen.add(key)
        ranking.append(c.row())
        if len(ranking) >= top:
            break
    return {
        "version": SELECTION_VERSION,
        "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": dataset,
        "rules": {"max_cone": rules.max_cone, "max_roll": rules.max_roll},
        "objective": objective.to_dict(),
        "choice": choice,
        "fallback": result.fallback,
        "conventions": {k: v.to_dict() for k, v in sorted(result.conventions.items())},
        "singles": {k: Candidate(k, "single", k, None, rules, m, objective.score(m)).row()
                    for k, m in sorted(result.singles.items())},
        "ranking": ranking,
    }


def write_selection(doc: dict, path: Optional[str] = None) -> str:
    import yaml

    path = path or selection_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("# Выбор оценки позы головы — пишет `python -m scraper pose select` (не править руками:\n"
                 "# переопределение — настройки анализа pose_backend / --pose-backend).\n")
        yaml.safe_dump(doc, fh, allow_unicode=True, sort_keys=False, width=120)
    os.replace(tmp, path)
    return path


def read_selection(path: Optional[str] = None) -> Optional[dict]:
    import yaml

    path = path or selection_path()
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else None
