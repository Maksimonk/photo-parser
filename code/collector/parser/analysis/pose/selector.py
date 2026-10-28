"""Автовыбор оценки позы: замер всех оценщиков и ансамблей на валидации → лучший вариант.

1. Каждый оценщик прогоняется на валидации (кэш ``benchmark``); соглашение его осей
   (перестановка yaw/pitch, знаки) подбирается по наименьшей ошибке — модели
   обучены в разных системах координат.
2. Кандидаты: каждый оценщик (со сдвигом порога решения и без), ансамбли «медиана»,
   «медиана по конусу» (голосование), «взвешенное» (веса — обратные MSE на валидации),
   «согласие» (порог расхождения — перебором) по разным составам; всё это — и с прогоном
   по отражению лица (``mirror``), если его ответы есть.
3. Цель (настраивается): Fβ решения keep/reject по конусу (β < 1 — точность важнее:
   ложное «годно» хуже пропуска; лицо за порогом в пределах допуска — не ошибка) минус
   штраф за долю ``uncertain`` (0, когда «не уверен» — сразу отказ: ручной работы нет);
   при равенстве — меньше MAE конуса, затем быстрее.
4. Ваши фото без разметки (``real``, если база анализа есть): оценщик, который молчит на
   большой доле ваших лиц, в выбор не берётся; из неотличимых по AFLW вариантов первым
   идёт тот, чьё решение устойчивее к отражению фото и повороту кадра (``pose.real``).
   Разметки на ваших фото нет — подгонки под них нет: только отбор по устойчивости.
5. Итог — ``configs/pose_selected.yaml``: выбор, рейтинг, соглашения осей, запасные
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

from .benchmark import TOLERANCE, Metrics, Record, Sample, counts_score, evaluate, outcomes
from .cone import ConeRules
from .ensemble import AGREEMENT, MEDIAN, MEDIAN_CONE, WEIGHTED, EnsembleSpec, combine, inverse_mse_weights
from .mirror import merge, unmirror
from .real import MAX_FAIL, RealSet, Stability, stability
from .types import IDENTITY, Convention, PoseEstimate

SELECTION_VERSION = 2


@dataclass(frozen=True)
class Objective:
    beta: float = 0.5  # Fβ: β < 1 — точность (не пропустить «не анфас» в годные) важнее полноты
    uncertain_penalty: float = 0.0  # штраф за долю uncertain (0 — «не уверен» сразу отказ, без человека)
    failure_penalty: float = 0.1  # штраф за долю лиц без ответа
    tolerance: float = TOLERANCE  # градусы за порогом, которые ошибкой не считаются

    def score(self, m: Metrics) -> float:
        # Fβ со взвешенными ложными «годно» (профиль среди «анфас» хуже лица на 20°)
        return m.f_beta_w - self.uncertain_penalty * m.uncertain - self.failure_penalty * (m.failures / max(1, m.n))

    def to_dict(self) -> dict:
        return {"beta": self.beta, "uncertain_penalty": self.uncertain_penalty,
                "failure_penalty": self.failure_penalty, "tolerance": self.tolerance}

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "Objective":
        if not data:
            return cls()
        # файл выбора старой версии — без допуска (как тогда и выбирали)
        return cls(float(data.get("beta", 0.5)), float(data.get("uncertain_penalty", 0.2)),
                   float(data.get("failure_penalty", 0.1)), float(data.get("tolerance", 0.0)))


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
    mirror: bool = False  # каждый оценщик смотрит и отражение лица
    real: Optional[Stability] = None  # устойчивость на ваших фото (если считалась)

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
                "precision": round(m.precision, 4), "fp": m.fp, "fp_severe": m.fp_severe, "near": m.near,
                "recall": round(m.recall, 4), "uncertain": round(m.uncertain, 4),
                "failures": m.failures, "mae_yaw": _r(m.mae_yaw), "mae_pitch": _r(m.mae_pitch),
                "mae_roll": _r(m.mae_roll), "mae_cone": _r(m.mae_cone), "ms": round(m.ms_mean, 2),
                "margin": self.rules.margin, "max_spread": self.rules.max_spread, "shift": self.rules.shift,
                "mirror": self.mirror,
                "guard": f"{self.guard}>{self.rules.guard_max:g}" if self.guard else None,
                "se_gap": None if self.se_gap is None or not math.isfinite(self.se_gap) else round(self.se_gap, 2),
                **({"real_keep": self.real.keep, "real_unstable": self.real.unstable, "real_failed": self.real.failed}
                   if self.real is not None else {})}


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
           objective: Objective = Objective(), margins: Sequence[float] = (0.0,),
           shifts: Sequence[float] = (-3.0, -1.5, 0.0, 1.5, 3.0),
           spreads: Sequence[float] = (6.0, 8.0, 10.0, 12.0, 15.0), max_members: int = 5,
           one_se: bool = True, guards: Sequence[float] = (25.0, 30.0, 40.0),
           mirrors: Optional[dict[str, dict[str, Record]]] = None, real: Optional[RealSet] = None,
           policy: str = "reject", log: Callable[[str], None] = print) -> SelectionResult:
    """Выбрать лучший вариант по валидации. ``records[backend][sample_id]`` — ответы (сырые оси);
    ``mirrors`` — так же, по отражению лица (нет — без вариантов с зеркалом); ``real`` — ответы на
    ваших фото (без разметки: отбор молчащих оценщиков и устойчивость среди равных).

    ``margins`` — полоса «не уверен» у порога (нужна, только если «не уверен» уходит
    человеку; при отказе она равна сдвигу порога вниз), ``shifts`` — сдвиги порога решения.
    """
    val = [s for s in samples]
    conventions: dict[str, Convention] = {}
    estimates: dict[str, list[PoseEstimate]] = {}
    base0 = replace(rules, margin=0.0, max_spread=None, shift=0.0)

    def ev(ests: Sequence[PoseEstimate], r: ConeRules) -> Metrics:
        return evaluate(val, ests, r, beta=objective.beta, tolerance=objective.tolerance)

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
            if objective.score(ev(ests_t, base0)) > objective.score(ev(ests, base0)):
                conv, ests = tuned, ests_t
        conventions[name] = conv
        estimates[name] = ests
    singles: dict[str, Metrics] = {n: ev(e, base0) for n, e in estimates.items()}
    silent: set[str] = set()  # молчат на ваших фото — в выбор не берутся
    if real is not None and real.n:
        silent = {n for n in estimates if real.fail_rate(n) > MAX_FAIL}
        if silent:
            log(f"[*] поза: на ваших фото ({real.n} лиц) не отвечают чаще {MAX_FAIL:.0%}: "
                + ", ".join(f"{n} {real.fail_rate(n):.0%}" for n in sorted(silent)))
    # составы ансамблей: годные одиночки (отвечают ≥ 80 %), лучшие по MAE конуса
    usable = [n for n, met in singles.items() if met.failures <= 0.2 * len(val) and math.isfinite(met.mae_cone)
              and n not in silent]
    usable.sort(key=lambda n: singles[n].mae_cone)
    teams: list[tuple[str, ...]] = []
    for k in range(2, min(max_members, len(usable)) + 1):
        teams.append(tuple(usable[:k]))
    # и все тройки из лучших пяти (разнообразие семейств может обыграть «лучших подряд»)
    for team in itertools.combinations(usable[:5], 3):
        if team not in teams:
            teams.append(team)
    # четвёрки и пятёрки из лучших семи, где голосуют обе породы: сети по кропу лица и модели
    # по точкам (глаза, нос, рот, контур лица до ушей) — ошибаются они по-разному
    from . import backends as _backends

    def mixed(team: tuple[str, ...]) -> bool:
        fams = {_backends.BACKENDS[n].family if n in _backends.BACKENDS else "other" for n in team}
        return "deep" in fams and bool(fams & {"landmark", "heuristic"})

    for k in (4, 5):
        for team in itertools.combinations(usable[:7], k):
            if team not in teams and mixed(team):
                teams.append(team)
    grid = dict(margins=margins, shifts=shifts, spreads=spreads, guards=guards)
    candidates = _candidates(val, estimates, singles, usable, teams, base0, objective, mirror=False, **grid)
    if mirrors:
        # прогон по отражению: соглашение осей — то же, что у прямого (это та же модель)
        both = {}
        for name, ests in estimates.items():
            recs = mirrors.get(name) or {}
            back = [unmirror(m) for m in ests_of(name, recs, conventions[name])]
            both[name] = [merge(d, m) for d, m in zip(ests, back, strict=True)]
        candidates += _candidates(val, both, singles, usable, teams, base0, objective, mirror=True, **grid)
    if silent:
        candidates = [c for c in candidates if not ({c.backend, c.guard} | set(c.ensemble.members if c.ensemble else ()))
                      & silent]
    candidates.sort(key=Candidate.sort_key)
    real_of = _real_judge(real, conventions, policy) if real is not None and real.n else None
    best = one_se_choice(candidates, objective, log=log, real_of=real_of) if one_se else candidates[0]
    if real_of is not None:
        real_of(best)
    candidates.remove(best)
    candidates.insert(0, best)  # рейтинг: выбранный — первым, дальше по цели
    fallback = [n for n in sorted(singles, key=lambda n: (-objective.score(singles[n]), singles[n].mae_cone))
                if singles[n].failures < len(val)]
    if best.kind == "single" and best.backend in fallback:
        fallback.remove(best.backend)
    m = best.metrics
    log(f"[+] поза: выбран {best.name} (цель {best.score:.4f}, Fβ {m.f_beta:.3f}, точность {m.precision:.3f}, "
        f"полнота {m.recall:.3f}, ложных «анфас» за допуском {m.fp}, uncertain {m.uncertain:.1%})")
    if best.real is not None:
        r = best.real
        log(f"[+] поза: на ваших фото ({r.n} лиц): принято {r.keep}, решение неустойчиво {r.unstable}, "
            f"кто-то из оценщиков молчит {r.failed}")
    return SelectionResult(best, candidates, conventions, fallback, singles)


def _candidates(val: Sequence[Sample], estimates: dict[str, list[PoseEstimate]], singles: dict[str, Metrics],
                usable: Sequence[str], teams: Sequence[tuple[str, ...]], base: ConeRules, objective: Objective, *,
                mirror: bool, margins: Sequence[float], shifts: Sequence[float], spreads: Sequence[float],
                guards: Sequence[float]) -> list[Candidate]:
    """Все варианты на одних ответах оценщиков (прямых или сведённых с отражением)."""
    tag = "+mirror" if mirror else ""

    def make(name, kind, backend, spec, r, ests, guard=None):
        met = evaluate(val, ests, r, beta=objective.beta, tolerance=objective.tolerance)
        return Candidate(name, kind, backend, spec, r, met, objective.score(met),
                         outcomes(val, ests, r, tolerance=objective.tolerance), guard=guard, mirror=mirror)

    def suffix(r: ConeRules) -> str:
        return (f"@shift{r.shift:+g}" if r.shift else "") + (f"@margin{r.margin:g}" if r.margin else "")

    rule_grid = [replace(base, margin=m, shift=sh) for sh in shifts for m in margins]
    out: list[Candidate] = []
    for name, ests in estimates.items():
        if singles[name].failures >= len(val):
            continue
        for r in rule_grid:
            out.append(make(f"{name}{tag}{suffix(r)}", "single", name, None, r, ests))
    per_sample = [{n: estimates[n][i] for n in estimates} for i in range(len(val))]
    for team in teams:
        weights = inverse_mse_weights({n: errors_of(val, estimates[n]) for n in team})
        for mode in (MEDIAN, MEDIAN_CONE, WEIGHTED):
            spec = EnsembleSpec(mode, team, weights if mode == WEIGHTED else {})
            ests = [combine(spec, row) for row in per_sample]
            for r in rule_grid:
                out.append(make(f"{spec.name}{tag}{suffix(r)}", "ensemble", None, spec, r, ests))
            # «согласие»: те же ответы, но спорящие участники → uncertain
            agree = EnsembleSpec(AGREEMENT, team, spec.weights, combine=mode)
            ests_a = [replace(e, backend=agree.name) for e in ests]
            for sp in spreads:
                for r in rule_grid:
                    ra = replace(r, max_spread=sp)
                    out.append(make(f"{agree.name}{tag}@spread{sp:g}{suffix(r)}", "ensemble", None, agree, ra, ests_a))
    out.sort(key=Candidate.sort_key)
    return out + _guarded(out, estimates, usable, val, objective, guards=guards)


def _real_judge(real: RealSet, conventions: dict[str, Convention], policy: str) -> Callable[[Candidate], Stability]:
    """Устойчивость кандидата на ваших фото (считается по требованию и запоминается в кандидате)."""
    views: dict[tuple[str, bool], dict[str, list[PoseEstimate]]] = {}

    def of(name: str, mirror: bool) -> dict[str, list[PoseEstimate]]:
        if (name, mirror) not in views:
            views[(name, mirror)] = real.estimates(name, conventions.get(name, IDENTITY), mirror=mirror)
        return views[(name, mirror)]

    def judge(c: Candidate) -> Stability:
        if c.real is None:
            members = [c.backend] if c.kind == "single" else list(c.ensemble.members)
            guard = of(c.guard, c.mirror) if c.guard else None
            c.real = stability({m: of(m, c.mirror) for m in members}, None if c.kind == "single" else c.ensemble,
                               c.rules, policy=policy, guard=guard)
        return c.real

    return judge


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
                met = evaluate(val, guarded, r, beta=objective.beta, tolerance=objective.tolerance)
                met.ms_mean += float(np.mean([e.runtime_ms for e in estimates[g]]))
                out.append(Candidate(f"{c.name}+guard:{g}>{thr:g}", c.kind, c.backend, c.ensemble, r, met,
                                     objective.score(met), outcomes(val, guarded, r, tolerance=objective.tolerance),
                                     guard=g, mirror=c.mirror))
    return out


BOOTSTRAP = 300
BOOTSTRAP_SEED = 20261027


def one_se_choice(candidates: list[Candidate], objective: Objective, *, top: int = 150,
                  log: Callable[[str], None] = print,
                  real_of: Optional[Callable[[Candidate], Stability]] = None) -> Candidate:
    """Правило одной стандартной ошибки: среди неотличимых от лучшего — самый простой и быстрый.

    Парный бутстреп по лицам валидации: для кандидата c — разница целей (лучший − c) на
    ``BOOTSTRAP`` выборках с возвращением; c «неотличим», если средняя разница ≤ её SE.
    Из неотличимых: сначала устойчивее на ваших фото (``real_of``: доля лиц, где решение
    меняется от отражения или поворота кадра, — в целых процентах), затем одиночный
    оценщик лучше ансамбля, меньше участников; ансамбль,
    сводящий оси по отдельности (медиана, взвешенное), — после медианы по конусу: он может
    принять позу, которой не видел ни один участник; дальше без отражения, без
    дополнительных правил (полоса, расхождение, страховка), меньший сдвиг порога, затем
    быстрее, затем выше цель.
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
        extra_rules = c.rules.margin > 0 or c.rules.max_spread is not None or c.rules.guard_max is not None
        how = None if c.ensemble is None else (c.ensemble.combine if c.ensemble.mode == AGREEMENT else c.ensemble.mode)
        axis_mix = how in (MEDIAN, WEIGHTED)
        unstable = 0
        if real_of is not None:
            st = real_of(c)
            unstable = round(100 * (st.unstable + st.failed) / max(1, st.n))
        return (unstable, c.members, axis_mix, c.mirror, extra_rules, abs(c.rules.shift), round(c.metrics.ms_mean, 1),
                -c.score)

    chosen = min(eligible, key=simplicity) if eligible else pool[0]
    if chosen is not pool[0]:
        log(f"[*] поза: лучший по валидации {pool[0].name} ({pool[0].score:.4f}); неотличимых по бутстрепу "
            f"(1 SE): {len(eligible)} — берём проще и быстрее: {chosen.name} ({chosen.score:.4f})")
    return chosen


# --- файл выбора ---------------------------------------------------------------------------------


def selection_path() -> str:
    from ..config import project_root

    return os.environ.get("PHOTO_PARSER_POSE_SELECTED") or os.path.join(project_root(), "configs", "pose_selected.yaml")


def to_document(result: SelectionResult, *, rules: ConeRules, objective: Objective, dataset: dict,
                top: int = 40) -> dict[str, Any]:
    best = result.best
    choice: dict[str, Any] = {"kind": best.kind, "name": best.name, "mirror": best.mirror,
                              "rules": {"margin": best.rules.margin, "max_spread": best.rules.max_spread,
                                        "shift": best.rules.shift}}
    if best.guard:
        choice["guard"] = {"backend": best.guard, "max_cone": best.rules.guard_max}
    if best.real is not None:
        choice["real"] = best.real.to_dict()
    if best.kind == "single":
        choice["backend"] = best.backend
    else:
        choice["ensemble"] = best.ensemble.to_dict()
    # по одному лучшему кандидату на «вид» (без вариаций полос и сдвигов) — читаемый рейтинг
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
