"""Фильтр позы в работе: выбранный вариант (или заданный вручную) → оценка и решение по лицу.

Источник выбора, по старшинству:

1. ``--pose-backend`` / настройка ``pose_backend``: имя оценщика, ``ensemble``
   (ансамбль из выбора) или ``all`` (все оценщики рядом — для сравнения; решение —
   по выбранному варианту);
2. ``auto`` (по умолчанию) — ``configs/pose_selected.yaml`` (``python -m scraper pose select``);
3. файла выбора нет — медиана доступных оценщиков, страховка — эвристика по 5 точкам.

Пороги конуса и наклона — из настроек анализа (``pose_max_cone``, ``pose_max_roll``);
полоса у границы, порог расхождения и сдвиг порога — из выбора, если не заданы в
настройках; прогон по отражению лица — как в выборе. «Не уверен» по умолчанию — отказ
(``pose_uncertain = reject``: фильтр пропускает только подтверждённый анфас, ручной
работы нет); ``ask`` — вопрос «поворот головы» в «Разметке».
Запасной путь: выбранный не ответил или уверенность ниже ``pose_min_confidence`` —
следующий оценщик рейтинга (``fallback``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

from . import backends
from .cone import UNCERTAIN_REJECT, ConeRules, Decision, decide, resolve, REASON_UNKNOWN, UNCERTAIN
from .ensemble import MEDIAN, EnsembleSpec, combine
from .mirror import merge, mirror_input, unmirror
from .selector import read_selection
from .types import Convention, PoseEstimate, PoseInput

ALL = "all"
AUTO = "auto"
ENSEMBLE = "ensemble"
SAFETY_NET = "heuristic5"  # всегда есть (нужны только 5 точек детектора)


@dataclass
class PoseOutcome:
    """Итог по лицу: ответы оценщиков, итоговая оценка, решение."""

    final: PoseEstimate
    decision: Decision
    estimates: dict[str, PoseEstimate] = field(default_factory=dict)
    used: str = ""  # что дало итог: имя оценщика / ансамбля (с пометкой fallback)
    fallback: bool = False

    def to_dict(self) -> dict:
        return {"final": self.final.to_dict(), "decision": self.decision.decision,
                "reason": self.decision.reason, "used": self.used, "fallback": self.fallback,
                "estimates": {k: v.to_dict() for k, v in self.estimates.items()}}


class PoseFilter:
    def __init__(self, *, choice_backend: Optional[str], ensemble: Optional[EnsembleSpec], rules: ConeRules,
                 conventions: dict[str, Convention], fallback: list[str], extra: tuple[str, ...] = (),
                 min_confidence: float = 0.0, use_fallback: bool = True, source: str = "",
                 guard: Optional[str] = None, mirror: bool = False, uncertain: str = UNCERTAIN_REJECT,
                 log: Callable[[str], None] = print):
        self.choice_backend = choice_backend
        self.mirror = mirror
        self.uncertain = uncertain
        self.ensemble = ensemble
        self.rules = rules
        self.conventions = conventions
        self.fallback_order = [n for n in fallback if n in backends.BACKENDS]
        self.min_confidence = min_confidence
        self.use_fallback = use_fallback
        self.source = source
        self.log = log
        names = list(ensemble.members) if ensemble else [choice_backend] if choice_backend else []
        self.primary = tuple(n for n in names if n)
        # страховка (независимый оценщик): только при выборе auto/ensemble — заданному вручную не мешает
        self.guard = guard if guard in backends.BACKENDS and guard not in self.primary else None
        if self.guard is None:
            self.rules = replace(self.rules, guard_max=None)
        self.extra = tuple(n for n in extra if n not in self.primary and n != self.guard)
        self._backends: dict[str, backends.PoseBackend] = {}

    # --- создание ----------------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg, *, override: Optional[str] = None, selection: Optional[dict] = None,
                    log: Callable[[str], None] = print) -> "PoseFilter":
        """Собрать фильтр из настроек анализа и файла выбора (``override`` — ``--pose-backend``)."""
        sel = selection if selection is not None else (read_selection() or {})
        want = (override or getattr(cfg, "pose_backend", AUTO) or AUTO).strip()
        choice = sel.get("choice") or {}
        sel_rules = choice.get("rules") or {}
        margin = cfg.pose_margin if cfg.pose_margin is not None else float(sel_rules.get("margin") or 0.0)
        spread = cfg.pose_max_spread if cfg.pose_max_spread is not None else sel_rules.get("max_spread")
        shift = cfg.pose_shift if cfg.pose_shift is not None else float(sel_rules.get("shift") or 0.0)
        guard = choice.get("guard") or {}
        rules = ConeRules(cfg.pose_max_cone, cfg.pose_max_roll, margin, spread,
                          float(guard["max_cone"]) if guard.get("max_cone") is not None else None, shift,
                          unanimous=bool(getattr(cfg, "pose_unanimous", True)),
                          unanimous_slack=float(getattr(cfg, "pose_unanimous_slack", 0.0) or 0.0))
        conventions = {k: Convention.from_dict(v) for k, v in (sel.get("conventions") or {}).items()}
        fallback = list(sel.get("fallback") or [])
        if SAFETY_NET not in fallback:
            fallback.append(SAFETY_NET)
        common = dict(rules=rules, conventions=conventions, fallback=fallback,
                      min_confidence=cfg.pose_min_confidence, use_fallback=cfg.pose_fallback, log=log,
                      guard=guard.get("backend"), mirror=bool(choice.get("mirror")),
                      uncertain=getattr(cfg, "pose_uncertain", UNCERTAIN_REJECT))
        ensemble = EnsembleSpec.from_dict(choice["ensemble"]) if choice.get("ensemble") else None
        extra: tuple[str, ...] = ()
        if want == ALL:
            extra = tuple(backends.names())
            want = AUTO
        if want == AUTO:
            if choice.get("kind") == "single" and choice.get("backend"):
                return cls(choice_backend=choice["backend"], ensemble=None, extra=extra,
                           source=f"выбор: {choice.get('name')}", **common)
            if ensemble is not None:
                return cls(choice_backend=None, ensemble=ensemble, extra=extra,
                           source=f"выбор: {choice.get('name')}", **common)
            # выбора нет: медиана того, что даёт результат без сети и с ней (что загрузится)
            spec = EnsembleSpec(MEDIAN, ("mediapipe", "ddfa", "insight3d68"), min_members=1)
            return cls(choice_backend=None, ensemble=spec, extra=extra,
                       source="выбора нет (python -m scraper pose select): медиана mediapipe/ddfa/insight3d68",
                       **common)
        if want == ENSEMBLE:
            spec = ensemble or EnsembleSpec(MEDIAN, ("mediapipe", "ddfa", "insight3d68"), min_members=1)
            return cls(choice_backend=None, ensemble=spec, source=f"ансамбль: {spec.name}", **common)
        if want not in backends.BACKENDS:
            raise ValueError(f"--pose-backend {want!r}: есть auto, ensemble, all, {', '.join(backends.BACKENDS)}")
        common["guard"] = None
        common["mirror"] = False
        return cls(choice_backend=want, ensemble=None, source=f"задан вручную: {want}", **common)

    # --- работа ------------------------------------------------------------------------------

    def _backend(self, name: str) -> backends.PoseBackend:
        if name not in self._backends:
            b = backends.create(name)
            b.convention = self.conventions.get(name, b.convention)
            problem = b.ensure_loaded()
            if problem:
                self.log(f"[!] поза: оценщик {name} недоступен: {problem}")
            self._backends[name] = b
        return self._backends[name]

    @property
    def name(self) -> str:
        return self.ensemble.name if self.ensemble else (self.choice_backend or "")

    def version(self) -> str:
        """Версия ответов оценщиков (для кэша в базе): выбор, страховка, отражение, классы оценщиков.

        Пороги и правила решения (конус, наклон, полоса, расхождение, сдвиг, предел страховки, «не уверен»,
        единогласие) в версию не входят (F13, ревью 4.12): решение пересчитывается по сохранённым ответам
        (``store.redecide``) — движение порога не гоняет модели позы заново по всем лицам.
        """
        parts = [self.name, f"g{self.guard}", f"mirror{int(self.mirror)}"]
        parts += [f"{n}={backends.BACKENDS[n].cls}" for n in self.primary if n in backends.BACKENDS]
        return "|".join(parts)

    def rules_key(self) -> str:
        """Правила решения по сохранённым ответам (сменились — ``store.redecide``, без моделей)."""
        r = self.rules
        return "|".join([f"cone{r.max_cone:g}", f"roll{r.max_roll}", f"m{r.margin:g}", f"s{r.max_spread}",
                         f"gmax{r.guard_max}", f"shift{r.shift:g}", f"u:{self.uncertain}",
                         f"un{int(r.unanimous)}:{r.unanimous_slack:g}", f"minconf{self.min_confidence:g}"])

    def _ok(self, e: PoseEstimate) -> bool:
        return e.ok and e.confidence >= self.min_confidence

    def _estimate(self, name: str, inp: PoseInput, mirrored: list,
                  trace: Optional[dict] = None) -> PoseEstimate:
        """Ответ оценщика; с прогоном по отражению — сведённый с ним (отражение — одно на лицо).

        ``trace`` — для разбора позы: прямой ответ, ответ по отражению и сведённый.
        """
        backend = self._backend(name)
        direct = backend.estimate(inp)
        if not self.mirror:
            if trace is not None:
                trace[name] = {"direct": direct}
            return direct
        if not mirrored:
            mirrored.append(mirror_input(inp))
        back = unmirror(backend.estimate(mirrored[0]))
        merged = merge(direct, back)
        if trace is not None:
            trace[name] = {"direct": direct, "mirrored": back, "merged": merged}
            trace["_mirror_input"] = mirrored[0]
        return merged

    def evaluate(self, inp: PoseInput, *, trace: Optional[dict] = None) -> PoseOutcome:
        estimates: dict[str, PoseEstimate] = {}
        mirrored: list[PoseInput] = []
        for name in (*self.primary, *((self.guard,) if self.guard else ()), *self.extra):
            estimates[name] = self._estimate(name, inp, mirrored, trace)
        used = self.name
        if self.ensemble is not None:
            final = combine(self.ensemble, {k: v for k, v in estimates.items() if self._ok(v)})
        else:
            final = estimates.get(self.choice_backend) or PoseEstimate.failed(used, "not_run")
            if not self._ok(final) and final.ok:
                final = replace(final, error=f"уверенность {final.confidence:.2f} < {self.min_confidence:g}")
        fell_back = False
        if not final.ok and self.use_fallback:
            for name in self.fallback_order:
                if name in self.primary:
                    continue
                if name not in estimates:
                    estimates[name] = self._estimate(name, inp, mirrored, trace)
                if self._ok(estimates[name]):
                    final, used, fell_back = estimates[name], f"{name} (запасной)", True
                    break
        if not final.ok:
            return PoseOutcome(final, resolve(Decision(UNCERTAIN, REASON_UNKNOWN), self.uncertain), estimates,
                               used, fell_back)
        guard = estimates.get(self.guard) if self.guard else None
        guard_cone = guard.cone if guard is not None and guard.ok and not fell_back else None
        if guard_cone is not None:
            final = replace(final, guard_cone=guard_cone)
        decision = decide(final.yaw, final.pitch, final.roll, self.rules, spread=final.spread, guard_cone=guard_cone,
                          member_cones=self.member_cones(estimates), fell_back=fell_back)
        return PoseOutcome(final, resolve(decision, self.uncertain), estimates, used, fell_back)

    def decision_key(self) -> str:
        """Версия ответов вместе с правилами решения (кэш разбора позы, ``store.redecide``)."""
        return f"{self.version()}#{self.rules_key()}"

    def member_cones(self, estimates: dict[str, PoseEstimate]) -> Optional[list[float]]:
        """Конусы ответивших участников ансамбля (для единогласия); не ансамбль — None."""
        if self.ensemble is None:
            return None
        return [estimates[n].cone for n in self.ensemble.members if n in estimates and self._ok(estimates[n])]


_RULE_PART = re.compile(r"^(?:cone-?[\d.e+-]+|roll.*|shift-?[\d.e+-]+|m-?[\d.e+-]+|s(?:None|-?[\d.e+-]+)|u:.*)$")
_GUARD_PART = re.compile(r"^g(.*?)>.*$")
_ISO_SUFFIX = re.compile(r"\+iso\d+$")


def model_version(version: Optional[str]) -> str:
    """Версия из базы → версия ответов оценщиков (как ``PoseFilter.version``), с припиской «+iso», если была.

    До F13 (ревью 4.12) в версию фильтра входили и пороги (``…|cone15|roll15.0|m0|sNone|gX>Y|shift…|u:…|…``):
    такие строки приводятся к нынешнему виду, чтобы смена порога не перезапускала модели позы."""
    text = str(version or "")
    m = _ISO_SUFFIX.search(text)
    tail = m.group(0) if m else ""
    parts = (text[: m.start()] if m else text).split("|")
    out = parts[:1]
    for part in parts[1:]:
        if "=" not in part and _RULE_PART.match(part):
            continue
        g = _GUARD_PART.match(part) if "=" not in part else None
        out.append(f"g{g.group(1)}" if g else part)
    return "|".join(out) + tail


def required_weights(cfg, *, selection: Optional[dict] = None, fallback_heads: int = 2) -> dict[str, list[str]]:
    """Веса, нужные фильтру позы: выбранные оценщики, страховка и первые запасные → {вес: [оценщики]}.

    Их качает ``--upgrade`` / проверяет ``doctor`` (весь каталог — ``models download``).
    """
    if not getattr(cfg, "pose_filter", True):
        return {}
    flt = PoseFilter.from_config(cfg, selection=selection if selection is not None else (read_selection() or {}),
                                 log=lambda _m: None)
    names = [*flt.primary, *((flt.guard,) if flt.guard else ())]
    names += [n for n in flt.fallback_order if n not in names][:fallback_heads]
    out: dict[str, list[str]] = {}
    for name in names:
        for weight in backends.create(name).weights:
            out.setdefault(weight, []).append(name)
    return out
