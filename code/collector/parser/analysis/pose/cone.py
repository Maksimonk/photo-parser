"""Конус «анфас»: угол между направлением лица и осью камеры и решение по нему.

Направление лица после поворота yaw (вокруг вертикали) и pitch (вокруг горизонтали)
— вектор (−sin y·cos p, sin p, cos y·cos p) в осях кадра; его угол с осью камеры θ:

    cos θ = cos(yaw) · cos(pitch)

Это верно для любого порядка поворотов yaw/pitch (проверено тестом), а roll —
поворот в плоскости кадра — θ не меняет. Отдельные пороги по осям не годятся:
углы «квадрата» yaw = pitch = 15° дают θ ≈ 21°.

Знаки углов (как во всём анализе): yaw > 0 — нос к левому краю кадра,
pitch > 0 — голова опущена, roll > 0 — линия глаз по часовой. Для конуса знак не важен.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

KEEP = "keep"
REJECT = "reject"
UNCERTAIN = "uncertain"

REASON_CONE = "pose_not_frontal"  # направление лица вне конуса
REASON_ROLL = "pose_tilted"  # голова завалена в плоскости кадра сильнее порога
REASON_UNCERTAIN = "pose_uncertain"  # у границы конуса или оценщики спорят
REASON_UNKNOWN = "pose_unknown"  # ни один оценщик не дал позу


def cone_angle(yaw: float, pitch: float) -> float:
    """Угол (градусы) между направлением лица и осью камеры."""
    c = math.cos(math.radians(yaw)) * math.cos(math.radians(pitch))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def facing_vector(yaw: float, pitch: float) -> np.ndarray:
    """Единичный вектор «куда смотрит лицо» в осях кадра: x — вправо, y — вниз, z — к камере.

    yaw > 0 — нос к левому краю (x < 0), pitch > 0 — голова опущена (y > 0).
    """
    y, p = math.radians(yaw), math.radians(pitch)
    return np.array([-math.sin(y) * math.cos(p), math.sin(p), math.cos(y) * math.cos(p)])


def angle_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Угол (градусы) между направлениями двух оценок (yaw, pitch) — мера расхождения."""
    c = float(np.dot(facing_vector(*a), facing_vector(*b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


@dataclass(frozen=True)
class ConeRules:
    """Пороги фильтра (из настроек анализа; в коде — только значения по умолчанию).

    * ``max_cone`` — лицо годно, если угол конуса ≤ этого (градусы);
    * ``max_roll`` — допустимый наклон в плоскости кадра; ``None`` — не проверять
      (roll записывается всегда — для последующего выравнивания);
    * ``margin`` — полоса у границы [max_cone − margin, max_cone + margin]:
      ответ ``uncertain`` (вопрос человеку) вместо keep/reject; 0 — без полосы;
    * ``max_spread`` — оценщики ансамбля расходятся по направлению сильнее — ``uncertain``;
      ``None`` — не проверять;
    * ``shift`` — сдвиг порога решения по оценке: годно, если оценка конуса
      ≤ ``max_cone + shift`` (подбирается на валидации: у разных оценщиков своё смещение
      у границы; правило «15°» при этом не меняется — по нему считаются метрики).
    """

    max_cone: float = 15.0
    max_roll: Optional[float] = 15.0
    margin: float = 0.0
    max_spread: Optional[float] = None
    # страховка: независимый (обычно дешёвый) оценщик видит конус больше этого, а итог —
    # «годно» → uncertain (ловит редкие грубые промахи одной модели: профиль принят за анфас)
    guard_max: Optional[float] = None
    shift: float = 0.0
    # единогласие (D-062): годно, только если КАЖДЫЙ ответивший участник ансамбля видит конус
    # ≤ порога решения + ``unanimous_slack``; иначе (или ансамбль на лице не собрался и решает
    # запасной оценщик) — uncertain: «поворот неясен». Выбрано на AFLW2000-3D (валидация), проверено на тесте и BIWI
    unanimous: bool = False
    unanimous_slack: float = 0.0

    @property
    def threshold(self) -> float:
        """Порог решения по оценке конуса (градусы)."""
        return self.max_cone + self.shift

    def to_dict(self) -> dict:
        return {"max_cone": self.max_cone, "max_roll": self.max_roll, "margin": self.margin,
                "max_spread": self.max_spread, "guard_max": self.guard_max, "shift": self.shift,
                "unanimous": self.unanimous, "unanimous_slack": self.unanimous_slack}

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "ConeRules":
        data = data or {}
        roll = data.get("max_roll", 15.0)
        spread = data.get("max_spread")
        guard = data.get("guard_max")
        return cls(max_cone=float(data.get("max_cone", 15.0)),
                   max_roll=None if roll is None else float(roll),
                   margin=float(data.get("margin", 0.0) or 0.0),
                   max_spread=None if spread is None else float(spread),
                   guard_max=None if guard is None else float(guard),
                   shift=float(data.get("shift", 0.0) or 0.0),
                   unanimous=bool(data.get("unanimous", False)),
                   unanimous_slack=float(data.get("unanimous_slack", 0.0) or 0.0))

    @property
    def member_limit(self) -> float:
        """Единогласие: конус каждого участника — не больше этого (градусы)."""
        return self.threshold + self.unanimous_slack


@dataclass(frozen=True)
class Decision:
    decision: str  # keep | reject | uncertain
    reason: Optional[str]  # None у keep


def decide(yaw: Optional[float], pitch: Optional[float], roll: Optional[float], rules: ConeRules,
           *, spread: Optional[float] = None, guard_cone: Optional[float] = None,
           member_cones: Optional[Sequence[float]] = None, fell_back: bool = False) -> Decision:
    """Решение по одной (итоговой) оценке позы; ``guard_cone`` — конус по оценщику-страховке.

    ``member_cones`` — конусы ответивших участников ансамбля, ``fell_back`` — ансамбль не ответил
    и решает запасной оценщик: при ``rules.unanimous`` оба случая дают uncertain, если согласия нет.
    """
    if yaw is None or pitch is None or not (math.isfinite(yaw) and math.isfinite(pitch)):
        return Decision(UNCERTAIN, REASON_UNKNOWN)
    if rules.max_spread is not None and spread is not None and spread > rules.max_spread:
        return Decision(UNCERTAIN, REASON_UNCERTAIN)
    theta = cone_angle(yaw, pitch)
    if rules.margin > 0 and abs(theta - rules.threshold) <= rules.margin:
        return Decision(UNCERTAIN, REASON_UNCERTAIN)
    if theta > rules.threshold:
        return Decision(REJECT, REASON_CONE)
    if rules.guard_max is not None and guard_cone is not None and guard_cone > rules.guard_max:
        return Decision(UNCERTAIN, REASON_UNCERTAIN)  # страховка не согласна: не анфас
    if rules.unanimous and not unanimous_ok(rules, member_cones, fell_back):
        return Decision(UNCERTAIN, REASON_UNCERTAIN)  # не все оценщики видят анфас: поворот неясен
    if rules.max_roll is not None and roll is not None and math.isfinite(roll) and abs(roll) > rules.max_roll:
        return Decision(REJECT, REASON_ROLL)
    return Decision(KEEP, None)


def unanimous_ok(rules: ConeRules, member_cones: Optional[Sequence[float]], fell_back: bool = False) -> bool:
    """Единогласие: все ответившие участники видят анфас.

    * ``member_cones`` None — решает одиночный оценщик, выбранный сам по себе (не ансамбль): проверять не с чем;
    * решает запасной оценщик (``fell_back``), а кто-то из участников ансамбля на этом лице ответил — ансамбль
      работает, но согласия нет: неясно. Не ответил ни один участник (обычно у них нет весов: так на
      установке без ``models download``) — решение запасного остаётся, как до D-062.
    """
    if fell_back:
        return not member_cones
    if not member_cones:
        return True
    return max(float(c) for c in member_cones) <= rules.member_limit


# что делать с ответом «не уверен»: отказ (по умолчанию — без ручной работы) или вопрос человеку
UNCERTAIN_REJECT = "reject"
UNCERTAIN_ASK = "ask"
UNCERTAIN_POLICIES = (UNCERTAIN_REJECT, UNCERTAIN_ASK)


def resolve(decision: Decision, policy: str) -> Decision:
    """Применить политику к «не уверен»: при ``reject`` — отказ с той же причиной (фильтр анфаса
    пропускает только подтверждённый анфас), при ``ask`` — без изменений (вопрос в «Разметке»)."""
    if decision.decision == UNCERTAIN and policy == UNCERTAIN_REJECT:
        return Decision(REJECT, decision.reason or REASON_UNCERTAIN)
    return decision
