"""Выравнивание лица к 0° (наклон головы набок, roll) — голосованием нескольких мер, без человека.

Наклон меряют независимо: линия глаз по 5 точкам детектора и наклон головы у каждого оценщика
позы фильтра «анфас» (сети по кропу лица и модель по 68 точкам). Итог — медиана голосов: одна
ошибка не уводит угол. Цель — линия глаз по горизонтали: если глаза и оценщики расходятся
больше ``AGREE_MAX`` (так бывает у повёрнутых лиц: наклон головы в 3D ≠ наклон глаз на снимке;
у годных лиц на копии базы — не больше 6°), берётся линия глаз. Поворот — вокруг центра лица.

Кадр и сам поворот — ``analysis/frame.py``: кадр не сдвигается, часть за краем фото — чёрная
(решение владельца 2026-10-29: «лицо на месте» важнее краёв).

Итог по лицу — таблица ``face_level``: измеренный наклон, голоса, на сколько повёрнут кроп и
почему, если не повёрнут. Исходные фото не меняются.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

LEVEL_MIN = 1.0  # градусы: меньше — не поворачивать (на глаз не видно, а пиксели портятся)
LEVEL_MAX = 30.0  # больше — точки и модели ненадёжны, наклон такой силы — повод посмотреть
MAX_ROLL_VOTE = 60.0  # голос модели сильнее — сбой, не голос
AGREE_MAX = 6.0  # градусы: глаза и медиана оценщиков расходятся сильнее — по линии глаз
EYE_VOTE = "глаза"  # имя голоса «линия глаз по 5 точкам детектора»
VERSION = "level-v2"  # меняется вместе с правилами — кропы пересобираются


@dataclass
class Level:
    measured: Optional[float]  # наклон головы, градусы; > 0 — по часовой (как roll анализа)
    votes: dict[str, float]
    rule: str = "медиана голосов"

    @property
    def wanted(self) -> Optional[float]:
        """Угол поворота кропа или None (наклон мал, велик или неизвестен)."""
        m = self.measured
        return m if m is not None and LEVEL_MIN <= abs(m) <= LEVEL_MAX else None


def eye_line(landmarks: Any) -> Optional[float]:
    """Наклон линии глаз по 5 точкам (первые две — глаза слева направо по снимку)."""
    pts = landmarks
    if isinstance(pts, str):
        try:
            pts = json.loads(pts)
        except ValueError:
            return None
    try:
        (xa, ya), (xb, yb) = [(float(p[0]), float(p[1])) for p in list(pts)[:2]]
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(v) for v in (xa, ya, xb, yb)) or xb - xa <= 0:
        return None
    return math.degrees(math.atan2(yb - ya, xb - xa))


def measure(landmarks: Any, model_rolls: dict[str, Optional[float]]) -> Level:
    """Голоса и их медиана."""
    votes: dict[str, float] = {}
    eye = eye_line(landmarks)
    if eye is not None:
        votes[EYE_VOTE] = round(eye, 2)
    for name, roll in sorted(model_rolls.items()):
        if roll is not None and math.isfinite(roll) and abs(roll) <= MAX_ROLL_VOTE:
            votes[name] = round(float(roll), 2)
    if not votes:
        return Level(None, votes)
    models = [v for k, v in votes.items() if k != EYE_VOTE]
    if eye is not None and models and abs(eye - statistics.median(models)) > AGREE_MAX:
        gap = abs(eye - statistics.median(models))
        return Level(round(eye, 2), votes, f"по линии глаз: оценщики расходятся с ней на {gap:.0f}° (лицо повёрнуто)")
    return Level(round(statistics.median(votes.values()), 2), votes)


def model_rolls(query_all: Callable[..., Sequence[Any]], face_ids: Iterable[int]) -> dict[int, dict[str, float]]:
    """Наклон по каждому оценщику позы (``face_pose``) для лиц; ``query_all(sql, params)``."""
    ids = [int(i) for i in face_ids]
    out: dict[int, dict[str, float]] = {}
    for i in range(0, len(ids), 900):
        part = ids[i:i + 900]
        rows = query_all(f"SELECT face_id, backend, roll FROM face_pose WHERE error IS NULL AND roll IS NOT NULL "
                         f"AND face_id IN ({', '.join('?' * len(part))})", part)
        for r in rows:
            out.setdefault(int(r["face_id"]), {})[str(r["backend"])] = float(r["roll"])
    return out


def attach(query_all: Callable[..., Sequence[Any]], faces: Sequence[dict[str, Any]]) -> None:
    """Каждому лицу — ``level`` (``Level``) по его точкам и сохранённым ответам оценщиков."""
    rolls = model_rolls(query_all, [f["face_id"] for f in faces if f.get("face_id") is not None])
    for f in faces:
        f["level"] = measure(f.get("landmarks_json") or f.get("landmarks"),
                             rolls.get(int(f["face_id"]), {}) if f.get("face_id") is not None else {})


def decide(level: Optional[Level]) -> tuple[float, str]:
    """На сколько повернуть кроп и почему — пояснение для ``face_level.note``."""
    if level is None or level.measured is None:
        return 0.0, "наклон не измерить (нет точек и ответов оценщиков)"
    angle = level.wanted
    if angle is None:
        if abs(level.measured) < LEVEL_MIN:
            return 0.0, f"наклон {level.measured:+.1f}° — поворачивать не нужно"
        return 0.0, f"наклон {level.measured:+.1f}° больше {LEVEL_MAX:g}° — не поворачиваю (ненадёжно)"
    return float(angle), f"выпрямлено на {angle:+.1f}° ({level.rule})"


# --- запись в базу --------------------------------------------------------------------------


def store(db: Any, rows: Iterable[tuple[int, Level, float, str]], now: float) -> int:
    """``face_level``: измеренный наклон, голоса, на сколько повёрнут кроп, пояснение (без своей транзакции)."""
    n = 0
    for face_id, lvl, rotated, note in rows:
        db.execute(
            "INSERT INTO face_level (face_id, measured, votes_json, rotated, note, computed_at) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(face_id) DO UPDATE SET measured = excluded.measured, "
            "votes_json = excluded.votes_json, rotated = excluded.rotated, note = excluded.note, "
            "computed_at = excluded.computed_at",
            (int(face_id), lvl.measured, json.dumps(lvl.votes, ensure_ascii=False), round(rotated, 2), note, now))
        n += 1
    return n
