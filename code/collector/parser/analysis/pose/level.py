"""Выравнивание лица к 0° (наклон головы набок, roll) — голосованием нескольких мер, без человека.

Наклон меряют независимо: линия глаз по 5 точкам детектора и наклон головы у каждого оценщика
позы фильтра «анфас» (сети по кропу лица и модель по 68 точкам). Итог — медиана голосов: одна
ошибка не уводит угол. Цель — линия глаз по горизонтали: если глаза и оценщики расходятся
больше ``AGREE_MAX`` (так бывает у повёрнутых лиц: наклон головы в 3D ≠ наклон глаз на снимке;
у годных лиц на копии базы — не больше 6°), берётся линия глаз. Поворот — вокруг центра лица.

Края не дорисовываются никогда (решение владельца): если повёрнутый кадр выходит за фото, кадр
сдвигается и сужается (лицо при этом целиком в кадре, с полем) до первого, что помещается; не
поместился и самый узкий — кадр как есть, без поворота, и причина записывается.

Итог по лицу — таблица ``face_level``: измеренный наклон, голоса, на сколько повёрнут кроп и
почему, если не повёрнут. Исходные фото не меняются.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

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


# --- кадр с поворотом, без дорисовки краёв --------------------------------------------------


def _inside(m_back: np.ndarray, box: tuple[float, float, float, float], img_w: int, img_h: int) -> bool:
    x0, y0, x1, y1 = box
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64)
    src = corners @ m_back[:, :2].T + m_back[:, 2]
    return bool(src[:, 0].min() >= 0 and src[:, 1].min() >= 0 and src[:, 0].max() <= img_w
                and src[:, 1].max() <= img_h)


def fit_rotated(box: tuple[int, int, int, int], face: tuple[float, float, float, float], angle: float,
                img_w: int, img_h: int, *, min_margin: float = 0.12, steps: int = 14) -> Optional[tuple[int, int, int, int]]:
    """Кадр (в осях выпрямленного фото) той же пропорции, что ``box``, целиком внутри повёрнутого фото.

    Сначала ``box`` как есть; не помещается — сдвиги и сужение вокруг лица (лицо ``face`` =
    x, y, w, h — целиком в кадре, с полем ``min_margin`` его размера). Ничего — None.
    """
    import cv2

    x0, y0, x1, y1 = box
    fx, fy, fw, fh = face
    cx, cy = fx + fw / 2.0, fy + fh / 2.0
    back = cv2.invertAffineTransform(cv2.getRotationMatrix2D((cx, cy), angle, 1.0))
    if _inside(back, (x0, y0, x1, y1), img_w, img_h):
        return box
    bw, bh = x1 - x0, y1 - y0
    need_w, need_h = fw * (1 + 2 * min_margin), fh * (1 + 2 * min_margin)
    s_min = max(need_w / bw, need_h / bh)
    if s_min > 1.0:
        return None
    for k in range(steps + 1):
        s = 1.0 - (1.0 - s_min) * k / steps
        w, h = bw * s, bh * s
        # предпочтение — та же композиция вокруг лица, что у исходного кадра
        px0, py0 = cx + (x0 - cx) * s, cy + (y0 - cy) * s
        lo_x, hi_x = fx + fw * (1 + min_margin) - w, fx - fw * min_margin
        lo_y, hi_y = fy + fh * (1 + min_margin) - h, fy - fh * min_margin
        if lo_x > hi_x or lo_y > hi_y:
            continue
        options = []
        for tx in np.linspace(lo_x, hi_x, 9):
            for ty in np.linspace(lo_y, hi_y, 9):
                options.append((abs(tx - px0) + abs(ty - py0), tx, ty))
        for _, tx, ty in sorted(options):
            cand = (tx, ty, tx + w, ty + h)
            if _inside(back, cand, img_w, img_h):
                return tuple(int(round(v)) for v in cand)  # type: ignore[return-value]
    return None


def cut(bgr: np.ndarray, box: tuple[int, int, int, int], face: tuple[float, float, float, float],
        level: Optional[Level]) -> tuple[np.ndarray, float, str]:
    """Кроп ``box`` с выравниванием: (снимок, на сколько повёрнут, пояснение)."""
    import cv2

    x0, y0, x1, y1 = box
    plain = bgr[max(0, y0):max(0, y1), max(0, x0):max(0, x1)].copy()
    angle = level.wanted if level is not None else None
    if level is None or level.measured is None:
        return plain, 0.0, "наклон не измерить (нет точек и ответов оценщиков)"
    if angle is None:
        if abs(level.measured) < LEVEL_MIN:
            return plain, 0.0, f"наклон {level.measured:+.1f}° — поворачивать не нужно"
        return plain, 0.0, f"наклон {level.measured:+.1f}° больше {LEVEL_MAX:g}° — не поворачиваю (ненадёжно)"
    img_h, img_w = bgr.shape[:2]
    fitted = fit_rotated(box, face, angle, img_w, img_h)
    if fitted is None:
        return plain, 0.0, f"наклон {angle:+.1f}°, но повёрнутый кадр не помещается в фото (лицо у края) — как есть"
    fx, fy, fw, fh = face
    m = cv2.getRotationMatrix2D((fx + fw / 2.0, fy + fh / 2.0), angle, 1.0)
    bx0, by0, bx1, by1 = fitted
    m[0, 2] -= bx0
    m[1, 2] -= by0
    out = cv2.warpAffine(bgr, m, (bx1 - bx0, by1 - by0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    note = f"выпрямлено на {angle:+.1f}° ({level.rule})"
    if fitted != tuple(box):
        note += " (кадр сдвинут/сужен: иначе выходил за фото)"
    return out, float(angle), note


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
