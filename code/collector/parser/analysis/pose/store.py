"""Поза в базе анализа: ответы оценщиков (``face_pose``) и итог по лицу (``face_pose_decision``).

Итог применяет этап качества: решение reject → причина отказа (``pose_not_frontal`` /
``pose_tilted``; отказ «не уверен» — тоже ``pose_not_frontal``: анфас не подтверждён,
подробность — в ``face_pose_decision.reason``); uncertain (настройка ``pose_uncertain =
ask``) → вопрос человеку (флаг «поворот головы»). Ручная метка «поворот головы» сильнее
моделей: «анфас» — годно, иначе — отказ ``pose_not_frontal``.
"""

from __future__ import annotations

import json
from typing import Optional

from ...db.connection import Database
from .cone import KEEP, REASON_CONE, REASON_ROLL, REJECT, UNCERTAIN

POSE_REASONS = frozenset({REASON_CONE, REASON_ROLL})  # причины отказа, которые ставит фильтр позы
POSE_CHECK = "head_pose"  # вопрос человеку при uncertain — атрибут «поворот головы»


def store_outcome(db: Database, face_id: int, outcome, filter_version: str, now: float) -> None:
    """Записать ответы оценщиков и итог (без своей транзакции)."""
    db.execute("DELETE FROM face_pose WHERE face_id = ?", (face_id,))
    for name, est in outcome.estimates.items():
        db.execute(
            "INSERT INTO face_pose (face_id, backend, yaw, pitch, roll, cone, confidence, runtime_ms, error, "
            "computed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (face_id, name, est.yaw, est.pitch, est.roll, est.cone, est.confidence, round(est.runtime_ms, 2),
             est.error, now))
    fin = outcome.final
    db.execute(
        """
        INSERT INTO face_pose_decision (face_id, filter_version, used, fallback, yaw, pitch, roll, cone, spread,
            confidence, decision, reason, computed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(face_id) DO UPDATE SET filter_version = excluded.filter_version, used = excluded.used,
            fallback = excluded.fallback, yaw = excluded.yaw, pitch = excluded.pitch, roll = excluded.roll,
            cone = excluded.cone, spread = excluded.spread, confidence = excluded.confidence,
            decision = excluded.decision, reason = excluded.reason, computed_at = excluded.computed_at
        """,
        (face_id, filter_version, outcome.used, int(outcome.fallback), fin.yaw, fin.pitch, fin.roll, fin.cone,
         fin.spread, fin.confidence, outcome.decision.decision, outcome.decision.reason, now))


def images_missing_pose(db: Database, filter_version: str) -> list[str]:
    """Картинки с лицами (кроме ложных), где итога позы нет или он посчитан другим фильтром.

    Отбракованные картинки (стали дублем после детекции) не в счёт: этап позы их пропускает,
    иначе они вставали бы в очередь при каждом запуске.
    """
    from ..quality import NOT_REAL_FACES

    marks = ",".join("?" * len(NOT_REAL_FACES))
    rows = db.query_all(
        f"SELECT DISTINCT f.sha256 FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 "
        f"LEFT JOIN face_pose_decision d ON d.face_id = f.face_id "
        f"WHERE a.status != 'rejected' AND COALESCE(f.reject_reason, '') NOT IN ({marks}) "
        f"AND (d.face_id IS NULL OR d.filter_version != ?)", (*sorted(NOT_REAL_FACES), filter_version))
    return [r["sha256"] for r in rows]


def decision_of(db: Database, face_id: int) -> Optional[dict]:
    row = db.query_one("SELECT * FROM face_pose_decision WHERE face_id = ?", (face_id,))
    return dict(row) if row else None


def manual_pose(db: Database, face_id: int) -> Optional[str]:
    """Текущая ручная метка «поворот головы» (frontal / slight_turn / …) или None."""
    row = db.query_one("SELECT value FROM manual_labels WHERE face_id = ? AND attribute = ? "
                       "AND superseded_by IS NULL ORDER BY id DESC LIMIT 1", (face_id, POSE_CHECK))
    return row["value"] if row and row["value"] else None


def effective(db: Database, face_id: int) -> tuple[str, Optional[str]]:
    """(решение, причина) по позе с учётом ручной метки: keep | reject | uncertain."""
    manual = manual_pose(db, face_id)
    if manual is not None and manual != "unable_to_identify":
        return (KEEP, None) if manual == "frontal" else (REJECT, REASON_CONE)
    d = decision_of(db, face_id)
    if d is None:
        return KEEP, None  # позу ещё не считали — не мешаем остальному анализу
    if d["decision"] == REJECT and d["reason"] not in POSE_REASONS:
        return REJECT, REASON_CONE  # «не уверен» / «не оценить» → отказ: анфас не подтверждён
    return d["decision"], d["reason"]


def flag_text(d: dict) -> str:
    parts = [f"поворот головы у границы: конус {d['cone']:.0f}°" if d.get("cone") is not None
             else "позу не удалось оценить"]
    if d.get("spread") is not None:
        parts.append(f"оценщики расходятся на {d['spread']:.0f}°")
    if d.get("used"):
        parts.append(f"оценка: {d['used']}")
    return "; ".join(parts)


def details(d: dict) -> str:
    return json.dumps({k: d.get(k) for k in ("yaw", "pitch", "roll", "cone", "spread", "used", "decision", "reason")},
                      ensure_ascii=False)


def keep_decision() -> str:
    return KEEP


def uncertain() -> str:
    return UNCERTAIN
