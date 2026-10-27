"""Раскладка лиц по решению — одна для настоящего разбора (``data/photos``) и прогона по папке (``test_samples``).

``faces/accepted/…`` — годные; ``faces/uncertain/…`` — нужен взгляд человека (поза у
границы конуса, оценщики спорят — только при ``pose_uncertain = ask``, по умолчанию это
отказ); ``faces/rejected/<причина>/…`` — отбракованные.
Ложные срабатывания (не лица) в ``faces`` не кладутся вовсе.
"""

from __future__ import annotations

import os
from typing import Optional

ACCEPTED, UNCERTAIN, REJECTED = "accepted", "uncertain", "rejected"


def face_bucket(decision: str, reason: Optional[str]) -> str:
    """Подпапка лица: accepted | uncertain | rejected/<причина>."""
    if decision == "reject":
        return os.path.join(REJECTED, reason or "other")
    if decision == "uncertain":
        return UNCERTAIN
    return ACCEPTED


def bucket_for_reason(reject_reason: Optional[str], pose_decision: Optional[str] = None) -> str:
    """Для лица из базы: причина отказа → rejected/…; иначе uncertain по позе; иначе accepted."""
    if reject_reason:
        return face_bucket("reject", reject_reason)
    if pose_decision == "uncertain":
        return UNCERTAIN
    return ACCEPTED
