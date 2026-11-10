"""Строгий отбор в «Разметке» (D-057): ручное решение по отсеянному лицу.

``POST /api/review/selection`` — ``{"face_id": N, "value": "accept" | "reject" | null}``:
«всё же годное», «подтвердить отказ», снять решение. Действует сразу (причина отказа лица),
живёт ручной меткой ``selection`` — анализ её не перетирает.
"""

from __future__ import annotations

from typing import Any

from ..db.connection import Database


def post_selection(db: Database, body: dict, *, reviewer: str, now: float) -> tuple[int, Any]:
    from ..analysis import strict

    value = body.get("value")
    if value in ("", "none"):
        value = None
    result = strict.set_selection(db, int(body["face_id"]), value, reviewer=reviewer, now=now)
    return 200, result
