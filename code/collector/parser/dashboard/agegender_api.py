"""Возраст и пол в дашборде (только чтение): разбор лица и отчёт исследования.

* ``GET /api/agegender/face/<id>[?live=1]`` — разбор возраста и пола лица (``analysis/agegender_explain``):
  из базы мгновенно, с ``live=1`` — модели заново на лице (кэш рядом с ``analysis.sqlite``);
* ``GET /api/agegender/report`` — таблицы исследования из ``configs/age_gender_selected.yaml``.
"""

from __future__ import annotations

import os
from typing import Any, Optional

PREFIX = "/api/agegender/"


def handle_get(path: str, query: dict[str, list[str]], ctx: Any) -> Optional[tuple[int, Any]]:
    """(код, объект для JSON) или None — маршрут не наш."""
    if not path.startswith(PREFIX):
        return None
    route = path[len(PREFIX):]
    if route == "report":
        from ..analysis import agegender, agegender_report

        return 200, agegender_report.tables(agegender.selection())
    if route.startswith("face/"):
        try:
            face_id = int(route[len("face/"):])
        except ValueError:
            return 400, {"error": "номер лица — число"}
        if not os.path.isfile(ctx.analysis_path):
            return 404, {"error": "анализ ещё не запускался"}
        from ..analysis import agegender_explain
        from ..db.connection import Database

        db = Database(ctx.analysis_path, read_only=True)  # GET: только чтение (D-067)
        try:
            data = agegender_explain.explain(
                db, face_id, data_dir=ctx.data_dir,
                cache_dir=os.path.join(os.path.dirname(ctx.analysis_path), "agegender_explain"),
                live_run=(query.get("live") or [""])[0] == "1")
        finally:
            db.close()
        return (200, data) if data else (404, {"error": "нет лица"})
    return 404, {"error": "нет такого раздела"}
