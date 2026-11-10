"""Вкладка «Баланс датасета» в «Разметке»: JSON и CSV поверх ``analysis/balance.py`` (только чтение).

* ``GET /api/balance?scope=good|all&unit=faces|persons&exclude=age_group:0-12,…`` — распределения,
  перекрёстные таблицы, сайты;
* ``GET /api/balance.csv?…`` — то же таблицей (UTF-8, «;», открывается в Excel).
"""

from __future__ import annotations

from typing import Any, Iterator, Optional


def _one(query: dict[str, list[str]], key: str, default: str) -> str:
    values = query.get(key)
    return values[0] if values and values[0] else default


def _report(query: dict[str, list[str]], ctx: Any) -> Optional[dict[str, Any]]:
    from ..analysis import balance
    from .review_api import _analysis_config, _db

    db = _db(ctx.analysis_path)
    if db is None:
        return None
    try:
        return balance.report(db, _analysis_config(), scope=_one(query, "scope", "good"),
                              unit=_one(query, "unit", "faces"),
                              exclude=balance.parse_exclude(_one(query, "exclude", "")),
                              collector_path=ctx.db_path)
    finally:
        db.close()


def handle_get(path: str, query: dict[str, list[str]], ctx: Any) -> Optional[tuple[int, Any]]:
    """(код, объект для JSON) или None — маршрут не наш."""
    if path != "/api/balance":
        return None
    try:
        doc = _report(query, ctx)
    except ValueError as exc:
        return 400, {"error": str(exc)}
    if doc is None:
        return 200, {"empty": True, "message": "анализ ещё не запускался: python -m scraper analyze"}
    return 200, doc


def csv_chunks(query: dict[str, list[str]], ctx: Any) -> Optional[Iterator[bytes]]:
    from ..analysis import balance

    doc = _report(query, ctx)
    return None if doc is None else balance.table_csv(doc)
