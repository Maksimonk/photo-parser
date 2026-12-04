"""Фильтры таблиц дашборда: выбранные значения + период по времени."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Iterable, Optional, Sequence

from .. import clock, urls

EMPTY = "(пусто)"
_DATE_ONLY = re.compile(r"^\d{2}\.\d{2}\.\d{4}$")
_URL_FIELDS = frozenset({"url", "page_url", "source_url"})


def parse_filters(raw: Optional[str]) -> dict[str, dict[str, Any]]:
    """JSON из query. Пустое / битое — нет фильтра (скачивается всё)."""
    text = (raw or "").strip()
    if not text or text in ("{}", "null"):
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key, spec in data.items():
        if not isinstance(key, str) or not key or not isinstance(spec, dict):
            continue
        item: dict[str, Any] = {}
        selected = spec.get("in")
        if isinstance(selected, list):
            item["in"] = ["" if value is None else str(value) for value in selected]
        # «кроме этих» — когда значений больше, чем помещается в окно фильтра (facets_for cap)
        excluded = spec.get("out")
        if isinstance(excluded, list) and excluded:
            item["out"] = ["" if value is None else str(value) for value in excluded]
        gt = str(spec.get("gt") or "").strip()
        lt = str(spec.get("lt") or "").strip()
        if gt:
            item["gt"] = gt
        if lt:
            item["lt"] = lt
        if item:
            out[key] = item
    return out


def parse_bound(value: Optional[str], *, end_of_day: bool = False) -> Optional[datetime]:
    """«Больше/меньше, чем»: наш штамп, ISO или только дата ``12.09.2026``."""
    text = (value or "").strip()
    if not text:
        return None
    if _DATE_ONLY.match(text):
        suffix = " 23:59:59 UTC" if end_of_day else " 00:00:00 UTC"
        text = text + suffix
    parsed = clock.parse(text)
    if parsed is not None:
        return parsed
    if not text.endswith("UTC"):
        return clock.parse(text + " UTC")
    return None


def display_value(value: Any) -> str:
    if value is None or value == "":
        return EMPTY
    return str(value)


def cell_key(value: Any) -> str:
    if value is None or value == "":
        return ""
    return str(value)


def _in_selected(field: str, text: str, selected: Sequence[str]) -> bool:
    if text in selected:
        return True
    if field not in _URL_FIELDS:
        return False
    return any(item != "" and urls.same_page_url(text, item) for item in selected)


def row_matches(row: dict[str, Any], filters: dict[str, dict[str, Any]]) -> bool:
    for field, spec in filters.items():
        raw = row.get(field)
        text = cell_key(raw)
        selected = spec.get("in")
        if selected is not None and not _in_selected(field, text, selected):
            return False
        excluded = spec.get("out")
        if excluded and _in_selected(field, text, excluded):
            return False
        if "gt" in spec or "lt" in spec:
            moment = clock.parse(str(raw)) if raw not in (None, "") else None
            if "gt" in spec:
                bound = parse_bound(spec["gt"], end_of_day=False)
                if bound is not None and (moment is None or moment < bound):
                    return False
            if "lt" in spec:
                bound = parse_bound(spec["lt"], end_of_day=True)
                if bound is not None and (moment is None or moment > bound):
                    return False
    return True


def apply_filters(
    rows: Iterable[dict[str, Any]], filters: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    if not filters:
        return list(rows)
    return [row for row in rows if row_matches(row, filters)]


def facets_for(
    rows: Iterable[dict[str, Any]], columns: Sequence[str], *, cap: int = 400
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for column in columns:
        seen: set[str] = set()
        values: list[str] = []
        for row in rows:
            label = display_value(row.get(column))
            if label in seen:
                continue
            seen.add(label)
            values.append(label)
            if len(values) >= cap:
                break
        values.sort(key=lambda item: (item == EMPTY, item.casefold()))
        out[column] = values
    return out
