"""Время проекта: всегда UTC, пояс берётся с устройства.

Запись и показ: ``12.09.2026 19:57:23 UTC``.
Старый ISO (``2026-09-12T19:57:23+00:00``) при чтении тоже понимаем.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

DISPLAY_FORMAT = "%d.%m.%Y %H:%M:%S UTC"


def now_utc() -> datetime:
    """Текущий момент: часы и пояс устройства → UTC, без микросекунд."""
    local = datetime.now().astimezone()
    return local.astimezone(timezone.utc).replace(microsecond=0)


def stamp(moment: Optional[datetime] = None) -> str:
    """Строка для журналов, логов и новых записей в SQLite."""
    dt = moment if moment is not None else now_utc()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.replace(microsecond=0).strftime(DISPLAY_FORMAT)


def parse(value: Optional[str]) -> Optional[datetime]:
    """Разобрать наш формат или ISO. Результат всегда UTC."""
    text = (value or "").strip()
    if not text:
        return None
    if text.endswith(" UTC"):
        try:
            return datetime.strptime(text, DISPLAY_FORMAT).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    normalized = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.replace(microsecond=0)


def display(value: Optional[str]) -> str:
    """Для экрана: привести любую понятную метку к ``12.09.2026 19:57:23 UTC``."""
    dt = parse(value)
    if dt is None:
        return (value or "").strip()
    return stamp(dt)
