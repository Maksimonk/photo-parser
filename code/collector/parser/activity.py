"""Журнал действий: таблица TSV ``data/database/activity.log``.

Новое действие в коде — вызов ``log(action, where, detail, level=…)``.
Без этого вызова событие на вкладке «Журнал» не появится. Любая новая
функция, которую видно пользователю (запуск, сброс, скачивание, настройка),
должна писать сюда.

Уровни: ``info`` / ``ok`` / ``warn`` / ``error``.
Строка: время, уровень, действие, место, суть.
"""

from __future__ import annotations

import os
import threading
from typing import Optional

from . import clock, config

_LOCK = threading.Lock()
_HEADER = "# at\tlevel\taction\twhere\tdetail\n"
_MAX_BYTES = 8 * 1024 * 1024
_KEEP_BYTES = 2 * 1024 * 1024
_LEVELS = frozenset({"info", "ok", "warn", "error"})


def log(
    action: str,
    where: str = "",
    detail: str = "",
    *,
    level: str = "info",
) -> None:
    """Записать одно действие. Не печатает в терминал — для этого есть print / errors."""
    if level not in _LEVELS:
        level = "info"
    action = (action or "").replace("\t", " ").replace("\n", " ").strip() or "event"
    where = (where or "").replace("\t", " ").replace("\n", " ")
    detail = (detail or "").replace("\t", " ").replace("\n", " ")
    line = f"{clock.stamp()}\t{level}\t{action}\t{where}\t{detail}\n"
    path = config.activity_log_path()
    encoded = line.encode("utf-8", errors="replace")
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with _LOCK:
            _rotate_if_needed(path)
            write_header = not os.path.isfile(path) or os.path.getsize(path) == 0
            with open(path, "ab") as fh:
                if write_header:
                    fh.write(_HEADER.encode("utf-8"))
                fh.write(encoded)
    except OSError:
        # журнал — вспомогательный: нет прав/места/только чтение — команда не должна
        # падать после уже сделанной работы (раньше migrate терял свой отчёт)
        pass


def read_entries(*, limit: Optional[int] = 200) -> list[dict[str, str]]:
    """Хвост журнала. ``limit=None`` — все строки."""
    path = config.activity_log_path()
    if not os.path.isfile(path):
        return []
    entries: list[dict[str, str]] = []
    with _LOCK:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t", 4)
                if len(parts) < 5:
                    continue
                entries.append(
                    {
                        "at": parts[0],
                        "level": parts[1],
                        "action": parts[2],
                        "where": parts[3],
                        "detail": parts[4],
                    }
                )
    if limit is None:
        return entries
    return entries[-max(1, min(int(limit), 5000)) :]


def count_entries() -> int:
    path = config.activity_log_path()
    if not os.path.isfile(path):
        return 0
    total = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            if raw and not raw.startswith("#"):
                total += 1
    return total


def _rotate_if_needed(path: str) -> None:
    if not os.path.isfile(path):
        return
    size = os.path.getsize(path)
    if size <= _MAX_BYTES:
        return
    with open(path, "rb") as fh:
        fh.seek(max(0, size - _KEEP_BYTES), os.SEEK_SET)
        tail = fh.read()
    if b"\n" in tail:
        tail = tail.split(b"\n", 1)[1]
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(_HEADER.encode("utf-8"))
        fh.write(tail)
    os.replace(tmp, path)
