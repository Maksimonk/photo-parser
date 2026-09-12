"""Журнал ошибок: терминал + ``data/database/errors.log``.

Строка: время, код, место, суть. Без общих фраз.
"""

from __future__ import annotations

import os
from typing import Optional

from . import clock, config

_HEADER = "# at\tcode\twhere\terror\n"


def report(code: str, where: str, error: str, *, quiet: bool = False) -> None:
    """Записать ошибку в файл и (по умолчанию) напечатать в терминал."""
    line = f"{clock.stamp()}\t{code}\t{where}\t{error}\n"
    path = config.errors_log_path()
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    write_header = not os.path.isfile(path) or os.path.getsize(path) == 0
    with open(path, "a", encoding="utf-8") as fh:
        if write_header:
            fh.write(_HEADER)
        fh.write(line)
    from .activity import log as activity_log

    activity_log(code, where, error, level="error")
    if not quiet:
        print(f"[!] {code}: {where}: {error}")


def report_exc(code: str, where: str, exc: BaseException) -> None:
    report(code, where, f"{type(exc).__name__}: {exc}")


def read_entries(*, limit: Optional[int] = 200) -> list[dict[str, str]]:
    """Прочитать ошибки из файла. ``limit=None`` — все строки."""
    path = config.errors_log_path()
    if not os.path.isfile(path):
        return []
    entries: list[dict[str, str]] = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 3)
            if len(parts) < 4:
                continue
            entries.append(
                {
                    "at": parts[0],
                    "code": parts[1],
                    "where": parts[2],
                    "error": parts[3],
                }
            )
    if limit is None:
        return entries
    return entries[-max(1, min(int(limit), 5000)) :]


def count_entries() -> int:
    return len(read_entries(limit=None))


def dump_to_terminal() -> int:
    """Напечатать журнал ошибок в терминал. 0 — даже если ошибок нет."""
    path = config.errors_log_path()
    entries = read_entries(limit=None)
    if not entries:
        print(f"[*] ошибок нет ({path})")
        return 0
    print(f"[*] ошибки: {path} ({len(entries)})")
    for item in entries:
        print(f"[!] {item['code']}: {item['where']}: {item['error']}")
    return 0
