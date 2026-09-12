"""Массовая загрузка ссылок в очередь: ``data/database/queue.txt``.

Не путать с ``data/database/block/urls.txt`` — тот файл только запрещает.
Формат тот же: один URL на строку, ``#`` — комментарий.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from . import config, urls
from .activity import log as activity_log
from .block.lists import normalize_listed_url
from .crawl import _SKIP_SCHEMES, is_followable

if TYPE_CHECKING:
    from .db import LinkRepository

QUEUE_FILENAME = "queue.txt"
_HEADER = (
    "# Ссылки на разбор — один URL на строку.\n"
    "# Не путать с data/database/block/urls.txt (это запреты).\n"
    "# http/https и слэш в конце не важны: это одна страница.\n"
    "# Метки ?ysclid= / ?gclid= / ?utm_* (в любом месте query) снимаются.\n"
    "# Пустые строки и комментарии (# …) пропускаются.\n"
    "#\n"
    "# Загрузить в очередь:\n"
    "#   python main.py --import-queue\n"
    "#   или меню: 4) Вручную загрузить ссылки по шаблону queue.txt\n"
    "\n"
)


@dataclass
class ImportResult:
    path: str
    added: int = 0
    known: int = 0
    skipped: int = 0
    known_status: list[tuple[str, Optional[str]]] = field(default_factory=list)
    skipped_lines: list[str] = field(default_factory=list)


def queue_file_path() -> str:
    return config.queue_file_path()


def ensure_queue_file(path: Optional[str] = None) -> str:
    target = os.path.abspath(path or queue_file_path())
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if not os.path.isfile(target):
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(_HEADER)
    return target


def read_queue_lines(path: Optional[str] = None) -> list[str]:
    target = path or queue_file_path()
    if not os.path.isfile(target):
        return []
    items: list[str] = []
    with open(target, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            items.append(line)
    return items


def import_queue(
    links: "LinkRepository",
    *,
    path: Optional[str] = None,
) -> ImportResult:
    """Прочитать txt и дописать новые URL в ``links``. Уже известные не сбрасывает."""
    target = ensure_queue_file(path)
    result = ImportResult(path=target)
    cleaned = links.sanitize_stored_urls()
    if cleaned:
        activity_log("link_strip_tracking", "links", f"count={cleaned}", level="ok")
    raw_lines = read_queue_lines(target)
    seen: set[str] = set()
    fresh: list[str] = []
    source = os.path.basename(target)
    for line in raw_lines:
        scheme = line.split(":", 1)[0].lower()
        if scheme in _SKIP_SCHEMES or scheme == "ftp":
            result.skipped += 1
            result.skipped_lines.append(line)
            continue
        host_part = line.split("/")[0]
        if "://" not in line and (not "." in host_part or " " in line):
            result.skipped += 1
            result.skipped_lines.append(line)
            continue
        url = normalize_listed_url(line)
        key = urls.page_url_key(url) if url else ""
        if not url or not key or not is_followable(url):
            result.skipped += 1
            result.skipped_lines.append(line)
            continue
        if key in seen:
            result.skipped += 1
            result.skipped_lines.append(line)
            continue
        seen.add(key)
        row = links.get(url)
        if row is not None:
            result.known += 1
            result.known_status.append((url, row["status"]))
            continue
        fresh.append(url)
    if fresh:
        result.added = links.add_discovered(fresh, source_url=source, depth=1)
    activity_log(
        "queue_import",
        target,
        f"added={result.added} known={result.known} skipped={result.skipped}",
        level="ok" if result.added else "info",
    )
    return result


def print_import_result(result: ImportResult) -> None:
    print(
        f"[+] {os.path.basename(result.path)}: добавлено {result.added}, "
        f"уже в базе {result.known}, пропущено {result.skipped}"
    )
    print(f"[*] файл: {result.path}")
    for url, status in result.known_status[:8]:
        label = "очередь" if status is None else status
        print(f"    уже была: {url} ({label})")
    extra = len(result.known_status) - 8
    if extra > 0:
        print(f"    … ещё {extra}")
    for line in result.skipped_lines[:5]:
        print(f"    пропуск: {line}")
    extra_skip = len(result.skipped_lines) - 5
    if extra_skip > 0:
        print(f"    … ещё {extra_skip} пропусков")
