"""Журнал метрик сбора вкладками (D-126): где потолок вкладок и почему их не больше.

Координатор раз в ``METRICS_SECONDS`` дописывает строку JSON в ``<замок>.metrics.jsonl``: сколько вкладок
разрешено / живы / грузят страницу / ждут работы, сколько сайтов можно взять прямо сейчас, браузеры и
вкладок на браузер, процессор по группам (браузеры, драйверы Playwright, вкладки, фоновый анализ),
свободная память, давление на процессор (PSI), страниц в минуту и решение подбора. Карточка «Сбор» в
дашборде читает хвост — строка «почему не больше», график за 10 минут.

Файл живёт, пока идёт сбор (больше ``MAX_BYTES`` — прежняя половина в ``.1``); в конце сбора копия уходит в
``run/metrics/`` (последние ``ARCHIVE_KEEP``) — посмотреть, что было ночью.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any, Optional

METRICS_SUFFIX = ".metrics.jsonl"
METRICS_SECONDS = 10.0
MAX_BYTES = 2 * 1024 * 1024
ARCHIVE_DIR = "metrics"
ARCHIVE_KEEP = 10


def metrics_path(lock_path: str) -> str:
    return f"{lock_path}{METRICS_SUFFIX}"


def append(path: str, item: dict) -> None:
    """Дописать строку; файл вырос — прежний в ``.1`` (ошибки записи не мешают сбору)."""
    try:
        if os.path.getsize(path) > MAX_BYTES:
            os.replace(path, path + ".1")
    except OSError:
        pass
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    except OSError:
        pass


def tail(path: str, seconds: float = 600.0, *, now: Optional[float] = None, max_bytes: int = 256 * 1024) -> list[dict]:
    """Строки за последние ``seconds`` (по полю ``t``), старые первыми."""
    now = time.time() if now is None else now
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            chunk = fh.read()
    except OSError:
        return []
    out = []
    for raw in chunk.splitlines():
        try:
            item = json.loads(raw)
        except ValueError:
            continue
        if isinstance(item, dict) and now - float(item.get("t") or 0) <= seconds:
            out.append(item)
    return out


def archive(lock_path: str, started: float) -> Optional[str]:
    """Конец сбора: журнал метрик — в ``run/metrics/<замок>-<дата>.jsonl``; хранить последние ``ARCHIVE_KEEP``."""
    path = metrics_path(lock_path)
    if not os.path.isfile(path):
        return None
    folder = os.path.join(os.path.dirname(path), ARCHIVE_DIR)
    name = f"{os.path.basename(lock_path)}-{time.strftime('%Y%m%d-%H%M%S', time.localtime(started))}.jsonl"
    target = os.path.join(folder, name)
    try:
        os.makedirs(folder, exist_ok=True)
        with open(target, "wb") as out:
            for part in (path + ".1", path):
                try:
                    with open(part, "rb") as fh:
                        shutil.copyfileobj(fh, out)
                except OSError:
                    continue
        names = sorted((n for n in os.listdir(folder) if n.endswith(".jsonl")),
                       key=lambda n: os.path.getmtime(os.path.join(folder, n)))
        for old in names[:-ARCHIVE_KEEP]:
            os.remove(os.path.join(folder, old))
    except OSError:
        return None
    return target


def remove(lock_path: str) -> None:
    for part in (metrics_path(lock_path), metrics_path(lock_path) + ".1"):
        try:
            os.remove(part)
        except OSError:
            pass


def why_not_more(item: dict) -> str:
    """Одна строка: почему вкладок сейчас не больше — первое сработавшее правило."""
    allowed, maximum = item.get("allowed"), item.get("max")
    reason = item.get("reason") or ""
    note = str(item.get("note") or "")
    alive, busy, ready = item.get("alive"), item.get("busy"), item.get("ready")
    if allowed is not None and maximum is not None and allowed >= maximum:
        return f"достигнут заданный максимум — {maximum} вкладок"
    if item.get("paused"):
        return "сбор на паузе"
    if item.get("starved") or reason == "очередь" or ready == 0:
        waiting = f"{max(0, int(alive) - int(busy))} из {alive} вкладок ждут работы" \
            if alive and busy is not None else "вкладки ждут работы"
        return (f"мало работы: {waiting}, сайтов, где можно взять страницу прямо сейчас, — {ready if ready is not None else '?'}. "
                "Вкладок не может быть больше, чем таких сайтов (одна страница на сайт сразу); "
                "больше страниц даст очередь шире — больше разных сайтов")
    if reason == "память":
        return f"мало свободной памяти ({item.get('mem_available_mb', '?')} МБ) — подбор держит число вкладок"
    if reason == "процессор":
        cpu = item.get("cpu")
        return "процессор занят" + (f" на {cpu * 100:.0f} %" if isinstance(cpu, (int, float)) else "") + \
            " (без фонового анализа: он уступает сбору) — подбор держит число вкладок"
    if item.get("browsers_reason") == "браузер" and item.get("browsers_changed_recently"):
        return "браузеры перегружены событиями вкладок — делю вкладки на большее число браузеров: " + \
            str(item.get("browsers_note") or "")
    if reason == "сайты":
        return note or "тайм-ауты только на отдельных сайтах — это сайты, а не нехватка ресурсов"
    if reason == "сеть":
        return "сеть или сайты на пределе: " + (note or "страницы грузятся медленнее обычного")
    return ("идёт разгон: " + note) if note else "идёт разгон"


def summary_line(item: dict) -> str:
    """«Вкладок: 19 разрешено · 19 открыто · 14 грузят · 5 ждут работы (готовых сайтов: 21) · браузеров 3 по ≤8»."""
    parts = [f"{item.get('allowed', '?')} разрешено из {item.get('max', '?')}"]
    if item.get("alive") is not None:
        parts.append(f"{item['alive']} запущено")
    if item.get("busy") is not None:
        parts.append(f"{item['busy']} грузят страницу")
        if item.get("alive"):
            parts.append(f"{max(0, int(item['alive']) - int(item['busy']))} ждут работы")
    text = "Вкладок: " + " · ".join(parts)
    if item.get("ready") is not None:
        text += f" (сайтов, где можно взять страницу: {item['ready']})"
    if item.get("browsers"):
        text += f" · браузеров {item['browsers']}, в каждом до {item.get('per_browser', '?')}"
    return text


def compact(value: Any, digits: int = 2) -> Any:
    return round(float(value), digits) if isinstance(value, (int, float)) else value
