"""Идущие сборы для главной страницы дашборда (D-104).

Сборов может идти несколько сразу (D-082): каждый держит свой замок ``collector.lock`` или
``collector.lock.runN``, у каждого — N воркеров (вкладок), и каждый воркер — своя строка ``runs``
со статусом ``running``. Здесь строки собираются обратно в сборы:

* новые строки несут в ``runs.config_json`` имя замка своего сбора (``collect_lock``) и пачку
  (``batch_id``);
* у старых строк этих ключей нет — их узнаём по pid: воркер держит замок ``<замок сбора>.wN``
  с своим pid, одиночный сбор пишет строку сам (pid = pid владельца замка). Кого не узнали —
  отдельной карточкой «сбор (старый формат)».

Главная опрашивает обзор раз в секунду, поэтому всё кэшируется на несколько секунд; счёт
разобранных страниц (просмотр ``links`` по статусу, индекса по ``last_run_id`` нет) — реже.
"""

from __future__ import annotations

import glob
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

from .. import clock

TTL = 5.0  # с: сборы и их прогоны
PAGES_TTL = 15.0  # с: страницы, разобранные сборами (просмотр разобранных ссылок)
RECENT_RUNS = 400  # законченные прогоны сбора ищем среди последних строк runs
OLD_FORMAT = "сбор (старый формат)"

_lock = threading.Lock()
_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_pages_cache: dict[str, tuple[float, tuple[int, ...], dict[int, int]]] = {}
_WORKER_RE = re.compile(r"\.w\d+$")


def clear_cache() -> None:
    with _lock:
        _cache.clear()
        _pages_cache.clear()


def _read_json(path: str) -> Optional[dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _as_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _config(row: dict[str, Any]) -> dict[str, Any]:
    try:
        data = json.loads(row.get("config_json") or "{}")
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _argv_batch(argv: Any) -> Optional[int]:
    """``--batch N`` из командной строки владельца замка."""
    if not isinstance(argv, list):
        return None
    for i, arg in enumerate(argv):
        if arg == "--batch" and i + 1 < len(argv):
            return _as_int(argv[i + 1])
        if isinstance(arg, str) and arg.startswith("--batch="):
            return _as_int(arg.split("=", 1)[1])
    return None


def _argv_url(argv: Any) -> Optional[str]:
    if not isinstance(argv, list):
        return None
    for arg in argv:
        if isinstance(arg, str) and arg.startswith(("http://", "https://")):
            return arg
    return None


def _held_locks() -> list[dict[str, Any]]:
    """Занятые замки сборов: владелец, путь, где лежат файлы сбора (на прежнем месте — там)."""
    from ..locks import collector_lock_paths, is_locked, legacy_path, read_holder

    out = []
    for path in collector_lock_paths():
        old = legacy_path(path)
        if old and is_locked(old, legacy=False):
            real = old  # процесс прежней версии держит замок рядом с базой
        elif is_locked(path, legacy=False):
            real = path
        else:
            continue
        out.append({"path": real, "name": os.path.basename(real), "holder": read_holder(real) or {}})
    return out


def _worker_pids(lock_path: str) -> set[int]:
    """pid живых воркеров сбора: каждый держит ``<замок>.wN`` со своим pid."""
    from ..locks import is_locked, read_holder

    pids = set()
    for path in glob.glob(glob.escape(lock_path) + ".w*"):
        if not _WORKER_RE.search(path) or not is_locked(path, legacy=False):
            continue
        pid = _as_int((read_holder(path) or {}).get("pid"))
        if pid:
            pids.add(pid)
    return pids


def _candidate_runs(db: Any) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT run_id, status, url, started_at, finished_at, pid, host, heartbeat_at, config_json, "
        "saved, skipped_duplicates, capture_errors FROM runs "
        "WHERE status = 'running' OR run_id > (SELECT COALESCE(MAX(run_id), 0) FROM runs) - ? "
        "ORDER BY run_id",
        (RECENT_RUNS,),
    )
    return [dict(row) for row in rows]


def _started_ts(row: dict[str, Any]) -> Optional[float]:
    dt = clock.parse(row.get("started_at"))
    return dt.timestamp() if dt else None


def _photo_counts(db: Any, run_ids: list[int]) -> dict[int, dict[str, int]]:
    """Сохранённые фото и дубли по прогонам (индекс images.run_id)."""
    if not run_ids:
        return {}
    marks = ",".join("?" * len(run_ids))
    rows = db.query_all(
        "SELECT run_id, SUM(CASE WHEN download_status = 'downloaded' THEN 1 ELSE 0 END) AS saved, "
        "SUM(CASE WHEN download_status = 'duplicate' THEN 1 ELSE 0 END) AS duplicates "
        f"FROM images WHERE run_id IN ({marks}) GROUP BY run_id",
        tuple(run_ids),
    )
    return {int(r["run_id"]): {"saved": int(r["saved"] or 0), "duplicates": int(r["duplicates"] or 0)}
            for r in rows}


def _page_counts(db: Any, key: str, run_ids: list[int]) -> dict[int, int]:
    """Разобранные страницы по прогонам: ``links.last_run_id`` + ``status = 'parsed'``.

    Индекса по last_run_id нет: запрос идёт по индексу статуса через все разобранные ссылки
    (замер: 500 тыс. разобранных — ~40 мс), поэтому держим ответ ``PAGES_TTL`` секунд."""
    if not run_ids:
        return {}
    ids = tuple(sorted(run_ids))
    now = time.monotonic()
    with _lock:
        hit = _pages_cache.get(key)
    if hit and hit[1] == ids and now - hit[0] < PAGES_TTL:
        return hit[2]
    marks = ",".join("?" * len(ids))
    rows = db.query_all(
        f"SELECT last_run_id AS run_id, COUNT(*) AS n FROM links "
        f"WHERE status = 'parsed' AND last_run_id IN ({marks}) GROUP BY last_run_id",
        ids,
    )
    out = {int(r["run_id"]): int(r["n"] or 0) for r in rows}
    with _lock:
        _pages_cache[key] = (now, ids, out)
    return out


def _target(batch: Optional[int], runs: list[dict[str, Any]], argv: Any, kind: str) -> dict[str, Any]:
    """Что разбирает сбор: пачку ссылок, общую очередь или адрес."""
    if batch is not None:
        return {"kind": "batch", "batch_id": batch}
    if kind == "watch":
        return {"kind": "watch"}
    url = _argv_url(argv)
    if not url:
        for row in runs:
            value = str(row.get("url") or "")
            if value.startswith(("http://", "https://")):
                url = value
                break
    if url:
        return {"kind": "url", "url": url}
    return {"kind": "queue"}


def _kind(purpose: str) -> str:
    text = (purpose or "").lower()
    if text.startswith("coordinator"):
        return "tabs"
    if text.startswith("browsers"):
        return "browsers"
    if text.startswith("watch"):
        return "watch"
    if text.startswith("collector"):
        return "single"
    return "other"


def _build(db: Any, key: str) -> list[dict[str, Any]]:
    from ..db.repository import effective_run

    held = _held_locks()
    rows = _candidate_runs(db)
    live = {int(r["run_id"]) for r in rows
            if r.get("status") == "running" and effective_run(dict(r)).get("status") == "running"}
    by_name = {h["name"]: h for h in held}
    for h in held:
        h["pid"] = _as_int(h["holder"].get("pid"))
        h["started_ts"] = h["holder"].get("started_at")
        h["workers"] = _worker_pids(h["path"])
        h["runs"], h["live"] = [], []
    orphans: dict[Optional[str], list[dict[str, Any]]] = {}
    for row in rows:
        name = _config(row).get("collect_lock")
        name = name if isinstance(name, str) and name else None
        is_live = int(row["run_id"]) in live
        owner = by_name.get(name) if name else None
        if owner is None and is_live:
            pid = _as_int(row.get("pid"))
            owner = next((h for h in held if pid and (pid == h["pid"] or pid in h["workers"])), None)
        if owner is not None and not is_live:
            # закончившийся прогон этого же сбора (воркер перезапускался); имя замка бывает от прошлого сбора
            ts, since = _started_ts(row), owner["started_ts"]
            if not isinstance(since, (int, float)) or ts is None or ts < float(since) - 5:
                continue
        if owner is not None:
            owner["runs"].append(row)
            if is_live:
                owner["live"].append(row)
        elif is_live and (row.get("pid") or row.get("heartbeat_at")):
            # строки без pid и heartbeat — из давних версий, владельца не проверить: не показываем
            orphans.setdefault(name, []).append(row)  # замок сбора не виден (другой компьютер / старая строка)

    groups: list[dict[str, Any]] = []
    for h in held:
        holder = h["holder"]
        groups.append({
            "lock": h["name"], "path": h["path"], "pid": h["pid"], "purpose": holder.get("purpose") or "",
            "started_ts": float(h["started_ts"]) if isinstance(h["started_ts"], (int, float)) else None,
            "argv": holder.get("argv"), "runs": h["runs"], "live": h["live"],
        })
    for name, items in orphans.items():
        starts = [t for t in (_started_ts(r) for r in items) if t is not None]
        groups.append({"lock": name, "path": None, "pid": None, "purpose": "" if name else OLD_FORMAT,
                       "started_ts": min(starts) if starts else None, "argv": None,
                       "runs": items, "live": items, "old_format": not name, "lock_seen": False})

    run_ids = sorted({int(r["run_id"]) for g in groups for r in g["runs"]})
    photos = _photo_counts(db, run_ids)
    pages = _page_counts(db, key, run_ids)
    out = []
    for g in groups:
        ids = [int(r["run_id"]) for r in g["runs"]]
        batch = next((_as_int(_config(r).get("batch_id")) for r in g["runs"]
                      if _config(r).get("batch_id") is not None), None)
        if batch is None:
            batch = _argv_batch(g["argv"])
        kind = "old" if g.get("old_format") else _kind(g["purpose"])
        tabs = _read_json(f"{g['path']}.tabs.json") if g["path"] else None
        live_cfg = _read_json(f"{g['path']}.live.json") if g["path"] else None
        started = g["started_ts"]
        out.append({
            "lock": g["lock"],
            "pid": g["pid"],
            "purpose": g["purpose"],
            "kind": kind,
            "lock_seen": g.get("lock_seen", True),  # False — замок не найден, сбор узнан по строкам runs
            "started_ts": started,
            "since": clock.stamp(datetime.fromtimestamp(started, timezone.utc)) if started else None,
            "tabs": _tabs_view(tabs, len(g["live"])),
            # «параметры на ходу» (D-103): {"updated": …, "values": {"paused": true, …}}
            "paused": bool(((live_cfg or {}).get("values") or {}).get("paused")),
            "photos": sum(photos.get(i, {}).get("saved", 0) for i in ids),
            "duplicates": sum(photos.get(i, {}).get("duplicates", 0) for i in ids),
            "pages": sum(pages.get(i, 0) for i in ids),
            "target": _target(batch, g["runs"], g["argv"], kind),
            "run_ids": [int(r["run_id"]) for r in g["live"]],
        })
    out.sort(key=lambda item: (not item["lock_seen"], item["started_ts"] or 0))
    return out


_TABS_KNOWN = ("allowed", "max", "note", "congested", "timeout_factor", "last")


def _tabs_view(tabs: Optional[dict[str, Any]], running: int) -> dict[str, Any]:
    """Подбор вкладок (D-101) из ``<замок>.tabs.json``: разрешено / максимум, причина, перегрузка.

    ``congested`` — упёрлись (сеть, процессор, память), ``timeout_factor`` — во сколько раз растянуты
    тайм-ауты страниц; прочие простые поля подбора — в ``extra`` как есть (для подписи на карточке)."""
    tabs = tabs or {}
    try:
        factor = float(tabs["timeout_factor"]) if tabs.get("timeout_factor") is not None else None
    except (TypeError, ValueError):
        factor = None
    extra = {k: v for k, v in tabs.items()
             if k not in _TABS_KNOWN and isinstance(k, str) and isinstance(v, (str, int, float, bool))}
    return {
        "running": running,
        "allowed": _as_int(tabs.get("allowed")),
        "max": _as_int(tabs.get("max")),
        "note": str(tabs.get("note") or ""),
        "congested": bool(tabs.get("congested")),
        "timeout_factor": factor,
        "extra": extra,
    }


def active_collects(db: Any, key: str) -> list[dict[str, Any]]:
    """Идущие сборы (карточки «Идущие сборы» на главной); ``elapsed_s`` — на момент запроса."""
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
    if hit and now - hit[0] < TTL:
        items = hit[1]
    else:
        items = _build(db, key)
        with _lock:
            _cache[key] = (now, items)
    wall = time.time()
    return [{**item, "elapsed_s": int(max(0.0, wall - item["started_ts"])) if item["started_ts"] else None}
            for item in items]
