"""Сводка «всё сразу» для ``python -m scraper status --all`` (только чтение).

Сбор (кто держит блокировку, просьба остановиться), очередь (можно сейчас / ждёт /
за пределом глубины), ``queue.txt``, фоновый анализ и его задания, открытые вопросы
разметки, модели профиля, диск, ``install.json``. Каждая часть независима: нет
analysis.sqlite или пакета анализа — в этой части пометка, остальное печатается.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import time
from typing import Any, Optional

from . import config


def _lock_info(path: str) -> dict[str, Any]:
    from .locks import is_locked, locked_holder_pid, read_holder

    running = is_locked(path)
    holder = (read_holder(path) or {}) if running else {}
    started = holder.get("started_at")
    return {
        "running": running,
        "pid": locked_holder_pid(path) if running else None,
        "purpose": holder.get("purpose"),
        "since": time.strftime("%d.%m.%Y %H:%M", time.localtime(float(started))) if started else None,
    }


def _queue(db: Any) -> dict[str, Any]:
    from .db import LinkRepository
    from .queuefile import due_count, last_run_config, last_run_whole_site, pending_file_lines, waiting_count
    from .settings import UNLIMITED_DEPTH, load_settings

    links = LinkRepository(db)
    settings = load_settings()
    # как пойдёт «Разобрать очередь» без флагов (cli.build_run_args + resolve_queue_depth):
    # глубина — настройки → прерванный прогон; «весь сайт» — настройки → прерванный прогон
    if settings.crawl_depth is not None:
        depth = max(0, settings.crawl_depth)
        whole = settings.crawl_whole_site is True
    else:
        try:
            depth = max(0, int(last_run_config(db).get("crawl_depth") or 0))
        except (TypeError, ValueError):
            depth = 0
        whole = (settings.crawl_whole_site is True
                 or (settings.crawl_whole_site is None and last_run_whole_site(db)))
    if whole and depth == 0:
        depth = UNLIMITED_DEPTH
    own = links.seed_domains()  # «свои» сайты: домены ваших ссылок (глубина 0)
    lines, not_imported = pending_file_lines(links)
    waiting = waiting_count(links)
    own_waiting = waiting_count(links, domains=own)
    return {
        "depth": depth if depth < UNLIMITED_DEPTH else "без предела",
        "whole_site": whole,
        # «весь сайт» не уходит на чужие домены — и счётчик их не считает
        "due_now": due_count(links, depth, allowed_domains=own if whole else None),
        "waiting": waiting,
        "beyond_depth": waiting_count(links, min_depth=depth + 1) if depth < UNLIMITED_DEPTH else 0,
        # страницы ваших сайтов, которые можно взять сейчас при «весь сайт» (любая глубина)
        "own_sites_due": due_count(links, UNLIMITED_DEPTH, allowed_domains=own),
        "own_sites_waiting": own_waiting,
        # ссылки на другие сайты: собираются, только если сайт добавить (или обход без «весь сайт»)
        "other_sites_waiting": waiting - own_waiting,
        "queue_file": config.queue_file_path(),
        "queue_file_lines": lines,
        "queue_file_not_imported": not_imported,
    }


def _ro(path: str) -> Optional[sqlite3.Connection]:
    if not os.path.isfile(path):
        return None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error:
        return None


def _scalar(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> Optional[int]:
    try:
        row = conn.execute(sql, params).fetchone()
    except sqlite3.Error:
        return None
    return int(row[0]) if row is not None and row[0] is not None else 0


def _good_faces(conn: sqlite3.Connection) -> tuple[Optional[int], Optional[int]]:
    """(годных, ждут анализа поворота) — тем же запросом, что значок «Найдено» (analysis.criteria)."""
    try:
        from .analysis.criteria import good_count_sql

        row = conn.execute(good_count_sql()).fetchone()
    except (sqlite3.Error, ImportError, OSError, ValueError):
        return None, None
    return (int(row[0] or 0), int(row[1] or 0)) if row is not None else (0, 0)


def _analysis() -> dict[str, Any]:
    from .analysis_background import analysis_log_path, follow_lock_path

    adb_path = config.analysis_db_path()
    out: dict[str, Any] = {
        "background": _lock_info(follow_lock_path()),
        "foreground": _lock_info(config.analysis_lock_path(adb_path)),
        "log": analysis_log_path(),
    }
    conn = _ro(adb_path)
    if conn is None:
        out["db"] = "нет analysis.sqlite"
        return out
    try:
        jobs: dict[str, dict[str, int]] = {}
        try:
            for row in conn.execute(
                "SELECT stage, status, COUNT(*) AS n FROM analysis_jobs GROUP BY stage, status"
            ):
                jobs.setdefault(row["stage"], {})[row["status"]] = int(row["n"])
        except sqlite3.Error:
            pass
        out["jobs"] = jobs
        out["faces"] = _scalar(conn, "SELECT COUNT(*) FROM faces")
        # ровно как «Лица → Годные»: с «Критериями годных» и без лиц, чей поворот ещё ждёт анализа
        out["faces_kept"], out["faces_pending"] = _good_faces(conn)
        if out["faces_kept"] is None:  # база старой схемы (нет решений по дублям)
            out["faces_kept"] = _scalar(conn, "SELECT COUNT(*) FROM faces WHERE reject_reason IS NULL")
        out["persons"] = _scalar(conn, "SELECT COUNT(*) FROM persons")
        # как очередь «Разметить» по умолчанию: важные вопросы по годным лицам
        try:
            from .analysis.taxonomy import REVIEW_MIN_SEVERITY
        except Exception:  # noqa: BLE001 — анализ не установлен
            REVIEW_MIN_SEVERITY = 0.6
        queue_sql = ("FROM review_flags rf LEFT JOIN faces f ON f.face_id = rf.face_id "
                     "WHERE rf.status = 'open' AND rf.severity >= ? AND f.reject_reason IS NULL")
        out["review_open_flags"] = _scalar(conn, f"SELECT COUNT(*) {queue_sql}", (REVIEW_MIN_SEVERITY,))
        out["review_open_faces"] = _scalar(conn, f"SELECT COUNT(DISTINCT rf.face_id) {queue_sql}",
                                           (REVIEW_MIN_SEVERITY,))
        out["manual_labels"] = _scalar(conn, "SELECT COUNT(*) FROM manual_labels")
    finally:
        conn.close()
    return out


def _models() -> dict[str, Any]:
    try:
        from .analysis import models
        from .analysis.config import load_config
        from .analysis.zoo import registry as zoo
    except Exception as exc:  # noqa: BLE001 — анализ не установлен
        return {"installed": False, "reason": f"{type(exc).__name__}: {exc}"}
    cfg = load_config(warn=lambda _m: None)
    names = zoo.select(cfg.profile, enable=cfg.enable_models, disable=cfg.disable_models)
    weights = sorted({w for n in names for w in zoo.ZOO[n].weights})
    missing = [w for w in weights if not models.is_available(w)]
    return {"installed": True, "profile": cfg.profile, "models": len(names), "weights": len(weights),
            "missing": missing, "models_dir": models.models_dir()}


def overview(db: Any) -> dict[str, Any]:
    from .install_state import load_install_state
    from .watch import stop_file_path, stop_requested

    from .locks import collecting_holders, collector_lock_paths

    running_paths = [h["path"] for h in collecting_holders()]
    collector = _lock_info(running_paths[0] if running_paths else collector_lock_paths()[0])
    collector["runs"] = len(running_paths)
    collector["stop_requested"] = bool(collector["running"] and os.path.isfile(stop_file_path())
                                       and stop_requested(0))
    data: dict[str, Any] = {"collector": collector}
    for key, fn in (("queue", lambda: _queue(db)), ("analysis", _analysis), ("models", _models),
                    ("domains_file", lambda: _domains_file(db))):
        try:
            data[key] = fn()
        except Exception as exc:  # noqa: BLE001 — одна часть не мешает остальным
            data[key] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        data["disk_free_mb"] = shutil.disk_usage(
            config.data_root() if os.path.isdir(config.data_root()) else ".").free // (1024 * 1024)
    except OSError:
        pass
    data["install"] = load_install_state() or {}
    return data


def _domains_file(db: Any) -> dict[str, Any]:
    """Excel/domains.xlsx: сколько доменов в базе и совпадает ли файл (только чтение)."""
    from . import domains_file

    path = domains_file.domains_path()
    domains = domains_file.parsed_domains(db)
    exists = os.path.isfile(path)
    return {"path": path, "domains": len(domains), "exists": exists,
            "matches": exists and domains_file.matches_file(path, domains)}


def _jobs_line(jobs: dict[str, dict[str, int]]) -> str:
    totals: dict[str, int] = {}
    for per_status in jobs.values():
        for status, n in per_status.items():
            totals[status] = totals.get(status, 0) + n
    order = ("pending", "in_progress", "failed", "done", "skipped")
    names = {"pending": "ждут", "in_progress": "в работе", "failed": "ошибки", "done": "готово",
             "skipped": "пропущено"}
    return ", ".join(f"{names[s]} {totals[s]}" for s in order if totals.get(s)) or "заданий нет"


def render(data: dict[str, Any]) -> str:
    """Человеческий текст сводки."""
    lines = ["== Всё сразу"]
    c = data.get("collector", {})
    if c.get("running"):
        what = {"watch": "автосбор (watch)", "collector": "сбор (run)"}.get(c.get("purpose") or "",
                                                                            c.get("purpose") or "сбор")
        lines.append(f"Сбор: идёт — {what}, pid {c.get('pid') or '?'}, с {c.get('since') or '?'}"
                     + ("; попросили остановиться" if c.get("stop_requested") else ""))
    else:
        lines.append("Сбор: не идёт")
    q = data.get("queue", {})
    if "error" in q:
        lines.append(f"Очередь: не прочитать ({q['error']})")
    else:
        lines.append(f"Очередь: можно разобрать сейчас {q['due_now']}, всего ждут {q['waiting']} "
                     f"(глубина {q['depth']}" + ("; весь сайт" if q.get("whole_site") else "")
                     + (f"; за её пределом {q['beyond_depth']}" if q.get("beyond_depth") else "") + ")")
        if "own_sites_waiting" in q:
            lines.append(f"  ваших сайтов: ждут {q['own_sites_waiting']}, можно сейчас «весь сайт» "
                         f"{q['own_sites_due']}; ссылки на другие сайты: {q['other_sites_waiting']}")
        lines.append(f"queue.txt: активных строк {q['queue_file_lines']}, ещё не в очереди "
                     f"{q['queue_file_not_imported']} ({q['queue_file']})")
    dfile = data.get("domains_file", {})
    if "error" in dfile:
        lines.append(f"domains.xlsx: не прочитать ({dfile['error']})")
    elif dfile:
        state = ("совпадает с базой" if dfile["matches"] else "отличается от базы — приведу при сверке"
                 if dfile["exists"] else "ещё нет — создам при сверке")
        lines.append(f"domains.xlsx: спарсенных доменов {dfile['domains']}, файл {state} ({dfile['path']}; "
                     "python -m scraper domains — сверить сейчас)")
    a = data.get("analysis", {})
    if "error" in a:
        lines.append(f"Анализ: не прочитать ({a['error']})")
    else:
        bg, fg = a.get("background", {}), a.get("foreground", {})
        state = (f"фоновый идёт, pid {bg.get('pid') or '?'}" if bg.get("running")
                 else f"идёт в окне, pid {fg.get('pid') or '?'}" if fg.get("running") else "не идёт")
        lines.append(f"Анализ: {state}; журнал {a.get('log')}")
        if a.get("db"):
            lines.append(f"   {a['db']}")
        else:
            lines.append(f"   задания: {_jobs_line(a.get('jobs') or {})}")
            lines.append(f"   лиц {a.get('faces')}, годных в анфас {a.get('faces_kept')} (вкладка «Найдено» в «Разметке»), "
                         f"людей {a.get('persons')}")
            lines.append(f"Разметка: важных вопросов {a.get('review_open_flags')} "
                         f"по {a.get('review_open_faces')} лицам; ручных меток {a.get('manual_labels')}")
    m = data.get("models", {})
    if not m.get("installed"):
        lines.append("Модели: анализ не установлен" + (f" ({m['reason']})" if m.get("reason") else "")
                     if "error" not in m else f"Модели: не прочитать ({m['error']})")
    else:
        miss = m.get("missing") or []
        lines.append(f"Модели: профиль {m['profile']}, моделей {m['models']}, весов {m['weights']}"
                     + (f"; не хватает {len(miss)}: {', '.join(miss[:6])} — python main.py --upgrade"
                        if miss else " — все на месте"))
    if "disk_free_mb" in data:
        lines.append(f"Диск: свободно {data['disk_free_mb']} МБ")
    inst = data.get("install") or {}
    if inst:
        lines.append(f"Установка: профиль {inst.get('profile', '?')}, группы "
                     f"{', '.join(inst.get('groups') or [])}, обновлено {inst.get('updated_at', '?')}")
    lines.append("Самопроверка: python -m scraper doctor")
    return "\n".join(lines)
