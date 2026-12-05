"""Карточка «Сбор» на вкладке «Сейчас» (D-124, решение владельца 05.12.2026).

Раньше сбор был рассыпан: отдельные процессы в «Идёт сейчас» (каждое автопродолжение после капчи — своей
строкой «с одной ссылкой»), параметры на ходу — отдельной задачей-формой, остановка — ещё одной. Теперь одна
карточка: что идёт (сборы, открытые страницы, вкладки, скорость), очередь, автопродолжение одной строкой,
параметры прямо в карточке (пишутся сразу в файл на ходу — как ``python -m scraper tune``), «Остановить всё»
и лента событий сбора.

Только чтение базы (``?mode=ro``) и хвоста activity.log; запись — только файл параметров на ходу и пауза
сайтов (как ``tune``).
"""

from __future__ import annotations

import os
import sqlite3
import time
from typing import Any, Optional

from .. import config

# сколько открытых сейчас страниц показать
ACTIVE_LIMIT = 12
# скорость — по последним стольким минутам журнала
SPEED_WINDOW_SECONDS = 5 * 60
# хвост activity.log: читаем не весь файл (до 10 МБ), а последние столько байт
TAIL_BYTES = 512 * 1024
EVENTS_LIMIT = 30

# события сбора для ленты: действие журнала → (значок, как назвать)
EVENT_TITLES: dict[str, tuple[str, str]] = {
    "page_captcha": ("⚠", "капча"),
    "captcha_quarantine_release": ("↻", "продолжаю после карантина"),
    "site_ip_blocked": ("⛔", "запрещено подключение с IP сервера"),
    "page_blocked_redirect": ("⛔", "переход на запрещённый адрес"),
    "manual_close": ("✋", "закрыли вручную"),
    "site_demoted": ("↓", "в конец очереди"),
    "foreign_tab_closed": ("✕", "закрыта лишняя вкладка"),
    "site_backoff": ("⏸", "пауза сайта"),
    "site_pause_manual": ("⏸", "пауза сайта вручную"),
    "site_resume_manual": ("▶", "пауза снята"),
    "site_ip_retry": ("▶", "снова пробую сайт"),
    "browser_restart": ("↻", "браузер перезапущен"),
    "watchdog_fire": ("⏱", "страница зависла"),
    "live_tune": ("⚙", "параметры на ходу"),
    "tabs_pace": ("⇅", "вкладок в работе"),
    "tabs_browsers": ("▣", "вкладки по браузерам"),
    "tabs_memory": ("⚠", "мало памяти"),
    "shared_browser_restart": ("↻", "браузер вкладок перезапущен"),
    "collect_killed": ("☠", "прошлый сбор убит"),
    "run_start": ("▶", "прогон начат"),
    "run_finish": ("■", "прогон закончен"),
    "run_interrupted": ("■", "прогон прерван"),
    "queue_revive_dead": ("↻", "снова в очереди"),
}


# --- журнал --------------------------------------------------------------------------------------------


def tail_entries(max_bytes: int = TAIL_BYTES) -> list[dict[str, str]]:
    """Последние строки activity.log (только хвост файла: журнал до 10 МБ, карточка обновляется часто)."""
    path = config.activity_log_path()
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
                fh.readline()  # первая строка — оборванная
            raw = fh.read()
    except OSError:
        return []
    out = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t", 4)
        if len(parts) == 5:
            out.append({"at": parts[0], "level": parts[1], "action": parts[2], "where": parts[3],
                        "detail": parts[4]})
    return out


def _epoch(stamp: str) -> Optional[float]:
    from ..clock import parse

    try:
        moment = parse(stamp)
    except Exception:  # noqa: BLE001
        return None
    return moment.timestamp() if moment is not None else None


def speed(entries: list[dict[str, str]], now: Optional[float] = None) -> dict[str, Any]:
    """Страниц и фото в минуту за последние ``SPEED_WINDOW_SECONDS`` (по журналу всех сборов)."""
    now = time.time() if now is None else now
    pages = saved = 0
    for e in reversed(entries):
        at = _epoch(e["at"])
        if at is None:
            continue
        if now - at > SPEED_WINDOW_SECONDS:
            break
        if e["action"] == "page_done":
            pages += 1
        elif e["action"] == "image_saved":
            saved += 1
    minutes = SPEED_WINDOW_SECONDS / 60
    return {"pages_per_min": round(pages / minutes, 1), "photos_per_min": round(saved / minutes, 1),
            "window_min": int(minutes)}


def purpose_title(purpose: str) -> str:
    """Чем занят замок сбора — по-русски: «coordinator x4 (сбор 2)» → «во вкладках, до 4 (сбор 2)»."""
    import re

    text = str(purpose or "")
    tail = ""
    m = re.search(r"\s*(\(сбор \d+\))$", text)
    if m:
        text, tail = text[:m.start()], " " + m.group(1)
    m = re.fullmatch(r"coordinator x(\d+)", text)
    if m:
        return f"во вкладках, до {m.group(1)}{tail}"
    m = re.fullmatch(r"browsers x(\d+)", text)
    if m:
        return f"в {m.group(1)} окнах{tail}"
    names = {"collector": "в одном окне", "watch": "автосбор", "monitor": "бесконечный парсинг", "sweep": "обход"}
    return names.get(text, text or "сбор") + tail


def _where(e: dict[str, str]) -> str:
    if e["action"] == "live_tune":  # путь замка — человеку ни к чему
        from ..live_tune import collect_number

        return f"сбор №{collect_number(e['where'])}"
    return e["where"][:200]


def events(entries: list[dict[str, str]], limit: int = EVENTS_LIMIT) -> list[dict[str, str]]:
    """Лента событий сбора — новые первыми."""
    out = []
    for e in reversed(entries):
        title = EVENT_TITLES.get(e["action"])
        if title is None:
            continue
        out.append({"at": e["at"], "level": e["level"], "action": e["action"], "icon": title[0],
                    "title": title[1], "where": _where(e), "detail": e["detail"][:300]})
        if len(out) >= limit:
            break
    return out


# --- база ----------------------------------------------------------------------------------------------


def _ro(db_path: str) -> Optional[sqlite3.Connection]:
    if not db_path or not os.path.isfile(db_path):
        return None
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def active_pages(db_path: str, now: Optional[float] = None) -> list[dict[str, Any]]:
    """Страницы, открытые сейчас (в работе с живой арендой) — новые первыми."""
    now = time.time() if now is None else now
    conn = _ro(db_path)
    if conn is None:
        return []
    try:
        rows = conn.execute(
            "SELECT url, domain, last_attempt_at FROM links WHERE status = 'parsing' AND lease_expires_at > ? "
            "ORDER BY last_attempt_at DESC LIMIT ?", (now, ACTIVE_LIMIT)).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return [{"url": r["url"], "domain": r["domain"],
             "seconds": max(0, int(now - float(r["last_attempt_at"]))) if r["last_attempt_at"] else None}
            for r in rows]


def paused_sites(db_path: str) -> list[str]:
    conn = _ro(db_path)
    if conn is None:
        return []
    try:
        return [r["domain"] for r in conn.execute(
            "SELECT domain FROM sites WHERE status = 'paused' AND backoff_until > ? ORDER BY domain", (time.time(),))]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


# --- сборы ---------------------------------------------------------------------------------------------


def _collects() -> list[dict[str, Any]]:
    from .. import live_tune, tab_metrics, tabs_pace

    out = []
    for item in live_tune.running_collects():
        values = item.get("values") or {}
        try:
            tabs = tabs_pace.read_allowed(tabs_pace.tabs_path(item["path"]))
        except Exception:  # noqa: BLE001
            tabs = None
        metrics = _metrics(tab_metrics.tail(tab_metrics.metrics_path(item["path"])))
        out.append({"number": item["number"], "pid": item.get("pid"), "purpose": purpose_title(item.get("purpose")),
                    "started_at": item.get("started_at"), "values": values,
                    "changed": live_tune.describe(values) if values else "",
                    "tabs_allowed": tabs, "metrics": metrics,
                    "parent": str(item.get("purpose") or "").startswith("browsers")})
    return out


METRICS_SERIES_POINTS = 60


def _metrics(rows: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Журнал метрик вкладок (D-126) → последняя строка словами, «почему не больше», ряды за 10 мин."""
    from .. import tab_metrics

    if not rows:
        return None
    last = rows[-1]
    step = max(1, len(rows) // METRICS_SERIES_POINTS)
    picked = rows[::step][-METRICS_SERIES_POINTS:]
    if picked[-1] is not last:
        picked.append(last)
    series = {key: [r.get(key) for r in picked] for key in ("allowed", "alive", "busy", "pages_per_min")}
    groups = [(key, title) for key, title in (("browsers_cpu", "браузеры"), ("drivers_cpu", "драйверы Playwright"),
                                              ("tabs_cpu", "вкладки"), ("nice_cpu", "фон (анализ)"))
              if last.get(key) is not None]
    return {"summary": tab_metrics.summary_line(last), "why": str(last.get("why") or tab_metrics.why_not_more(last)),
            "t": last.get("t"), "series": series, "seconds": round(float(last.get("t") or 0) - float(rows[0].get("t") or 0)),
            "cpu": last.get("cpu"), "mem_available_mb": last.get("mem_available_mb"), "psi_cpu": last.get("psi_cpu"),
            "load1": last.get("load1"), "cores": [{"title": title, "value": last.get(key)} for key, title in groups],
            "hosts": last.get("hosts") or {}, "browsers_note": last.get("browsers_note") or ""}


def _auto_resume(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    from ..captcha import quarantine
    from ..settings import load_settings

    waiting: list[str] = []
    try:
        from . import server

        resumer = getattr(server, "_quarantine", None)
        waiting = list(getattr(resumer, "waiting", []) or [])
    except Exception:  # noqa: BLE001
        pass
    prefix = ("Автопродолжение после капчи: ", "Продолжить после капчи: ")
    running = []
    for t in tasks:
        title = str(t.get("title") or "")
        if t.get("auto") or title.startswith(prefix):
            for p in prefix:
                if title.startswith(p):
                    title = title[len(p):]
            running.append({"id": t.get("id"), "sites": title, "status": t.get("status")})
    return {"enabled": load_settings().captcha_auto_resume is not False, "held": quarantine.auto_held(),
            "running": running, "waiting": waiting}


def view(ctx: Any) -> dict[str, Any]:
    """Всё для карточки «Сбор» одним запросом."""
    from ..live_tune import SPECS
    from .control_api import running_tasks

    tasks = [t for t in running_tasks() if t.get("conflict") == "collector"]
    auto = _auto_resume(tasks)
    auto_ids = {r["id"] for r in auto["running"]}
    entries = tail_entries()
    return {
        "running": bool(_collects()) or bool(tasks),
        "collects": _collects(),
        "tasks": [{k: t.get(k) for k in ("id", "title", "status", "started_at", "running_at", "stoppable")}
                  for t in tasks if t.get("id") not in auto_ids],
        "auto_resume": auto,
        "active": active_pages(ctx.db_path),
        "speed": speed(entries),
        "events": events(entries),
        "paused_sites": paused_sites(ctx.db_path),
        "specs": [{"key": s.key, "kind": s.kind, "label": s.label, "min": s.minimum, "max": s.maximum,
                   "choices": list(s.choices), "help": s.help} for s in SPECS],
    }


# --- изменения ----------------------------------------------------------------------------------------


def tune(body: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Параметры на ходу из карточки: ``{"values": {ключ: значение | "" (как при запуске)}, "collect": "all" | N,
    "reset": bool, "pause_domains": "a.ru, b.ru", "resume_domains": "..."}`` — то же, что ``scraper tune``."""
    from .. import live_tune
    from ..activity import log as activity_log
    from .control_api import ApiError

    raw = body.get("values") or {}
    if not isinstance(raw, dict):
        raise ApiError(400, "values: нужен объект ключ → значение")
    changes: dict[str, Any] = {}
    for key, value in raw.items():
        try:
            changes[str(key)] = live_tune.parse_value(str(key), value)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from None
    pause = live_tune.parse_domains(str(body.get("pause_domains") or ""))
    resume = live_tune.parse_domains(str(body.get("resume_domains") or ""))
    reset = bool(body.get("reset"))
    applied: list[dict[str, Any]] = []
    if changes or reset:
        collects = [c for c in live_tune.running_collects()
                    if not str(c.get("purpose") or "").startswith("browsers")]
        if not collects:
            raise ApiError(409, "сбор сейчас не идёт — параметры на ходу менять не у чего (для следующих — "
                                "«Настройки сбора»)")
        try:
            chosen = live_tune.select(collects, None if body.get("collect") in (None, "") else str(body["collect"]))
        except ValueError as exc:
            raise ApiError(400, str(exc)) from None
        for item in chosen:
            before = dict(item["values"])
            try:
                after = live_tune.write_values(live_tune.live_path(item["path"]), changes,
                                               since=item.get("started_at"), reset=reset)
            except OSError as exc:
                raise ApiError(500, f"сбор {item['number']}: не записать параметры: {exc}") from None
            said = live_tune.describe_changes(before, after) or ["без изменений"]
            activity_log("live_tune", item["path"], "; ".join(said)[:300], level="ok")
            applied.append({"number": item["number"], "changes": said})
    paused: list[str] = []
    resumed: list[str] = []
    if pause or resume:
        from ..db.connection import Database

        db = Database(ctx.db_path)
        try:
            if pause:
                paused = live_tune.pause_domains(db, pause)
            if resume:
                resumed = live_tune.resume_domains(db, resume)
        finally:
            db.close()
    return {"applied": applied, "paused": paused, "resumed": resumed}


def stop_all(body: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """«Остановить всё»: автопродолжение после капчи — на паузу; свои задачи сбора — стоп; сборы, запущенные
    не отсюда (меню, терминал, автосбор), — как ``python -m scraper stop`` (задача «Остановить сбор»)."""
    from ..captcha import quarantine
    from .control_api import ApiError, running_tasks, start_task, stop_task

    now = bool(body.get("now"))
    quarantine.hold_auto("«Остановить всё» на вкладке «Сейчас»")
    stopped, problems = [], []
    for t in running_tasks():
        if t.get("conflict") != "collector" or t.get("status") == "stopping":
            continue
        try:
            stop_task(str(t["id"]), "now" if now else "soft")
            stopped.append(t.get("title") or t.get("kind"))
        except ApiError as exc:
            problems.append(f"{t.get('title') or t.get('id')}: {exc.message}")
    external = None
    if _collects():
        try:
            external = start_task("stop_collector", {"now": now}, ctx).get("id")
        except ApiError as exc:
            if exc.status != 409:  # 409 — такая остановка уже идёт
                problems.append(exc.message)
    return {"stopped": stopped, "stop_task": external, "problems": problems,
            "auto_held": quarantine.auto_held() is not None}


def auto_resume(body: dict[str, Any]) -> dict[str, Any]:
    """Кнопка в строке автопродолжения: ``{"hold": true}`` — пауза, ``false`` — снова продолжать самому."""
    from ..captcha import quarantine

    if body.get("hold"):
        quarantine.hold_auto("пауза кнопкой в карточке «Сбор»")
    else:
        quarantine.release_auto()
    return {"held": quarantine.auto_held()}
