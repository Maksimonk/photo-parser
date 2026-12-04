"""Перезапуск сборов после обновления (решение владельца 04.12.2026, F11).

Обновление (``scraper update`` / кнопка «Обновить» в дашборде) мягко останавливает сборы и бесконечный
парсинг. Чтобы на сервере сбор не стоял после обновления, перед остановкой записываем, что шло:

* ``save_running(data_dir)`` — задачи сбора дашборда (вид задачи и параметры запуска) и был ли запущен
  бесконечный парсинг → ``<data>/database/run/resume_after_update.json``. Повторный вызов (кнопка «Обновить»
  записала, потом сам update) список не теряет: записи сливаются, ничего не идёт — файл остаётся как был.
* ``resume_saved(data_dir)`` — поднять записанное задачами дашборда (как кнопкой: те же проверки и
  конфликты) и удалить файл. Возвращает строки «что запущено» для журнала обновления.

После перезагрузки сервера (решение владельца 05.12.2026) — то же без файла: ``resume_after_boot`` при
старте службы вскоре после загрузки ищет в журнале задач сборы и бесконечный парсинг, оборванные
выключением (статус «прервано извне», начаты до загрузки), и поднимает их как кнопкой. Сбор, остановленный
кнопкой, — «остановлено» и не поднимается.

Сборы из терминала (``scraper run`` в чужом окне) не перезапускаются — их только перечисляем в журнале.
Файл старше суток не поднимается: обновление, видимо, прервалось давно, и сбор уже запускали сами.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from types import SimpleNamespace
from typing import Any, Iterator

from . import config

FILENAME = "resume_after_update.json"
MAX_AGE_SECONDS = 24 * 3600
RESUME_KINDS = ("collect", "queue", "watch")  # задачи сбора дашборда; бесконечный парсинг — отдельно


def resume_path(data_dir: str | None = None) -> str:
    with _data_env(data_dir):
        return os.path.join(config.run_dir(), FILENAME)


@contextlib.contextmanager
def _data_env(data_dir: str | None) -> Iterator[None]:
    """Пути config.* — от этой папки данных (update может звать с явной папкой)."""
    if not data_dir or os.path.abspath(data_dir) == os.path.abspath(config.data_root()):
        yield
        return
    old = os.environ.get("PHOTO_PARSER_DATA_DIR")
    os.environ["PHOTO_PARSER_DATA_DIR"] = os.path.abspath(data_dir)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("PHOTO_PARSER_DATA_DIR", None)
        else:
            os.environ["PHOTO_PARSER_DATA_DIR"] = old


def _read(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _monitor_running() -> bool:
    from . import monitor
    from .locks import locked_holder_pid

    return bool(locked_holder_pid(monitor.lock_path()))


def _running_items() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(что перезапустить, сборы из терминала — только для журнала)."""
    from .dashboard import control_api
    from .locks import collecting_holders

    items: list[dict[str, Any]] = []
    task_pids: set[int] = set()
    monitor = _monitor_running()
    for task in control_api.running_tasks():
        raw = control_api._read_json(control_api._base(task["id"]) + ".json")
        for key in ("runner_pid", "child_pid"):
            try:
                task_pids.add(int(raw.get(key) or 0))
            except (TypeError, ValueError):
                pass
        if task.get("kind") == "monitor":
            monitor = True
        elif task.get("kind") in RESUME_KINDS:
            request = raw.get("request")
            if task.get("kind") == "collect" and not isinstance(request, dict):
                continue  # задача старой версии: ссылок запуска не сохранено
            items.append({"key": f"task:{task['id']}", "kind": task["kind"], "task_id": task["id"],
                          "title": task.get("title") or task["kind"],
                          "request": request if isinstance(request, dict) else {}})
    if monitor:
        items.append({"key": "monitor", "kind": "monitor", "title": "Бесконечный парсинг сайтов"})
    terminal = []
    for holder in collecting_holders():
        try:
            pid = int(holder.get("pid") or 0)
        except (TypeError, ValueError):
            pid = 0
        if pid and pid not in task_pids:
            terminal.append({"pid": pid, "argv": holder.get("argv"), "purpose": holder.get("purpose")})
    return items, terminal


def save_running(data_dir: str) -> int:
    """Записать идущие сборы и бесконечный парсинг перед обновлением. Возвращает, сколько записей в файле."""
    with _data_env(data_dir):
        path = os.path.join(config.run_dir(), FILENAME)
        try:
            items, terminal = _running_items()
        except Exception:  # noqa: BLE001 — запись «что шло» не должна мешать обновлению
            items, terminal = [], []
        old = _read(path)
        if old and time.time() - float(old.get("saved_at") or 0) > MAX_AGE_SECONDS:
            old = {}
        merged = {i["key"]: i for i in (old.get("items") or []) if isinstance(i, dict) and i.get("key")}
        merged.update({i["key"]: i for i in items})
        if not merged and not terminal:
            return 0
        doc = {"saved_at": time.time() if items or not old else old.get("saved_at"),
               "items": list(merged.values()),
               "terminal": (old.get("terminal") or []) + terminal}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        return len(merged)


def resume_saved(data_dir: str) -> list[str]:
    """Поднять записанное ``save_running`` и удалить файл. Строки — что запущено (или почему нет)."""
    with _data_env(data_dir):
        path = os.path.join(config.run_dir(), FILENAME)
        taken = f"{path}.taken{os.getpid()}"
        try:
            os.replace(path, taken)  # второй вызов (или второй процесс) файла уже не увидит
        except OSError:
            return []
        doc = _read(taken)
        try:
            os.remove(taken)
        except OSError:
            pass
        if not doc:
            return []
        if time.time() - float(doc.get("saved_at") or 0) > MAX_AGE_SECONDS:
            return ["[*] список сборов до обновления старше суток — не перезапускаю"]
        return _resume(doc)


def _resume(doc: dict[str, Any], event: str = "resume_after_update") -> list[str]:
    from . import monitor
    from .activity import log as activity_log
    from .dashboard import control_api

    ctx = SimpleNamespace(db_path=config.db_path(), analysis_path=config.analysis_db_path(),
                          data_dir=config.data_dir())
    out: list[str] = []
    for item in doc.get("items") or []:
        if not isinstance(item, dict):
            continue
        kind, title = str(item.get("kind") or ""), str(item.get("title") or item.get("kind") or "")
        try:
            if kind == "monitor":
                running = _monitor_running() or any(t.get("kind") == "monitor" for t in control_api.running_tasks())
                sites = monitor.load_sites()
                if running:
                    out.append(f"[*] {title}: уже идёт")
                    continue
                if not sites:
                    out.append(f"[*] {title}: список сайтов пуст — не запускаю")
                    continue
                task = control_api.start_task("monitor", {"sites": monitor.format_lines(sites)}, ctx, resuming=True)
            elif kind in RESUME_KINDS:
                task = control_api.start_task(kind, dict(item.get("request") or {}), ctx, resuming=True)
            else:
                continue
        except control_api.ApiError as exc:
            out.append(f"[!] {title}: не перезапущен — {exc.message}")
            activity_log(event, kind, exc.message[:300], level="warn")
            continue
        except Exception as exc:  # noqa: BLE001 — одна задача не мешает остальным
            out.append(f"[!] {title}: не перезапущен — {type(exc).__name__}: {exc}")
            activity_log(event, kind, f"{type(exc).__name__}: {exc}"[:300], level="error")
            continue
        out.append(f"[+] {title}: перезапущен (задача {task.get('id')})")
        activity_log(event, kind, f"task={task.get('id')}", level="ok")
    for holder in doc.get("terminal") or []:
        if isinstance(holder, dict):
            argv = " ".join(str(a) for a in (holder.get("argv") or []))[:200]
            out.append(f"[*] сбор из терминала (pid {holder.get('pid')}) сам не перезапускается: {argv or 'run'}")
    return out


# --- после перезагрузки сервера ----------------------------------------------------------------------
BOOT_MARKER = "boot_resume.json"
BOOT_RECENT_SECONDS = 30 * 60.0  # служба стартовала не позже — это старт после загрузки, а не перезапуск
SHUTDOWN_WINDOW_SECONDS = 3600.0  # итог «прервано» записан не раньше — сбор шёл до самого выключения


def boot_time() -> float | None:
    """Время загрузки системы (epoch): Linux — /proc/stat, macOS — sysctl; не узнать — None."""
    try:
        with open("/proc/stat", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("btime "):
                    return float(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    try:
        import re
        import subprocess

        out = subprocess.run(["sysctl", "-n", "kern.boottime"], capture_output=True, text=True,
                             timeout=5).stdout
        match = re.search(r"sec\s*=\s*(\d+)", out)
        return float(match.group(1)) if match else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _interrupted_by_boot(boot: float) -> list[dict[str, Any]]:
    """Задачи сбора, которые шли, когда сервер выключили: «прервано извне», начаты до загрузки, итог —
    около выключения или уже после загрузки (посредник убит, итог дописан при чтении журнала)."""
    from .dashboard import control_api

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for task in control_api.list_tasks(control_api.KEEP_TASKS):  # новые — первыми
        kind = task.get("kind")
        if kind not in (*RESUME_KINDS, "monitor") or task.get("status") != "interrupted":
            continue
        started = float(task.get("started_at") or 0)
        finished = float(task.get("finished_at") or 0)
        if not started or started >= boot or finished < boot - SHUTDOWN_WINDOW_SECONDS:
            continue
        raw = control_api._read_json(control_api._base(task["id"]) + ".json")
        request = raw.get("request")
        if kind == "collect" and not isinstance(request, dict):
            continue  # задача старой версии: ссылок запуска не сохранено
        key = "monitor" if kind == "monitor" else f"{kind}:{json.dumps(request, sort_keys=True, default=str)}"
        if key in seen:
            continue
        seen.add(key)
        items.append({"key": key, "kind": kind, "task_id": task["id"],
                      "title": task.get("title") or kind,
                      "request": request if isinstance(request, dict) else {}})
    return items


def resume_after_boot(data_dir: str, *, now: float | None = None, boot: float | None = None) -> list[str]:
    """Служба стартовала после загрузки сервера: поднять сборы, оборванные выключением. Один раз на загрузку
    (отметка ``run/boot_resume.json``); перезапуск службы позже в ту же загрузку ничего не поднимает."""
    now = time.time() if now is None else now
    boot = boot_time() if boot is None else boot
    if boot is None or now - boot > BOOT_RECENT_SECONDS:
        return []
    with _data_env(data_dir):
        marker = os.path.join(config.run_dir(), BOOT_MARKER)
        done = _read(marker)
        if abs(float(done.get("boot") or 0) - boot) < 5:
            return []
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        tmp = f"{marker}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"boot": boot, "at": now}, fh)
        os.replace(tmp, marker)  # отметка — до запуска: второй старт службы не поднимет сборы дважды
        items = _interrupted_by_boot(boot)
        if not items:
            return []
        return _resume({"items": items}, event="resume_after_boot")
