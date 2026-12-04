"""«Всё ли живо» без владельца (F9): ``python -m scraper health [--deep] [--json]`` и ``/api/health``.

Проверки (быстрые, только чтение; ``deep`` — ещё ``quick_check`` баз и связь баз по sha256):

* служба systemd и linger (Linux, если установлена);
* последнее скачанное фото и heartbeat идущих прогонов сбора;
* бесконечный парсинг (монитор): идёт, остановился сам или не запущен;
* анализ: сколько скачанных фото ещё не разобрано и идёт ли анализ;
* свободное место; ошибки за последний час (``errors.log``);
* возраст ежедневных копий обеих баз и экспорта ручной разметки;
* прерванное или упавшее обновление (``run/upgrade.json``).

``collect(data_dir, deep=False)`` → ``{"ok": bool, "checks": [{name, ok, level, detail}], "at": iso}``;
``level``: ``ok`` | ``warn`` | ``fail``. Коды выхода команды (для cron): 0 — всё в порядке,
1 — есть предупреждения, 2 — есть сбой. Модуль на стандартной библиотеке.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

from . import config

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXIT_OK, EXIT_WARN, EXIT_FAIL = 0, 1, 2
DISK_FAIL_MB, DISK_WARN_MB = 500, 2048
HEARTBEAT_STALE_SECONDS = 15 * 60
LAST_PHOTO_WARN_HOURS = 6.0  # сбор идёт, а фото нет дольше — что-то не так
ERRORS_WARN, ERRORS_FAIL = 10, 100  # за час
BACKUP_WARN_DAYS, BACKUP_FAIL_DAYS = 2.0, 7.0
MONITOR_STALE_SECONDS = 2 * 3600  # монитор жив, а его состояние не обновлялось дольше


class _Paths:
    """Пути данных: те же, что у config (с переопределениями окружения), или от переданной папки."""

    def __init__(self, data_dir: Optional[str]):
        root = os.path.abspath(data_dir) if data_dir else os.path.abspath(config.data_root())
        if os.path.basename(root) == config.DATABASE_DIRNAME and os.path.isfile(
                os.path.join(root, config.DB_FILENAME)):
            root = os.path.dirname(root)  # передали папку database/
        own = root == os.path.abspath(config.data_root())
        self.root = root
        self.database = os.path.abspath(config.database_dir()) if own else os.path.join(root, config.DATABASE_DIRNAME)
        self.db = os.path.abspath(config.db_path()) if own else os.path.join(self.database, config.DB_FILENAME)
        self.analysis = (os.path.abspath(config.analysis_db_path()) if own
                         else os.path.join(self.database, config.ANALYSIS_DB_FILENAME))
        self.errors = os.path.abspath(config.errors_log_path()) if own else os.path.join(self.database,
                                                                                        config.ERRORS_FILENAME)


def _ro(path: str) -> sqlite3.Connection:
    import pathlib

    conn = sqlite3.connect(f"{pathlib.Path(path).as_uri()}?mode=ro", uri=True, timeout=10)
    conn.execute("PRAGMA busy_timeout=10000")
    return conn


def _ago(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} с назад"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} мин назад"
    if seconds < 48 * 3600:
        return f"{seconds / 3600:.1f} ч назад"
    return f"{seconds / 86400:.1f} дн назад"


def _check(name: str, level: str, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": level != "fail", "level": level, "detail": detail}


# --- отдельные проверки ------------------------------------------------------------------------


def check_service(_p: _Paths, now: float) -> dict[str, Any]:
    from . import service

    supported, why = service.supported()
    if not supported or not service.installed():
        return _check("Служба", "ok", "не установлена" + (f" ({why})" if why and not supported else ""))
    if not service.is_active():
        return _check("Служба", "fail", f"{service.UNIT} не работает — systemctl --user start {service.UNIT}")
    linger = service.linger_enabled()
    if linger is False:
        return _check("Служба", "warn", "работает, но linger выключен: после выхода из SSH остановится "
                                         "(sudo loginctl enable-linger $USER)")
    return _check("Служба", "ok", "работает")


def _collecting() -> bool:
    try:
        from .locks import any_collecting

        return any_collecting()
    except Exception:  # noqa: BLE001
        return False


def _monitor_running() -> bool:
    try:
        from .locks import is_locked
        from .monitor import lock_path

        return is_locked(lock_path())
    except Exception:  # noqa: BLE001
        return False


def check_last_photo(p: _Paths, now: float) -> dict[str, Any]:
    from .clock import parse

    if not os.path.isfile(p.db):
        return _check("Последнее фото", "ok", "базы сбора ещё нет")
    conn = _ro(p.db)
    try:
        row = conn.execute("SELECT downloaded_at FROM images WHERE download_status = 'downloaded' "
                           "AND downloaded_at IS NOT NULL ORDER BY image_id DESC LIMIT 1").fetchone()
    finally:
        conn.close()
    moment = parse(row[0]) if row else None
    if moment is None:
        return _check("Последнее фото", "ok", "фото ещё нет")
    age = now - moment.timestamp()
    active = _collecting() or _monitor_running()
    level = "warn" if active and age > LAST_PHOTO_WARN_HOURS * 3600 else "ok"
    tail = " — сбор идёт, а новых фото нет" if level == "warn" else ""
    return _check("Последнее фото", level, f"{_ago(age)} ({row[0]}){tail}")


def check_heartbeat(p: _Paths, now: float) -> dict[str, Any]:
    if not os.path.isfile(p.db):
        return _check("Прогоны сбора", "ok", "базы сбора ещё нет")
    conn = _ro(p.db)
    try:
        rows = conn.execute("SELECT run_id, heartbeat_at, host FROM runs WHERE status = 'running'").fetchall()
    finally:
        conn.close()
    if not rows:
        return _check("Прогоны сбора", "ok", "не идут")
    import socket

    host = socket.gethostname()
    stale = [r for r in rows if (r[2] in (None, "", host)) and (now - float(r[1] or 0)) > HEARTBEAT_STALE_SECONDS]
    fresh = len(rows) - len(stale)
    if stale and not _collecting():
        return _check("Прогоны сбора", "warn",
                      f"{len(stale)} прогонов «идёт» без признаков жизни (последний сигнал "
                      f"{_ago(now - max(float(r[1] or 0) for r in stale))}) — сбор не запущен; закроются при "
                      "следующем сборе")
    if stale:
        return _check("Прогоны сбора", "warn", f"идут: {fresh}; без сигнала дольше "
                                                f"{HEARTBEAT_STALE_SECONDS // 60} мин: {len(stale)} (зависли?)")
    return _check("Прогоны сбора", "ok", f"идут: {fresh}, сигнал свежий")


def check_monitor(p: _Paths, now: float) -> dict[str, Any]:
    try:
        from . import monitor

        sites = monitor.load_sites()
        state = monitor.state_path()
    except Exception as exc:  # noqa: BLE001
        return _check("Бесконечный парсинг", "warn", f"не проверить: {type(exc).__name__}: {exc}")
    try:
        touched = os.path.getmtime(state)
    except OSError:
        touched = None
    if _monitor_running():
        if touched is not None and now - touched > MONITOR_STALE_SECONDS:
            return _check("Бесконечный парсинг", "warn", f"запущен, но состояние не менялось {_ago(now - touched)}"
                                                          " (завис?)")
        return _check("Бесконечный парсинг", "ok", f"идёт: сайтов {len(sites)}")
    if sites and touched is not None and now - touched < 24 * 3600:
        return _check("Бесконечный парсинг", "warn",
                      f"не идёт, хотя работал {_ago(now - touched)} (сайтов {len(sites)}) — остановлен или упал")
    return _check("Бесконечный парсинг", "ok", f"не запущен (сайтов в списке {len(sites)})")


def check_analysis(p: _Paths, now: float) -> dict[str, Any]:
    if not (os.path.isfile(p.db) and os.path.isfile(p.analysis)):
        return _check("Анализ", "ok", "баз ещё нет")
    conn = _ro(p.db)
    try:
        conn.execute("ATTACH DATABASE ? AS a", (f"file:{p.analysis}?mode=ro",))
        tail = int(conn.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT sha256 FROM images WHERE download_status = 'downloaded' "
            "AND sha256 IS NOT NULL) d WHERE NOT EXISTS (SELECT 1 FROM a.analysis_images x "
            "WHERE x.sha256 = d.sha256)").fetchone()[0])
        pending = int(conn.execute("SELECT COUNT(*) FROM a.analysis_images WHERE status = 'pending'").fetchone()[0])
    except sqlite3.Error as exc:
        return _check("Анализ", "warn", f"не проверить: {exc}")
    finally:
        conn.close()
    try:
        from .locks import is_locked

        running = is_locked(config.analysis_lock_path(p.analysis)) or is_locked(
            config.analysis_follow_lock_path(p.analysis))
    except Exception:  # noqa: BLE001
        running = False
    backlog = tail + pending
    if not backlog:
        return _check("Анализ", "ok", "всё скачанное разобрано" + ("; анализ идёт" if running else ""))
    text = f"ждут разбора: {tail} новых фото, {pending} в очереди"
    if running:
        return _check("Анализ", "ok", text + "; анализ идёт")
    return _check("Анализ", "warn", text + "; анализ не идёт (python -m scraper analyze или кнопка в дашборде)")


def check_disk(p: _Paths, now: float) -> dict[str, Any]:
    folder = p.root if os.path.isdir(p.root) else os.getcwd()
    free = shutil.disk_usage(folder).free // (1024 * 1024)
    level = "fail" if free < DISK_FAIL_MB else ("warn" if free < DISK_WARN_MB else "ok")
    return _check("Место на диске", level, f"свободно {free} МБ")


def check_errors(p: _Paths, now: float) -> dict[str, Any]:
    from .clock import parse

    count = 0
    try:
        with open(p.errors, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 2 * 1024 * 1024))
            lines = fh.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    for line in reversed(lines):
        if not line or line.startswith("#"):
            continue
        moment = parse(line.split("\t", 1)[0])
        if moment is None:
            continue
        if now - moment.timestamp() > 3600:
            break
        count += 1
    level = "fail" if count >= ERRORS_FAIL else ("warn" if count >= ERRORS_WARN else "ok")
    return _check("Ошибки за час", level, f"{count} (журнал {p.errors})")


def _newest_backup_age(db_path: str, now: float) -> Optional[float]:
    from .db_maintenance import _daily_files

    files = _daily_files(db_path)
    if not files:
        return None
    return now - files[0][0].timestamp()


def check_backups(p: _Paths, now: float) -> dict[str, Any]:
    parts, level = [], "ok"
    for label, path in (("сбор", p.db), ("анализ", p.analysis)):
        if not os.path.isfile(path):
            continue
        age = _newest_backup_age(path, now)
        if age is None:
            parts.append(f"{label}: ежедневных копий нет")
            level = "warn" if level == "ok" else level
            continue
        days = age / 86400
        if days > BACKUP_FAIL_DAYS:
            level = "fail"
        elif days > BACKUP_WARN_DAYS and level == "ok":
            level = "warn"
        parts.append(f"{label}: {_ago(age)}")
    try:
        from .db_maintenance import latest_labels_export

        export = latest_labels_export(p.database)
        if export:
            parts.append(f"ручная разметка: {_ago(now - os.path.getmtime(export))}")
    except Exception:  # noqa: BLE001
        pass
    if not parts:
        return _check("Копии баз", "ok", "баз ещё нет")
    hint = "" if level == "ok" else " — python -m scraper db backup"
    return _check("Копии баз", level, "; ".join(parts) + hint)


def check_upgrade(p: _Paths, now: float) -> dict[str, Any]:
    from .upgrade import describe_state, read_state

    state = read_state()
    if state and state.get("alive"):
        return _check("Обновление", "ok", f"идёт: шаг «{state.get('step') or '?'}»")
    text = describe_state(state)
    if text:
        return _check("Обновление", "fail", text + " — повторите ./setup.sh (или python main.py --upgrade)")
    return _check("Обновление", "ok", "не прерывалось")


def check_databases_deep(p: _Paths, now: float) -> dict[str, Any]:
    from .db_maintenance import pair_link, quick_check

    parts, level = [], "ok"
    for label, path in (("сбор", p.db), ("анализ", p.analysis)):
        if not os.path.isfile(path):
            continue
        verdict = quick_check(path)
        if verdict != "ok":
            level = "fail"
            parts.append(f"{label}: quick_check {verdict[:80]}")
        else:
            parts.append(f"{label}: ok")
    link = pair_link(p.db, p.analysis)
    if link["sha_mismatch"] or link["orphans"]:
        level = "fail" if link["sha_mismatch"] else ("warn" if level == "ok" else level)
        parts.append(f"связь: без фото {link['orphans']}, другой sha256 {link['sha_mismatch']}")
    return _check("Базы (глубоко)", level, "; ".join(parts) or "баз ещё нет")


CHECKS: tuple[Callable[[_Paths, float], dict[str, Any]], ...] = (
    check_service, check_last_photo, check_heartbeat, check_monitor, check_analysis, check_disk,
    check_errors, check_backups, check_upgrade,
)


def collect(data_dir: Optional[str] = None, *, deep: bool = False) -> dict[str, Any]:
    """Все проверки. Упавшая проверка — сама становится ``warn`` с причиной (не роняет остальные)."""
    p = _Paths(data_dir)
    now = time.time()
    checks = []
    for fn in CHECKS + ((check_databases_deep,) if deep else ()):
        try:
            checks.append(fn(p, now))
        except Exception as exc:  # noqa: BLE001 — проверка сама упала: это тоже ответ
            name = fn.__name__.removeprefix("check_")
            checks.append(_check(name, "warn", f"проверка не прошла: {type(exc).__name__}: {exc}"))
    return {"ok": all(c["ok"] for c in checks), "checks": checks,
            "at": datetime.now(timezone.utc).replace(microsecond=0).isoformat()}


def exit_code(result: dict[str, Any]) -> int:
    levels = {c["level"] for c in result["checks"]}
    return EXIT_FAIL if "fail" in levels else (EXIT_WARN if "warn" in levels else EXIT_OK)


MARKS = {"ok": "✓", "warn": "!", "fail": "✗"}


def main(argv: Optional[Sequence[str]] = None, *, out: Callable[[str], None] = print) -> int:
    ap = argparse.ArgumentParser(prog="python -m scraper health",
                                 description="Всё ли живо: служба, сбор, монитор, анализ, место, ошибки, копии, "
                                             "обновление. Код выхода: 0 — в порядке, 1 — предупреждения, 2 — сбой.")
    ap.add_argument("--deep", action="store_true", help="ещё quick_check баз и связь баз по sha256 (дольше)")
    ap.add_argument("--json", action="store_true", help="результат в JSON")
    args = ap.parse_args(list(argv) if argv is not None else None)
    from .upgrade import _to_project_root

    # cron запускает из домашней папки: data/ по умолчанию считается от папки проекта
    _to_project_root(PROJECT_ROOT, lambda _t: None)
    try:
        from .envfile import load_dotenv

        load_dotenv()
    except Exception:  # noqa: BLE001
        pass
    result = collect(deep=args.deep)
    code = exit_code(result)
    if args.json:
        out(json.dumps({**result, "exit_code": code}, ensure_ascii=False, indent=1))
    else:
        for c in result["checks"]:
            out(f"   [{MARKS.get(c['level'], '?')}] {c['name']:<22} {c['detail']}")
        out({EXIT_OK: "== Всё в порядке", EXIT_WARN: "== Есть предупреждения",
             EXIT_FAIL: "== Есть сбой"}[code] + f" (код {code})")
    return code
