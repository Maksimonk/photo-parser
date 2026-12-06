"""Анализ лиц — отдельным фоновым процессом, параллельно со сбором (по умолчанию).

Сбор (``main.py``, ``python -m scraper run``) после захвата своей блокировки
запускает ``python -m scraper analyze --follow`` отдельным процессом:

* сбор его не ждёт и не замедляется: у анализа пониженный приоритет (``nice``) и
  половина ядер;
* анализ проходит по новым фото, ждёт ``FOLLOW_INTERVAL`` секунд и проходит снова,
  пока идёт сбор; после конца сбора — последний проход и выход;
* Ctrl+C в окне сбора анализ не прерывает (отдельная сессия процесса); прерванный
  анализ безопасно продолжается следующим запуском;
* журнал — ``database/analysis.log``; второй фоновый анализ не запускается.

Выключить: настройка ``analysis_mode = manual`` (меню → Настройки) или флаг
``--analysis manual``; тогда анализ — только командой ``analyze`` / пунктом меню.

``analysis_mode = idle`` (задача владельца 4.12: «анализ не должен тормозить сбор») — фоновый анализ
и поиск дублей фото идут, только пока сбор не идёт (замки ``collector.lock*``, бесконечный парсинг
``monitor.lock``): начался сбор — анализ после текущего снимка встаёт на паузу (ждёт вне транзакции,
замок записи базы не держит, процессор не занимает), сбор кончился — продолжает сам. Запускают его
сбор (процесс сразу ждёт конца сбора) и проверка полноты дашборда, когда сбор не идёт.
Модуль лёгкий: без OpenCV/torch (их грузит сам процесс анализа).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from typing import Callable, Optional, Sequence

from . import config
from .activity import log as activity_log
from .locks import is_locked, locked_holder_pid

FOLLOW_INTERVAL = 20.0  # секунд между проходами, пока идёт сбор
MODES = ("background", "idle", "manual")
AUTO_MODES = ("background", "idle")  # режимы, в которых анализ запускается сам
IDLE_POLL_SECONDS = 5.0  # режим idle: как часто смотреть, не кончился ли сбор
_REQUIRED = ("cv2", "numpy", "onnxruntime")
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def analysis_log_path() -> str:
    return os.path.join(config.database_dir(), "analysis.log")


# журнал фонового анализа растёт без предела (бывал 354 МБ): при запуске — только хвост
LOG_MAX_BYTES = 20 * 1024 * 1024
LOG_KEEP_BYTES = 5 * 1024 * 1024


def trim_analysis_log(path: str = "") -> None:
    path = path or analysis_log_path()
    try:
        size = os.path.getsize(path)
        if size <= LOG_MAX_BYTES:
            return
        with open(path, "rb") as fh:
            fh.seek(size - LOG_KEEP_BYTES)
            tail = fh.read()
        if b"\n" in tail:
            tail = tail.split(b"\n", 1)[1]
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(f"# … начало журнала обрезано ({size // (1024 * 1024)} МБ)\n".encode("utf-8"))
            fh.write(tail)
        os.replace(tmp, path)
    except OSError:
        pass  # журнал — не повод не запускать анализ


def follow_lock_path() -> str:
    """Замок «следящего» анализа: держится всё время его жизни, а не одного прохода."""
    return config.analysis_follow_lock_path()


def missing_dependency() -> Optional[str]:
    for module in _REQUIRED:
        if importlib.util.find_spec(module) is None:
            return module
    return None


def configured_mode() -> str:
    try:
        from .settings import load_settings

        mode = load_settings().analysis_mode
    except Exception:  # noqa: BLE001 — битые настройки не мешают сбору
        mode = None
    return mode if mode in MODES else "background"


def collection_running() -> Optional[str]:
    """Что из сбора идёт сейчас (режим idle ждёт его конца) или None: обычный сбор, параллельные сборы
    (D-082), бесконечный парсинг."""
    from .locks import any_collecting

    if any_collecting():
        return "идёт сбор"
    try:
        from .monitor import lock_path as monitor_lock_path

        if is_locked(monitor_lock_path()):
            return "идёт бесконечный парсинг"
    except Exception:  # noqa: BLE001 — нет модуля / каталога: бесконечного парсинга нет
        pass
    return None


# D-130: сбор с «--analysis idle» / «manual» просит уже идущий фоновый анализ уступить. 6.12 анализ запустила проверка
# полноты дашборда в обычном фоновом режиме (настройка analysis_mode не задана) за 8 минут до сбора с
# «--analysis idle» — и он работал всю ночь рядом со сбором. Просьба — файл в run/ с pid сбора; анализ (любой
# режим) перед каждым снимком смотрит: есть просьба живого сбора и сбор идёт — пауза до его конца
YIELD_PREFIX = "analysis-yield-"


def request_yield(mode: str, *, directory: Optional[str] = None) -> Optional[str]:
    """Сбор просит фоновый анализ не мешать, пока идёт (файл убирается при выходе; мёртвый — не в счёт)."""
    import atexit
    import json
    import socket

    folder = directory or config.run_dir()
    path = os.path.join(folder, f"{YIELD_PREFIX}{os.getpid()}.json")
    try:
        os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"pid": os.getpid(), "host": socket.gethostname(), "mode": mode}, fh)
    except OSError:
        return None

    def drop() -> None:
        try:
            os.remove(path)
        except OSError:
            pass

    atexit.register(drop)
    try:
        from .outcomes import add_saver

        add_saver(drop)
    except Exception:  # noqa: BLE001
        pass
    return path


def yield_requested(*, directory: Optional[str] = None) -> Optional[str]:
    """Есть живой сбор, просящий анализ уступить → его режим («idle» / «manual»), иначе None."""
    import json
    import socket

    folder = directory or config.run_dir()
    try:
        names = [n for n in os.listdir(folder) if n.startswith(YIELD_PREFIX) and n.endswith(".json")]
    except OSError:
        return None
    host = socket.gethostname()
    for name in names:
        path = os.path.join(folder, name)
        try:
            with open(path, encoding="utf-8") as fh:
                info = json.load(fh)
            pid = int(info.get("pid") or 0)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        if info.get("host") and info["host"] != host:
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            try:
                os.remove(path)  # сбор умер, не убрав просьбу
            except OSError:
                pass
            continue
        except OSError:
            pass
        return str(info.get("mode") or "idle")
    return None


def start_background_analysis(*, mode: Optional[str] = None, log: Callable[[str], None] = print,
                              extra_args: Sequence[str] = ()) -> Optional[int]:
    """Запустить фоновый анализ, если нужно и можно. Вернуть pid или None.

    ``extra_args`` — к ``analyze --follow`` (проверка полноты: ``--only …``, ``--retry-failed-hours``).
    Режим ``idle`` — ``analyze --follow --idle``: проходы только пока сбор не идёт.
    """
    if os.environ.get("PHOTO_PARSER_BACKGROUND_ANALYSIS", "1") == "0":
        return None
    mode = mode or configured_mode()
    if mode not in AUTO_MODES:
        return None
    if mode == "idle" and "--idle" not in extra_args:
        extra_args = [*extra_args, "--idle"]
    missing = missing_dependency()
    if missing:
        log(f"[*] Анализ лиц в фоне не запущен: нет модуля {missing} "
            "(pip install -r requirements-analysis.txt)")
        return None
    pid = locked_holder_pid(follow_lock_path())
    if pid or is_locked(follow_lock_path()):
        log(f"[*] Анализ лиц уже идёт в фоне (pid {pid or '?'}), журнал: {analysis_log_path()}")
        return None
    os.makedirs(config.database_dir(), exist_ok=True)
    env = dict(os.environ, PHOTO_PARSER_DASHBOARD="0", PYTHONUNBUFFERED="1")
    trim_analysis_log()
    try:
        log_fh = open(analysis_log_path(), "a", encoding="utf-8")
    except OSError as exc:
        log(f"[!] Анализ лиц в фоне не запущен: журнал {analysis_log_path()}: {exc}")
        return None
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "scraper", "analyze", "--follow", *extra_args],
            cwd=_PROJECT_ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log_fh, stderr=subprocess.STDOUT,
            start_new_session=True,  # Ctrl+C в окне сбора анализ не прерывает
        )
    except OSError as exc:
        log(f"[!] Анализ лиц в фоне не запущен: {exc}")
        return None
    finally:
        log_fh.close()
    log(f"[*] Анализ лиц идёт отдельным процессом (pid {proc.pid}) — сбор его не ждёт; "
        f"журнал: {analysis_log_path()}")
    activity_log("analysis_background", analysis_log_path(), f"pid={proc.pid}", level="info")
    return proc.pid


def stop_background_analysis(*, only_if_idle: bool = True, reason: str = "",
                             log: Callable[[str], None] = print) -> Optional[int]:
    """Остановить фоновый анализ (SIGTERM — сделанное сохранено, досчитает проверка полноты D-069).

    ``only_if_idle`` — только если не идёт ни один сбор (параллельные сборы D-082 его ещё кормят).
    Вернуть pid, которому послан сигнал, или None.
    """
    import signal

    from .locks import any_collecting

    pid = locked_holder_pid(follow_lock_path())
    if not pid or (only_if_idle and any_collecting()):
        return None
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return None
    log(f"[*] Фоновый анализ (pid {pid}) остановлен{': ' + reason if reason else ''} — сделанное сохранено, "
        "недосчитанное подхватится следующим запуском")
    activity_log("analysis_stop", "analysis --follow", f"pid={pid} {reason}", level="warn")
    return pid
