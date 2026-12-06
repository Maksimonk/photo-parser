"""Локальный HTTP-дашборд: каждый запрос открывает SQLite заново.

Порт прошлого запуска освобождается: lock-файл + /api/health. Чужой процесс
на том же порту не трогаем — берём следующий свободный.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import mimetypes
import os
import re
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlparse

from .. import activity as activity_journal
from .. import analysis_db, clock, config, console
from .filters import apply_filters, display_value, facets_for, parse_filters
from .xlsx import build_xlsx
from ..block import load_blocklist
from ..errors import count_entries, read_entries, report as report_error
from ..settings import load_settings
from ..db import (
    BlockedAttemptRepository,
    ImageRepository,
    LinkRepository,
    RunRepository,
    initialize_database,
)
from ..db.connection import Database

APP_NAME = "photo-parser-dashboard"
HOST = "127.0.0.1"
PORT_SPAN = 20
_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

_start_lock = threading.Lock()
_handle: Optional["DashboardHandle"] = None
_restarting = threading.Event()  # идёт перезапуск новым кодом: цикл serve не должен выйти раньше exec


def current_handle() -> Optional["DashboardHandle"]:
    return _handle


def restart_pending() -> bool:
    return _restarting.is_set()


@dataclass
class DashboardHandle:
    url: str
    port: int
    db_path: str
    data_dir: str
    server: ThreadingHTTPServer
    thread: threading.Thread
    analysis_path: Optional[str] = None
    host: Optional[str] = None
    allow_hosts: tuple[str, ...] = ()

    @property
    def alive(self) -> bool:
        return self.thread.is_alive()

    def stop(self) -> None:
        stop_dashboard(self)


def start_dashboard(
    *,
    db_path: Optional[str] = None,
    data_dir: Optional[str] = None,
    analysis_path: Optional[str] = None,
    port: Optional[int] = None,
    host: Optional[str] = None,
    allow_hosts: Sequence[str] = (),
) -> DashboardHandle:
    """Поднять сервер в фоне. Повторный вызов в том же процессе возвращает тот же handle.

    ``host`` — адрес, на котором слушать (по умолчанию 127.0.0.1). Другой адрес открывает
    дашборд без пароля всей сети: разрешает его только явный флаг ``serve --allow-remote``
    (D-068). Заголовок Host тогда сверяется с этим адресом, именем машины и ``allow_hosts``.
    """
    global _handle
    with _start_lock:
        if _handle is not None and _handle.alive:
            return _handle

        db_path = os.path.abspath(db_path or config.db_path())
        data_dir = os.path.abspath(data_dir or config.data_dir())
        analysis_path = os.path.abspath(analysis_path or config.analysis_db_path())
        preferred = int(port) if port else config.dashboard_port()
        if not (1 <= preferred <= 65535):
            preferred = config.DEFAULT_DASHBOARD_PORT

        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        bootstrap = initialize_database(db_path)
        try:  # прежние списки вкладки «Категории» (D-083) — один раз; сама вкладка читает базу только на чтение
            from .. import site_categories

            if site_categories._has_tables(bootstrap):
                site_categories.import_legacy(bootstrap)
        except Exception:  # noqa: BLE001 — перенос старого списка не мешает дашборду
            pass
        finally:
            bootstrap.close()
        # схема анализа — один раз при старте: запросы страниц читают базу только на чтение
        from ..analysis_db import initialize_analysis_database

        initialize_analysis_database(analysis_path).close()

        _configure_hosts(host, allow_hosts)
        _reclaim_previous(preferred)
        server, bound = _bind_server(preferred)
        from ..locks import tidy_run_files

        try:  # замки прошедших сборов и воркеров, прежние замки рядом с базами (до папки run/)
            tidy_run_files()
        except Exception:  # noqa: BLE001
            pass

        ctx = _DashboardContext(
            db_path=db_path,
            data_dir=data_dir,
            analysis_path=analysis_path,
            port=bound,
        )
        server.RequestHandlerClass = _make_handler(ctx)
        thread = threading.Thread(
            target=server.serve_forever,
            name="photo-parser-dashboard",
            daemon=True,
        )
        thread.start()
        _write_lock(pid=os.getpid(), port=bound, db_path=db_path)
        _start_autocalibrate(analysis_path)
        _start_domains_checker(db_path)
        _start_completeness()
        _start_quarantine(ctx)
        _start_boot_resume(data_dir)
        handle = DashboardHandle(
            url=f"http://{_url_host()}:{bound}/",
            port=bound,
            db_path=db_path,
            data_dir=data_dir,
            server=server,
            thread=thread,
            analysis_path=analysis_path,
            host=host,
            allow_hosts=tuple(allow_hosts or ()),
        )
        _handle = handle
        atexit.register(stop_dashboard)
        return handle


_autocal = None
_domains = None


def _start_domains_checker(db_path: str) -> None:
    """Сверка Excel/domains.xlsx с базой раз в 5 минут, пока работает дашборд (domains_file.py)."""
    global _domains
    if _domains is not None or os.environ.get("PHOTO_PARSER_DOMAINS_FILE", "1") == "0":
        return
    from .. import domains_file

    _domains = domains_file.Checker(db_path).start()


_quarantine = None


def _start_quarantine(ctx: Any) -> None:
    """Карантин после капчи (D-086): истёк — продолжить сбор домена (настройка captcha_auto_resume)."""
    global _quarantine
    if _quarantine is not None or os.environ.get("PHOTO_PARSER_QUARANTINE", "1") == "0":
        return
    from .control_api import QuarantineResumer

    _quarantine = QuarantineResumer(ctx).start()


BOOT_RESUME_DELAY = 20.0  # после загрузки сервера: дать сети и сеансу подняться


def _start_boot_resume(data_dir: str) -> None:
    """Служба после перезагрузки сервера — поднять сборы, оборванные выключением (collect_resume)."""
    if os.environ.get("PHOTO_PARSER_SERVICE") != "1" or os.environ.get("PHOTO_PARSER_BOOT_RESUME", "1") == "0":
        return

    def run() -> None:
        time.sleep(BOOT_RESUME_DELAY)
        try:
            from ..collect_resume import resume_after_boot

            lines = resume_after_boot(data_dir)
        except Exception as exc:  # noqa: BLE001 — дашборд работает и без этого
            lines = [f"[!] после перезагрузки сборы не подняты: {type(exc).__name__}: {exc}"]
        for line in lines:
            print(f"[*] После перезагрузки: {line}", flush=True)
        try:
            # служба перезапущена обновлением из дашборда (D-133): поднять записанное перед обновлением;
            # файл забирается целиком — обновление из терминала, поднявшее его раньше, не повторится
            from ..collect_resume import resume_path, resume_saved
            from ..locks import is_locked

            if not is_locked(os.path.join(os.path.dirname(resume_path(data_dir)), "upgrade.lock")):
                for line in resume_saved(data_dir):
                    print(f"[*] После обновления: {line}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[!] после обновления не поднято: {type(exc).__name__}: {exc}", flush=True)

    threading.Thread(target=run, name="boot-resume", daemon=True).start()


def _start_autocalibrate(analysis_path: str) -> None:
    """Фоновая автокалибровка ансамбля по ручным меткам (analysis/autocal.py)."""
    global _autocal
    if _autocal is not None or os.environ.get("PHOTO_PARSER_AUTOCALIBRATE", "1") == "0":
        return
    try:
        from ..analysis.autocal import AutoCalibrator
    except ImportError:  # анализ не установлен — сайт работает и без него
        return
    _autocal = AutoCalibrator(analysis_path).start()


_completeness = None


def _start_completeness() -> None:
    """Проверка полноты расчёта при запуске и по расписанию (analysis/completeness_schedule.py, D-069)."""
    global _completeness
    if _completeness is not None or os.environ.get("PHOTO_PARSER_COMPLETENESS", "1") == "0":
        return
    try:
        from ..analysis.completeness_schedule import Watcher
    except ImportError:  # анализ не установлен — сайт работает и без него
        return
    delay = float(os.environ.get("PHOTO_PARSER_COMPLETENESS_DELAY", "20") or 20)
    _completeness = Watcher(first_delay=delay).start()


def stop_dashboard(handle: Optional[DashboardHandle] = None) -> None:
    global _handle
    target = handle or _handle
    if target is None:
        return
    try:
        target.server.shutdown()
    except Exception:
        pass
    try:
        target.server.server_close()
    except Exception:
        pass
    target.thread.join(timeout=2.0)
    _remove_our_lock(target.port)
    if _handle is target:
        _handle = None


def restart_in_place(handle: DashboardHandle, reason: str, *, execv: Any = None, exit_: Any = None) -> bool:
    """Перезапустить процесс дашборда новым кодом (D-077): тот же процесс, те же аргументы, тот же порт.

    Вызывает ``upkeep``, когда сбор и анализ не идут. Служба systemd выходит с кодом 75 — её
    ``Restart=`` поднимает новый код (так systemd видит перезапуск и пишет его в журнал). Задачи
    «Управления» — отдельные процессы с итогом в файлах: перезапуск дашборда их не трогает.
    Вернуть False, если перезапуститься не вышло (дашборд тогда снова поднят старым кодом).
    """
    import sys

    from .. import service
    from ..upkeep import SERVICE_RESTART_CODE

    execv = execv or os.execv
    exit_ = exit_ or os._exit
    port = handle.port
    activity_journal.log("dashboard_restart", f"port={port}", reason, level="info")
    print(f"[*] {reason}: перезапускаю дашборд на том же порту {port} (несколько секунд)", flush=True)
    _restarting.set()
    stop_dashboard(handle)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError, AttributeError):
            pass
    if service.inside_service():
        exit_(SERVICE_RESTART_CODE)
        return True
    # тот же порт: явный --port в аргументах сильнее, иначе — через переменную окружения
    os.environ["PHOTO_PARSER_DASHBOARD_PORT"] = str(port)
    argv = list(getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv])
    try:
        execv(sys.executable, [sys.executable, *argv[1:]])
        return True
    except OSError as exc:
        print(f"[!] перезапуск не удался ({exc}) — дашборд снова поднят старым кодом; перезапустите его сами",
              flush=True)
        try:
            # те же адрес и разрешённые имена: дашборд с --host 0.0.0.0 не должен переехать на 127.0.0.1
            start_dashboard(db_path=handle.db_path, data_dir=handle.data_dir, port=port,
                            analysis_path=handle.analysis_path, host=handle.host, allow_hosts=handle.allow_hosts)
        except Exception as again:  # noqa: BLE001
            print(f"[!] дашборд не поднялся: {again}", flush=True)
        finally:
            _restarting.clear()
        return False


# --- lock / leftover port ----------------------------------------------------


def _lock_path() -> str:
    return config.dashboard_lock_path()


def _read_lock() -> Optional[dict[str, Any]]:
    path = _lock_path()
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_lock(*, pid: int, port: int, db_path: str) -> None:
    path = _lock_path()
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "app": APP_NAME,
        "pid": pid,
        "port": port,
        "db_path": db_path,
        "started_at": clock.stamp(),
    }
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def _remove_our_lock(port: int) -> None:
    lock = _read_lock()
    if not lock:
        return
    if lock.get("pid") == os.getpid() and int(lock.get("port") or 0) == port:
        try:
            os.remove(_lock_path())
        except OSError:
            pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stop_pid(pid: int) -> None:
    if pid <= 0 or pid == os.getpid():
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        return
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.05)
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    deadline = time.time() + 1.0
    while time.time() < deadline and _pid_alive(pid):
        time.sleep(0.05)


def _probe_health(port: int, timeout: float = 0.4) -> Optional[dict[str, Any]]:
    url = f"http://{_url_host()}:{port}/api/health?probe=1"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError):
        return None
    if isinstance(data, dict) and data.get("app") == APP_NAME:
        return data
    return None


def _reclaim_previous(preferred: int) -> None:
    """Остановить наш дашборд с прошлого запуска; чужой порт не занимаем силой.

    Убиваем только процесс, который сам подтвердил по /api/health, что он наш
    дашборд с этим pid. Устаревший lock (порт молчит) — просто игнорируем: PID
    мог достаться чужому процессу. И никогда не трогаем процесс, который держит
    блокировку сборщика: это идущий сбор, новый дашборд встанет на соседний порт.
    """

    pids: set[int] = set()
    service_pids: set[int] = set()
    from ..locks import collecting_pid

    collector_pid = collecting_pid()
    lock = _read_lock()
    if lock:
        try:
            lock_pid = int(lock.get("pid") or 0)
        except (TypeError, ValueError):
            lock_pid = 0
        if lock_pid and lock_pid != os.getpid() and _pid_alive(lock_pid):
            lock_port = int(lock.get("port") or 0)
            health = _probe_health(lock_port) if lock_port else None
            if health is not None and health.get("pid") == lock_pid:
                pids.add(lock_pid)
                if health.get("service"):
                    service_pids.add(lock_pid)
    for port in {preferred, int(lock.get("port") or 0) if lock else 0}:
        if not port:
            continue
        health = _probe_health(port)
        if not health:
            continue
        try:
            other = int(health.get("pid") or 0)
        except (TypeError, ValueError):
            other = 0
        if other and other != os.getpid():
            pids.add(other)
            if health.get("service"):
                service_pids.add(other)
    if collector_pid is not None and collector_pid in pids:
        pids.discard(collector_pid)
        print(f"[*] Дашборд: процесс {collector_pid} сейчас собирает — не трогаю, беру другой порт")
    if os.environ.get("PHOTO_PARSER_SERVICE") != "1":
        # дашборд службы systemd (service.py) не отнимаем: она бы перезапустилась и отняла порт обратно
        for pid in sorted(service_pids):
            if pid in pids:
                pids.discard(pid)
                print(f"[*] Дашборд службы уже работает (pid {pid}) — не трогаю, беру другой порт")
    for pid in pids:
        _stop_pid(pid)
    if pids:
        time.sleep(0.15)


# браузер сам закрыл соединение: вкладку закрыли, картинку перестали грузить при прокрутке, простаивавшее
# keep-alive соединение сброшено. Это не ошибка дашборда — без трассировки в терминале.
CLIENT_GONE = (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)


class _DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        if isinstance(sys.exc_info()[1], CLIENT_GONE):
            return
        super().handle_error(request, client_address)


class _DashboardServer6(_DashboardServer):
    address_family = socket.AF_INET6


def _server_class() -> type:
    return _DashboardServer6 if ":" in _BIND_HOST else _DashboardServer


# адрес, на котором слушает дашборд, и имена, которые принимаются в заголовке Host (D-060, D-068)
_BIND_HOST = HOST
_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::", ""})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _url_host() -> str:
    """Адрес для своих запросов и для ссылки в терминале."""
    if _BIND_HOST in _WILDCARD_HOSTS or _BIND_HOST in _LOOPBACK_HOSTS:
        return HOST
    return f"[{_BIND_HOST}]" if ":" in _BIND_HOST else _BIND_HOST


def _machine_names() -> set[str]:
    """Имена и адреса этой машины — для заголовка Host при --host 0.0.0.0."""
    names: set[str] = set()
    for name in (socket.gethostname(), socket.getfqdn()):
        if name:
            names.add(name.lower())
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            names.add(str(info[4][0]).lower())
    except OSError:
        pass
    try:  # основной исходящий адрес (пакет не отправляется: UDP connect только выбирает маршрут)
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("192.0.2.1", 9))
            names.add(probe.getsockname()[0])
        finally:
            probe.close()
    except OSError:
        pass
    return {f"[{n}]" if ":" in n and not n.startswith("[") else n for n in names}


def _configure_hosts(host: Optional[str], allow_hosts: Sequence[str] = ()) -> None:
    global _BIND_HOST, _ALLOWED_HOSTS
    _BIND_HOST = (host or HOST).strip().strip("[]") or HOST
    allowed = set(_LOCAL_HOSTS)
    if _BIND_HOST not in _LOOPBACK_HOSTS:
        if _BIND_HOST not in _WILDCARD_HOSTS:
            allowed.add(f"[{_BIND_HOST}]" if ":" in _BIND_HOST else _BIND_HOST.lower())
        else:
            allowed |= _machine_names()
    for name in allow_hosts:
        name = (name or "").strip().lower()
        if name:
            allowed.add(f"[{name.strip('[]')}]" if ":" in name else name)
    _ALLOWED_HOSTS = frozenset(allowed)


def _bind_server(preferred: int) -> tuple[ThreadingHTTPServer, int]:
    last_error: Optional[OSError] = None
    for port in range(preferred, preferred + PORT_SPAN):
        try:
            return _server_class()((_BIND_HOST, port), BaseHTTPRequestHandler), port
        except OSError as exc:
            last_error = exc
            continue
    raise RuntimeError(
        f"Не удалось занять порт дашборда {preferred}–{preferred + PORT_SPAN - 1}: {last_error}"
    )


# --- live queries ------------------------------------------------------------


_TIME_KEYS = frozenset(
    {
        "started_at",
        "finished_at",
        "discovered_at",
        "parsed_at",
        "created_at",
        "updated_at",
        "downloaded_at",
        "applied_at",
        "attempted_at",
        "at",
    }
)

_EXPORT_KINDS = frozenset({"images", "links", "runs", "blocked", "activity"})
_XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _thumb_url(item: dict, path) -> "str | None":
    """Плитка — миниатюра ≤ 320 px из кэша (как в «Разметке»), а не оригинал: десятки полноразмерных
    снимков сразу тормозили страницу (D-083). Нет sha (ещё не скачано) — оригинал."""
    if not path:
        return None
    sha = item.get("sha256")
    return f"/thumb/{sha}.jpg" if sha else f"/photo/{item['image_id']}"


def _row_dict(row: Any) -> dict[str, Any]:
    item = {key: row[key] for key in row.keys()}
    for key in _TIME_KEYS:
        if item.get(key):
            item[key] = clock.display(str(item[key]))
    return item


def _image_view(item: dict[str, Any]) -> dict[str, Any]:
    width, height = item.get("width"), item.get("height")
    item["size"] = f"{width}×{height}" if width and height else ""
    return item


def _link_view(item: dict[str, Any]) -> dict[str, Any]:
    if item.get("status") in (None, ""):
        item["status"] = "очередь"
    return item


def _blocked_view(item: dict[str, Any]) -> dict[str, Any]:
    how = [
        name
        for flag, name in (
            (item.get("by_domain"), "domain"),
            (item.get("by_url"), "url"),
            (item.get("by_pattern"), "pattern"),
        )
        if flag
    ]
    item["how"] = ", ".join(how)
    item["anyway"] = "да" if item.get("parsed_anyway") else "нет"
    item["rule"] = (
        (item.get("matched_lines") or item.get("matched_pattern") or "").strip()
    )
    return item


def _page_of(
    rows: list[dict[str, Any]],
    filters: dict[str, Any],
    *,
    limit: Optional[int],
    offset: int,
) -> tuple[list[dict[str, Any]], int]:
    matched = apply_filters(rows, filters)
    if limit is None:
        return matched[offset:], len(matched)
    return matched[offset : offset + max(1, limit)], len(matched)


def _filters_of(query: dict[str, list[str]]) -> dict[str, Any]:
    return parse_filters((query.get("filters") or [None])[0])


def resolve_photo_path(data_dir: str, rel_path: Optional[str]) -> Optional[str]:
    """Путь к файлу только внутри data/: без .. и абсолютных путей снаружи."""
    if not rel_path or not isinstance(rel_path, str):
        return None
    rel_path = rel_path.strip()
    if not rel_path or os.path.isabs(rel_path):
        return None
    root = os.path.realpath(data_dir)
    candidate = os.path.realpath(os.path.join(root, rel_path))
    if candidate != root and not candidate.startswith(root + os.sep):
        return None
    if not os.path.isfile(candidate):
        return None
    return candidate


def _clamp_limit(raw: Optional[str], default: int, ceiling: int = 200) -> int:
    try:
        value = int(raw) if raw is not None else default
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, ceiling))


def _parse_page_limit(raw: Optional[str], default: int = 50) -> Optional[int]:
    """``all`` — без потолка (экран). Число режется 200. Выгрузка Excel этим не пользуется."""
    text = "" if raw is None else str(raw).strip().lower()
    if text in ("all", "*"):
        return None
    try:
        value = int(text) if text else default
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, 200))


def _clamp_offset(raw: Optional[str]) -> int:
    try:
        value = int(raw) if raw is not None else 0
    except (TypeError, ValueError):
        value = 0
    return max(0, value)


def _empty_overview(db_path: str, data_dir: str, analysis_path: str) -> dict[str, Any]:
    return {
        "generated_at": clock.stamp(),
        "db_path": db_path,
        "data_dir": data_dir,
        "analysis_db_path": analysis_path,
        "db_exists": os.path.isfile(db_path),
        "images": {
            "total": 0,
            "duplicates": 0,
            "need_phash": 0,
            "by_download_status": {},
            "top_domains": [],
        },
        "links": {
            "total": 0,
            "parsed": 0,
            "parsing": 0,
            "failed": 0,
            "pending": 0,
            "blocked": 0,
            "popup_closed": 0,
        },
        "recent": {"images_hour": 0, "images_day": 0, "pages_hour": 0, "pages_day": 0},
        "blocked_attempts": {
            "total": 0,
            "skipped": 0,
            "parsed_anyway": 0,
            "by_domain": 0,
            "by_url": 0,
            "by_pattern": 0,
        },
        "analysis": {"total": 0},
        "errors": {"total": 0, "path": config.errors_log_path()},
        "activity": {"total": 0, "path": config.activity_log_path()},
        "console": {"path": config.console_log_path()},
        "current_run": None,
        "active_collects": [],  # идущие сборы (D-104): по карточке на замок сбора
        "runs_total": 0,
        "readonly": True,
        "blocklist": {
            "path": config.blocklist_path(),
            "domains": 0,
            "urls": 0,
            "patterns": 0,
        },
    }


def _open_collector(db_path: str) -> Optional[Database]:
    """database.sqlite пишет только сбор (D-027): страницы дашборда читают её ``mode=ro``."""
    if not os.path.isfile(db_path):
        return None
    return Database(db_path, read_only=True)


# время в базе — «дд.мм.гггг ЧЧ:ММ:СС UTC» (clock.stamp); старые строки — ISO. Для сравнения — «гггг-мм-дд ЧЧ:ММ:СС»
_SORTABLE = ("(CASE WHEN {c} LIKE '__.__.____%' THEN substr({c}, 7, 4) || '-' || substr({c}, 4, 2) || '-' || "
             "substr({c}, 1, 2) || ' ' || substr({c}, 12, 8) ELSE substr(replace({c}, 'T', ' '), 1, 19) END)")
_RECENT_TTL = 20.0  # с: главная опрашивает часто — счёт за час/сутки не чаще
# фото за сутки ищутся с конца кусками по номерам строк (номера растут со временем): раньше — только последние
# 50 000 строк, и при сборе быстрее 50 000 фото в сутки счётчик упирался в «+50 000»
_RECENT_IMAGES = 50_000
_RECENT_QUIET_CHUNKS = 2         # столько кусков подряд без фото за сутки — дальше старое, хватит
_RECENT_MAX_ROWS = 20_000_000    # предел просмотра (на случай перепутанных номеров)
_recent_cache: dict[str, tuple[float, dict[str, int]]] = {}


def _recent_images(db: Any, img: str, hour: str, day: str) -> tuple[int, int]:
    """Фото, скачанные за час и за сутки: с последних номеров строк назад кусками по ``_RECENT_IMAGES``, пока
    в кусках есть скачанные за сутки (без потолка — сколько бы ни собрали)."""
    top = int((db.query_one("SELECT MAX(image_id) AS m FROM images") or {"m": 0})["m"] or 0)
    hours = days = 0
    quiet = 0
    high = top
    while high > 0 and top - high < _RECENT_MAX_ROWS:
        low = high - _RECENT_IMAGES
        row = db.query_one(
            f"SELECT SUM({img} >= ?) AS h, SUM({img} >= ?) AS d, COUNT(*) AS n FROM images "
            "WHERE image_id > ? AND image_id <= ? AND downloaded_at IS NOT NULL", (hour, day, low, high))
        found = int(row["d"] or 0)
        hours += int(row["h"] or 0)
        days += found
        if found:
            quiet = 0
        elif int(row["n"] or 0):
            quiet += 1  # скачанные есть, но все старше суток
            if quiet >= _RECENT_QUIET_CHUNKS:
                break
        high = low
    return hours, days


def _recent_counts(db: Any, key: str) -> dict[str, int]:
    """Сколько фото скачано и страниц разобрано за последний час и сутки (для главной)."""
    import time as _time
    from datetime import datetime, timedelta, timezone

    hit = _recent_cache.get(key)
    if hit and _time.monotonic() - hit[0] < _RECENT_TTL:
        return hit[1]
    now = datetime.now(timezone.utc)
    hour = (now - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    day = (now - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    img = _SORTABLE.format(c="downloaded_at")
    page = _SORTABLE.format(c="parsed_at")
    out = {"images_hour": 0, "images_day": 0, "pages_hour": 0, "pages_day": 0}
    try:
        out["images_hour"], out["images_day"] = _recent_images(db, img, hour, day)
        row = db.query_one(f"SELECT SUM({page} >= ?) AS h, SUM({page} >= ?) AS d FROM links "
                           f"WHERE status = 'parsed' AND parsed_at IS NOT NULL", (hour, day))
        out["pages_hour"], out["pages_day"] = int(row["h"] or 0), int(row["d"] or 0)
    except Exception:  # noqa: BLE001 — счётчик скорости не должен ронять главную
        pass
    _recent_cache[key] = (_time.monotonic(), out)
    return out


QUARANTINE_TTL = 300.0  # с: объём карантина файлов пересчитывается в фоне не чаще
_quarantine_files: dict[str, Any] = {}
_quarantine_lock = threading.Lock()


def _quarantine_volume(data_dir: str) -> Optional[dict[str, Any]]:
    """Объём карантина файлов для «Обзора» (``parser.quarantine_files.summary``): обход папок — в фоне, раз в
    5 минут; ответ главной не ждёт. Модуля нет — None."""
    now = time.monotonic()
    with _quarantine_lock:
        hit = _quarantine_files.get(data_dir)
        busy = _quarantine_files.get(("busy", data_dir))
        if (hit is None or now - hit[0] > QUARANTINE_TTL) and not busy:
            _quarantine_files[("busy", data_dir)] = True

            def refresh() -> None:
                try:
                    from .. import quarantine_files

                    value = quarantine_files.summary(data_dir)
                except Exception:  # noqa: BLE001 — модуля нет / папка недоступна
                    value = None
                with _quarantine_lock:
                    _quarantine_files[data_dir] = (time.monotonic(), value)
                    _quarantine_files.pop(("busy", data_dir), None)

            threading.Thread(target=refresh, name="quarantine-volume", daemon=True).start()
    return hit[1] if hit else None


def _run_counts(db: Any, run_ids: list[int]) -> dict[int, dict[str, int]]:
    """Живые счётчики фото только этих прогонов (раньше — GROUP BY по всем фото при каждом опросе)."""
    ids = sorted({int(i) for i in run_ids if i})
    if not ids:
        return {}
    rows = db.query_all(
        "SELECT run_id, SUM(download_status = 'downloaded') AS saved, SUM(download_status = 'duplicate') AS duplicates, "
        f"SUM(download_status = 'failed') AS failed FROM images WHERE run_id IN ({', '.join('?' * len(ids))}) "
        "GROUP BY run_id", ids)
    return {int(r["run_id"]): {"saved": int(r["saved"] or 0), "duplicates": int(r["duplicates"] or 0),
                               "failed": int(r["failed"] or 0)} for r in rows}


# --- кэш строк таблиц для фильтров и фасетов (perf, п. 2 отчёта о скорости дашборда) ---------------
ROWS_SLOW = 0.25  # с: сборка строк дольше — при идущей записи повторять не чаще, чем раз в 10× её время
ROWS_STALE_MAX = 10.0
_rows_cache: dict[Any, tuple[Any, float, float, list[dict[str, Any]]]] = {}
_rows_lock = threading.Lock()


def _file_stamp(*paths: str) -> tuple[Any, ...]:
    out: list[Any] = []
    for path in paths:
        try:
            st = os.stat(path)
            out += [st.st_ino, st.st_mtime_ns, st.st_size]
        except OSError:
            out += [None, None, None]
    return tuple(out)


def _cached_rows(key: Any, stamp: Any, build: Any) -> list[dict[str, Any]]:
    """Строки таблицы для фильтра / фасетов / Excel: база не менялась — те же строки (обход всех фото с
    проверкой файла — секунды на большой базе). Идёт запись и сборка медленная — не чаще раза в 10× её время
    (до 10 с). Строки общие: вызывающие их не меняют."""
    now = time.monotonic()
    with _rows_lock:
        hit = _rows_cache.get(key)
    if hit and (hit[0] == stamp or (hit[2] > ROWS_SLOW and now - hit[1] < min(ROWS_STALE_MAX, hit[2] * 10))):
        return hit[3]
    started = time.monotonic()
    rows = build()
    with _rows_lock:
        _rows_cache[key] = (stamp, now, time.monotonic() - started, rows)
    return rows


def _db_stamp(db_path: str) -> tuple[Any, ...]:
    """Метка базы: сам файл и журнал WAL (пустой WAL = нет WAL: его создаёт первое чтение)."""
    try:
        wal = os.stat(db_path + "-wal")
        wal_part: tuple[Any, ...] = (wal.st_size, wal.st_mtime_ns) if wal.st_size else (0, None)
    except OSError:
        wal_part = (0, None)
    return _file_stamp(db_path) + wal_part


HEALTH_TTL = 10.0  # с: значок «самопроверка» опрашивает каждая открытая страница — проверки не чаще
_health_cache: dict[Any, tuple[float, dict[str, Any]]] = {}


def _health_checks(data_dir: str, *, deep: bool) -> Optional[dict[str, Any]]:
    """``parser.health.collect`` (None — модуля нет). Быстрые проверки — из кэша на HEALTH_TTL, глубокие — всегда
    заново (по кнопке «Полная проверка»)."""
    try:
        from .. import health
    except ImportError:
        return None
    key = (data_dir, deep)
    now = time.monotonic()
    hit = _health_cache.get(key)
    if hit and not deep and now - hit[0] < HEALTH_TTL:
        return hit[1]
    try:
        result = health.collect(data_dir, deep=deep)
    except Exception as exc:  # noqa: BLE001 — сломанная проверка не роняет /api/health
        result = {"ok": False, "at": None, "checks": [
            {"name": "health", "ok": False, "level": "warn", "detail": f"проверки упали: {type(exc).__name__}: {exc}"}]}
    _health_cache[key] = (now, result)
    return result


def _upgrade_state() -> Optional[dict[str, Any]]:
    """Прерванное / упавшее обновление (``parser.upgrade.read_state`` / ``describe_state``) — для строки в
    шапке. None — всё в порядке, идёт или в этой версии нет состояния обновления."""
    try:
        from .. import upgrade
    except Exception:  # noqa: BLE001
        return None
    read_state = getattr(upgrade, "read_state", None)
    describe = getattr(upgrade, "describe_state", None)
    if read_state is None or describe is None:
        return None
    try:
        state = read_state()
        detail = describe(state)
    except Exception:  # noqa: BLE001
        return None
    if not detail:
        return None
    return {"interrupted": bool(state and state.get("interrupted")), "ok": False,
            "status": (state or {}).get("status"), "step": (state or {}).get("step"), "detail": detail}


def live_overview(db_path: str, data_dir: str, analysis_path: str) -> dict[str, Any]:
    payload = _empty_overview(db_path, data_dir, analysis_path)
    # объём карантина файлов: «quarantine» (как ждёт интерфейс) и прежнее имя «quarantine_files»
    payload["quarantine"] = payload["quarantine_files"] = _quarantine_volume(data_dir)
    db = _open_collector(db_path)
    if db is None:
        payload["analysis"]["total"] = analysis_db.count_rows(analysis_path)
        payload["errors"]["total"] = count_entries()
        payload["activity"]["total"] = activity_journal.count_entries()
        payload["blocklist"] = _blocklist_counts()
        return payload
    try:
        images = ImageRepository(db)
        links = LinkRepository(db)
        runs = RunRepository(db)
        blocked = BlockedAttemptRepository(db)
        payload["images"] = images.stats()
        payload["links"] = links.stats()
        payload["blocked_attempts"] = blocked.stats()
        payload["recent"] = _recent_counts(db, db_path)
        payload["runs_total"] = runs.max_run_id()
        latest = runs.recent(1)
        payload["current_run"] = (
            _with_live_run_counts(_row_dict(latest[0]), _run_counts(db, [latest[0]["run_id"]]))
            if latest
            else None
        )
        try:
            from .collects import active_collects

            payload["active_collects"] = active_collects(db, db_path)
        except Exception:  # noqa: BLE001 — карточки сборов не должны ронять главную
            payload["active_collects"] = []
        payload["analysis"]["total"] = analysis_db.count_rows(analysis_path)
        payload["errors"]["total"] = count_entries()
        payload["activity"]["total"] = activity_journal.count_entries()
        payload["blocklist"] = _blocklist_counts()
        return payload
    finally:
        db.close()


LINK_DOMAINS_TTL = 2.0      # с: окно «домены статуса» опрашивается каждые 3 с — счёт не чаще
LINK_DOMAINS_LIMIT = 500    # доменов в ответе (самые большие); всего доменов — числом
_LINK_STATUS = re.compile(r"^[a-z_]{1,32}$")
_link_domains_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_link_domains_lock = threading.Lock()


def live_link_domains(db_path: str, status: str) -> dict[str, Any]:
    """Главная, «Страницы сайтов»: нажали на статус — какие домены в нём и сколько страниц у каждого (вживую).

    Для статусов с ошибкой — пример текста ошибки домена; для «сейчас» — сколько разных сборов держат страницы."""
    status = (status or "").strip()
    if not _LINK_STATUS.match(status):
        return {"status": status, "error": "нет такого статуса", "domains": [], "domains_total": 0, "links_total": 0}
    key = (db_path, status)
    now = time.monotonic()
    with _link_domains_lock:
        hit = _link_domains_cache.get(key)
        # долгий счёт (миллионы «разобрано») — обновлять реже: не дольше трети времени на подсчёт
        if hit and now - hit[0] < max(LINK_DOMAINS_TTL, 3 * float(hit[1].get("took_s") or 0)):
            return hit[1]
    out: dict[str, Any] = {"status": status, "domains": [], "domains_total": 0, "links_total": 0}
    db = _open_collector(db_path)
    if db is None:
        return out
    started = time.monotonic()
    try:
        rows = db.query_all(
            "SELECT domain, COUNT(*) AS n, MAX(last_error) AS error, COUNT(DISTINCT lease_owner) AS owners "
            "FROM links WHERE " + ("(status IS NULL OR status = ?)" if status == "pending" else "status = ?")
            + " GROUP BY domain ORDER BY n DESC, domain", (status,))  # «в очереди» — статус пустой (NULL)
    except Exception as exc:  # noqa: BLE001 — база занята: окно покажет ошибку и спросит снова
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
        return out
    finally:
        db.close()
    out["domains_total"] = len(rows)
    out["links_total"] = sum(int(r["n"] or 0) for r in rows)
    with_error = status in ("failed", "dead", "captcha", "gone", "robots", "blocked")
    out["domains"] = [{"domain": r["domain"] or "", "n": int(r["n"] or 0),
                       **({"error": " ".join(str(r["error"]).split())[:200]} if with_error and r["error"] else {}),
                       **({"owners": int(r["owners"] or 0)} if status == "parsing" else {})}
                      for r in rows[:LINK_DOMAINS_LIMIT]]
    out["updated"] = round(time.time(), 3)
    out["took_s"] = round(time.monotonic() - started, 3)
    with _link_domains_lock:
        _link_domains_cache[key] = (time.monotonic(), out)
    return out


def _collect_images(db_path: str, data_dir: str) -> list[dict[str, Any]]:
    return _cached_rows(("images", db_path, data_dir), _db_stamp(db_path),
                        lambda: _build_images(db_path, data_dir))


def _build_images(db_path: str, data_dir: str) -> list[dict[str, Any]]:
    db = _open_collector(db_path)
    if db is None:
        return []
    try:
        items = []
        for row in ImageRepository(db).dashboard_rows():
            item = _image_view(_row_dict(row))
            path = resolve_photo_path(data_dir, item.get("path"))
            item["has_file"] = path is not None
            item["thumb"] = _thumb_url(item, path)
            items.append(item)
        return items
    finally:
        db.close()


def live_images(
    db_path: str,
    data_dir: str,
    limit: Optional[int],
    offset: int = 0,
    filters: Optional[dict[str, Any]] = None,
    photos_only: bool = False,
) -> dict[str, Any]:
    empty = {"items": [], "total": 0, "limit": limit, "offset": offset}
    filters = filters or {}
    if photos_only and limit is not None:
        # «Последние фото»: только настоящие фото с файлом — без failed, skipped и прочих строк без файла
        db = _open_collector(db_path)
        if db is None:
            return empty
        try:
            rows, total = ImageRepository(db).page(limit=limit, offset=offset, photos_only=True)
            items = []
            for row in rows:
                item = _image_view(_row_dict(row))
                path = resolve_photo_path(data_dir, item.get("path"))
                if path is None:
                    continue  # строка есть, файла нет (перенесён) — плитку не показывать
                item["has_file"] = True
                item["thumb"] = _thumb_url(item, path)
                items.append(item)
            return {"items": items, "total": total, "limit": limit, "offset": offset}
        finally:
            db.close()
    if not filters and limit is not None:
        db = _open_collector(db_path)
        if db is None:
            return empty
        try:
            rows, total = ImageRepository(db).page(limit=limit, offset=offset)
            items = []
            for row in rows:
                item = _image_view(_row_dict(row))
                path = resolve_photo_path(data_dir, item.get("path"))
                item["has_file"] = path is not None
                item["thumb"] = _thumb_url(item, path)
                items.append(item)
            return {"items": items, "total": total, "limit": limit, "offset": offset}
        finally:
            db.close()
    page, total = _page_of(_collect_images(db_path, data_dir), filters, limit=limit, offset=offset)
    return {"items": page, "total": total, "limit": limit, "offset": offset}


def _collect_links(db_path: str) -> list[dict[str, Any]]:
    return _cached_rows(("links", db_path), _db_stamp(db_path), lambda: _build_links(db_path))


def _build_links(db_path: str) -> list[dict[str, Any]]:
    db = _open_collector(db_path)
    if db is None:
        return []
    try:
        return [_link_view(_row_dict(row)) for row in LinkRepository(db).dashboard_rows()]
    finally:
        db.close()


def live_links(
    db_path: str,
    limit: Optional[int],
    offset: int = 0,
    filters: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    empty = {"items": [], "total": 0, "limit": limit, "offset": offset}
    filters = filters or {}
    if not filters and limit is not None:
        db = _open_collector(db_path)
        if db is None:
            return empty
        try:
            rows, total = LinkRepository(db).page(limit=limit, offset=offset)
            return {
                "items": [_link_view(_row_dict(row)) for row in rows],
                "total": total,
                "limit": limit,
                "offset": offset,
            }
        finally:
            db.close()
    page, total = _page_of(_collect_links(db_path), filters, limit=limit, offset=offset)
    return {"items": page, "total": total, "limit": limit, "offset": offset}


def _with_live_run_counts(
    item: dict[str, Any], by_run: dict[int, dict[str, int]]
) -> dict[str, Any]:
    """Для running берём saved/дубли из images — они пишутся сразу, runs — в конце."""
    try:
        run_id = int(item.get("run_id") or 0)
    except (TypeError, ValueError):
        return item
    from ..db.repository import effective_run

    live = by_run.get(run_id)
    if live and item.get("status") == "running":
        item["saved"] = live["saved"]
        item["skipped_duplicates"] = live["duplicates"]
        item["capture_errors"] = max(int(item.get("capture_errors") or 0), live["failed"])
    return effective_run(item)


def _collect_runs(db_path: str) -> list[dict[str, Any]]:
    db = _open_collector(db_path)
    if db is None:
        return []
    try:
        by_run = ImageRepository(db).counts_by_run()
        return [
            _with_live_run_counts(_row_dict(row), by_run)
            for row in RunRepository(db).dashboard_rows()
        ]
    finally:
        db.close()


def live_runs(
    db_path: str,
    limit: Optional[int],
    offset: int = 0,
    filters: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    filters = filters or {}
    if not filters and limit is not None:
        # без фильтра — страница из базы; живые счётчики — только у идущих прогонов этой страницы
        db = _open_collector(db_path)
        if db is None:
            return {"items": [], "total": 0, "limit": limit, "offset": offset}
        try:
            page = db.query_all("SELECT * FROM runs ORDER BY run_id DESC LIMIT ? OFFSET ?", (max(1, limit), offset))
            total = int(db.query_one("SELECT COUNT(*) AS n FROM runs")["n"])
            live = _run_counts(db, [r["run_id"] for r in page if r["status"] == "running"])
            items = [_with_live_run_counts(_row_dict(row), live) for row in page]
        finally:
            db.close()
        return {"items": items, "total": total, "limit": limit, "offset": offset}
    rows = _collect_runs(db_path)
    page, total = _page_of(rows, filters, limit=limit, offset=offset)
    return {"items": page, "total": total, "limit": limit, "offset": offset}


def live_console(limit: int = 400) -> dict[str, Any]:
    lines = console.read_tail(limit)
    return {
        "path": config.console_log_path(),
        "items": [
            {
                "text": line,
                "plain": console.strip_ansi(line),
                "html": console.ansi_to_html(line),
                "kind": console.line_kind(line),
            }
            for line in lines
        ],
        "total": console.count_lines(),
        "limit": limit,
    }


def live_errors(limit: int = 200) -> dict[str, Any]:
    items = read_entries(limit=limit)
    items.reverse()
    for item in items:
        item["at"] = clock.display(item.get("at"))
    return {
        "path": config.errors_log_path(),
        "items": items,
        "total": count_entries(),
        "limit": limit,
    }


def _collect_activity() -> list[dict[str, Any]]:
    path = config.activity_log_path()
    return _cached_rows(("activity", path), _file_stamp(path), _build_activity)


def _build_activity() -> list[dict[str, Any]]:
    items = activity_journal.read_entries(limit=None)
    items.reverse()
    for item in items:
        item["at"] = clock.display(item.get("at"))
    return items


def live_activity(
    limit: Optional[int] = 50,
    offset: int = 0,
    filters: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    filters = filters or {}
    items = _collect_activity()
    page, total = _page_of(items, filters, limit=limit, offset=offset)
    return {
        "path": config.activity_log_path(),
        "items": page,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


def _blocklist_counts() -> dict[str, Any]:
    lists = live_block_lists()
    return {
        "path": lists["path"],
        "domains": len(lists["lists"]["domains"]),
        "urls": len(lists["lists"]["urls"]),
        "patterns": len(lists["lists"]["patterns"]),
    }


def live_block_lists() -> dict[str, Any]:
    """Текущие файлы data/database/block/ — не снимок и не таблица попыток."""
    blocklist = load_blocklist()
    settings = load_settings()
    return {
        "path": config.blocklist_path(),
        "lists": {
            "domains": list(blocklist.domains),
            "urls": list(blocklist.urls),
            "patterns": list(blocklist.patterns),
        },
        "allow": {
            "domains": settings.allow_blocked_domains,
            "urls": settings.allow_blocked_urls,
            "patterns": settings.allow_blocked_patterns,
        },
    }


def _collect_blocked(db_path: str) -> list[dict[str, Any]]:
    db = _open_collector(db_path)
    if db is None:
        return []
    try:
        return [_blocked_view(_row_dict(row)) for row in BlockedAttemptRepository(db).dashboard_rows()]
    finally:
        db.close()


def live_blocked(
    db_path: str,
    limit: Optional[int],
    offset: int = 0,
    filters: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    payload = live_block_lists()
    filters = filters or {}
    rows = _collect_blocked(db_path)
    page, total = _page_of(rows, filters, limit=limit, offset=offset)
    payload["items"] = page
    payload["total"] = total
    payload["limit"] = limit
    payload["offset"] = offset
    return payload


_TABLE_FACETS = {
    "images": ("download_status", "domain", "size", "page_url", "created_at"),
    "links": ("status", "depth", "domain", "url", "discovered_at"),
    "runs": ("status", "url", "saved", "skipped_duplicates", "capture_errors", "started_at", "finished_at"),
    "blocked": ("domain", "url", "how", "rule", "anyway", "attempted_at"),
    "activity": ("at", "level", "action", "where", "detail"),
}

_EXPORT_COLUMNS = {
    "images": (
        ("image_id", "id"),
        ("download_status", "статус"),
        ("domain", "домен"),
        ("size", "размер"),
        ("page_url", "страница"),
        ("source_url", "картинка"),
        ("path", "файл"),
        ("format", "формат"),
        ("file_size", "байты"),
        ("run_id", "прогон"),
        ("created_at", "время"),
        ("page_title", "title"),
    ),
    "links": (
        ("link_id", "id"),
        ("status", "статус"),
        ("depth", "глубина"),
        ("domain", "домен"),
        ("url", "url"),
        ("source_url", "откуда"),
        ("discovered_at", "найдена"),
        ("parsed_at", "разобрана"),
    ),
    "runs": (
        ("run_id", "id"),
        ("status", "статус"),
        ("url", "url"),
        ("saved", "saved"),
        ("skipped_duplicates", "дубли"),
        ("capture_errors", "ошибки"),
        ("started_at", "начало"),
        ("finished_at", "конец"),
    ),
    "blocked": (
        ("attempt_id", "id"),
        ("domain", "домен"),
        ("url", "url"),
        ("how", "как"),
        ("rule", "запрет"),
        ("anyway", "всё равно"),
        ("run_id", "прогон"),
        ("attempted_at", "время"),
    ),
    "activity": (
        ("at", "время"),
        ("level", "уровень"),
        ("action", "действие"),
        ("where", "место"),
        ("detail", "суть"),
    ),
}

_EXPORT_SHEETS = {
    "images": "Картинки",
    "links": "Очередь",
    "runs": "Прогоны",
    "blocked": "Попытки запретов",
    "activity": "Журнал",
}


def live_facets(kind: str, db_path: str, data_dir: str) -> dict[str, Any]:
    columns = _TABLE_FACETS[kind]
    rows = _rows_for_kind(kind, db_path, data_dir)
    facets = facets_for(rows, columns, cap=FACET_CAP)
    # capped: значений больше, чем показано, — снятая галка в окне фильтра значит «исключить это»
    capped = {}
    for column, values in facets.items():
        capped[column] = len(values) >= FACET_CAP and _more_values(rows, column, set(values))
    return {"kind": kind, "facets": facets, "capped": capped}


FACET_CAP = 400


def _more_values(rows: list[dict[str, Any]], column: str, shown: set[str]) -> bool:
    return any(display_value(row.get(column)) not in shown for row in rows)


def _rows_for_kind(kind: str, db_path: str, data_dir: str) -> list[dict[str, Any]]:
    if kind == "images":
        return _collect_images(db_path, data_dir)
    if kind == "links":
        return _collect_links(db_path)
    if kind == "runs":
        return _collect_runs(db_path)
    if kind == "blocked":
        return _collect_blocked(db_path)
    if kind == "activity":
        return _collect_activity()
    return []


def export_xlsx(
    kind: str,
    db_path: str,
    data_dir: str,
    filters: Optional[dict[str, Any]] = None,
) -> tuple[str, bytes]:
    """Без фильтров — все строки; с фильтрами — только подходящие."""
    rows = apply_filters(_rows_for_kind(kind, db_path, data_dir), filters or {})
    columns = _EXPORT_COLUMNS[kind]
    headers = [title for _, title in columns]
    data = [[row.get(key) for key, _ in columns] for row in rows]
    name = f"photo-parser-{kind}.xlsx"
    return name, build_xlsx(headers, data, sheet_name=_EXPORT_SHEETS[kind])


# --- HTTP --------------------------------------------------------------------

SOCKET_TIMEOUT = 120.0  # с: простаивающее keep-alive и медленный клиент не держат поток вечно
HEAVY_SLOTS = 2  # тяжёлых расчётов (белый фон, поворот / возраст «заново») одновременно
HEAVY_WAIT = 20.0  # с: дольше слот не ждём — 503 и «повторите»
_heavy = threading.BoundedSemaphore(HEAVY_SLOTS)
# защита от встраивания в чужую страницу (кликджекинг) и от подмены типа
SECURITY_HEADERS = {
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
# картинки: адрес по содержимому (sha) — кэш надолго; по номеру — проверка ETag (304 через SSH-туннель — без тела)
CACHE_IMMUTABLE = "private, max-age=31536000, immutable"
CACHE_DAY = "private, max-age=86400"
CACHE_REVALIDATE = "private, no-cache"


def _heavy_request(path: str, query: dict[str, list[str]]) -> bool:
    """Запрос, который считает модели в потоке ответа (секунды CPU): белый фон, «заново» для поворота / возраста."""
    if path.startswith(("/face_bg/", "/face_mask/")):
        return True
    live = (query.get("live") or [""])[0] == "1"
    return live and path.startswith(("/api/review/pose/", "/api/agegender/face/"))


def _foreign_fetch(headers: Any, *, strict: bool) -> bool:
    """Запрос пришёл со страницы чужого сайта (Sec-Fetch-Site). Переход по ссылке (navigate) — можно.

    ``strict`` (запись и тяжёлые GET) — и «same-site» (другая страница на localhost:другой_порт); свой
    адрес — и через SSH-туннель на localhost:порт — всегда «same-origin». Старые браузеры без заголовка — по
    Origin (у записи) и Host, как раньше."""
    site = (headers.get("Sec-Fetch-Site") or "").lower()
    if site in ("", "same-origin", "none"):
        return False
    if site == "same-site" and not strict:
        return False
    navigate = (headers.get("Sec-Fetch-Mode") or "").lower() == "navigate"
    dest = (headers.get("Sec-Fetch-Dest") or "document").lower()
    return not (navigate and dest == "document")


def _etag(body: bytes) -> str:
    return '"' + hashlib.blake2b(body, digest_size=12).hexdigest() + '"'

# общие файлы страниц: static/<имя>.js|.css (без подкаталогов и точек в имени)
_STATIC_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}\.(js|css)$")
_STATIC_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})
_ALLOWED_HOSTS = _LOCAL_HOSTS  # + адрес из --host и --allow-host (_configure_hosts)


def _host_name(value: str) -> str:
    value = value.strip().lower()
    if value.startswith("["):
        return value[: value.find("]") + 1] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def _host_allowed(value: Optional[str], *, required: bool) -> bool:
    """Host — только 127.0.0.1 / localhost (или явно разрешённый адрес): защита от DNS rebinding (D-060).

    SSH-туннель (``ssh -L 8765:127.0.0.1:8765``) приходит с Host 127.0.0.1:<локальный порт> — проходит.
    """
    if not value:
        return not required
    return _host_name(value) in _ALLOWED_HOSTS


def _origin_allowed(origin: Optional[str], host: Optional[str]) -> bool:
    """Origin (если браузер его прислал) — наш же адрес: http://<Host>."""
    if not origin or origin == "null":
        return origin is None
    parsed = urlparse(origin)
    return (parsed.scheme == "http" and _host_name(parsed.netloc) in _ALLOWED_HOSTS
            and (host is None or parsed.netloc.lower() == host.strip().lower()))


@dataclass
class _DashboardContext:
    db_path: str
    data_dir: str
    analysis_path: str
    port: int


def _make_handler(ctx: _DashboardContext):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = SOCKET_TIMEOUT  # StreamRequestHandler.setup: settimeout на сокет соединения
        _sent = False  # заголовки ответа уже ушли (после них 500 не отправить — только закрыть)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            self._guarded(self._route_get)

        def do_POST(self) -> None:
            self._guarded(self._route_post)

        def _guarded(self, route: Any) -> None:
            """Неожиданная ошибка — ответ 500 с JSON (а не оборванное соединение и «Failed to fetch»)."""
            self._sent = False
            try:
                route()
            except CLIENT_GONE:
                self.close_connection = True
            except (TimeoutError, socket.timeout):
                self.close_connection = True
            except Exception as exc:  # noqa: BLE001 — любая ошибка обработчика
                try:
                    report_error("dashboard", urlparse(self.path).path[:200], f"{type(exc).__name__}: {exc}",
                                 quiet=True)
                except Exception:  # noqa: BLE001 — журнал ошибок недоступен: ответ важнее
                    pass
                if self._sent:
                    self.close_connection = True  # тело уже идёт — честно оборвать
                    return
                message = str(exc) or type(exc).__name__
                if "database is locked" in message:
                    message = "база занята (идёт запись) — повторите через несколько секунд"
                try:
                    self._send_json({"error": f"ошибка сервера: {type(exc).__name__}: {message}"[:2000],
                                     "server_error": True}, status=500)
                except CLIENT_GONE:
                    self.close_connection = True

        def _route_post(self) -> None:
            # запись — разметка (analysis.sqlite, review_api.py) и «Управление»: задачи из белого
            # списка и файлы настроек (control_api.py). Защита — D-018, D-060.
            from . import control_api, review_api

            path = unquote(urlparse(self.path).path)
            if not path.startswith(("/api/review/", "/api/control/")):
                self._reject_write()
                return
            if (not _host_allowed(self.headers.get("Host"), required=True)
                    or not _origin_allowed(self.headers.get("Origin"), self.headers.get("Host"))
                    or _foreign_fetch(self.headers, strict=True)):
                self.close_connection = True
                self._send_json({"error": "чужой адрес: только http://127.0.0.1"}, status=403)
                return
            if path == "/api/control/external/upload-raw":
                self._upload_raw()
                return
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                self.close_connection = True
                self._send_json({"error": "нужен application/json"}, status=415)
                return
            limit = (control_api.EXTERNAL_UPLOAD_LIMIT * 4 // 3 + 4096) if path == "/api/control/external/upload" \
                else (control_api.UPLOAD_LIMIT * 4 // 3 + 4096) if path.startswith("/api/control/") else 1 << 20
            raw_length = (self.headers.get("Content-Length") or "0").strip()
            if not raw_length.isdigit():
                # -1 / мусор: rfile.read(-1) ждал бы конца соединения — поток висел навсегда
                self.close_connection = True
                self._send_json({"error": "плохой Content-Length"}, status=400)
                return
            length = int(raw_length)
            if length > limit:
                self.close_connection = True
                self._send_json({"error": "слишком большой запрос"}, status=413)
                return
            try:
                data = self.rfile.read(length)
            except (TimeoutError, socket.timeout):
                self.close_connection = True
                self._send_json({"error": "тело запроса не пришло вовремя"}, status=408)
                return
            if len(data) < length:
                self.close_connection = True
                self._send_json({"error": "тело запроса оборвалось"}, status=400)
                return
            try:
                body = json.loads(data or b"{}")
            except ValueError:
                self._send_json({"error": "плохой JSON"}, status=400)
                return
            if not isinstance(body, dict):
                self._send_json({"error": "ожидался объект"}, status=400)
                return
            if path.startswith("/api/control/"):
                result = control_api.handle_post(path, body, self.headers, ctx)
            else:
                result = review_api.handle_post(path, body, self.headers, ctx)
            status, payload = result if result else (404, {"error": "not found"})
            self._send_json(payload, status=status)

        def _upload_raw(self) -> None:
            """Файл внешней базы телом запроса (``?name=…``), кусками на диск — не JSON с base64 в памяти."""
            from . import control_api

            if self.headers.get(control_api.WRITE_HEADER) != "1":
                self.close_connection = True
                self._send_json({"error": f"нужен заголовок {control_api.WRITE_HEADER}: 1"}, status=403)
                return
            if "application/octet-stream" not in (self.headers.get("Content-Type") or ""):
                self.close_connection = True
                self._send_json({"error": "нужен application/octet-stream"}, status=415)
                return
            raw_length = (self.headers.get("Content-Length") or "").strip()
            if not raw_length.isdigit():
                self.close_connection = True
                self._send_json({"error": "плохой Content-Length"}, status=400)
                return
            name = (parse_qs(urlparse(self.path).query).get("name") or [""])[0]
            try:
                result = control_api.external_upload_stream(name, self.rfile, int(raw_length))
            except control_api.ApiError as exc:
                self.close_connection = True
                self._send_json({"error": exc.message}, status=exc.status)
                return
            self._send_json(result)

        def do_PUT(self) -> None:
            self._reject_write()

        def do_DELETE(self) -> None:
            self._reject_write()

        def do_PATCH(self) -> None:
            self._reject_write()

        def _reject_write(self) -> None:
            self._send_json({"error": "read-only"}, status=405)

        def _route_get(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)

            if not _host_allowed(self.headers.get("Host"), required=False):
                # DNS rebinding: чужое имя, указывающее на 127.0.0.1, не читает данные дашборда
                self._send_error(403, "чужой адрес: откройте http://127.0.0.1")
                return
            heavy = _heavy_request(path, query)
            if _foreign_fetch(self.headers, strict=heavy) or (
                    heavy and not _origin_allowed(self.headers.get("Origin"), self.headers.get("Host"))):
                # чужая страница не дёргает тяжёлые расчёты картинками и не встраивает дашборд
                self._send_error(403, "запрос с чужой страницы")
                return
            if heavy:
                if not _heavy.acquire(timeout=HEAVY_WAIT):
                    self._send(503, "application/json; charset=utf-8",
                               json.dumps({"error": "заняты тяжёлые расчёты — повторите через несколько секунд"},
                                          ensure_ascii=False).encode("utf-8"), extra={"Retry-After": "5"})
                    return
                try:
                    self._route_get_inner(path, query)
                finally:
                    _heavy.release()
                return
            self._route_get_inner(path, query)

        def _route_get_inner(self, path: str, query: dict[str, list[str]]) -> None:
            if path in ("/", "/index.html"):
                self._send_static("index.html", "text/html; charset=utf-8")
                return
            if path in ("/control", "/control.html"):
                self._send_static("control.html", "text/html; charset=utf-8")
                return
            if path.startswith("/static/"):
                name = path[len("/static/"):]
                kind = _STATIC_TYPES.get(os.path.splitext(name)[1])
                if kind is None or not _STATIC_NAME.match(name):
                    self._send_error(404, "not found")
                    return
                self._send_static(name, kind)
                return
            if path == "/api/control/domains.xlsx":
                from . import control_api

                found = control_api.domains_xlsx()
                if found is None:
                    self._send_error(404, "файла Excel/domains.xlsx ещё нет")
                    return
                self._send(200, found[0], found[1],
                           extra={"Content-Disposition": f'attachment; filename="{found[2]}"'})
                return
            if path.startswith("/api/control/"):
                from . import control_api

                status, payload = control_api.handle_get(path, query, ctx) or (404, {"error": "not found"})
                self._send_json(payload, status=status)
                return
            if path == "/api/health":
                payload = {
                    "app": APP_NAME,
                    "ok": True,
                    "pid": os.getpid(),
                    "port": ctx.port,
                    "db_path": ctx.db_path,
                    "data_dir": ctx.data_dir,
                    "readonly": True,
                    "service": os.environ.get("PHOTO_PARSER_SERVICE") == "1",
                }
                deep = (query.get("deep") or [""])[0] == "1"
                if (query.get("probe") or [""])[0] != "1":
                    # самопроверка (parser.health) — для значка в шапке; ?probe=1 (узнать прежний дашборд при
                    # запуске) — только «я жив», мгновенно
                    checks = _health_checks(ctx.data_dir, deep=deep)
                    if checks is None and deep:
                        self._send_json({**payload, "error": "проверки недоступны: нет parser.health"}, status=501)
                        return
                    if checks is not None:
                        # «ok» остаётся «сервер жив» (по нему ждут запуска); итог проверок — «healthy»
                        payload.update(checks=checks.get("checks") or [], at=checks.get("at"),
                                       healthy=bool(checks.get("ok")), health=checks)
                    upgrade = _upgrade_state()
                    if upgrade is not None:
                        payload["upgrade"] = upgrade
                self._send_json(payload)
                return
            if path == "/api/console":
                limit = _clamp_limit((query.get("limit") or [None])[0], 400, 2000)
                self._send_json(live_console(limit))
                return
            if path == "/api/errors":
                limit = _clamp_limit((query.get("limit") or [None])[0], 200, 500)
                self._send_json(live_errors(limit))
                return
            if path == "/api/activity":
                limit = _parse_page_limit((query.get("limit") or [None])[0])
                offset = _clamp_offset((query.get("offset") or [None])[0])
                self._send_json(live_activity(limit, offset, _filters_of(query)))
                return
            if path == "/api/overview":
                self._send_json(live_overview(ctx.db_path, ctx.data_dir, ctx.analysis_path))
                return
            if path == "/api/images":
                limit = _parse_page_limit((query.get("limit") or [None])[0])
                offset = _clamp_offset((query.get("offset") or [None])[0])
                self._send_json(
                    live_images(
                        ctx.db_path, ctx.data_dir, limit, offset, _filters_of(query),
                        photos_only=(query.get("photos") or [""])[0] == "1",
                    )
                )
                return
            if path == "/api/links":
                limit = _parse_page_limit((query.get("limit") or [None])[0])
                offset = _clamp_offset((query.get("offset") or [None])[0])
                self._send_json(
                    live_links(ctx.db_path, limit, offset, _filters_of(query))
                )
                return
            if path == "/api/link-domains":
                self._send_json(live_link_domains(ctx.db_path, (query.get("status") or [""])[0]))
                return
            if path == "/api/runs":
                limit = _parse_page_limit((query.get("limit") or [None])[0])
                offset = _clamp_offset((query.get("offset") or [None])[0])
                self._send_json(live_runs(ctx.db_path, limit, offset, _filters_of(query)))
                return
            if path == "/api/blocked":
                limit = _parse_page_limit((query.get("limit") or [None])[0])
                offset = _clamp_offset((query.get("offset") or [None])[0])
                self._send_json(
                    live_blocked(ctx.db_path, limit, offset, _filters_of(query))
                )
                return
            if path.startswith("/api/facets/"):
                kind = path[len("/api/facets/") :]
                if kind not in _EXPORT_KINDS:
                    self._send_error(404, "not found")
                    return
                self._send_json(live_facets(kind, ctx.db_path, ctx.data_dir))
                return
            if path.startswith("/api/export/"):
                kind = path[len("/api/export/") :].removesuffix(".xlsx")
                if kind not in _EXPORT_KINDS:
                    self._send_error(404, "not found")
                    return
                filename, body = export_xlsx(
                    kind, ctx.db_path, ctx.data_dir, _filters_of(query)
                )
                self._send(
                    200,
                    _XLSX_TYPE,
                    body,
                    extra={
                        "Content-Disposition": f'attachment; filename="{filename}"',
                    },
                )
                return
            if path.startswith("/photo/"):
                self._send_photo(path[len("/photo/") :])
                return
            if path in ("/review", "/review.html"):
                self._send_static("review.html", "text/html; charset=utf-8")
                return
            if path in ("/db", "/db.html"):
                self._send_static("db.html", "text/html; charset=utf-8")
                return
            if path.startswith("/api/agegender/"):
                from . import agegender_api

                status, payload = agegender_api.handle_get(path, query, ctx) or (404, {"error": "not found"})
                self._send_json(payload, status=status)
                return
            if path == "/api/db" or path.startswith("/api/db/"):
                self._send_db_api(path, query)
                return
            if path.startswith("/orig/"):
                from . import review_api

                found = review_api.original_image(path[len("/orig/"):], ctx)
                if found is None:
                    self._send_error(404, "not found")
                    return
                self._send_cached(found[0], found[1], CACHE_IMMUTABLE)  # адрес — sha256 содержимого
                return
            if path.startswith("/person/") and path.endswith(".jpg"):
                from . import review_api

                try:
                    face_id = review_api.person_face_id(int(path[len("/person/"):-len(".jpg")]), ctx)
                except ValueError:
                    face_id = None
                body = review_api.face_thumbnail(face_id, ctx) if face_id is not None else None
                if body is None:
                    self._send_error(404, "not found")
                    return
                self._send_cached("image/jpeg", body, CACHE_REVALIDATE)  # лучший кадр человека меняется
                return
            if path.startswith("/thumb/") and path.endswith(".jpg"):
                from . import review_api

                body = review_api.image_thumbnail(path[len("/thumb/"):-len(".jpg")], ctx)
                if body is None:
                    self._send_error(404, "not found")
                    return
                self._send_cached("image/jpeg", body, CACHE_DAY)  # по sha; сутки — на случай новой версии миниатюр
                return
            if path == "/api/review/photos.csv":
                from . import review_api

                chunks = review_api.photos_csv(query, ctx)
                if chunks is None:
                    self._send_error(404, "анализ ещё не запускался")
                    return
                self._send_stream("text/csv; charset=utf-8", chunks, {
                    "Content-Disposition": 'attachment; filename="photos.csv"'})
                return
            if path == "/api/review/search.csv":
                from . import review_api

                chunks = review_api.search_csv(query, ctx)
                if chunks is None:
                    self._send_error(404, "анализ ещё не запускался")
                    return
                self._send_stream("text/csv; charset=utf-8", chunks, {
                    "Content-Disposition": 'attachment; filename="faces.csv"'})
                return
            if path.startswith("/export/"):
                from . import review_api

                if path == "/export/" + review_api.BEST_ZIP:  # папка export/best целиком (F15)
                    folder = review_api.best_dir()
                    if folder is None:
                        self._send_error(404, "папки export/best ещё нет — задача «Выгрузить лучшие кадры людей»")
                        return
                    self._send_stream("application/zip", review_api.best_zip_chunks(folder), {
                        "Content-Disposition": f'attachment; filename="best-{time.strftime("%Y%m%d-%H%M%S")}.zip"'})
                    return
                archive = review_api.export_file(path[len("/export/"):])
                if archive is None:
                    self._send_error(404, "not found")
                    return

                def chunks(target: str = archive) -> Any:
                    with open(target, "rb") as fh:
                        yield from iter(lambda: fh.read(1 << 20), b"")

                self._send_stream(review_api.export_type(archive), chunks(), {
                    "Content-Disposition": f'attachment; filename="{os.path.basename(archive)}"'})
                return
            if path.startswith(("/face_bg/", "/face_mask/")) and path.endswith((".png", ".jpg")):
                # белый фон и маска выреза (D-091, D-093); PNG — без потерь (.jpg — прежний адрес)
                from . import review_api

                prefix = "/face_mask/" if path.startswith("/face_mask/") else "/face_bg/"
                try:
                    face_id = int(path[len(prefix):-4])
                except ValueError:
                    self._send_error(404, "not found")
                    return
                body = review_api.face_bg_preview(face_id, ctx, mask=prefix == "/face_mask/")
                if body is None:
                    self._send_error(404, "нет кропа или модели отделения фона "
                                          "(python -m scraper models download birefnet_portrait)")
                    return
                self._send_cached("image/png", body, CACHE_REVALIDATE)
                return
            if path.startswith("/face/") and path.endswith(".jpg"):
                from . import review_api

                try:
                    face_id = int(path[len("/face/"):-len(".jpg")])
                except ValueError:
                    self._send_error(404, "not found")
                    return
                body = review_api.face_thumbnail(face_id, ctx)
                if body is None:
                    self._send_error(404, "not found")
                    return
                self._send_cached("image/jpeg", body, CACHE_REVALIDATE)  # рамку лица могут поправить
                return
            if path.startswith("/api/review/"):
                from . import review_api

                status, payload = review_api.handle_get(path, query, ctx) or (404, {"error": "not found"})
                self._send_json(payload, status=status)
                return
            if path in ("/api/balance", "/api/balance.csv"):
                # «Баланс датасета» (balance_api.py): только чтение
                from . import balance_api

                if path.endswith(".csv"):
                    chunks = balance_api.csv_chunks(query, ctx)
                    if chunks is None:
                        self._send_error(404, "анализ ещё не запускался")
                        return
                    self._send_stream("text/csv; charset=utf-8", chunks, {
                        "Content-Disposition": 'attachment; filename="balance.csv"'})
                    return
                status, payload = balance_api.handle_get(path, query, ctx) or (404, {"error": "not found"})
                self._send_json(payload, status=status)
                return
            self._send_error(404, "not found")

        def _send_db_api(self, path: str, query: dict[str, list[str]]) -> None:
            """Страница «Базы данных» (db_api.py): JSON или поток CSV, только чтение."""
            from . import db_api

            route = db_api.csv_route(path)
            if route is None:
                status, payload = db_api.handle_get(path, query, ctx)
                self._send_json(payload, status=status)
                return
            try:
                filename, chunks = db_api.table_csv(ctx, route[0], route[1], query)
            except db_api.ApiError as e:
                self._send_error(e.status, e.message)
                return
            self._send_stream("text/csv; charset=utf-8", chunks, {
                "Content-Disposition": f'attachment; filename="{filename}"'})

        def _send_stream(self, content_type: str, chunks: Any, extra: dict[str, str]) -> None:
            """Ответ кусками (chunked): большая выгрузка не собирается в памяти."""
            self._sent = True
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            for key, value in {**SECURITY_HEADERS, **extra}.items():
                self.send_header(key, value)
            self.end_headers()
            try:
                for chunk in chunks:
                    if chunk:
                        self.wfile.write(b"%X\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.write(b"0\r\n\r\n")
            except CLIENT_GONE:
                self.close_connection = True
            finally:
                close = getattr(chunks, "close", None)
                if close:
                    close()

        def _send_photo(self, raw_id: str) -> None:
            try:
                image_id = int(raw_id)
            except ValueError:
                self._send_error(404, "not found")
                return
            db = _open_collector(ctx.db_path)
            if db is None:
                self._send_error(404, "not found")
                return
            try:
                row = ImageRepository(db).get(image_id)
            finally:
                db.close()
            if row is None:
                self._send_error(404, "not found")
                return
            photo = resolve_photo_path(ctx.data_dir, row["path"])
            if photo is None:
                self._send_error(404, "not found")
                return
            mime = mimetypes.guess_type(photo)[0] or "application/octet-stream"
            try:
                with open(photo, "rb") as fh:
                    body = fh.read()
            except OSError:
                self._send_error(404, "not found")
                return
            self._send_cached(mime, body, CACHE_REVALIDATE)

        def _send_static(self, name: str, content_type: str) -> None:
            path = os.path.join(_STATIC_DIR, name)
            real = os.path.realpath(path)
            if not real.startswith(os.path.realpath(_STATIC_DIR) + os.sep):
                self._send_error(404, "not found")
                return
            try:
                body = open(real, "rb").read()
            except OSError:
                self._send_error(404, "not found")
                return
            self._send(200, content_type, body)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self._send(status, "application/json; charset=utf-8", body)

        def _send_error(self, status: int, message: str) -> None:
            self._send_json({"error": message}, status=status)

        def _send_cached(self, content_type: str, body: bytes, cache: str) -> None:
            """Картинка с ETag: тот же снимок второй раз — 304 без тела (через SSH-туннель не качается заново)."""
            tag = _etag(body)
            asked = self.headers.get("If-None-Match") or ""
            if tag in [x.strip() for x in asked.split(",")] or asked.strip() == "*":
                self._sent = True
                self.send_response(304)
                self.send_header("ETag", tag)
                self.send_header("Cache-Control", cache)
                for key, value in SECURITY_HEADERS.items():
                    self.send_header(key, value)
                self.end_headers()
                return
            self._send(200, content_type, body, extra={"ETag": tag, "Cache-Control": cache})

        def _send(
            self,
            status: int,
            content_type: str,
            body: bytes,
            extra: Optional[dict[str, str]] = None,
        ) -> None:
            extra = extra or {}
            self._sent = True
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if "Cache-Control" not in extra:
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
            if status == 405:
                self.send_header("Allow", "GET, HEAD")
            for key, value in {**SECURITY_HEADERS, **extra}.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

    return Handler


def wait_until_interrupt() -> None:
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[*] дашборд остановлен")
