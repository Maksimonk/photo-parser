"""Долгоживущие процессы (дашборд, служба, меню, автосбор) догоняют окружение и код сами (D-077).

Один лёгкий поток на процесс (``Upkeep``), такт ``TICK`` секунд:

* **окружение** — при запуске, раз в ``ENV_CHECK_MINUTES`` и сразу, как изменился код на диске:
  ``envsync.ensure`` (быстрая сверка отпечатка; отстало — фоновая синхронизация отдельным процессом);
* **код** — сигнатура на диске (git HEAD и время/размер файлов ``code/collector``, ``scraper``,
  ``main.py``) против той, с которой процесс стартовал. Изменение засчитывается, когда сигнатура не
  менялась целый такт и git не держит ``index.lock`` (не посреди ``git pull``);
* **пакеты** — версии установленных пакетов против стартовых: обновлён уже загруженный пакет — процессу
  тоже нужен перезапуск (новые пакеты не в счёт — их подхватят новые процессы задач);
* **перезапуск** — только когда не идут сбор, анализ, задачи «Управления» и синхронизация окружения;
  иначе — «доступна новая версия, перезапуск после сбора» (и перезапуск, когда они закончатся). Дашборд
  перезапускается сам (тот же процесс, те же аргументы, тот же порт: ``dashboard.server.restart_in_place``),
  служба systemd — выходом с кодом 75 (её ``Restart=`` поднимает новый код), меню и автосбор — только
  сообщением (у них в процессе может идти сбор). Запущенный сбор и анализ никогда не прерываются.

Ещё поток раз в сутки делает копии обеих баз и экспорт ручной разметки (``db_maintenance.daily_care``:
пока идёт сбор или анализ — ждёт, но не дольше суток от прошлой копии) и раз в час обрезает растущие
журналы (``trim_logs``); ``PHOTO_PARSER_DAILY_CARE=0`` — не делать.

``PHOTO_PARSER_AUTO_RESTART=0`` — только сообщение, без перезапуска; ``PHOTO_PARSER_UPKEEP=0`` — поток не
запускается вовсе. Модуль только на стандартной библиотеке.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import Any, Callable, Optional

from . import config, envsync

PROJECT_ROOT = envsync.PROJECT_ROOT
TICK = 30.0
ENV_CHECK_MINUTES = 30.0
RESTART_SWITCH = "PHOTO_PARSER_AUTO_RESTART"
UPKEEP_SWITCH = "PHOTO_PARSER_UPKEEP"
SERVICE_RESTART_CODE = 75  # EX_TEMPFAIL: служба выходит, systemd (Restart=) запускает новый код
CARE_SWITCH = "PHOTO_PARSER_DAILY_CARE"
CARE_MINUTES = 10.0  # как часто спрашивать «нужна ли сегодня копия» (дёшево: список файлов)
LOG_TRIM_MINUTES = 60.0
LOG_MAX_BYTES = 64 * 1024 * 1024  # свои журналы, которые растут, пока процесс жив
LOG_KEEP_BYTES = 16 * 1024 * 1024
_WATCH_DIRS = (os.path.join("code", "collector"), "scraper")
_WATCH_FILES = ("main.py",)
_WATCH_EXT = (".py", ".html", ".js", ".css")

_current: Optional["Upkeep"] = None


# --- код на диске ------------------------------------------------------------------------------


def git_dir(root: str) -> Optional[str]:
    path = os.path.join(root, ".git")
    if os.path.isdir(path):
        return path
    try:  # worktree: в .git строка «gitdir: …»
        with open(path, encoding="utf-8") as fh:
            text = fh.read().strip()
    except OSError:
        return None
    if text.startswith("gitdir:"):
        target = text[len("gitdir:"):].strip()
        return target if os.path.isabs(target) else os.path.normpath(os.path.join(root, target))
    return None


def git_head(root: str) -> str:
    """Коммит HEAD чтением файлов .git (без процесса git): так проверка — доли миллисекунды."""
    gd = git_dir(root)
    if not gd:
        return ""
    try:
        with open(os.path.join(gd, "HEAD"), encoding="utf-8") as fh:
            head = fh.read().strip()
    except OSError:
        return ""
    if not head.startswith("ref:"):
        return head
    ref = head[4:].strip()
    common = gd
    try:
        with open(os.path.join(gd, "commondir"), encoding="utf-8") as fh:
            common = os.path.normpath(os.path.join(gd, fh.read().strip()))
    except OSError:
        pass
    for base in (gd, common):
        try:
            with open(os.path.join(base, ref), encoding="utf-8") as fh:
                return fh.read().strip()
        except OSError:
            continue
    try:
        with open(os.path.join(common, "packed-refs"), encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    except OSError:
        pass
    return ref


def git_busy(root: str) -> bool:
    """git сейчас меняет файлы (pull, checkout): ждём, пока закончит."""
    gd = git_dir(root)
    return bool(gd) and any(os.path.exists(os.path.join(gd, n)) for n in ("index.lock", "HEAD.lock"))


def code_signature(root: str = PROJECT_ROOT) -> str:
    digest = hashlib.sha1(git_head(root).encode())
    paths: list[str] = [os.path.join(root, f) for f in _WATCH_FILES]
    for rel in _WATCH_DIRS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(root, rel)):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__" and not d.startswith("."))
            paths += [os.path.join(dirpath, n) for n in sorted(filenames) if n.endswith(_WATCH_EXT)]
    for path in paths:
        try:
            st = os.stat(path)
        except OSError:
            continue
        digest.update(f"{os.path.relpath(path, root)}|{st.st_mtime_ns}|{st.st_size}\n".encode())
    return digest.hexdigest()


# --- что сейчас идёт -------------------------------------------------------------------------


def busy_reason(*, include_env_sync: bool = True) -> Optional[str]:
    """Почему перезапускать нельзя: сбор, бесконечный парсинг, анализ, задача «Управления», синхронизация
    окружения (``include_env_sync=False`` — без неё: так спрашивает сама синхронизация)."""
    from .analysis_background import follow_lock_path
    from .locks import is_locked

    checks = [(config.collector_lock_path(), "идёт сбор"),
              (config.analysis_lock_path(), "идёт анализ"),
              (follow_lock_path(), "идёт фоновый анализ")]
    try:
        from .monitor import lock_path as monitor_lock

        checks.append((monitor_lock(), "идёт бесконечный парсинг"))
    except Exception:  # noqa: BLE001
        pass
    if include_env_sync:
        checks.append((envsync.lock_path(), "идёт синхронизация окружения"))
    for path, why in checks:
        if is_locked(path):
            return why
    from .locks import any_collecting

    if any_collecting():
        return "идёт сбор"
    folder = os.path.join(config.database_dir(), "tasks")
    try:
        names = sorted(n for n in os.listdir(folder) if n.endswith(".lock"))
    except OSError:
        names = []
    for name in names:
        if is_locked(os.path.join(folder, name)):
            title = ""
            try:
                with open(os.path.join(folder, name[:-5] + ".json"), encoding="utf-8") as fh:
                    title = str((json.load(fh) or {}).get("title") or "")
            except (OSError, ValueError, AttributeError):
                pass
            return f"идёт задача «{title}»" if title else "идёт задача «Управления»"
    return None


def trim_logs(database_dir: Optional[str] = None) -> list[str]:
    """Обрезать на месте (``errors.trim_log``) журналы, которые пишут долгоживущие процессы: фоновый анализ,
    синхронизация окружения, обновление, задачи «Управления». Вернуть обрезанные."""
    from .errors import trim_log

    folder = database_dir or config.database_dir()
    names = ["analysis.log", "env_sync.log", "upgrade.log"]
    try:
        names += [os.path.join("tasks", n) for n in os.listdir(os.path.join(folder, "tasks")) if n.endswith(".log")]
    except OSError:
        pass
    done = []
    for name in names:
        path = os.path.join(folder, name)
        if trim_log(path, max_bytes=LOG_MAX_BYTES, keep_bytes=LOG_KEEP_BYTES,
                    header=f"# … начало журнала обрезано (больше {LOG_MAX_BYTES // 2**20} МБ)\n"):
            done.append(path)
    return done


# --- поток -------------------------------------------------------------------------------------


class Upkeep:
    """``restart(reason)`` — как перезапустить этот процесс (дашборд/служба; вернул False — не вышло,
    дальше только сообщение); None — только сообщение. ``label`` — кого перезапускать (винительный падеж).
    """

    def __init__(self, *, root: str = PROJECT_ROOT, restart: Optional[Callable[[str], Any]] = None,
                 notify: Optional[Callable[[str], None]] = None, tick: float = TICK,
                 env_minutes: float = ENV_CHECK_MINUTES, log: Callable[[str], None] = print,
                 label: str = "дашборд"):
        self.root = root
        self.restart = restart
        self.notify = notify
        self.tick = tick
        self.env_seconds = env_minutes * 60.0
        self.log = log
        self.label = label
        self.started_at = time.time()
        self.baseline_code = code_signature(root)
        self.baseline_dists = envsync.installed_distributions()
        self._seen_code = self.baseline_code
        self.last_env_check = 0.0
        self.env: dict[str, Any] = {}
        self.pending: Optional[str] = None
        self.pending_since: Optional[float] = None
        self.waiting: Optional[str] = None
        self.restarting = False
        self._told: Optional[str] = None
        self._noticed: Optional[str] = None
        self.last_care = 0.0
        self.last_trim = 0.0
        self.care: dict[str, Any] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def auto_restart(self) -> bool:
        return self.restart is not None and os.environ.get(RESTART_SWITCH, "1") != "0"

    def _env_check(self, now: float) -> None:
        self.last_env_check = now
        try:
            self.env = envsync.ensure(self.root, log=self.log)
        except Exception as exc:  # noqa: BLE001 — фон не роняет процесс
            self.log(f"[!] проверка окружения: {type(exc).__name__}: {exc}")

    def step(self, now: Optional[float] = None) -> Optional[str]:
        """Один такт. Вернуть причину перезапуска, если она есть (и перезапустить, если можно)."""
        now = time.time() if now is None else now
        sig = code_signature(self.root)
        code_new = False
        if sig != self.baseline_code:
            if sig != self._seen_code:
                # код на диске только что изменился (git pull?) — сразу сверить окружение: требования новые
                self._env_check(now)
            elif not git_busy(self.root):
                code_new = True
        self._seen_code = sig
        if now - self.last_env_check >= self.env_seconds:
            self._env_check(now)
        changed = envsync.changed_packages(self.baseline_dists, envsync.installed_distributions())
        reasons = (["новая версия кода"] if code_new else []) + (
            [f"обновлены библиотеки ({', '.join(changed[:4])}{' …' if len(changed) > 4 else ''})"] if changed else [])
        if not reasons:
            self.pending = self.pending_since = self.waiting = None
            return None
        reason = " и ".join(reasons)
        if self.pending is None:
            self.pending_since = now
        self.pending = reason
        self.waiting = busy_reason()
        if not self.auto_restart():
            if self._told != reason:
                self._told = reason
                text = (f"[!] Доступна {reason}: этот процесс ({self.label}) держит старую — перезапустите его, "
                        "когда удобно (сбор и анализ, если идут, доработают)")
                (self.notify or self.log)(text)
            return reason
        if self.waiting:
            if self._told != reason + "|" + self.waiting:
                self._told = reason + "|" + self.waiting
                self.log(f"[*] Доступна {reason} — перезапущу {self.label}, когда закончится: "
                         f"{self.waiting.removeprefix('идёт ')}")
            return reason
        if not self.restarting:
            self.restarting = True
            self.log(f"[*] {reason[0].upper() + reason[1:]} — перезапускаю {self.label} (сбор и анализ не идут)")
            try:
                assert self.restart is not None
                done = self.restart(reason)
            except Exception as exc:  # noqa: BLE001
                self.log(f"[!] перезапуск не удался: {type(exc).__name__}: {exc}")
                done = False
            finally:
                self.restarting = False
            if done is False:  # не вышло (exec не сработал) — дальше только сообщение, без новых попыток
                self.restart = None
        return reason

    def notice(self) -> Optional[str]:
        """Для меню: текст один раз на каждую новую причину (None — сказать нечего)."""
        if self.pending and self._noticed != self.pending:
            self._noticed = self.pending
            return (f"[!] Доступна {self.pending}. Меню держит старую: выйдите (0) и запустите python main.py "
                    "снова — сбор и анализ, если идут в фоне, доработают.")
        return None

    def status(self) -> dict[str, Any]:
        return {"pending": self.pending, "since": self.pending_since,
                "waiting": busy_reason() if self.pending else None,
                "mode": "auto" if self.auto_restart() else "message", "process": self.label,
                "started_at": self.started_at, "pid": os.getpid()}

    def housekeep(self, now: Optional[float] = None) -> None:
        """Раз в ``CARE_MINUTES``: ежедневные копии баз и экспорт разметки (F10); раз в ``LOG_TRIM_MINUTES`` —
        обрезка растущих журналов. ``PHOTO_PARSER_DAILY_CARE=0`` — не делать."""
        now = time.time() if now is None else now
        if os.environ.get(CARE_SWITCH, "1") == "0":
            return
        if now - self.last_care >= CARE_MINUTES * 60:
            self.last_care = now
            from .db_maintenance import daily_care

            self.care = daily_care(config.db_path(), config.analysis_db_path(),
                                   busy=busy_reason(include_env_sync=False), log=self.log)
        if now - self.last_trim >= LOG_TRIM_MINUTES * 60:
            self.last_trim = now
            trim_logs()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.step()
            except Exception as exc:  # noqa: BLE001 — фон не роняет процесс; попробуем в следующий такт
                self.log(f"[!] обслуживание ({self.label}): {type(exc).__name__}: {exc}")
            try:
                self.housekeep()
            except Exception as exc:  # noqa: BLE001
                self.log(f"[!] ежедневное обслуживание ({self.label}): {type(exc).__name__}: {exc}")
            if self._stop.wait(self.tick):
                return

    def start(self) -> "Upkeep":
        global _current
        _current = self
        self._thread = threading.Thread(target=self._loop, name="photo-parser-upkeep", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()


def current() -> Optional[Upkeep]:
    return _current


def start(*, restart: Optional[Callable[[str], Any]] = None, notify: Optional[Callable[[str], None]] = None,
          label: str = "дашборд", log: Optional[Callable[[str], None]] = None) -> Optional[Upkeep]:
    """Запустить поток для этого процесса (один на процесс). ``PHOTO_PARSER_UPKEEP=0`` — не запускать."""
    if os.environ.get(UPKEEP_SWITCH, "1") == "0":
        return None
    if _current is not None and _current._thread is not None and _current._thread.is_alive():
        return _current

    def _print(text: str) -> None:
        print(text, flush=True)

    try:
        tick = float(os.environ.get("PHOTO_PARSER_UPKEEP_TICK") or TICK)  # проверки и отладка: чаще
    except ValueError:
        tick = TICK
    try:
        return Upkeep(restart=restart, notify=notify, label=label, log=log or _print, tick=max(0.5, tick)).start()
    except Exception as exc:  # noqa: BLE001 — без обслуживания процесс всё равно работает
        (log or _print)(f"[!] обслуживание не запустилось: {type(exc).__name__}: {exc}")
        return None


def ensure_environment(log: Optional[Callable[[str], None]] = None) -> None:
    """Короткие команды (run, analyze): сверить окружение и при нужде запустить фоновую синхронизацию.
    Сама команда работает как есть: чего нет — та функция выключается со своим сообщением."""
    if os.environ.get(UPKEEP_SWITCH, "1") == "0":
        return
    try:
        # библиотеки эта команда сейчас загрузит сама (сбор, анализ): pip под ней — не сейчас, а в простое
        envsync.ensure(log=log or (lambda text: print(text, flush=True)), skip_packages=True)
    except Exception:  # noqa: BLE001 — проверка окружения не мешает работе команды
        pass
