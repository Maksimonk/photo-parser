"""Почему умер прошлый сбор (D-128): при следующем запуске — строка с причиной из системного журнала.

5 декабря systemd-oomd убил сбор SIGKILL — ни строки в выводе, ни события в журнале: окна закрыты, сбор
пропал. Теперь сбор при старте пишет «признак жизни» ``run/life/collect-<pid>.json`` (pid, время запуска
процесса, загрузка системы, юнит systemd) и раз в минуту обновляет его; при выходе — удаляет. Файл остался,
а процесса нет — сбор умер молча. Следующий сбор при старте ищет причину:

* сменился boot id — компьютер перезагружался или выключался;
* журнал systemd пользователя по юниту сбора (``journalctl --user -u``): «systemd-oomd killed N process(es)»,
  «Failed with result 'oom-kill'», «code=killed, status=9/KILL»;
* системный журнал: строка systemd-oomd с именем юнита (``journalctl -t systemd-oomd``), ядро — «Killed
  process <pid>» / «oom-kill: … task_memcg=…<юнит>» (``journalctl -k``); нет доступа — ``/var/log/syslog``
  и ``kern.log`` (+ ``.1``);
* задача дашборда, которую прервали кнопкой, — так и пишется: это не молчаливая смерть.

Строка — в вывод (лог задачи) и событием ``collect_killed`` в журнал (карточка «Сбор» дашборда).
Заодно убиваются браузеры, оставшиеся от умершего сбора (одноразовый профиль с его pid в имени).
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

LIFE_DIRNAME = "life"
PREFIX = "collect-"
HEARTBEAT_SECONDS = 60.0
JOURNAL_TIMEOUT = 15.0
# хвост файлов /var/log, который читаем при поиске (если journalctl недоступен)
LOG_TAIL_BYTES = 64 * 1024 * 1024
SYSLOG_FILES = ("/var/log/syslog", "/var/log/syslog.1", "/var/log/kern.log", "/var/log/kern.log.1")


def life_dir() -> str:
    from . import config

    return os.path.join(config.run_dir(), LIFE_DIRNAME)


def boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def proc_start(pid: int) -> Optional[int]:
    """Время запуска процесса (такты с загрузки, /proc/<pid>/stat) — отличить его от чужого с тем же pid."""
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as fh:
            raw = fh.read().decode("latin-1")
        return int(raw[raw.rfind(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def own_cgroup() -> str:
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("0::"):
                    return line[3:].strip()
    except OSError:
        pass
    return ""


def _atomic_json(path: str, data: dict) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, path)


class Life:
    """Признак жизни этого сбора: файл + обновление раз в минуту (поток), удаление при выходе."""

    def __init__(self, path: str, data: dict):
        self.path = path
        self.data = data
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "Life":
        thread = threading.Thread(target=self._beat_loop, name="collect-life", daemon=True)
        self._thread = thread
        thread.start()
        return self

    def _beat_loop(self) -> None:
        while not self._stop.wait(HEARTBEAT_SECONDS):
            self.beat()

    def beat(self) -> None:
        self.data["heartbeat"] = time.time()
        try:
            _atomic_json(self.path, self.data)
        except OSError:
            pass

    def end(self, code: Optional[int] = None) -> None:
        """Чистый выход: признак убрать (смерть больше не «молчаливая»)."""
        self._stop.set()
        try:
            os.remove(self.path)
        except OSError:
            pass


def begin(kind: str, *, directory: Optional[str] = None) -> Optional[Life]:
    """Сбор начался: записать признак жизни. Не вышло (нет места, нет прав) — None, сбор идёт как раньше."""
    from .tab_scopes import own_unit

    folder = directory or life_dir()
    pid = os.getpid()
    now = time.time()
    data = {"pid": pid, "host": socket.gethostname(), "boot_id": boot_id(), "proc_start": proc_start(pid),
            "started": now, "heartbeat": now, "kind": kind, "unit": own_unit() or "", "cgroup": own_cgroup()}
    try:
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{PREFIX}{pid}.json")
        _atomic_json(path, data)
    except OSError:
        return None
    return Life(path, data).start()


def _alive(info: dict) -> bool:
    """Процесс из признака ещё жив (тот же, а не чужой с тем же pid)."""
    pid = int(info.get("pid") or 0)
    if not pid:
        return False
    if info.get("boot_id") and boot_id() and info.get("boot_id") != boot_id():
        return False
    start = proc_start(pid)
    if start is not None and info.get("proc_start") is not None:
        return int(start) == int(info["proc_start"])
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


# --- причина -------------------------------------------------------------------------------------


@dataclass
class Verdict:
    reason: str            # коротко: «systemd-oomd, нехватка памяти»
    evidence: str = ""     # строка из журнала
    silent: bool = True    # False — смерть не молчаливая (прервали кнопкой): писать без тревоги


def _run(cmd: list[str]) -> list[str]:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=JOURNAL_TIMEOUT, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if done.returncode not in (0, 1):
        return []
    return [line for line in (done.stdout or "").splitlines() if line.strip() and not line.startswith("-- ")]


def _journal(args: list[str], since: float, until: float) -> list[str]:
    return _run(["journalctl", "--no-pager", "-q", "-o", "short-iso", f"--since=@{int(since)}",
                 f"--until=@{int(until)}", *args])


def _tail_lines(path: str, needles: tuple[str, ...]) -> list[str]:
    """Строки хвоста файла журнала, где есть хоть одна из ``needles`` (нет прав / файла — пусто)."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            if size > LOG_TAIL_BYTES:
                fh.seek(size - LOG_TAIL_BYTES)
                fh.readline()
            raw = fh.read()
    except OSError:
        return []
    text = raw.decode("utf-8", errors="replace")
    return [line for line in text.splitlines() if any(n in line for n in needles)]


_ISO = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")


def _in_window(line: str, since: float, until: float) -> bool:
    """Строка syslog в окне времени (ISO-метка в начале строки); метки нет или не разобрать — да."""
    match = _ISO.match(line)
    if not match:
        return True
    try:
        from datetime import datetime

        moment = datetime.fromisoformat(line.split()[0]).timestamp()
    except (ValueError, IndexError):
        return True
    return since <= moment <= until


def _short(line: str, limit: int = 300) -> str:
    return re.sub(r"\s+", " ", line).strip()[:limit]


def _dashboard_killed(unit: str) -> bool:
    """Задачу дашборда прервали кнопкой «Прервать» (её файл .stop с mode=kill)."""
    if not unit.startswith("photo-parser-collect-") or not unit.endswith(".service"):
        return False
    task_id = unit[len("photo-parser-collect-"):-len(".service")]
    try:
        from .dashboard.control_api import tasks_dir

        with open(os.path.join(tasks_dir(), f"{task_id}.stop"), encoding="utf-8") as fh:
            return (json.load(fh) or {}).get("mode") == "kill"
    except (OSError, ValueError, ImportError, AttributeError):
        return False


def explain(info: dict, *, journal: Callable[[list[str], float, float], list[str]] = _journal,
            tail: Callable[[str, tuple[str, ...]], list[str]] = _tail_lines,
            files: tuple[str, ...] = SYSLOG_FILES, now: Optional[float] = None) -> Verdict:
    """Причина смерти сбора по его признаку жизни: перезагрузка, systemd-oomd, ядро, SIGKILL, не найдено."""
    now = time.time() if now is None else now
    pid = int(info.get("pid") or 0)
    unit = str(info.get("unit") or "")
    last = float(info.get("heartbeat") or info.get("started") or now)
    since, until = last - 120.0, min(now, last + HEARTBEAT_SECONDS + 600.0)
    current_boot = boot_id()
    if info.get("boot_id") and current_boot and info["boot_id"] != current_boot:
        return Verdict("компьютер перезагружался или выключался")
    if unit and _dashboard_killed(unit):
        return Verdict("прерван кнопкой «Прервать» в дашборде", silent=False)
    unit_lines = journal(["--user", "-u", unit], since, until) if unit else []
    oomd_unit = next((l for l in unit_lines if "systemd-oomd" in l), "")
    oomd = [l for l in journal(["-t", "systemd-oomd"], since, until) if not unit or unit in l]
    if not oomd and unit:
        for path in files:
            oomd += [l for l in tail(path, (unit,)) if "systemd-oomd" in l and _in_window(l, since, until)]
    if oomd or oomd_unit:
        return Verdict("systemd-oomd, нехватка памяти", _short((oomd or [oomd_unit])[0]))
    killed_pid = f"Killed process {pid} "
    kernel = [l for l in journal(["-k"], since, until)
              if (pid and killed_pid in l) or (unit and "oom-kill" in l and unit in l)]
    if not kernel:
        needles = tuple(n for n in ((killed_pid if pid else ""), unit) if n)
        for path in files:
            kernel += [l for l in tail(path, needles) if ("Killed process" in l or "oom-kill" in l)
                       and _in_window(l, since, until)
                       and ((pid and killed_pid in l) or (unit and unit in l))]
    if kernel:
        return Verdict("ядро (OOM killer): память кончилась", _short(kernel[0]))
    oom_unit = next((l for l in unit_lines if "oom-kill" in l or "OOM killer" in l), "")
    if oom_unit:
        return Verdict("нехватка памяти (OOM)", _short(oom_unit))
    killed = next((l for l in unit_lines if "status=9/KILL" in l or "code=killed" in l), "")
    if killed:
        return Verdict("убит сигналом (SIGKILL: kill -9 или «Прервать»)", _short(killed))
    failed = next((l for l in unit_lines if "Failed with result" in l or "status=" in l), "")
    if failed:
        return Verdict("юнит сбора завершился с ошибкой", _short(failed))
    return Verdict("причина в системных журналах не найдена (kill -9, обрыв питания или нет доступа к журналу)")


def kill_orphan_browsers(dead_pid: int, *, snap: Optional[Callable[[], dict]] = None) -> int:
    """Браузеры, оставшиеся от умершего сбора: главный процесс Chromium с одноразовым профилем, в имени
    которого pid этого сбора (``photo-parser-tabs-<pid>-…``). Вернёт, скольким послан SIGKILL."""
    import signal

    from . import proc_stats
    from .shared_browser import TEMP_PROFILE_PREFIX

    marker = f"{TEMP_PROFILE_PREFIX}{int(dead_pid)}-"
    killed = 0
    try:
        procs = (snap or proc_stats.snapshot)()
    except Exception:  # noqa: BLE001
        return 0
    for proc in procs.values():
        if proc.pid == os.getpid():
            continue
        try:
            text = proc_stats.args_of(proc)
        except Exception:  # noqa: BLE001
            continue
        if marker not in text or "--type=" in text or "--user-data-dir=" not in text:
            continue
        try:
            os.kill(proc.pid, signal.SIGKILL)
            killed += 1
        except (ProcessLookupError, PermissionError, OSError):
            continue
    return killed


def check_previous(*, directory: Optional[str] = None, log: Callable[[str], None] = print,
                   explain_fn: Callable[[dict], Verdict] = explain) -> list[dict]:
    """Перед стартом сбора: признаки жизни умерших сборов → строка с причиной, событие, уборка.

    Живые сборы (параллельные, D-082) и признаки с другого компьютера не трогаются. Вернёт список
    найденных {"info", "verdict"}."""
    folder = directory or life_dir()
    try:
        names = sorted(n for n in os.listdir(folder) if n.startswith(PREFIX) and n.endswith(".json"))
    except OSError:
        return []
    host = socket.gethostname()
    found = []
    for name in names:
        path = os.path.join(folder, name)
        try:
            with open(path, encoding="utf-8") as fh:
                info = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(info, dict) or int(info.get("pid") or 0) == os.getpid():
            continue
        if info.get("host") and info["host"] != host:
            continue  # база на общем диске: чужой компьютер — не нам судить
        if _alive(info):
            continue
        try:
            verdict = explain_fn(info)
        except Exception as exc:  # noqa: BLE001 — разбор журналов не мешает сбору
            verdict = Verdict(f"причину не выяснить ({type(exc).__name__})")
        _report(info, verdict, log)
        orphans = 0
        try:
            orphans = kill_orphan_browsers(int(info.get("pid") or 0))
        except Exception:  # noqa: BLE001
            orphans = 0
        if orphans:
            log(f"[*] Закрыл браузеры, оставшиеся от прошлого сбора: {orphans}")
        try:
            os.remove(path)
        except OSError:
            pass
        found.append({"info": info, "verdict": verdict})
    return found


def _when(ts: Any) -> str:
    try:
        return time.strftime("%d.%m %H:%M", time.localtime(float(ts)))
    except (TypeError, ValueError, OverflowError):
        return "?"


def _report(info: dict, verdict: Verdict, log: Callable[[str], None]) -> None:
    unit = str(info.get("unit") or "")
    what = (f"pid {info.get('pid')}, начат {_when(info.get('started'))}, последний признак жизни "
            f"{_when(info.get('heartbeat'))}" + (f", юнит {unit}" if unit else ""))
    head = "[*] Прошлый сбор" if not verdict.silent else "[!] Прошлый сбор убит"
    line = f"{head} ({verdict.reason}) — {what}"
    log(line)
    if verdict.evidence:
        log(f"    из системного журнала: {verdict.evidence}")
    try:
        from .activity import log as activity_log

        detail = f"{verdict.reason}; {what}" + (f"; журнал: {verdict.evidence}" if verdict.evidence else "")
        activity_log("collect_killed", unit or f"pid {info.get('pid')}", detail[:600],
                     level="warn" if verdict.silent else "info")
    except Exception:  # noqa: BLE001 — журнал не мешает сбору
        pass
