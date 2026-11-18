"""Сторож браузеров: ни одного живого Chromium после смерти процесса, который его запустил.

Почему нужен (D-079). Playwright запускает Chromium лидером *своей* группы процессов
(``detached: true`` в драйвере): так драйвер может убить браузер целиком. Обратная сторона —
``kill -9`` группы процессов задачи («Прервать» в дашборде: ``killpg`` посредника) до браузера
не доходит. Драйвер (node) убит тем же ``SIGKILL`` и прибрать за собой не успевает — окна
Chrome for Testing остаются висеть, хотя ни одного процесса сбора уже нет.

Сторож — маленький процесс без зависимостей (только стандартная библиотека), который
запускает каждый процесс, открывающий браузер (``ensure_guard`` из ``browser_session``):

* живёт в **своей сессии** (``start_new_session``): ``killpg`` группы задачи и Ctrl+C терминала
  его не задевают;
* раз в несколько секунд (и сразу по сигналу «запустил браузер») смотрит таблицу процессов
  (``ps``) и запоминает браузеры среди потомков владельца — pid, группу и время старта
  (защита от переиспользования pid);
* владелец умер (EOF на трубе, которую держит только он, или сменился родитель) —
  ``SIGKILL`` запомненным группам браузеров и выход. Владелец закончил чисто — браузеры уже
  закрыты, убивать нечего.

Чужие браузеры не трогаются никогда: только потомки владельца, только с именем
chrome/chromium/headless_shell/msedge, только если время старта совпало с запомненным.
Подключение по CDP к чужому Chrome (``--cdp``) и общий браузер вкладок у воркера —
не его потомки, сторож воркера их не тронет (общий браузер сторожит координатор).

``kill_tree`` — то же для «Прервать» в дашборде: убить всё дерево процессов задачи, включая
браузеры в их собственных группах (вторая линия защиты, сторож — первая).
"""

from __future__ import annotations

import atexit
import os
import select
import signal
import subprocess
import sys
import threading
from typing import NamedTuple, Optional

BROWSER_NAMES = ("chrome", "chromium", "headless_shell", "msedge")
SCAN_SECONDS = 3.0


class Proc(NamedTuple):
    pid: int
    ppid: int
    pgid: int
    start: str  # lstart: «Thu Nov 12 12:29:37 2026» — вместе с pid однозначно задаёт процесс
    name: str  # basename команды, в нижнем регистре


def is_browser_name(name: str) -> bool:
    return any(marker in name for marker in BROWSER_NAMES)


def process_table() -> list[Proc]:
    """Все процессы через ``ps`` (macOS и Linux). Пусто — ``ps`` недоступен."""
    try:
        # LC_ALL=C: на Ubuntu с русской локалью lstart иначе печатается по-русски (другое число слов)
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,pgid=,lstart=,comm="],
                             capture_output=True, text=True, timeout=10,
                             env={**os.environ, "LC_ALL": "C", "LANG": "C"}).stdout
    except Exception:  # noqa: BLE001 — нет ps / песочница: сторожить нечем
        return []
    rows: list[Proc] = []
    for line in out.splitlines():
        parts = line.split(None, 8)
        if len(parts) < 9:
            continue
        try:
            pid, ppid, pgid = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        rows.append(Proc(pid, ppid, pgid, " ".join(parts[3:8]), os.path.basename(parts[8].strip()).lower()))
    return rows


def descendants(table: list[Proc], root: int) -> list[Proc]:
    """Потомки ``root`` (без него самого) по цепочке ppid."""
    children: dict[int, list[Proc]] = {}
    for proc in table:
        children.setdefault(proc.ppid, []).append(proc)
    out: list[Proc] = []
    stack = list(children.get(root, ()))
    seen: set[int] = set()
    while stack:
        proc = stack.pop()
        if proc.pid in seen or proc.pid == root:
            continue
        seen.add(proc.pid)
        out.append(proc)
        stack.extend(children.get(proc.pid, ()))
    return out


def _kill(pid: int, sig: int, *, group: bool) -> bool:
    try:
        (os.killpg if group else os.kill)(pid, sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def kill_tree(root: int, *, sig: int = signal.SIGKILL, include_root: bool = True) -> int:
    """Убить ``root`` и всех его потомков, включая их собственные группы процессов.

    Браузер Playwright — лидер своей группы: ``killpg`` группы задачи его не достаёт, а этот
    обход — да. Группа убивается, только если её лидер — сам ``root`` или его потомок (чужие
    группы не трогаются). Возвращает, скольким процессам отправлен сигнал.
    """
    table = process_table()
    tree = descendants(table, root)
    own_group = os.getpgid(0)
    leaders = {proc.pid for proc in tree} | {root}
    sent = 0
    for pgid in sorted({proc.pgid for proc in tree if proc.pgid in leaders and proc.pgid != own_group}):
        if pgid != root or include_root:
            sent += _kill(pgid, sig, group=True)
    for proc in tree:
        sent += _kill(proc.pid, sig, group=False)
    if include_root:
        sent += _kill(root, sig, group=False)
    return sent


# --- сам сторож (отдельный процесс) ---------------------------------------------------


def _guard_main(argv: list[str]) -> int:
    """``python -I browser_guard.py <pid владельца> [секунд между проверками]``."""
    owner = int(argv[1])
    interval = float(argv[2]) if len(argv) > 2 else SCAN_SECONDS
    me = os.getpid()
    # Ctrl+C терминала и закрытие окна — владельцу; сторож уходит только вместе с ним
    for name in ("SIGINT", "SIGHUP", "SIGPIPE"):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, signal.SIG_IGN)
    stopping = {"term": False}

    def on_term(_signum, _frame) -> None:  # noqa: ANN001 — systemctl stop: убрать браузеры и выйти
        stopping["term"] = True

    signal.signal(signal.SIGTERM, on_term)
    known: dict[int, tuple[int, str]] = {}  # pid браузера → (группа, время старта)

    def scan() -> None:
        if os.getppid() != owner:
            return  # владельца уже нет: дерево распалось, держимся за запомненное
        table = process_table()
        if not table:
            return
        alive = {proc.pid: proc for proc in table}
        for pid in [pid for pid, (_g, start) in known.items()
                    if pid not in alive or alive[pid].start != start]:
            known.pop(pid, None)  # закрылся сам
        for proc in descendants(table, owner):
            if proc.pid != me and is_browser_name(proc.name):
                known[proc.pid] = (proc.pgid, proc.start)

    scan()
    while not stopping["term"]:
        try:
            ready, _, _ = select.select([sys.stdin], [], [], interval)
        except (InterruptedError, OSError, ValueError):
            ready = []
        if stopping["term"]:
            break
        if ready:
            try:
                data = os.read(sys.stdin.fileno(), 4096)
            except OSError:
                data = b""
            if not data:
                break  # трубу держал только владелец: его нет (или он закончил)
        if os.getppid() != owner:
            break
        scan()
    _kill_known(known)
    return 0


def _kill_known(known: dict[int, tuple[int, str]]) -> int:
    """SIGKILL запомненным браузерам, которые ещё живы (сверка pid + время старта)."""
    if not known:
        return 0
    alive = {proc.pid: proc for proc in process_table()}
    sent = 0
    leaders = {pgid for pid, (pgid, start) in known.items()}
    for pgid in leaders:
        leader = alive.get(pgid)
        if leader is not None and pgid in known and known[pgid][1] == leader.start:
            sent += _kill(pgid, signal.SIGKILL, group=True)
    for pid, (_pgid, start) in known.items():
        proc = alive.get(pid)
        if proc is not None and proc.start == start:
            sent += _kill(pid, signal.SIGKILL, group=False)
    return sent


# --- сторона владельца ------------------------------------------------------------------


_guard: Optional[subprocess.Popen] = None
_guard_owner = 0
_guard_lock = threading.Lock()


def guard_enabled() -> bool:
    return sys.platform != "win32" and os.environ.get("PHOTO_PARSER_BROWSER_GUARD", "1") != "0"


def ensure_guard() -> Optional[int]:
    """Запустить сторожа этого процесса (один на процесс) и попросить пересмотреть браузеры.

    Звать сразу после запуска браузера. Возвращает pid сторожа (None — выключен/не вышло).
    """
    global _guard, _guard_owner
    if not guard_enabled():
        return None
    with _guard_lock:
        if _guard is not None and (_guard_owner != os.getpid() or _guard.poll() is not None):
            _guard = None  # после fork или сторож умер — новый
        if _guard is None:
            try:
                _guard = subprocess.Popen(
                    [sys.executable, "-I", os.path.abspath(__file__), str(os.getpid())],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    start_new_session=True, close_fds=True,
                )
            except OSError:
                return None
            _guard_owner = os.getpid()
            if not getattr(ensure_guard, "_atexit", False):
                atexit.register(_shutdown_guard)
                ensure_guard._atexit = True  # type: ignore[attr-defined]
            return _guard.pid
        _notify(_guard)
        return _guard.pid


def _notify(proc: subprocess.Popen) -> None:
    try:
        if proc.stdin is not None:
            proc.stdin.write(b"s")
            proc.stdin.flush()
    except (BrokenPipeError, OSError, ValueError):
        pass


def _shutdown_guard() -> None:
    """Выход процесса: свои браузеры — добить сразу, сторожу — EOF (он проверит ещё раз)."""
    global _guard
    with _guard_lock:
        proc, _guard = _guard, None
    if proc is None or _guard_owner != os.getpid():
        return
    try:
        table = process_table()
        for item in descendants(table, os.getpid()):
            if is_browser_name(item.name):
                _kill(item.pid, signal.SIGKILL, group=item.pgid == item.pid)
    except Exception:  # noqa: BLE001 — выход процесса не должен падать
        pass
    try:
        if proc.stdin is not None:
            proc.stdin.close()
    except OSError:
        pass


if __name__ == "__main__":
    sys.exit(_guard_main(sys.argv))
