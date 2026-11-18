"""Блокировка единственного экземпляра: один сборщик на один датасет.

Два процесса сбора на одной базе делают одну и ту же работу и раньше перетирали
файлы друг друга (номер файла считался по листингу каталога). Теперь процесс сбора
держит ``flock`` на ``<database>/collector.lock``; ядро снимает блокировку само,
когда процесс умирает (в том числе от ``kill -9``), поэтому «вечных» lock-файлов нет.

Файл не удаляется при выходе (удаление lock-файла создаёт гонки) — в нём лежит
JSON с pid/host/временем последнего владельца, чтобы сообщение об отказе было понятным.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from typing import Any, Optional

try:  # на Windows fcntl нет: блокировка тогда только информационная
    import fcntl

    _HAVE_FCNTL = True
except ImportError:  # pragma: no cover
    _HAVE_FCNTL = False


class LockBusy(RuntimeError):
    """Блокировку держит другой живой процесс."""

    def __init__(self, path: str, holder: Optional[dict[str, Any]]):
        self.path = path
        self.holder = holder or {}
        pid = self.holder.get("pid", "?")
        purpose = self.holder.get("purpose", "?")
        super().__init__(f"{path} занят процессом pid={pid} ({purpose})")


def owner_id() -> str:
    """Идентификатор владельца аренды: хост:pid — виден в БД (lease_owner)."""
    return f"{socket.gethostname()}:{os.getpid()}"


class ProcessLock:
    """``with ProcessLock(path, purpose="collector"):`` — эксклюзивно, без ожидания."""

    def __init__(self, path: str, *, purpose: str):
        self.path = path
        self.purpose = purpose
        self._fh = None

    @property
    def held(self) -> bool:
        return self._fh is not None

    def acquire(self) -> "ProcessLock":
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fh = open(self.path, "a+", encoding="utf-8")
        if _HAVE_FCNTL:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                holder = read_holder(self.path)
                fh.close()
                raise LockBusy(self.path, holder) from None
        info = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "purpose": self.purpose,
            "started_at": time.time(),
            "argv": sys.argv[1:][:20],
        }
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps(info, ensure_ascii=False))
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
        self._fh = fh
        return self

    def release(self) -> None:
        fh = self._fh
        self._fh = None
        if fh is None:
            return
        try:
            if _HAVE_FCNTL:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()

    def __enter__(self) -> "ProcessLock":
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


def read_holder(path: str) -> Optional[dict[str, Any]]:
    """Что записал последний владелец (может быть уже мёртв — см. ``is_locked``)."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.loads(fh.read() or "{}")
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_locked(path: str) -> bool:
    """Держит ли сейчас кто-то блокировку (проба без захвата)."""
    if not _HAVE_FCNTL or not os.path.isfile(path):
        return False
    try:
        fh = open(path, "a+", encoding="utf-8")
    except OSError:
        return False
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    else:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False
    finally:
        fh.close()


def locked_holder_pid(path: str) -> Optional[int]:
    """PID процесса, который прямо сейчас держит блокировку, иначе None."""
    if not is_locked(path):
        return None
    holder = read_holder(path) or {}
    try:
        pid = int(holder.get("pid") or 0)
    except (TypeError, ValueError):
        return None
    if holder.get("host") and holder.get("host") != socket.gethostname():
        return None
    return pid or None


# --- несколько сборов сразу (D-082) ------------------------------------------------------------
# Каждый сбор (run / координатор воркеров / watch) держит свой замок: основной ``collector.lock``
# или следующий свободный ``collector.lock.run<N>``. Сборы делят общую очередь в SQLite: аренды и
# эксклюзивный захват не дают двоим открыть одну ссылку, ``reclaim_stale`` трогает только аренды
# умерших владельцев. Свой замок процесс записывает в PHOTO_PARSER_COLLECTOR_LOCK — от него считаются
# слоты воркеров, адрес общего браузера вкладок и файл остановки, поэтому сборы не мешают друг другу.
RUN_SUFFIX = ".run"
MAX_PARALLEL_RUNS = 64


def collector_lock_base() -> str:
    """Основной замок сбора (без суффикса ``.runN`` своего сбора)."""
    import re

    from . import config

    return re.sub(r"\.run\d+$", "", config.collector_lock_path())


def collector_lock_paths() -> list[str]:
    """Основной замок и замки дополнительных сборов, которые есть на диске."""
    import glob
    import re

    base = collector_lock_base()
    extra = [p for p in glob.glob(base + RUN_SUFFIX + "*") if re.search(r"\.run\d+$", p)]
    return [base] + sorted(extra, key=lambda p: int(p.rsplit(RUN_SUFFIX, 1)[1]))


def collecting_holders() -> list[dict[str, Any]]:
    """Идущие сборы: владельцы занятых замков (``path`` — какой замок)."""
    out = []
    for path in collector_lock_paths():
        if is_locked(path):
            out.append({**(read_holder(path) or {}), "path": path})
    return out


def any_collecting() -> bool:
    return any(is_locked(p) for p in collector_lock_paths())


def collecting_pid() -> Optional[int]:
    """pid первого идущего сбора (для подписей «идёт сбор, pid …»)."""
    for path in collector_lock_paths():
        pid = locked_holder_pid(path)
        if pid:
            return pid
    return None


def acquire_collector(purpose: str, *, parallel: bool = True) -> "ProcessLock":
    """Замок нового сбора: основной, а если он занят — следующий свободный ``.runN``.

    ``parallel=False`` — только основной (как раньше). Занятый своим сбором путь записывается в
    окружение (наследуют воркеры). Все заняты — ``LockBusy`` основного замка.
    """
    from . import config

    base = collector_lock_base()
    try:
        lock = ProcessLock(base, purpose=purpose).acquire()
        os.environ["PHOTO_PARSER_COLLECTOR_LOCK"] = base
        return lock
    except LockBusy:
        if not parallel:
            raise
        first_busy = sys.exc_info()[1]
    for n in range(2, MAX_PARALLEL_RUNS + 1):
        path = f"{base}{RUN_SUFFIX}{n}"
        try:
            lock = ProcessLock(path, purpose=f"{purpose} (сбор {n})").acquire()
        except LockBusy:
            continue
        os.environ["PHOTO_PARSER_COLLECTOR_LOCK"] = path
        print(f"[*] Уже идёт другой сбор — этот запускаю параллельно (сбор {n}, свои браузеры)", flush=True)
        _ = config  # путь своего сбора — config.collector_lock_path() в этом процессе и потомках
        return lock
    raise first_busy  # type: ignore[misc]
