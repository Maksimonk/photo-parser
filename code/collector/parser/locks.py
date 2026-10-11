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
