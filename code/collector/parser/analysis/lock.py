"""Единственный экземпляр анализа: неблокирующий flock на ``analysis.lock``.

Два параллельных ``analyze`` держали бы разные индексы почти-дубликатов и
центроидов в памяти и портили бы друг другу результат. Замок снимает ОС при
любой смерти процесса (в том числе SIGKILL), поэтому «залипнуть» он не может.
Файл замка не удаляется: удаление открывает гонку «оба считают, что замок
свободен».
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

try:  # POSIX
    import fcntl

    _HAVE_FCNTL = True
except ImportError:  # pragma: no cover — Windows
    import msvcrt

    _HAVE_FCNTL = False


class AnalysisLockedError(RuntimeError):
    """Анализ уже запущен другим процессом."""


def _try_lock(fd: int) -> bool:
    try:
        if _HAVE_FCNTL:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:  # pragma: no cover
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    try:
        if _HAVE_FCNTL:
            fcntl.flock(fd, fcntl.LOCK_UN)
        else:  # pragma: no cover
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


def _read_holder(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip() or "?"
    except OSError:
        return "?"


@contextmanager
def analysis_lock(path: str) -> Iterator[str]:
    """Взять замок или сразу упасть с понятной ошибкой (без ожидания)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    from ..locks import is_locked, legacy_path, same_file

    old = legacy_path(path)
    if old and is_locked(old, legacy=False):  # анализ прежней версии держит замок на старом месте
        raise AnalysisLockedError(f"анализ уже запущен (pid {_read_holder(old)}); замок {old}. "
                                  "Дождитесь окончания или остановите тот процесс.")
    for _attempt in range(20):
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        if not _try_lock(fd):
            os.close(fd)
            holder = _read_holder(path)
            raise AnalysisLockedError(
                f"анализ уже запущен (pid {holder}); замок {path}. "
                "Дождитесь окончания или остановите тот процесс."
            )
        if not _HAVE_FCNTL or same_file(fd, path):
            break
        _unlock(fd)  # файл замка убрали, пока открывали (locks.tidy_run_files) — взять заново
        os.close(fd)
    try:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        yield path
    finally:
        _unlock(fd)
        os.close(fd)
