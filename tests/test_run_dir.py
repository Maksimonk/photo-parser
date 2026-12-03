"""Замки и файлы прогонов — одной папкой ``database/run/``; старые и лишние убираются, занятые — нет."""

from __future__ import annotations

import os

import pytest

from parser import config, locks
from parser.locks import LockBusy, ProcessLock, is_locked, tidy_run_files


def _touch(path: str, text: str = "{}") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def test_locks_live_in_run_dir(dataset):
    run = config.run_dir()
    assert os.path.dirname(config.collector_lock_path()) == run
    assert os.path.dirname(config.dashboard_lock_path()) == run
    assert os.path.dirname(config.analysis_lock_path()) == config.run_dir_beside(config.analysis_db_path())
    assert config.analysis_follow_lock_path().endswith(os.path.join("run", "analysis.follow.lock"))


def test_lock_held_at_old_place_counts_as_busy(dataset):
    """Процесс прежней версии держит замок рядом с базой — новая версия его видит и не берёт свой."""
    old = os.path.join(config.database_dir(), "collector.lock")
    holder = ProcessLock(old, purpose="old version").acquire()
    try:
        assert is_locked(config.collector_lock_path())
        assert locks.any_collecting()
        with pytest.raises(LockBusy):
            ProcessLock(config.collector_lock_path(), purpose="new").acquire()
    finally:
        holder.release()
    assert not is_locked(config.collector_lock_path())
    ProcessLock(config.collector_lock_path(), purpose="new").acquire().release()


def test_tidy_removes_only_free_run_files():
    run, db = config.run_dir(), config.database_dir()
    stale = [os.path.join(run, n) for n in ("collector.lock.run3", "collector.lock.run3.w1", "collector.lock.run3.cdp.json",
                                            "collector.lock.w7")]
    stale += [os.path.join(db, n) for n in ("collector.lock", "collector.lock.run2.w4", "analysis.lock",
                                           "database.sqlite.migrate.lock", "collector.lock.run2.cdp.json")]
    for path in stale:
        _touch(path)
    keep_data = os.path.join(db, "settings.json")
    _touch(keep_data)
    base = os.path.join(run, "collector.lock")
    _touch(base)
    busy = ProcessLock(os.path.join(run, "collector.lock.run4"), purpose="running").acquire()
    busy_endpoint = os.path.join(run, "collector.lock.run4.cdp.json")
    _touch(busy_endpoint)
    try:
        out = tidy_run_files()
        assert not [p for p in stale if os.path.exists(p)]
        assert out["removed"] == len(stale)
        assert os.path.exists(base) and os.path.exists(keep_data)  # основной замок и данные — на месте
        assert os.path.exists(busy.path) and os.path.exists(busy_endpoint)  # идущий сбор не трогается
        # после уборки замок снова берётся (файл создаётся заново)
        ProcessLock(os.path.join(run, "collector.lock.run3"), purpose="again").acquire().release()
    finally:
        busy.release()


def test_acquire_retries_when_file_was_removed(monkeypatch):
    """Файл замка убрали между open и flock — замок берётся на новом файле, а не на удалённом."""
    path = os.path.join(config.run_dir(), "collector.lock.run9")
    _touch(path)
    real_open = open
    removed = []

    def racing_open(file, *a, **kw):
        fh = real_open(file, *a, **kw)
        if file == path and not removed:
            os.remove(path)  # «уборка» успела удалить файл
            removed.append(True)
        return fh

    monkeypatch.setattr("builtins.open", racing_open)
    lock = ProcessLock(path, purpose="t").acquire()
    try:
        assert os.path.exists(path) and is_locked(path)
    finally:
        lock.release()
