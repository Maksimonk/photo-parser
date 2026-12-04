"""Сверка прогонов на старте: строка running, чей pid жив, но достался другому процессу, — оборвана."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import main as collector_main
from parser.db import RunRepository, initialize_database
from parser.locks import ProcessLock, live_lock_pids


def _running_row(runs: RunRepository, run_id: int, pid: int, beat: float) -> None:
    runs.start(run_id, url="https://example.com/", all_dir="x", parser_version="t")
    runs.db.execute("UPDATE runs SET pid = ?, heartbeat_at = ? WHERE run_id = ?", (pid, beat, run_id))


def test_reused_pid_run_closed_but_lock_holder_kept(dataset, tmp_path):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        db = initialize_database()
        try:
            runs = RunRepository(db)
            old = time.time() - 2 * collector_main.REUSED_PID_QUIET_SECONDS
            _running_row(runs, 1, sleeper.pid, old)  # pid жив, замков не держит, давно молчит
            _running_row(runs, 2, sleeper.pid, time.time())  # свежий — не трогаем
            reused = collector_main._reused_run_pids(runs)
            assert reused == {sleeper.pid}
            # свежая строка с тем же pid — по номеру тоже закроется: pid явно чужой (строка 1 это доказала)
            assert runs.reconcile_stale(reused_pids=reused) == [1, 2]
            assert runs.db.query_one("SELECT status FROM runs WHERE run_id = 1")["status"] == "interrupted"
        finally:
            db.close()
    finally:
        sleeper.kill()
        sleeper.wait()


def test_pid_holding_collector_lock_is_not_reused(dataset):
    from parser import config

    lock = ProcessLock(config.collector_lock_path(), purpose="test")
    lock.acquire()
    try:
        assert os.getpid() in live_lock_pids()
    finally:
        lock.release()
