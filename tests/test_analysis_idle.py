"""Режим анализа idle (задача владельца 4.12): анализ и поиск дублей — только пока сбор не идёт; начался
сбор — пауза после текущего снимка без замка записи базы; кончился — продолжить самому."""

from __future__ import annotations

import argparse
import sqlite3
import time

import pytest

from parser import analysis_background as bg
from parser import config
from parser.locks import ProcessLock


def test_collection_running_sees_collector_and_endless_parsing(dataset):
    from parser.monitor import lock_path as monitor_lock_path

    assert bg.collection_running() is None
    with ProcessLock(config.collector_lock_path(), purpose="collector"):
        assert bg.collection_running() == "идёт сбор"
    with ProcessLock(monitor_lock_path(), purpose="monitor"):
        assert bg.collection_running() == "идёт бесконечный парсинг"
    assert bg.collection_running() is None


def test_idle_follow_waits_pauses_mid_pass_and_resumes(dataset, monkeypatch):
    from parser.analysis import cli as acli

    state = {"collecting": True}
    events: list[str] = []
    monkeypatch.setattr(bg, "collection_running", lambda: "идёт сбор" if state["collecting"] else None)

    def fake_sleep(_s):
        events.append("sleep")
        state["collecting"] = False  # сбор закончился, пока анализ ждал

    monkeypatch.setattr(time, "sleep", fake_sleep)
    monkeypatch.setattr(acli, "_background_priority", lambda: None)
    monkeypatch.setattr(acli, "_probes_when_idle", lambda *a: None)
    calls = []

    def fake_run(**kw):
        calls.append(kw)
        gate = kw["gate"]
        for i in range(3):
            if len(calls) == 1 and i == 1:
                state["collecting"] = True  # сбор начался посреди прохода
            gate()
            assert not state["collecting"]  # снимок разбирается только когда сбор не идёт
            events.append(f"pass{len(calls)}:img{i}")
        return {"persons": 0, "jobs": {}}

    out: list[str] = []
    code = acli._follow(argparse.Namespace(profile=None, idle=True), fake_run, RuntimeError, None, None,
                        out.append)
    assert code == 0 and len(calls) == 2  # во время первого прохода шёл сбор — ещё проход за его фото
    assert events == ["sleep", "pass1:img0", "sleep", "pass1:img1", "pass1:img2",
                      "pass2:img0", "pass2:img1", "pass2:img2"]
    assert sum("на паузе" in line for line in out) == 2 and "сбор не идёт — выход" in out[-1]


def test_background_mode_gate_does_not_wait_without_request(dataset, monkeypatch):
    from parser.analysis import cli as acli

    monkeypatch.setattr(acli, "_background_priority", lambda: None)
    monkeypatch.setattr(acli, "_probes_when_idle", lambda *a: None)
    monkeypatch.setattr(bg, "collection_running", lambda: "идёт сбор")
    monkeypatch.setattr(time, "sleep", lambda _s: pytest.fail("фоновый режим без просьбы сбора не ждёт"))
    calls = []

    def fake_run(**kw):
        kw["gate"]()
        calls.append(kw)
        return {}

    monkeypatch.setattr(acli, "_collecting_any", lambda: False)
    code = acli._follow(argparse.Namespace(profile=None), fake_run, RuntimeError, None, None, lambda _m: None)
    assert code == 0 and len(calls) == 1


def test_collect_with_idle_asks_running_background_analysis_to_pause(dataset, monkeypatch):
    """D-130: анализ, запущенный дашбордом в обычном режиме, уступает сбору с «--analysis idle»."""
    from parser.analysis import cli as acli
    from parser.cli import start_collect_analysis

    monkeypatch.setattr(bg, "start_background_analysis", lambda **kw: None)
    assert bg.yield_requested() is None
    start_collect_analysis("idle")
    assert bg.yield_requested() == "idle"

    state = {"collecting": True}
    monkeypatch.setattr(bg, "collection_running", lambda: "идёт сбор" if state["collecting"] else None)
    monkeypatch.setattr(time, "sleep", lambda _s: state.update(collecting=False))
    monkeypatch.setattr(acli, "_background_priority", lambda: None)
    monkeypatch.setattr(acli, "_probes_when_idle", lambda *a: None)
    monkeypatch.setattr(acli, "_collecting_any", lambda: False)
    seen = []

    def fake_run(**kw):
        kw["gate"]()
        seen.append(state["collecting"])
        return {}

    out: list[str] = []
    acli._follow(argparse.Namespace(profile=None), fake_run, RuntimeError, None, None, out.append)
    assert seen and not any(seen)  # снимки — только после конца сбора
    assert any("сбор просит не мешать (--analysis idle)" in line for line in out)


def test_yield_request_of_dead_collect_is_ignored(dataset, tmp_path):
    import json
    import socket
    import subprocess
    import sys

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    folder = tmp_path / "run"
    folder.mkdir()
    stale = folder / f"{bg.YIELD_PREFIX}{proc.pid}.json"
    stale.write_text(json.dumps({"pid": proc.pid, "host": socket.gethostname(), "mode": "idle"}))
    assert bg.yield_requested(directory=str(folder)) is None
    assert not stale.exists()


def test_manual_analyze_wait_is_logged_once(dataset, monkeypatch):
    from parser.analysis import cli as acli

    monkeypatch.setattr(acli, "_background_priority", lambda: None)
    monkeypatch.setattr(acli, "_probes_when_idle", lambda *a: None)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    tries = []

    class Locked(Exception):
        pass

    def fake_run(**kw):
        tries.append(1)
        if len(tries) < 4:
            raise Locked
        return {}

    out: list[str] = []
    acli._follow(argparse.Namespace(profile=None), fake_run, Locked, None, None, out.append)
    assert len(tries) == 4 and sum("ручной analyze" in line for line in out) == 1


def test_start_in_idle_mode_passes_flag(dataset, monkeypatch):
    seen = []

    class Proc:
        pid = 4242

    monkeypatch.setenv("PHOTO_PARSER_BACKGROUND_ANALYSIS", "1")
    monkeypatch.setattr(bg, "missing_dependency", lambda: None)
    monkeypatch.setattr(bg.subprocess, "Popen", lambda argv, **kw: seen.append(argv) or Proc())
    assert bg.start_background_analysis(mode="idle", log=lambda _m: None) == 4242
    assert seen[0][-3:] == ["analyze", "--follow", "--idle"]
    assert bg.start_background_analysis(mode="manual", log=lambda _m: None) is None


def test_completeness_launches_in_idle_mode_only_without_collection(dataset, monkeypatch):
    from parser.analysis import completeness_schedule as sched

    monkeypatch.setattr(bg, "configured_mode", lambda: "idle")
    monkeypatch.setattr(bg, "collection_running", lambda: "идёт бесконечный парсинг")
    assert "бесконечный парсинг" in sched.busy() and "idle" in sched.busy()
    monkeypatch.setattr(bg, "collection_running", lambda: None)
    assert sched.busy() is None


def test_pipeline_calls_gate_before_each_image_outside_transactions(dataset, tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from analysis_fakes import FakeFace
    from test_analysis_pipeline import GOOD_BOX, add_photo, run
    from test_analysis_pipeline import env as pipeline_env

    gen = pipeline_env.__wrapped__(dataset, tmp_path, monkeypatch)
    env = next(gen)
    try:
        add_photo(env, "one", (320, 240), 51, [FakeFace(GOOD_BOX, 0)])
        add_photo(env, "two", (330, 250), 52, [FakeFace(GOOD_BOX, 1)])
        free = []

        def gate():
            # база анализа свободна для записи: проход ждёт вне транзакции
            con = sqlite3.connect(config.analysis_db_path(), timeout=0)
            try:
                con.execute("BEGIN IMMEDIATE")
                con.execute("ROLLBACK")
                free.append(True)
            finally:
                con.close()

        run(env, gate=gate)
        assert len(free) >= 2 * 4  # хотя бы по снимку на этапах prefilter, detect, quality, embed
    finally:
        next(gen, None)
