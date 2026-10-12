"""Анализ — отдельным процессом параллельно со сбором; папки для человека."""

from __future__ import annotations

import argparse
import json
import os
import sys

import pytest

from parser import analysis_background as bg
from parser import config
from parser.locks import ProcessLock


def test_background_analysis_is_spawned_once(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_BACKGROUND_ANALYSIS", "1")
    spawned = []

    class FakePopen:
        def __init__(self, cmd, **kw):
            spawned.append((cmd, kw))
            self.pid = 4242

    monkeypatch.setattr(bg.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(bg, "missing_dependency", lambda: None)
    lines = []
    assert bg.start_background_analysis(mode="background", log=lines.append) == 4242
    cmd, kw = spawned[0]
    assert cmd[1:] == ["-m", "scraper", "analyze", "--follow"]
    assert kw["start_new_session"] and kw["env"]["PHOTO_PARSER_DASHBOARD"] == "0"
    assert "отдельным процессом" in lines[-1] and os.path.isfile(bg.analysis_log_path())
    # ручной режим и выключатель — не запускает
    assert bg.start_background_analysis(mode="manual", log=lines.append) is None
    # уже идёт (замок «следящего» анализа занят) — второй не запускается
    with ProcessLock(bg.follow_lock_path(), purpose="test"):
        assert bg.start_background_analysis(mode="background", log=lines.append) is None
    assert "уже идёт" in lines[-1] and len(spawned) == 1
    monkeypatch.setattr(bg, "missing_dependency", lambda: "cv2")
    assert bg.start_background_analysis(mode="background", log=lines.append) is None
    assert "cv2" in lines[-1]


def test_mode_comes_from_settings(tmp_path, monkeypatch):
    path = os.path.join(config.database_dir(), "settings.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"analysis_mode": "manual"}, fh)
    monkeypatch.setenv("PHOTO_PARSER_SETTINGS", path)
    assert bg.configured_mode() == "manual"


def test_follow_repeats_while_collector_runs(tmp_path, monkeypatch):
    from parser.analysis import cli as acli

    monkeypatch.setattr(bg, "FOLLOW_INTERVAL", 0.0)
    collector = ProcessLock(config.collector_lock_path(), purpose="test collector").acquire()
    calls = []

    def fake_run(**kw):
        calls.append(kw)
        if len(calls) == 2:
            collector.release()  # сбор закончился во время второго прохода
        return {"persons": 1, "jobs": {}}

    monkeypatch.setattr(acli, "_background_priority", lambda: None)
    out = []
    code = acli._follow(argparse.Namespace(profile=None), fake_run, RuntimeError, None, None, out.append)
    # 1: сбор идёт; 2: сбор шёл в начале прохода; 3: последний после конца сбора
    assert code == 0 and len(calls) == 3 and all(c["reuse_models"] for c in calls)
    assert "выход" in out[-1]


@pytest.mark.skipif(sys.platform != "darwin", reason="клон APFS — только macOS")
def test_raw_copy_is_a_clone_not_a_hardlink(tmp_path):
    from parser.analysis.folders import clone_or_copy

    src, dst = tmp_path / "a.jpg", tmp_path / "b.jpg"
    src.write_bytes(b"photo")
    clone_or_copy(str(src), str(dst))
    dst.write_bytes(b"edited")
    assert src.read_bytes() == b"photo"  # правка копии оригинал не трогает
