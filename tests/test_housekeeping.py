"""Суточная уборка 04:00 и мелкие фото (ревью 4.12 п. 7; задача владельца для F2): карантин пакетами,
отступ при занятой базе сбора, ручное не трогается, возврат — restore-deleted."""

from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import time

import pytest

from parser import config
from parser.analysis import housekeeping, photo_base
from parser.analysis_db import initialize_analysis_database
from parser.db import ImageRepository, initialize_database

OLD = 3 * 24 * 3600.0


def _shot(repo, name, w, h, *, age=OLD, now=None):
    from analysis_fakes import store_image

    shot = store_image(repo, name, f"{name}-{w}x{h}".encode())
    repo.db.execute("UPDATE images SET width = ?, height = ? WHERE image_id = ?", (w, h, shot.image_id))
    when = (now or time.time()) - age
    os.utime(os.path.join(config.data_dir(), shot.path), (when, when))
    return shot


def _status():
    con = sqlite3.connect(config.db_path())
    try:
        return dict(con.execute("SELECT image_id, download_status FROM images").fetchall())
    finally:
        con.close()


@pytest.fixture
def base(dataset, tmp_path):
    db = initialize_database()
    adb = initialize_analysis_database()
    yield type("B", (), {"db": db, "repo": ImageRepository(db), "adb": adb, "root": str(tmp_path / "deleted")})
    adb.close()
    db.close()


def test_small_photos_go_to_quarantine_in_batches_manual_and_young_stay(base, monkeypatch):
    now = time.time()
    narrow = _shot(base.repo, "narrow", 200, 900)  # ширина меньше
    low = _shot(base.repo, "low", 900, 250)  # высота меньше
    tiny = _shot(base.repo, "tiny", 120, 120)
    big = _shot(base.repo, "big", 1200, 800)
    marked = _shot(base.repo, "marked", 100, 100)  # человек ставил метку — не трогать
    fresh = _shot(base.repo, "fresh", 100, 100, age=60)  # минуту назад: сбор, возможно, ещё пишет
    base.adb.execute("INSERT INTO analysis_images (sha256, image_id, path, status) VALUES (?, ?, ?, 'done')",
                     (marked.sha256, marked.image_id, marked.path))
    base.adb.execute("INSERT INTO faces (face_id, sha256, image_id, x, y, w, h, det_score, created_at) "
                     "VALUES (1, ?, ?, 1, 1, 10, 10, 0.9, 0)", (marked.sha256, marked.image_id))
    base.adb.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
                     "VALUES (1, 'gender', 'male', 'M', 1)")
    monkeypatch.setattr(housekeeping, "BATCH", 2)
    pauses, lines = [], []
    res = housekeeping.quarantine_small(base.adb, config.db_path(), data_dir=config.data_dir(), now=now,
                                        size=(300, 300), quarantine_root=base.root, sleep=pauses.append,
                                        log=lines.append)
    assert res["photos"] == 3 and res["files"] == 3 and res["manual"] == 1 and res["young"] == 1
    assert len(pauses) == 1  # 3 снимка пакетами по 2 — пауза между пакетами
    status = _status()
    assert {status[s.image_id] for s in (narrow, low, tiny)} == {"deleted"}
    assert {status[s.image_id] for s in (big, marked, fresh)} == {"downloaded"}
    where = res["quarantine"]
    assert where.endswith("-small") and os.path.isfile(os.path.join(where, tiny.path))
    assert not os.path.exists(os.path.join(config.data_dir(), tiny.path))
    manifest = json.load(open(os.path.join(where, "manifest.json"), encoding="utf-8"))
    assert "слишком мелкая картинка" in manifest["reason"] and len(manifest["files"]) == 3
    assert any("ручными метками" in line and "1 снимков" in line for line in lines)
    # вернуть: на место, строка скачана и помечена — уборка её больше не трогает
    back = photo_base.restore_deleted(where, config.db_path(), data_dir=config.data_dir())
    assert back["files"] == 3 and back["rows"] == 3
    again = housekeeping.quarantine_small(base.adb, config.db_path(), data_dir=config.data_dir(), now=now + 1,
                                          size=(300, 300), quarantine_root=base.root, sleep=pauses.append)
    assert again["photos"] == 0
    # 0 × 0 — правило выключено
    assert housekeeping.small_candidates(config.db_path(), base.adb, data_dir=config.data_dir(), now=now,
                                         size=(0, 0)).shas == []


def test_busy_collector_database_backs_off_then_moves(base):
    now = time.time()
    shots = [_shot(base.repo, f"s{i}", 100, 100) for i in range(3)]
    blocker = sqlite3.connect(config.db_path(), timeout=0.1, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")  # сбор держит запись базы
    waits, lines = [], []

    def sleep(seconds):
        waits.append(seconds)
        if blocker.in_transaction:
            blocker.execute("COMMIT")  # сбор дописал своё — база свободна

    res = housekeeping.quarantine_in_batches(config.db_path(), [s.sha256 for s in shots], data_dir=config.data_dir(),
                                             now=now, tag="small", reason="тест", quarantine_root=base.root,
                                             busy_timeout_ms=50, backoff=7.0, pause=0, sleep=sleep, log=lines.append)
    blocker.close()
    assert waits == [7.0] and res["backoffs"] == 1 and res["photos"] == 3 and res["files"] == 3
    assert {_status()[s.image_id] for s in shots} == {"deleted"}
    assert any("занята" in line for line in lines)


def test_busy_collector_database_gives_up_and_puts_files_back(base):
    now = time.time()
    shots = [_shot(base.repo, f"b{i}", 100, 100) for i in range(2)]
    blocker = sqlite3.connect(config.db_path(), timeout=0.1, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        waits = []
        res = housekeeping.quarantine_in_batches(config.db_path(), [s.sha256 for s in shots],
                                                 data_dir=config.data_dir(), now=now, tag="small", reason="тест",
                                                 quarantine_root=base.root, busy_timeout_ms=50, retries=2,
                                                 backoff=1.0, sleep=waits.append)
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()
    assert waits == [1.0, 2.0] and res["deferred"] == 2 and res["photos"] == 0
    for s in shots:  # файлы на месте, строки сбора не тронуты
        assert os.path.isfile(os.path.join(config.data_dir(), s.path))
        assert _status()[s.image_id] == "downloaded"


def test_in_progress_analysis_is_skipped(base):
    now = time.time()
    shot = _shot(base.repo, "busy", 100, 100)
    base.adb.execute("INSERT INTO analysis_jobs (sha256, stage, status, attempts, created_at, updated_at) "
                     "VALUES (?, 'detect', 'in_progress', 1, 0, 0)", (shot.sha256,))
    picked = housekeeping.small_candidates(config.db_path(), base.adb, data_dir=config.data_dir(), now=now,
                                           size=(300, 300))
    assert picked.shas == [] and picked.busy == 1


def _at(day, hour, minute=0):
    return dt.datetime(2026, 12, day, hour, minute).timestamp()


def test_daily_schedule_at_four_with_fake_time(dataset, monkeypatch):
    calls = []
    monkeypatch.setattr(housekeeping, "run", lambda **kw: calls.append(kw["now"]) or {"at": kw["now"]})
    monkeypatch.setenv("PHOTO_PARSER_HOUSEKEEPING", "1")
    assert housekeeping.slot(_at(4, 3, 59)) == _at(3, 4)
    assert housekeeping.slot(_at(4, 4, 0)) == _at(4, 4)
    assert housekeeping.run_if_due(now=_at(4, 4, 1), log=lambda _m: None) is not None  # ещё ни разу
    assert housekeeping.run_if_due(now=_at(4, 4, 30), log=lambda _m: None) is None  # сегодня уже была
    assert housekeeping.run_if_due(now=_at(5, 3, 59), log=lambda _m: None) is None  # до 04:00
    assert housekeeping.run_if_due(now=_at(5, 4, 0), log=lambda _m: None) is not None
    # дашборд был выключен в 04:00 — уборка при первой проверке после
    assert housekeeping.run_if_due(now=_at(6, 11, 15), log=lambda _m: None) is not None
    assert calls == [_at(4, 4, 1), _at(5, 4, 0), _at(6, 11, 15)]
    assert housekeeping.load_state()["last_run"] == _at(6, 11, 15)


def test_daily_failure_is_retried_next_tick(dataset, monkeypatch):
    def boom(**_kw):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(housekeeping, "run", boom)
    lines = []
    res = housekeeping.run_if_due(now=_at(4, 4, 1), log=lines.append)
    assert "locked" in res["error"] and lines
    assert housekeeping.due(_at(4, 4, 2))  # не засчитана — повтор


# --- со всем конвейером: старт анализа и «лиц нет» во время сбора ---------------------------------------


@pytest.fixture
def env(dataset, tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from test_analysis_pipeline import env as pipeline_env

    gen = pipeline_env.__wrapped__(dataset, tmp_path, monkeypatch)
    yield next(gen)
    next(gen, None)


def _age(shot, seconds_before):
    os.utime(os.path.join(config.data_dir(), shot.path), (seconds_before, seconds_before))


def test_analysis_start_quarantines_small_photos(env, monkeypatch):
    from analysis_fakes import FakeFace
    from test_analysis_pipeline import GOOD_BOX, add_photo, run

    monkeypatch.setenv("PHOTO_PARSER_MIN_IMAGE_SIZE", "300x300")
    small = add_photo(env, "small", (320, 240), 41, [FakeFace(GOOD_BOX, 0)])
    big = add_photo(env, "big", (400, 320), 42, [FakeFace(GOOD_BOX, 1)])
    for shot, (w, h) in ((small, (320, 240)), (big, (400, 320))):
        env.db.execute("UPDATE images SET width = ?, height = ? WHERE image_id = ?", (w, h, shot.image_id))
        _age(shot, env.clock() - OLD)
    summary = run(env)
    assert summary["small_photos"]["photos"] == 1
    status = _status()
    assert status[small.image_id] == "deleted" and status[big.image_id] == "downloaded"
    from test_analysis_pipeline import query

    assert not query("SELECT * FROM faces WHERE sha256 = ?", (small.sha256,))  # время на него не тратилось
    assert query("SELECT COUNT(*) AS n FROM faces WHERE sha256 = ?", (big.sha256,))[0]["n"] == 1


def test_daily_no_face_cleanup_runs_during_collection(env):
    from analysis_fakes import FakeFace
    from test_analysis_pipeline import GOOD_BOX, add_photo, run

    from parser.analysis.config import AnalysisConfig
    from parser.locks import ProcessLock

    face = add_photo(env, "face", (400, 300), 43, [FakeFace(GOOD_BOX, 0)])
    empty = add_photo(env, "empty", (330, 250), 44, [])
    run(env, AnalysisConfig(auto_delete_no_face=False))
    now = time.time()
    for shot in (face, empty):
        _age(shot, now - OLD)
    cfg = AnalysisConfig(auto_delete_no_face=True)
    with ProcessLock(config.collector_lock_path(), purpose="collector"):  # ночной сбор идёт
        res = housekeeping.run(now=now, cfg=cfg, sleep=lambda _s: None, quarantine_root=str(env.tmp / "q"))
    assert res["no_face"]["photos"] == 1 and res["small"]["photos"] == 0
    status = _status()
    assert status[empty.image_id] == "deleted" and status[face.image_id] == "downloaded"
