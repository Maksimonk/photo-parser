"""Ревью 4.12.2026, анализ (агент F2): статусы снимков, лица после кластеризации, ArcFace, поза, фон."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from analysis_fakes import FakeFace  # noqa: E402
from parser.analysis.jobs import JobQueue  # noqa: E402
from parser.analysis.pipeline import close_stuck_pending  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from test_analysis_pipeline import GOOD_BOX, add_photo, env, faces_of, image_state, query, run  # noqa: E402,F401


def _adb():
    return initialize_analysis_database()


# --- п. 9: снимок с найденными лицами не остаётся навсегда «ждёт анализа» ------------------------------


def test_returned_source_with_faces_is_closed_not_pending(env):
    a = add_photo(env, "back", (320, 240), 31, [FakeFace(GOOD_BOX, 0)])
    run(env)
    assert image_state(a.sha256)["status"] == "done"
    # файл ушёл из сбора и вернулся: повторный prefilter ставит pending, лица уже есть
    env.db.execute("UPDATE images SET download_status = 'deleted' WHERE image_id = ?", (a.image_id,))
    run(env)
    assert image_state(a.sha256)["reject_reason"] == "source_deleted"
    env.db.execute("UPDATE images SET download_status = 'downloaded' WHERE image_id = ?", (a.image_id,))
    run(env)
    state = image_state(a.sha256)
    assert state["status"] == "done" and state["reject_reason"] is None and state["face_count"] == 1
    assert len(faces_of(a.sha256)) == 1  # лица не задвоились
    jobs = query("SELECT stage, status FROM analysis_jobs WHERE sha256 = ?", (a.sha256,))
    assert {j["status"] for j in jobs} == {"done"}


def test_close_stuck_pending_repairs_old_rows_once(env):
    a = add_photo(env, "stuck", (320, 240), 32, [FakeFace(GOOD_BOX, 0)])
    b = add_photo(env, "fresh", (330, 250), 33, [FakeFace(GOOD_BOX, 1)])
    run(env)
    adb = _adb()
    try:
        # как было на базе владельца: pending, лица есть, все задания выполнены
        adb.execute("UPDATE analysis_images SET status = 'pending' WHERE sha256 = ?", (a.sha256,))
        # а этот снимок честно ждёт поиска лиц — его не трогать
        adb.execute("UPDATE analysis_images SET status = 'pending' WHERE sha256 = ?", (b.sha256,))
        JobQueue(adb).requeue_one(b.sha256, "detect")
        with adb.transaction():
            assert close_stuck_pending(adb, 5.0) == 1
        with adb.transaction():
            assert close_stuck_pending(adb, 6.0) == 0
    finally:
        adb.close()
    assert image_state(a.sha256)["status"] == "done"
    assert image_state(b.sha256)["status"] == "pending"
