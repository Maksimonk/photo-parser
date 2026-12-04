"""F12: ``analyze --redetect`` — поиск лиц заново текущими детекторами, только по команде."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from analysis_fakes import FakeDetector, FakeFace  # noqa: E402
from parser import config  # noqa: E402
from parser.analysis import photo_base  # noqa: E402
from parser.analysis import redetect as rd  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from test_analysis_pipeline import GOOD_BOX, add_photo, faces_of, image_state, query, run  # noqa: E402
from test_analysis_pipeline import env as env  # noqa: E402,F401


class NewDetector(FakeDetector):
    version = "2"


def test_iou_match_is_greedy_and_one_to_one():
    old = [(0, 0, 10, 10), (100, 100, 10, 10)]
    new = [(1, 1, 10, 10), (0, 0, 9, 9), (300, 300, 5, 5)]
    assert rd.match(old, new) == [(0, 1)]  # (0,0,9,9) ближе; вторая новая рамка — без пары
    assert rd.iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)


def test_redetect_keeps_matched_and_manual_faces_adds_new_marks_vanished(env):
    shifted = (GOOD_BOX[0] + 0.01, GOOD_BOX[1], GOOD_BOX[2], GOOD_BOX[3])
    side = (0.70, 0.10, 0.22, 0.30)
    pair = add_photo(env, "pair", (640, 480), 61, [FakeFace(GOOD_BOX, 0), FakeFace(side, 1)])
    lone = add_photo(env, "lone", (500, 400), 62, [FakeFace(GOOD_BOX, 2)])
    empty = add_photo(env, "empty", (330, 250), 63, [])
    run(env)
    before = {f["face_id"]: f for f in faces_of(pair.sha256)}
    keep_id = min(before, key=lambda i: before[i]["x"])
    side_id = max(before, key=lambda i: before[i]["x"])
    [lone_face] = faces_of(lone.sha256)
    assert lone_face["person_id"] is not None
    adb = initialize_analysis_database()
    try:
        adb.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
                    "VALUES (?, 'gender', 'female', 'M', 1)", (side_id,))
        vectors = adb.query_one("SELECT COUNT(*) AS n FROM face_embeddings WHERE face_id = ?", (keep_id,))["n"]
        # до перепроверки «лиц нет» прежним набором детекторов — уходит в карантин (набор тот же)
        assert empty.image_id in photo_base.auto_candidates(adb, config.db_path())
    finally:
        adb.close()
    # мир изменился: первое лицо чуть сдвинуто, второго детекторы больше не видят, появилось третье
    env.world.add((640, 480), [FakeFace(shifted, 0), FakeFace((0.40, 0.55, 0.2, 0.3), 3)])
    env.world.add((500, 400), [])
    new_det = NewDetector(env.world)
    run(env, detector=new_det)  # обычный проход: лица уже есть — заново не ищет
    assert {f["face_id"] for f in faces_of(pair.sha256)} == set(before)
    adb = initialize_analysis_database()
    try:
        # набор детекторов сменился: «лиц нет» прежнего набора в карантин не уходит, пока не перепроверен
        assert empty.image_id not in photo_base.auto_candidates(adb, config.db_path())
        assert empty.image_id in photo_base.auto_candidates(adb, config.db_path(), stale=True)
    finally:
        adb.close()
    summary = run(env, detector=new_det, redetect=True)
    assert any("redetect" in m for m in summary["messages"])
    after = {f["face_id"]: f for f in faces_of(pair.sha256)}
    assert keep_id in after and after[keep_id]["x"] > before[keep_id]["x"]  # то же лицо, рамка новая
    assert after[keep_id]["detector_version"] == "2"
    assert after[side_id]["reject_reason"] == before[side_id]["reject_reason"]  # с ручной меткой — как было
    assert len(after) == 3  # новое лицо добавлено, ни одно не удалено
    adb = initialize_analysis_database()
    try:
        assert adb.query_one("SELECT COUNT(*) AS n FROM face_embeddings WHERE face_id = ?",
                             (keep_id,))["n"] == vectors  # векторы остались
        assert adb.query_one("SELECT COUNT(*) AS n FROM manual_labels WHERE face_id = ?", (side_id,))["n"] == 1
    finally:
        adb.close()
    [gone] = faces_of(lone.sha256)
    assert gone["face_id"] == lone_face["face_id"] and gone["reject_reason"] == "not_face"
    assert gone["person_id"] is None  # из персоны вышло, но не удалено
    assert image_state(empty.sha256)["reject_reason"] == "no_face"
    assert query("SELECT detector_version FROM analysis_images WHERE sha256 = ?",
                 (empty.sha256,))[0]["detector_version"] == "2"
    adb = initialize_analysis_database()
    try:
        # перепроверен текущим набором — теперь «лиц нет» можно в карантин
        ids = photo_base.auto_candidates(adb, config.db_path())
        assert empty.image_id in ids and lone.image_id in ids
        assert photo_base.auto_candidates(adb, config.db_path(), stale=True) == []
    finally:
        adb.close()
    # повторный --redetect: всё уже текущим набором — ничего не ищется заново
    calls = new_det.calls
    run(env, detector=new_det, redetect=True, cfg=AnalysisConfig())
    assert new_det.calls == calls
