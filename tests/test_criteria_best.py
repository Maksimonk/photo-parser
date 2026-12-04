"""Критерии годных (D-088): «Лучший кадр человека» считается; «Сделать лучшим» и другие решения о дублях и
личности меняют отпечаток данных — вердикты пересчитываются, а не остаются прежними."""

from __future__ import annotations

import time

import pytest

from parser.analysis import criteria
from parser.analysis.config import AnalysisConfig
from parser.analysis_db import initialize_analysis_database

CFG = AnalysisConfig()


@pytest.fixture
def adb(tmp_path, monkeypatch):
    """Один человек на двух снимках (лица 1 и 2, лучший — 1) и лицо 3 без персоны."""
    monkeypatch.setenv("PHOTO_PARSER_CRITERIA", str(tmp_path / "criteria.json"))
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    now = time.time()
    with db.transaction():
        for sha in ("a", "b", "c"):
            db.execute("INSERT INTO analysis_images (sha256, status, width, height) VALUES (?, 'done', 800, 800)",
                       (sha,))
        for fid, sha in ((1, "a"), (2, "b"), (3, "c")):
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, created_at, frame_height_px) "
                       "VALUES (?, ?, 0, 0, 200, 250, 0.95, 0, 360)", (fid, sha))
            db.execute("INSERT INTO face_pose_decision (face_id, filter_version, used, fallback, yaw, pitch, roll, "
                       "cone, spread, confidence, decision, computed_at) VALUES (?, 'v', 'e', 0, 1, 0, 1, 2, 1, .9, "
                       "'keep', ?)", (fid, now))
        db.execute("INSERT INTO persons (person_id, n_faces, best_face_id) VALUES (7, 2, 1)")
        db.execute("INSERT INTO face_person (face_id, person_id, is_best) VALUES (1, 7, 1), (2, 7, 0)")
        # правило «одно лицо человека»: второе лицо скрыто
        db.execute("INSERT INTO face_dup_face_decisions (id, face_id, group_key, decision, source, reviewer, "
                   "created_at) VALUES (1, 2, 5, 'drop', 'auto', 'auto:person', 1)")
    yield db
    db.close()


def _verdicts(db):
    return {r["face_id"]: (r["good"], r["why"]) for r in db.query_all("SELECT face_id, good, why FROM face_verdicts")}


def test_best_frame_is_measured(adb):
    """Раньше поле «лучший кадр» не вычислялось: «не посчитано» у всех, годных 0."""
    rows = {r["face_id"]: r for r in criteria.features(adb, CFG)}
    assert (rows[1]["best"], rows[2]["best"], rows[3]["best"]) == (True, False, None)
    criteria.save({"good": {"enabled": True, "values": {"best": "yes"}}})
    criteria.recompute(adb, CFG)
    v = _verdicts(adb)
    assert v[1] == (1, None)
    assert v[2][0] == 0 and "лучший кадр человека: нет" in v[2][1]
    assert v[3][0] == 0 and "не посчитано: лучший кадр человека" in v[3][1]


def test_make_best_swap_makes_verdicts_stale(adb):
    """«Сделать лучшим»: скрытые лица меняются местами, их число прежнее — вердикты всё равно пересчитываются."""
    criteria.save({"good": {"enabled": True, "values": {"dup_hidden": "no"}}})
    criteria.recompute(adb, CFG)
    assert _verdicts(adb)[1][0] == 1 and _verdicts(adb)[2][0] == 0
    before = criteria.fingerprint(adb)
    now = time.time()
    with adb.transaction():  # то, что пишет face_groups.make_best + rebuild
        adb.execute("INSERT INTO manual_best_face (id, person_id, face_id, reviewer, created_at) "
                    "VALUES (1, 7, 2, 'anna', ?)", (now,))
        adb.execute("UPDATE face_dup_face_decisions SET superseded_by = 2 WHERE id = 1")
        adb.execute("INSERT INTO face_dup_face_decisions (id, face_id, group_key, decision, source, reviewer, "
                    "created_at) VALUES (2, 2, 5, 'keep', 'manual', 'anna', ?)", (now,))
        adb.execute("INSERT INTO face_dup_face_decisions (id, face_id, group_key, decision, source, reviewer, "
                    "created_at) VALUES (3, 1, 5, 'drop', 'auto', 'auto:person', ?)", (now,))
        adb.execute("UPDATE face_person SET is_best = (face_id = 2)")
    assert adb.query_one("SELECT COUNT(*) AS n FROM excluded_faces")["n"] == 1  # число скрытых не поменялось
    assert criteria.fingerprint(adb) != before and criteria.stale(adb)
    assert criteria.refresh_if_stale(adb, CFG)["good"] == 2
    v = _verdicts(adb)
    assert v[2] == (1, None) and v[1][0] == 0  # выбранный кадр годен, прежний — скрыт
    assert criteria.refresh_if_stale(adb, CFG) is None  # уже свежие


def test_identity_decisions_change_fingerprint(adb):
    base = criteria.fingerprint(adb)
    adb.execute("INSERT INTO manual_face_constraints (face_a, face_b, kind, created_at) "
                "VALUES (1, 2, 'different_person', 1)")
    after_constraint = criteria.fingerprint(adb)
    assert after_constraint != base
    adb.execute("INSERT INTO manual_person_assignments (face_id, person_id, created_at) VALUES (3, 7, 1)")
    adb.execute("INSERT INTO face_person (face_id, person_id) VALUES (3, 7)")
    assert criteria.fingerprint(adb) != after_constraint


def test_accepted_definition_follows_owner_criteria(adb):
    assert criteria.accepted_definition()["source"] == "analysis_rules"
    criteria.save({"good": {"enabled": True, "values": {"cone_max": 20}}})
    d = criteria.accepted_definition()
    assert d["source"] == "criteria" and d["values"] == {"cone_max": 20.0} and d["criteria_key"]


def test_refresh_soon_recomputes_in_background(adb, tmp_path):
    """Дашборд после ручного решения: ответ сразу, вердикты пересчитываются в фоне."""
    criteria.save({"good": {"enabled": True, "values": {"dup_hidden": "no"}}})
    criteria.recompute(adb, CFG)
    adb.execute("UPDATE face_dup_face_decisions SET superseded_by = 9 WHERE id = 1")  # лицо 2 снова видно
    assert criteria.stale(adb)
    thread = criteria.refresh_soon(str(tmp_path / "analysis.sqlite"))
    assert thread is not None
    thread.join(30)
    assert not criteria.stale(adb) and _verdicts(adb)[2] == (1, None)
