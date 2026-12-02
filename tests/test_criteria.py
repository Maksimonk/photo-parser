"""Критерии владельца (D-088): «Критерии годных» и «Удаление из базы» — по сохранённым замерам, без анализа."""

from __future__ import annotations

import time

import pytest

from parser.analysis import criteria, search
from parser.analysis.config import AnalysisConfig
from parser.analysis_db import initialize_analysis_database

CFG = AnalysisConfig()
# лицо: (sha, высота фото, высота рамки, конус, наклон набок, причина отказа анализа)
FACES = {1: ("a", 1000, 300, 5.0, 1.0, None), 2: ("a", 1000, 300, 25.0, 1.0, "pose_not_frontal"),
         3: ("b", 150, 60, 4.0, 1.0, "too_small"), 4: ("c", 800, 200, 3.0, 2.0, "not_face"),
         5: ("d", 120, 40, 40.0, 1.0, "too_small")}


@pytest.fixture
def adb(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_CRITERIA", str(tmp_path / "criteria.json"))
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    now = time.time()
    with db.transaction():
        for sha, ph in {(v[0], v[1]) for v in FACES.values()}:
            db.execute("INSERT INTO analysis_images (sha256, status, width, height) VALUES (?, 'done', ?, ?)",
                       (sha, ph, ph))
        for fid, (sha, _ph, h, cone, roll, reason) in FACES.items():
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, reject_reason, created_at, "
                       "frame_height_px) VALUES (?, ?, 0, 0, ?, ?, 0.95, ?, 0, ?)",
                       (fid, sha, h * 0.8, h, reason, h * 1.45))
            db.execute("INSERT INTO face_quality (face_id, sharpness, inter_eye_px, total, computed_at) "
                       "VALUES (?, 40, 50, 0.8, ?)", (fid, now))
            db.execute("INSERT INTO face_pose_decision (face_id, filter_version, used, fallback, yaw, pitch, roll, "
                       "cone, spread, confidence, decision, computed_at) VALUES (?, 'v', 'e', 0, ?, 0, ?, ?, 1, .9, "
                       "?, ?)", (fid, cone, roll, cone, "keep" if cone <= 15 else "reject", now))
    yield db
    db.close()


def _good(db):
    return search.search_ids(db, search.Query.from_params({"status": "good"}), CFG)


def test_off_keeps_analysis_rules_on_uses_criteria_without_reanalysis(adb):
    assert criteria.recompute(adb, CFG)["good"] == 1
    assert _good(adb) == [1]  # выключено — как правила анализа
    criteria.save({"good": {"enabled": True, "values": {"photo_h_min": 130, "cone_max": 30}}})
    out = criteria.recompute(adb, CFG)
    assert out["good"] == 3 and _good(adb) == [1, 2, 3]  # 25° и мелкое лицо стали годными, «не лицо» — нет
    assert criteria.recompute(adb, CFG) == {"skipped": True}  # ничего не менялось
    res = search.search(adb, search.Query.from_params({"status": "rejected", "reason": "criteria"}), CFG)
    assert [it["face_id"] for it in res["items"]] == [5]
    assert "нужно от 130" in res["items"][0]["why"] and "нужно до 30" in res["items"][0]["why"]


def test_unknown_measure_fails_good_and_never_matches_drop(adb):
    criteria.save({"good": {"enabled": True, "values": {"age_min": 18}},
                   "drop": {"enabled": True, "values": {"age_max": 99}}})
    out = criteria.recompute(adb, CFG)
    assert out["good"] == 0 and out["drop_faces"] == 0  # возраста нет ни у кого
    row = adb.query_one("SELECT why FROM face_verdicts WHERE face_id = 1")
    assert "не посчитано: возраст" in row["why"]


def test_drop_needs_every_real_face_and_at_least_one_filled_value(adb):
    criteria.save({"drop": {"enabled": True, "values": {}}})
    criteria.recompute(adb, CFG, force=True)
    assert criteria.drop_candidates(adb) == []  # ничего не заполнено — не удаляется ничего
    criteria.save({"drop": {"enabled": True, "values": {"photo_h_max": 200}}})
    criteria.recompute(adb, CFG, force=True)
    assert criteria.drop_candidates(adb) == ["b", "d"]  # мелкие фото; «c» — только ложное лицо: не сюда
    criteria.save({"drop": {"enabled": True, "values": {"cone_min": 20}}})
    criteria.recompute(adb, CFG, force=True)
    assert criteria.drop_candidates(adb) == ["d"]  # на «a» есть лицо в анфас — снимок остаётся
    # ваша метка на лице — снимок не трогается
    adb.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
                "VALUES (5, 'gender', 'female', 't', 1)")
    assert criteria.drop_candidates(adb) == []


def test_values_are_validated():
    with pytest.raises(ValueError, match="«от» больше «до»"):
        criteria.clean({"cone_min": 30, "cone_max": 10})
    with pytest.raises(ValueError, match="нужно число"):
        criteria.clean({"frame_min": "много"})
    assert criteria.clean({"passport": "any", "frame_min": "400", "domains_include": "https://www.mipt.ru/x\n"}) == {
        "frame_min": 400.0, "domains_include": ["mipt.ru"]}


def test_manual_accept_and_reject_win(adb):
    criteria.save({"good": {"enabled": True, "values": {"cone_max": 10}}})
    for fid, value in ((2, "accept"), (1, "reject")):
        adb.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
                    "VALUES (?, 'selection', ?, 't', 1)", (fid, value))
    criteria.recompute(adb, CFG)
    verdict = {r["face_id"]: r["good"] for r in adb.query_all("SELECT face_id, good FROM face_verdicts")}
    assert verdict[2] == 1 and verdict[1] == 0
