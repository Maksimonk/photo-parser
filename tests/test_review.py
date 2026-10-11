"""Ручная разметка: метки, отмена, флаги, фильтры; автоматика метки не трогает."""

from __future__ import annotations

import time

import pytest

from parser.analysis import multimodel as mm
from parser.analysis import review
from parser.analysis.taxonomy import EnsembleRules
from parser.analysis.zoo.base import Prediction
from parser.analysis_db import initialize_analysis_database


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        for face_id in (1, 2, 3):
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, created_at) VALUES (?, 's', 0, 0, 9, 9, ?)",
                       (face_id, float(face_id)))
    yield db
    db.close()


def predict(db, face_id, model, attr, scores):
    with db.transaction():
        mm.store_predictions(db, face_id, model, "v1", [Prediction.categorical(attr, scores)], time.time())
        mm.recompute_ensemble(db, face_id, EnsembleRules(), time.time())


def test_conflict_flag_is_closed_by_manual_label_and_label_survives_recompute(adb):
    predict(adb, 1, "clip", "glasses", {"sunglasses": .9, "none": .1})
    predict(adb, 1, "parsing", "glasses", {"none": .9, "sunglasses": .1})
    flags = review.list_flags(adb)
    assert flags["open"] == 1 and flags["items"][0]["reason"] == "models_disagree"
    assert flags["items"][0]["ensemble"]["value"] == "unable_to_identify"
    review.set_label(adb, 1, "glasses", "eyeglasses", reviewer="me", now=time.time())
    assert review.list_flags(adb)["open"] == 0
    # пересчёт (reanalyze/calibrate) не трогает ручную метку и не поднимает флаг снова
    with adb.transaction():
        mm.recompute_ensemble(adb, 1, EnsembleRules(version="calibrated-v2", strong=0.95), time.time())
    eff = adb.query_one("SELECT * FROM effective_attributes WHERE face_id = 1 AND attribute = 'glasses'")
    assert eff["value"] == "eyeglasses" and eff["source"] == "manual" and eff["manually_verified"] == 1
    assert eff["rule_version"] == "calibrated-v2"
    assert review.list_flags(adb)["open"] == 0
    assert adb.query_one("SELECT COUNT(*) AS n FROM manual_labels")["n"] == 1


def test_confirm_undo_and_history(adb):
    predict(adb, 2, "a", "eyes", {"open": .95, "closed": .05})
    assert review.confirm(adb, [2], "eyes", reviewer="me", now=time.time()) == 1
    eff = adb.query_one("SELECT * FROM effective_attributes WHERE face_id = 2 AND attribute = 'eyes'")
    assert eff["value"] == "open" and eff["manually_verified"] == 1  # подтвердил то же значение
    review.set_label(adb, 2, "eyes", "closed", reviewer="me", now=time.time())
    review.undo_label(adb, 2, "eyes", reviewer="me", now=time.time())
    assert adb.query_one("SELECT value FROM effective_attributes WHERE face_id = 2 AND attribute = 'eyes'")["value"] == "open"
    review.undo_label(adb, 2, "eyes", reviewer="me", now=time.time())  # снова: к «подтверждено»
    history = [r["value"] for r in adb.query_all("SELECT value FROM manual_labels ORDER BY id")]
    # отмена — новая строка с предыдущим значением; отмена отмены возвращает его обратно
    assert history == ["open", "closed", "open", "closed"]


def test_bad_value_is_refused(adb):
    with pytest.raises(ValueError):
        review.set_label(adb, 1, "glasses", "monocle", reviewer="me", now=time.time())


def test_list_faces_filters_and_keyset(adb):
    predict(adb, 1, "a", "gender", {"male": .9, "female": .1})
    predict(adb, 2, "a", "gender", {"male": .55, "female": .45})
    predict(adb, 3, "a", "gender", {"female": .8, "male": .2})
    page = review.list_faces(adb, attribute="gender", sort="confidence", limit=2)
    assert [i["face_id"] for i in page["items"]] == [2, 3] and page["next"] is not None
    rest = review.list_faces(adb, attribute="gender", sort="confidence", after=page["next"], limit=2)
    assert [i["face_id"] for i in rest["items"]] == [1]
    only_unable = review.list_faces(adb, attribute="gender", filters={"value": "unable_to_identify"})
    assert [i["face_id"] for i in only_unable["items"]] == [2]  # 0.55 < порога 0.75
    review.set_label(adb, 2, "gender", "male", reviewer="me", now=time.time())
    manual = review.list_faces(adb, attribute="gender", filters={"source": "manual"})
    assert [i["face_id"] for i in manual["items"]] == [2]
    assert review.progress(adb, "gender") == {"verified": 1, "total": 3}


def test_identity_flag_resolution_writes_constraint(adb):
    with adb.transaction():
        mm.sync_flags(adb, face_id=None, check="identity",
                      flags=[mm.FlagSpec("identity_disagree", 0.7, "arcface: same 0.71; sface: different 0.32")],
                      details={}, now=time.time(), person_id=1, pair=(1, 2))
    flag = review.list_flags(adb, check="identity")["items"][0]
    review.resolve_identity_flag(adb, flag["id"], same=False, reviewer="me", now=time.time())
    c = adb.query_one("SELECT * FROM manual_face_constraints")
    assert c["kind"] == "different_person" and review.open_flag_count(adb) == 0
