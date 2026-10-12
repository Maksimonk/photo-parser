"""Автокалибровка и ручные числа: калибровка сама по новым меткам, возраст вручную."""

from __future__ import annotations

import time

import pytest

from parser.analysis import autocal, calibration, review
from parser.analysis import multimodel as mm
from parser.analysis.config import AnalysisConfig
from parser.analysis.taxonomy import EnsembleRules
from parser.analysis.zoo.base import Prediction
from parser.analysis_db import initialize_analysis_database


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    yield db
    db.close()


def _faces(db, n):
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        for face_id in range(1, n + 1):
            db.execute("INSERT INTO faces (face_id, sha256, created_at) VALUES (?, 's', 0)", (face_id,))


def _seed_eyes(db, n=60, label=True):
    """good права всегда, bad — через раз; метки человека — по желанию."""
    _faces(db, n)
    with db.transaction():
        for face_id in range(1, n + 1):
            truth = "open" if face_id % 3 else "closed"
            wrong = "closed" if truth == "open" else "open"
            mm.store_predictions(db, face_id, "good", "v1",
                                 [Prediction.categorical("eyes", {truth: .8, wrong: .2})], 0)
            bad = truth if face_id % 2 else wrong
            other = "open" if bad == "closed" else "closed"
            mm.store_predictions(db, face_id, "bad", "v1", [Prediction.categorical("eyes", {bad: .85, other: .15})], 0)
            mm.recompute_ensemble(db, face_id, EnsembleRules(), 0)
    if label:
        for face_id in range(1, n + 1):
            review.set_label(db, face_id, "eyes", "open" if face_id % 3 else "closed", reviewer="me", now=1.0)


def test_auto_calibration_runs_by_itself_when_labels_accumulate(adb):
    cfg = AnalysisConfig()
    _seed_eyes(adb, n=30)
    assert not autocal.due(adb, every=cfg.auto_calibrate_every)  # меток мало
    assert autocal.run_if_due(adb, cfg, log=lambda _m: None) is None
    for face_id in range(31, 61):
        _faces_extra(adb, face_id)
    assert autocal.due(adb, every=cfg.auto_calibrate_every)
    result = autocal.run_if_due(adb, cfg, log=lambda _m: None, now=100.0)
    assert result["source"] == "auto" and result["rule_version"].startswith("auto-")
    row = adb.query_one("SELECT source, labels_at FROM ensemble_rules")
    assert row["source"] == "auto" and row["labels_at"] == 60
    # сразу ещё раз — не нужно: новых меток нет
    assert not autocal.due(adb, every=cfg.auto_calibrate_every)
    status = review.calibration_status(adb)
    assert status["new_labels"] == 0 and status["source"] == "auto"
    # выключено в настройках — не калибрует
    assert autocal.run_if_due(adb, AnalysisConfig(auto_calibrate=False), log=lambda _m: None) is None


def _faces_extra(db, face_id):
    truth = "open" if face_id % 3 else "closed"
    wrong = "closed" if truth == "open" else "open"
    with db.transaction():
        db.execute("INSERT INTO faces (face_id, sha256, created_at) VALUES (?, 's', 0)", (face_id,))
        mm.store_predictions(db, face_id, "good", "v1", [Prediction.categorical("eyes", {truth: .8, wrong: .2})], 0)
        mm.recompute_ensemble(db, face_id, EnsembleRules(), 0)
    review.set_label(db, face_id, "eyes", truth, reviewer="me", now=1.0)


def test_background_calibrator_waits_for_a_pause(tmp_path, monkeypatch):
    path = str(tmp_path / "a.sqlite")
    db = initialize_analysis_database(path)
    try:
        _seed_eyes(db, n=60, label=False)
        now = time.time()
        for face_id in range(1, 61):
            review.set_label(db, face_id, "eyes", "open" if face_id % 3 else "closed", reviewer="me", now=now)
    finally:
        db.close()
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "absent.json"))
    cal = autocal.AutoCalibrator(path, idle_seconds=120, log=lambda _m: None)
    assert cal.check_once(now=now + 10) is None  # человек ещё размечает
    result = cal.check_once(now=now + 300)
    assert result and result["calibrated"]["eyes"]["weights"]["good"] > result["calibrated"]["eyes"]["weights"]["bad"]
    assert autocal.AutoCalibrator(str(tmp_path / "missing.sqlite")).check_once() is None


def test_interrupted_recompute_is_finished_later(adb):
    _seed_eyes(adb, n=60)
    calibration.RECOMPUTE_BATCH, old = 7, calibration.RECOMPUTE_BATCH
    try:
        result = calibration.calibrate(adb, now=5.0)
    finally:
        calibration.RECOMPUTE_BATCH = old
    # имитация обрыва: часть лиц со старой версией правил
    adb.execute("UPDATE face_attribute_ensemble SET rule_version = 'default-v1' WHERE face_id <= 10")
    assert calibration.finish_recompute(adb) == 10
    versions = {r["rule_version"] for r in adb.query_all("SELECT rule_version FROM face_attribute_ensemble")}
    assert versions == {result["rule_version"]}
    assert calibration.finish_recompute(adb) == 0


def test_numeric_label_age(adb):
    _faces(adb, 3)
    with adb.transaction():
        for face_id, (a, b) in {1: (30.0, 34.0), 2: (60.0, 20.0), 3: (8.0, 10.0)}.items():
            mm.store_predictions(adb, face_id, "m1", "v1", [Prediction.numeric("age_estimate", a, 0.8)], 0)
            mm.store_predictions(adb, face_id, "m2", "v1", [Prediction.numeric("age_estimate", b, 0.8)], 0)
            mm.recompute_ensemble(adb, face_id, EnsembleRules(), 0)
    with pytest.raises(ValueError):
        review.set_label(adb, 1, "age_estimate", "сорок", reviewer="me", now=1.0)
    with pytest.raises(ValueError):
        review.set_label(adb, 1, "age_estimate", "150", reviewer="me", now=1.0)
    with pytest.raises(ValueError):
        review.set_label(adb, 1, "eye_openness", "0.3", reviewer="me", now=1.0)
    review.set_label(adb, 2, "age_estimate", "41,5", reviewer="me", now=1.0)  # запятая — тоже число
    # спор моделей по возрасту (60 против 20) закрыт ручной меткой
    flag = adb.query_one("SELECT status, resolved_by FROM review_flags WHERE face_id = 2 "
                         "AND attribute_or_check = 'age_estimate'")
    assert flag["status"] == "resolved" and flag["resolved_by"] == "manual:me"
    eff = {r["face_id"]: r for r in adb.query_all(
        "SELECT * FROM effective_attributes WHERE attribute = 'age_estimate'")}
    assert eff[2]["value_num"] == 41.5 and eff[2]["source"] == "manual"
    assert eff[1]["value_num"] == 32.0 and eff[1]["source"] == "model"
    # «не определить» — без числа, а не возраст 0
    review.set_label(adb, 3, "age_estimate", "unable_to_identify", reviewer="me", now=1.0)
    eff3 = adb.query_one("SELECT value_num FROM effective_attributes WHERE face_id = 3 AND attribute = 'age_estimate'")
    assert eff3["value_num"] is None
    # выборка: фильтр по диапазону, сортировка по значению, подтверждение — округлённым
    page = review.list_faces(adb, attribute="age_estimate", filters={"value_min": "30", "value_max": "50"},
                             sort="value")
    assert [it["face_id"] for it in page["items"]] == [1, 2]
    assert page["items"][0]["value"] == "32"
    assert review.confirm(adb, [1], "age_estimate", reviewer="me", now=2.0) == 1
    assert adb.query_one("SELECT value FROM manual_labels WHERE face_id = 1 AND superseded_by IS NULL")["value"] == "32"
    facets = review.facets(adb, "age_estimate")
    assert facets == {"30–39": 1, "40–49": 1}


def test_calibrate_numeric_weights_by_error(adb):
    _faces(adb, 60)
    with adb.transaction():
        for face_id in range(1, 61):
            truth = 20 + face_id % 40
            mm.store_predictions(adb, face_id, "close", "v1", [Prediction.numeric("age_estimate", truth + 2, .8)], 0)
            mm.store_predictions(adb, face_id, "far", "v1", [Prediction.numeric("age_estimate", truth + 15, .8)], 0)
            mm.recompute_ensemble(adb, face_id, EnsembleRules(), 0)
    for face_id in range(1, 61):
        review.set_label(adb, face_id, "age_estimate", str(20 + face_id % 40), reviewer="me", now=1.0)
    result = calibration.calibrate(adb, now=3.0)
    w = result["calibrated"]["age_estimate"]["weights"]
    assert w["close"] > 1.0 > w["far"]
    est = adb.query_one("SELECT value_num FROM face_attribute_ensemble WHERE face_id = 1 AND attribute = 'age_estimate'")
    assert abs(est["value_num"] - 21) < 5  # ансамбль ближе к точной модели
