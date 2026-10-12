"""compare-models и calibrate: отчёт, веса по ручным меткам, метки не трогаются."""

from __future__ import annotations

import time

import pytest

from parser.analysis import calibration
from parser.analysis import multimodel as mm
from parser.analysis.taxonomy import EnsembleRules
from parser.analysis.zoo.base import Prediction
from parser.analysis_db import initialize_analysis_database


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    yield db
    db.close()


def _seed(db, n=60):
    """Модель good права всегда, bad — в половине случаев; метки человека на всех."""
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        for face_id in range(1, n + 1):
            truth = "open" if face_id % 3 else "closed"
            wrong = "closed" if truth == "open" else "open"
            db.execute("INSERT INTO faces (face_id, sha256, created_at) VALUES (?, 's', 0)", (face_id,))
            mm.store_predictions(db, face_id, "good", "v1",
                                 [Prediction.categorical("eyes", {truth: .8, wrong: .2})], 0)
            bad = truth if face_id % 2 else wrong
            mm.store_predictions(db, face_id, "bad", "v1",
                                 [Prediction.categorical("eyes", {bad: .85, ("open" if bad == "closed" else "closed"): .15})], 0)
            mm.recompute_ensemble(db, face_id, EnsembleRules(), 0)
            db.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
                       "VALUES (?, 'eyes', ?, 'me', 0)", (face_id, truth))


def test_compare_models_report(adb):
    _seed(adb)
    report = calibration.compare_models(adb)
    eyes = report["attributes"]["eyes"]
    pair = eyes["pairs"][0]
    assert {pair["a"], pair["b"]} == {"bad", "good"} and 0.4 < pair["agreement"] < 0.6
    acc = eyes["accuracy"]
    assert acc["models"]["good"]["accuracy"] == 1.0 and abs(acc["models"]["bad"]["accuracy"] - 0.5) < 0.05
    md = calibration.render_markdown(report)
    assert "## eyes" in md and "каппа" in md and "Матрица ошибок" in md


def test_calibrate_reweights_and_never_touches_labels(adb):
    _seed(adb)
    labels_before = [tuple(r) for r in adb.query_all("SELECT * FROM manual_labels ORDER BY id")]
    preds_before = adb.query_one("SELECT COUNT(*) AS n FROM face_attribute_predictions")["n"]
    result = calibration.calibrate(adb, now=time.time())
    w = result["calibrated"]["eyes"]["weights"]
    assert w["good"] > w["bad"]
    assert [tuple(r) for r in adb.query_all("SELECT * FROM manual_labels ORDER BY id")] == labels_before
    assert adb.query_one("SELECT COUNT(*) AS n FROM face_attribute_predictions")["n"] == preds_before
    versions = {r["rule_version"] for r in adb.query_all("SELECT rule_version FROM face_attribute_ensemble")}
    assert versions == {result["rule_version"]} and result["rule_version"].startswith("calibrated-")
    # после калибровки ансамбль слушает точную модель
    acc = calibration.compare_models(adb)["attributes"]["eyes"]["accuracy"]["ensemble"]["accuracy"]
    assert acc == 1.0


def test_calibrate_needs_enough_labels(adb):
    _seed(adb, n=20)
    result = calibration.calibrate(adb, now=time.time())
    assert result["calibrated"] == {} and "eyes" in result["skipped"]
    assert adb.query_one("SELECT COUNT(*) AS n FROM ensemble_rules")["n"] == 0
