"""«Баланс датасета»: лица без ответов моделей признаков считаются отдельно, а не тонут в «не определено»."""

from __future__ import annotations

import time

import pytest

from parser.analysis import balance
from parser.analysis.config import AnalysisConfig
from parser.analysis.multimodel import EnsembleRules, Prediction
from parser.analysis import multimodel as mm
from parser.analysis_db import initialize_analysis_database


@pytest.fixture
def adb(tmp_path):
    """Лица 1–2 смотрели модели признаков; 3–6 — нет (мелкие, отсеяны до моделей); 7 — модели не
    определили пол (ответ есть, но «не определить»). Персона 10 — лица 2 и 3."""
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    now = time.time()
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        for fid in range(1, 8):
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, reject_reason, created_at) "
                       "VALUES (?, 's', 0, 0, 90, 90, 0.9, ?, ?)", (fid, None if fid in (1, 2) else "too_small",
                                                                  float(fid)))
        db.execute("INSERT INTO persons (person_id, n_faces) VALUES (10, 2)")
        db.execute("INSERT INTO face_person (face_id, person_id) VALUES (2, 10), (3, 10)")
    for fid, gender in ((1, {"male": 0.95}), (2, {"female": 0.95}), (7, {"male": 0.5, "female": 0.5})):
        with db.transaction():
            mm.store_predictions(db, fid, "m", "v1", [Prediction.categorical("gender", gender)], now)
            mm.recompute_ensemble(db, fid, EnsembleRules(), now)
    yield db
    db.close()


def test_faces_without_features_are_a_separate_line(adb):
    cfg = AnalysisConfig()
    doc = balance.report(adb, cfg, scope="all")
    assert doc["total"] == 3 and doc["without_features"] == 4 and doc["total_all"] == 7
    gender = doc["dims"][0]
    assert gender["known"] + gender["unknown"] == 3  # «не определено» — только у смотренных моделями
    # люди: персона 10 смотрена (лицо 2) — не «без признаков»; лица 4, 5, 6 без персоны — без признаков
    persons = balance.report(adb, cfg, scope="all", unit="persons")
    assert persons["total"] == 3 and persons["without_features"] == 3
    text = b"".join(balance.table_csv(doc)).decode("utf-8")
    assert "4 лиц без признаков" in text
    good = balance.report(adb, cfg)
    assert good["total"] == 2 and good["without_features"] == 0
