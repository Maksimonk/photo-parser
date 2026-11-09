"""«Найдено» по возрасту и полу: диапазон лет по итоговому возрасту, сортировка, ручная метка сильнее модели."""

from __future__ import annotations

import time

import pytest

from parser.analysis import multimodel as mm
from parser.analysis import review, search
from parser.analysis.config import AnalysisConfig
from parser.analysis.taxonomy import EnsembleRules
from parser.analysis.zoo.attributes import age_group_scores
from parser.analysis.zoo.base import Prediction
from parser.analysis_db import initialize_analysis_database

CFG = AnalysisConfig()
# face_id: (возраст по MiVOLO, пол)
AGES = {1: (8.0, "female"), 2: (24.6, "male"), 3: (31.0, "female"), 4: (45.0, "male"), 5: (70.0, "female"), 6: (None, None)}


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    now = time.time()
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        for fid in AGES:
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, created_at) "
                       "VALUES (?, 's', 0, 0, 90, 90, 0.9, ?)", (fid, float(fid)))
            db.execute("INSERT INTO face_quality (face_id, sharpness, inter_eye_px, total, computed_at) "
                       "VALUES (?, 40, 50, 0.8, ?)", (fid, now))
            db.execute("INSERT INTO face_pose_decision (face_id, filter_version, used, fallback, yaw, pitch, roll, "
                       "cone, spread, confidence, decision, computed_at) VALUES (?, 'v', 'e', 0, 1, 1, 1, 2, 1, .9, "
                       "'keep', ?)", (fid, now))
    for fid, (age, gender) in AGES.items():
        if age is None:
            continue
        preds = [Prediction.categorical("gender", {gender: .97, "male" if gender == "female" else "female": .03}),
                 Prediction.numeric("age_estimate", age, 0.8), Prediction.categorical("age_group", age_group_scores(age))]
        with db.transaction():
            mm.store_predictions(db, fid, "mivolo", "v", preds, now)
            mm.recompute_ensemble(db, fid, EnsembleRules(), now)
    yield db
    db.close()


def run(db, sort="quality", **params):
    return search.search(db, search.Query.from_params({k: str(v) for k, v in params.items()}), CFG, sort=sort, limit=100)


def ids(db, **params):
    return sorted(i["face_id"] for i in run(db, **params)["items"])


def test_age_range_by_final_age_inclusive(adb):
    assert ids(adb) == [1, 2, 3, 4, 5, 6]  # без фильтра возраста — и лицо без возраста
    assert ids(adb, age_min=20, age_max=31) == [2, 3]  # «до 31» — включая 31 год
    assert ids(adb, age_min=46) == [5] and ids(adb, age_max=24) == [1, 2]  # 24.6 — это «24 года»
    assert ids(adb, age_min=0) == [1, 2, 3, 4, 5]  # граница задана — лицо без возраста не подходит
    assert ids(adb, a_gender="female", age_max=40) == [1, 3]  # старые фильтры работают вместе с новым


def test_sort_by_age_and_pages(adb):
    young = [i["face_id"] for i in run(adb, sort="age")["items"]]
    assert young == [1, 2, 3, 4, 5, 6]  # без возраста — в конце
    assert [i["face_id"] for i in run(adb, sort="age_desc")["items"]] == [5, 4, 3, 2, 1, 6]
    seen, after = [], None
    while True:
        res = search.search(adb, search.Query(), CFG, sort="age", after=after, limit=2)
        seen += [i["face_id"] for i in res["items"]]
        after = res["next"]
        if not after:
            break
    assert seen == young
    item = run(adb, sort="age")["items"][1]
    assert item["age"] == pytest.approx(24.6) and item["age_source"] == "model"
    assert item["attributes"]["age_group"] == "18-25" and item["attributes"]["gender"] == "male"


def test_manual_age_and_gender_beat_the_model(adb):
    now = time.time()
    review.set_label(adb, 2, "age_estimate", "52", reviewer="me", now=now)
    review.set_label(adb, 2, "gender", "female", reviewer="me", now=now)
    item = next(i for i in run(adb)["items"] if i["face_id"] == 2)
    assert item["age"] == 52.0 and item["age_source"] == "manual"
    # ручной возраст задаёт и группу (модели говорили 18–25)
    assert item["attributes"]["age_group"] == "51-65" and item["attributes"]["gender"] == "female"
    assert ids(adb, age_min=50, age_max=60) == [2] and 2 not in ids(adb, age_max=30)
    assert ids(adb, a_age_group="51-65") == [2] and 2 not in ids(adb, a_age_group="18-25")
    assert run(adb)["facets"]["age_group"]["51-65"] == 1
    assert 2 in ids(adb, a_gender="female")
    # ручная группа сильнее ручного возраста; «не определить» — возраста нет, модель не подставляется
    review.set_label(adb, 2, "age_group", "36-50", reviewer="me", now=now)
    assert ids(adb, a_age_group="36-50") == [2, 4]
    review.set_label(adb, 3, "age_estimate", "unable_to_identify", reviewer="me", now=now)
    assert 3 not in ids(adb, age_min=0)
    # снять метку — снова модель
    review.undo_label(adb, 2, "age_estimate", reviewer="me", now=now)
    item = next(i for i in run(adb)["items"] if i["face_id"] == 2)
    assert item["age"] == pytest.approx(24.6) and item["age_source"] == "model"


def test_csv_has_age_column(adb):
    raw = b"".join(search.table_csv(adb, search.Query(), CFG)).decode("utf-8-sig")
    head, *rows = raw.strip().splitlines()
    col = head.split(";").index("возраст, лет")
    assert {r.split(";")[0]: r.split(";")[col] for r in rows}["4"] == "45.0"
