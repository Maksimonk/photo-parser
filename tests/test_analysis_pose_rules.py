"""F13 (ревью 4.12): пороги позы — по сохранённым ответам, «+iso1» и старые версии не пропускаются."""

from __future__ import annotations

import dataclasses

from test_auto_decide import SELECTION, _face_with_pose

from parser.analysis.config import AnalysisConfig
from parser.analysis.pose import store as pose_store
from parser.analysis.pose.runtime import PoseFilter, model_version
from parser.analysis_db import initialize_analysis_database


def _filter(**kw):
    return PoseFilter.from_config(dataclasses.replace(AnalysisConfig(), **kw), selection=SELECTION,
                                  log=lambda _m: None)


def test_model_version_drops_thresholds_and_keeps_iso_tag():
    old = ("ensemble:median_cone[a+b]|cone15|roll15.0|m0|sNone|gNone>None|shift-1.5|mirror1|u:reject|"
           "a=A|b=B+iso1")
    assert model_version(old) == "ensemble:median_cone[a+b]|gNone|mirror1|a=A|b=B+iso1"
    assert model_version(model_version(old)) == model_version(old)
    assert model_version("mediapipe|cone12.5|roll10|m2.5|s20.0|gddfa>30.0|shift0|mirror0|u:ask|mediapipe=M") == \
        "mediapipe|gddfa|mirror0|mediapipe=M"


def test_pose_threshold_change_redecides_all_stored_answers_without_models(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    try:
        base, tight = _filter(), _filter(pose_max_cone=4.0)
        assert base.version() == tight.version() and base.decision_key() != tight.decision_key()
        # версия старого вида: пороги внутри (у пробных оценщиков нет классов — хвоста «имя=класс» нет)
        old = f"{base.name}|cone15|roll15.0|m0|sNone|gNone>None|shift-1.5|mirror0|u:reject+iso1"
        assert model_version(old) == base.version() + "+iso1"
        cones = {"m_a": 6.0, "m_b": 6.0, "m_c": 6.0}
        _face_with_pose(db, 1, cones, version=base.version() + "+iso1")
        _face_with_pose(db, 2, cones, version=old)  # как у 52 % решений на базе владельца
        _face_with_pose(db, 3, cones, version=base.version())
        # старые версии — не «посчитано прежним фильтром»: модели позы не перезапускаются
        assert pose_store.faces_missing_pose(db, tight.version(), {1: "+iso1", 2: "+iso1"}) == []
        with db.transaction():
            assert pose_store.redecide(db, base, 2.0) == set()
            assert pose_store.rules_stale(db, tight) == 3
            assert pose_store.redecide(db, tight, 3.0) == {"s1", "s2", "s3"}
            assert pose_store.rules_stale(db, tight) == 0
            assert pose_store.redecide(db, tight, 4.0) == set()  # правила те же — ничего
        assert {pose_store.decision_of(db, i)["decision"] for i in (1, 2, 3)} == {"reject"}
    finally:
        db.close()
