"""D-062: решение без человека — отказ только за неясный поворот, остальные вопросы необязательные."""

from __future__ import annotations

import json

import pytest

from parser.analysis import multimodel as mm
from parser.analysis import review, search
from parser.analysis.config import AnalysisConfig, config_from_dict
from parser.analysis.ensemble import FlagSpec
from parser.analysis.pose import store as pose_store
from parser.analysis.pose.cone import (KEEP, REASON_CONE, REASON_UNCERTAIN, REJECT, UNCERTAIN, ConeRules, decide,
                                       unanimous_ok)
from parser.analysis.pose.runtime import PoseFilter
from parser.analysis_db import initialize_analysis_database

STRICT = ConeRules(shift=-1.5, unanimous=True)  # порог решения 13.5°


def test_unanimity_needs_every_estimator_to_see_frontal():
    assert decide(5, 0, 0, STRICT, member_cones=[5, 6, 13.4]).decision == KEEP
    out = decide(5, 0, 0, STRICT, member_cones=[5, 6, 13.9])  # один оценщик видит 13.9° > 13.5°
    assert (out.decision, out.reason) == (UNCERTAIN, REASON_UNCERTAIN)
    assert decide(5, 0, 0, ConeRules(shift=-1.5, unanimous=True, unanimous_slack=1.0),
                  member_cones=[5, 6, 13.9]).decision == KEEP
    assert decide(5, 0, 0, ConeRules(shift=-1.5), member_cones=[5, 6, 40]).decision == KEEP  # большинство (как было)
    # за порогом — это отказ «не анфас», а не «неясно»
    assert decide(20, 0, 0, STRICT, member_cones=[20, 21, 3]).reason == REASON_CONE


def test_fallback_is_unclear_only_when_the_ensemble_partly_answered():
    # ответил один участник из трёх, решает запасной — согласия нет
    assert not unanimous_ok(STRICT, [4.0], fell_back=True)
    assert decide(3, 0, 0, STRICT, member_cones=[4.0], fell_back=True).decision == UNCERTAIN
    # участники не ответили вовсе (нет весов) — решение запасного остаётся, как до D-062
    assert unanimous_ok(STRICT, [], fell_back=True)
    assert decide(3, 0, 0, STRICT, member_cones=[], fell_back=True).decision == KEEP
    assert unanimous_ok(STRICT, None)  # одиночный выбранный оценщик: сравнивать не с чем


def test_settings_are_in_analysis_settings_and_form():
    cfg = AnalysisConfig()
    assert cfg.pose_unanimous is True and cfg.pose_unanimous_slack == 0.0 and cfg.review_optional_auto is True
    back = config_from_dict({"pose_unanimous": "false", "pose_unanimous_slack": 2, "review_optional_auto": False})
    assert back.pose_unanimous is False and back.pose_unanimous_slack == 2.0 and back.review_optional_auto is False
    from parser.dashboard.control_api import ANALYSIS_BY_KEY

    for key in ("pose_unanimous", "pose_unanimous_slack", "review_optional_auto"):
        assert key in ANALYSIS_BY_KEY and ANALYSIS_BY_KEY[key].help


SELECTION = {"choice": {"kind": "ensemble", "name": "e", "mirror": False,
                        "ensemble": {"mode": "median_cone", "members": ["m_a", "m_b", "m_c"]},
                        "rules": {"shift": -1.5}}, "fallback": []}


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    yield db
    db.close()


def _face_with_pose(db, face_id, cones, decision="keep", reason=None, fallback=0, version="v"):
    with db.transaction():
        db.execute("INSERT OR IGNORE INTO analysis_images (sha256, status) VALUES (?, 'done')", (f"s{face_id}",))
        db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, reject_reason, created_at) "
                   "VALUES (?, ?, 0, 0, 90, 90, 0.9, NULL, 1)", (face_id, f"s{face_id}"))
        for name, cone in cones.items():
            db.execute("INSERT INTO face_pose (face_id, backend, yaw, pitch, roll, cone, confidence, runtime_ms, error, "
                       "computed_at) VALUES (?, ?, ?, 0, 0, ?, 0.9, 1, NULL, 1)", (face_id, name, cone, abs(cone)))
        final = sorted(cones.values())[len(cones) // 2]
        db.execute("INSERT INTO face_pose_decision (face_id, filter_version, used, fallback, yaw, pitch, roll, cone, "
                   "spread, confidence, decision, reason, computed_at) VALUES (?, ?, 'e', ?, ?, 0, 0, ?, 1, 0.9, ?, ?, 1)",
                   (face_id, version, fallback, final, abs(final), decision, reason))


def test_redecide_applies_unanimity_to_stored_answers_without_models(adb):
    on = PoseFilter.from_config(AnalysisConfig(), selection=SELECTION, log=lambda _m: None)
    off = PoseFilter.from_config(AnalysisConfig(pose_unanimous=False), selection=SELECTION, log=lambda _m: None)
    assert on.version() == off.version() and on.decision_key() != off.decision_key()  # модели не перезапускаются
    _face_with_pose(adb, 1, {"m_a": 3.0, "m_b": 5.0, "m_c": 14.0}, version=on.version())  # m_c не видит анфас
    _face_with_pose(adb, 2, {"m_a": 3.0, "m_b": 5.0, "m_c": 7.0}, version=on.version())
    with adb.transaction():
        assert pose_store.redecide(adb, on, 2.0) == {"s1"}
    d = pose_store.decision_of(adb, 1)
    assert (d["decision"], d["reason"]) == (REJECT, REASON_UNCERTAIN)  # pose_uncertain = reject: отказ без вопроса
    assert pose_store.effective(adb, 1) == (REJECT, REASON_CONE)  # причина лица — «не анфас» (подробность — reason)
    assert pose_store.decision_of(adb, 2)["decision"] == KEEP
    with adb.transaction():
        assert pose_store.redecide(adb, on, 3.0) == set()  # повтор ничего не меняет
        assert pose_store.redecide(adb, off, 4.0) == {"s1"}  # настройку выключили — лицо вернулось
    assert pose_store.decision_of(adb, 1)["decision"] == KEEP


def test_found_explains_which_estimator_disagreed(adb):
    cfg = AnalysisConfig()
    _face_with_pose(adb, 1, {"m_a": 3.0, "m_b": 5.0, "m_c": 14.0}, decision=REJECT, reason=REASON_UNCERTAIN)
    with adb.transaction():
        adb.execute("UPDATE faces SET reject_reason = 'pose_not_frontal'")
    import parser.analysis.pose.selector as selector

    original = selector.read_selection
    selector.read_selection = lambda *a, **k: SELECTION
    try:
        status = search.face_status(adb, 1, cfg)
    finally:
        selector.read_selection = original
    assert "поворот неясен" in status["why"] and "m_c — 14°" in status["why"] and "до 13.5°" in status["why"]
    res = search.search(adb, search.Query(status="rejected", reason="pose_uncertain"), cfg)
    assert [it["face_id"] for it in res["items"]] == [1]


def _flag(db, face_id, check, reason, severity=0.9):
    with db.transaction():
        db.execute("INSERT OR IGNORE INTO analysis_images (sha256, status) VALUES ('q', 'done')")
        db.execute("INSERT OR IGNORE INTO faces (face_id, sha256, x, y, w, h, det_score, created_at) "
                   "VALUES (?, 'q', 0, 0, 90, 90, 0.9, 1)", (face_id,))
        mm.sync_flags(db, face_id=face_id, check=check, flags=[FlagSpec(reason, severity, "спор")], details={},
                      now=1.0, reasons=(reason,))


def test_questions_the_models_decide_are_optional(adb, tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "analysis_settings.json"))
    _flag(adb, 1, "gender", "models_disagree")  # пол: MiVOLO — ж, FairFace — м
    _flag(adb, 2, "face_detection", "detectors_disagree")
    _flag(adb, 3, "headwear", "low_agreement")  # не тема D-062 — по-прежнему в очереди
    _flag(adb, 4, "head_pose", "pose_uncertain")  # вопрос, включённый настройкой pose_uncertain = ask
    rows = {r["face_id"]: r for r in adb.query_all("SELECT * FROM review_flags")}
    assert rows[1]["severity"] == pytest.approx(0.45) and json.loads(rows[1]["details_json"])["optional"] is True
    assert rows[2]["severity"] < mm.REVIEW_MIN_SEVERITY and rows[3]["severity"] == pytest.approx(0.9)
    assert rows[4]["severity"] == pytest.approx(0.9)
    assert review.queue_counts(adb)["faces"] == 2  # «ждут разметки»: только headwear и вопрос позы
    assert review.queue_counts(adb, min_severity=0.0)["faces"] == 4  # «мелкие вопросы» — все
    with adb.transaction():
        assert mm.retune_optional_flags(adb, AnalysisConfig()) == 0  # уже необязательные
        assert mm.retune_optional_flags(adb, AnalysisConfig(review_optional_auto=False)) == 2
    assert review.queue_counts(adb)["faces"] == 4
    restored = adb.query_one("SELECT severity, details_json FROM review_flags WHERE face_id = 1")
    assert restored["severity"] == pytest.approx(0.9) and "optional" not in json.loads(restored["details_json"])
    with adb.transaction():
        assert mm.retune_optional_flags(adb, AnalysisConfig()) == 2
    assert review.queue_counts(adb)["faces"] == 2


def test_unanimity_measure_counts_errors_among_accepted():
    from parser.analysis.pose.types import PoseEstimate
    from parser.analysis.pose.unanimity import measure

    def row(gt, final, members):
        return {"gt": gt, "final": PoseEstimate("e", final, 0.0, 0.0, 0.9, spread=1.0), "members": members}

    rows = [row(5, 5, [4, 5, 6]), row(10, 10, [9, 10, 14]), row(25, 12, [11, 12, 30]), row(30, 30, [30, 30, 30])]
    base = ConeRules(shift=-1.5)
    assert measure(rows, base, 3.0) == {"faces": 4, "accepted": 3, "recall": 1.0, "errors": 1, "error_rate": 1 / 3}
    strict = measure(rows, ConeRules(shift=-1.5, unanimous=True), 3.0)
    assert (strict["accepted"], strict["errors"], strict["recall"]) == (1, 0, 0.5)
