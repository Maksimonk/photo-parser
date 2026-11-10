"""Разбор позы для вкладки «Фото»: что в базе, что видел каждый оценщик, прямой/зеркальный ответ, итог."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

sys.path.insert(0, os.path.dirname(__file__))
import pose_fakes  # noqa: E402

from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.pose import backends, explain  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402

LM = [[110.0, 120.0], [170.0, 124.0], [140.0, 150.0], [118.0, 175.0], [162.0, 178.0]]


@pytest.fixture
def world(tmp_path, monkeypatch):
    for name, cls in (("fake_a", "FakeA"), ("fake_b", "FakeB"), ("fake_note", "FakeNoting")):
        backends.register(name, "pose_fakes", cls, "heuristic")
    pose_fakes.ANSWERS.clear()
    pose_fakes.ANSWERS.update({"fake_a": (6.0, 2.0, 3.0, 0.9), "fake_b": (20.0, 0.0, 4.0, 0.9),
                               "fake_note": (9.0, -3.0, 5.0, 0.9)})
    sel = {"version": 2, "choice": {"kind": "ensemble", "name": "ensemble:median_cone[fake_a+fake_b+fake_note]",
                                    "mirror": True, "rules": {"margin": 0.0, "max_spread": None, "shift": 0.0},
                                    "ensemble": {"mode": "median_cone", "members": ["fake_a", "fake_b", "fake_note"],
                                                 "min_members": 2}},
           "fallback": [], "conventions": {}}
    path = tmp_path / "pose_selected.yaml"
    import yaml

    path.write_text(yaml.safe_dump(sel), encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_POSE_SELECTED", str(path))
    explain._FILTERS.clear()
    data = tmp_path / "data"
    data.mkdir()
    cv2.imwrite(str(data / "a.jpg"), np.full((300, 280, 3), 120, np.uint8))
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    now = time.time()
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, path, width, height, status) VALUES ('s', 'a.jpg', 280, 300, 'done')")
        db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, landmarks_json, created_at) "
                   "VALUES (1, 's', 90, 90, 100, 120, 0.95, ?, 0)", (json.dumps(LM),))
        for name, (yaw, pitch, roll) in (("fake_a", (6, 2, 3)), ("fake_b", (20, 0, 4)), ("fake_note", (9, -3, 5))):
            db.execute("INSERT INTO face_pose (face_id, backend, yaw, pitch, roll, cone, confidence, computed_at) "
                       "VALUES (1, ?, ?, ?, ?, ?, 0.9, ?)", (name, yaw, pitch, roll, (yaw ** 2 + pitch ** 2) ** .5, now))
        db.execute("INSERT INTO face_pose_decision (face_id, filter_version, used, yaw, pitch, roll, cone, decision, "
                   "computed_at) VALUES (1, 'v', 'ens', 9, -3, 4, 9.5, 'keep', ?)", (now,))
        db.execute("INSERT INTO face_level (face_id, measured, votes_json, rotated, note, computed_at) "
                   "VALUES (1, 4.0, '{\"глаза\": 3.8}', 4.0, 'выпрямлено', ?)", (now,))
    yield db, str(data), str(tmp_path / "pose_explain")
    db.close()


def test_stored_part_is_instant_and_names_roles(world):
    db, data, cache = world
    out = explain.explain(db, 1, AnalysisConfig(), data_dir=data, cache_dir=cache)
    assert out["filter"]["members"] == ["fake_a", "fake_b", "fake_note"] and out["filter"]["mirror"]
    assert {e["name"]: e["role"] for e in out["estimators"]} == {"fake_a": "member", "fake_b": "member",
                                                                 "fake_note": "member"}
    assert out["decision"]["decision"] == "keep" and out["decision"]["status"] == "good"
    assert out["level"]["rotated"] == 4.0 and out["landmarks5"] == LM
    assert "live" not in out
    assert explain.explain(db, 999, AnalysisConfig(), data_dir=data, cache_dir=cache) is None


def test_live_part_shows_what_each_estimator_saw_and_who_decided(world):
    db, data, cache = world
    out = explain.explain(db, 1, AnalysisConfig(), data_dir=data, cache_dir=cache, live_run=True)
    live = out["live"]
    note = live["estimators"]["fake_note"]
    assert note["seen"]["crop"] == [90, 90, 190, 210] and len(note["seen"]["points"]) == 5
    # отражение: кадр и точки — в осях исходного кадра (x → ширина − x)
    assert note["seen_mirrored"]["crop"] == [90, 90, 190, 210]
    # заглушка отвечает на отражение тем же углом: в осях исходного кадра это −9°, ответы расходятся
    assert note["mirrored"]["yaw"] == pytest.approx(-9.0) and "взят осторожный" in note["merge_rule"]
    # участники по конусу: a ≈ 6.3°, note ≈ 9.5°, b = 20° → итог — средний (note)
    assert [n for n, _ in live["order"]] == ["fake_a", "fake_note", "fake_b"] and live["chosen"] == "fake_note"
    # большинство видит анфас, но fake_b — 20°: единогласия нет (D-062) — «поворот неясен», отказ
    assert live["decision"] == "reject" and live["reason"] == "pose_uncertain"
    assert live["final"]["cone"] == pytest.approx(9.49, abs=0.01) and live["filter"]["unanimous"] is True
    assert len(os.listdir(cache)) == 1  # кэш на диске: повтор — без моделей
    majority = explain.explain(db, 1, AnalysisConfig(pose_unanimous=False), data_dir=data, cache_dir=cache,
                               live_run=True)
    assert majority["live"]["decision"] == "keep"  # как до D-062: решает большинство
    pose_fakes.ANSWERS["fake_note"] = (40.0, 0.0, 0.0, 0.9)
    again = explain.explain(db, 1, AnalysisConfig(), data_dir=data, cache_dir=cache, live_run=True)
    assert again["live"]["chosen"] == "fake_note" and again["live"]["final"]["cone"] == pytest.approx(9.49, abs=0.01)


def test_api_route(world, monkeypatch):
    from types import SimpleNamespace

    from parser.dashboard import review_api

    db, data, _ = world
    ctx = SimpleNamespace(analysis_path=db.path, db_path=os.path.join(data, "none.sqlite"), data_dir=data)
    status, out = review_api.handle_get("/api/review/pose/1", {"live": ["1"]}, ctx)
    assert status == 200 and out["live"]["chosen"] == "fake_note"
    assert review_api.handle_get("/api/review/pose/42", {}, ctx)[0] == 404
