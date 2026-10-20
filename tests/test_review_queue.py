"""Очередь «Разметить»: одно лицо — все его вопросы; ответы одной транзакцией и отмена целиком."""

from __future__ import annotations

import json
import sqlite3
import time
from types import SimpleNamespace

import pytest

from parser.analysis import multimodel as mm
from parser.analysis import review
from parser.analysis.taxonomy import EnsembleRules
from parser.analysis.zoo.base import Prediction
from parser.analysis_db import initialize_analysis_database
from parser.dashboard import review_api

HDR = {"X-Photo-Parser": "1"}


def predict(db, face_id, model, attr, scores):
    with db.transaction():
        mm.store_predictions(db, face_id, model, "v1", [Prediction.categorical(attr, scores)], time.time())
        mm.recompute_ensemble(db, face_id, EnsembleRules(), time.time())


def flag(db, face_id, check, reason, severity, pair=None, person_id=None):
    with db.transaction():
        # открытый флаг с тем же ключом мог уже поставить пересчёт ансамбля (индекс уникальности) —
        # тогда обновить важность у него
        db.execute(
            "UPDATE review_flags SET severity = ? WHERE status = 'open' AND face_id IS ? AND attribute_or_check = ? "
            "AND reason = ? AND COALESCE(face_pair_json, '') = ?",
            (severity, face_id, check, reason, json.dumps(sorted(pair)) if pair else ""))
        db.execute(
            "INSERT OR IGNORE INTO review_flags (face_id, person_id, face_pair_json, attribute_or_check, reason, severity, "
            "details_json, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', 0)",
            (face_id, person_id, json.dumps(sorted(pair)) if pair else None, check, reason, severity,
             json.dumps({"text": f"{check}: {reason}"})))
        return db.query_one(
            "SELECT MAX(id) AS id FROM review_flags WHERE status = 'open' AND face_id IS ? AND attribute_or_check = ? "
            "AND reason = ?", (face_id, check, reason))["id"]


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, image_id, width, height, status) "
                   "VALUES ('s', 7, 100, 100, 'done')")
        for face_id in (1, 2, 3, 4):
            db.execute("INSERT INTO faces (face_id, sha256, image_id, x, y, w, h, created_at) "
                       "VALUES (?, 's', 7, 0, 0, 9, 9, 0)", (face_id,))
        db.execute("UPDATE faces SET reject_reason = 'too_small' WHERE face_id = 4")
    yield db
    db.close()


def test_queue_groups_flags_by_face_and_orders_by_severity(adb):
    # лицо 1: два флага по очкам (одна карточка, один вопрос) + возраст; лицо 2: один важный
    predict(adb, 1, "clip", "glasses", {"sunglasses": .9, "none": .1})
    predict(adb, 1, "parsing", "glasses", {"none": .9, "sunglasses": .1})
    flag(adb, 1, "glasses", "low_agreement", 0.65)
    flag(adb, 1, "eyes", "models_disagree", 0.7)
    flag(adb, 2, "face_detection", "detectors_disagree", 0.9)
    flag(adb, 3, "gender", "low_agreement", 0.3)  # мелкий — не в очереди по умолчанию
    flag(adb, 4, "gender", "low_agreement", 0.9)  # отбракованное лицо — не в очереди
    data = review.list_face_queue(adb)
    assert [i["face_id"] for i in data["items"]] == [2, 1]
    assert data["counts"] == {"faces": 2, "questions": 3}
    face1 = data["items"][1]
    keys = [q["key"] for q in face1["questions"]]
    assert sorted(keys) == ["eyes", "glasses"]
    glasses = next(q for q in face1["questions"] if q["key"] == "glasses")
    assert len(glasses["flag_ids"]) == 2 and glasses["kind"] == "value"
    assert glasses["hotkeys"]["3"] == "sunglasses" and glasses["suggested"] is None  # модели спорят
    assert {m["model"] for m in glasses["models"]} == {"clip", "parsing"}
    assert data["items"][0]["questions"][0]["kind"] == "face"
    # «показать и мелкие вопросы» и «включая отбракованные»
    assert {i["face_id"] for i in review.list_face_queue(adb, min_severity=0)["items"]} == {1, 2, 3}
    assert {i["face_id"] for i in review.list_face_queue(adb, include_rejected=True)["items"]} == {1, 2, 4}
    assert [i["face_id"] for i in review.list_face_queue(adb, check="eyes")["items"]] == [1]


def test_queue_keyset_pagination(adb):
    for face_id, sev in ((1, 0.9), (2, 0.9), (3, 0.7)):
        flag(adb, face_id, "eyes", "models_disagree", sev)
    flag(adb, 2, "mouth", "models_disagree", 0.65)
    first = review.list_face_queue(adb, limit=2)
    assert [i["face_id"] for i in first["items"]] == [2, 1] and first["next"] == [0.9, 1, 1]
    rest = review.list_face_queue(adb, after=first["next"], limit=2)
    assert [i["face_id"] for i in rest["items"]] == [3] and rest["next"] is None


def test_suggestion_and_agreement_in_plain_words(adb):
    predict(adb, 1, "a", "eyes", {"open": .9, "closed": .1})
    predict(adb, 1, "b", "eyes", {"open": .8, "closed": .2})
    predict(adb, 1, "c", "eyes", {"closed": .7, "open": .3})
    flag(adb, 1, "eyes", "low_agreement", 0.8)
    q = review.face_questions(adb, 1)[0]
    assert q["suggested"] == "open" and q["agree"] == {"n": 2, "of": 3}
    assert q["importance"] == "высокая" and q["certainty"] in ("высоко", "средне", "низко")


def test_no_suggestion_when_no_model_gave_it(adb):
    # два далёких числа: середина (≈30) — не ответ ни одной модели, предлагать её нельзя
    with adb.transaction():
        mm.store_predictions(adb, 1, "r18", "v1", [Prediction.numeric("visible_pct", 3.0, 0.7)], time.time())
        mm.store_predictions(adb, 1, "r34", "v1", [Prediction.numeric("visible_pct", 58.0, 0.7)], time.time())
        mm.recompute_ensemble(adb, 1, EnsembleRules(), time.time())
    flag(adb, 1, "visible_pct", "numeric_spread", 0.9)
    q = review.face_questions(adb, 1)[0]
    assert q["kind"] == "confirm" and q["suggested"] is None and q["agree"] is None


def test_answer_face_writes_all_and_undo_restores_everything(adb):
    predict(adb, 1, "a", "eyes", {"open": .9, "closed": .1})
    f_eyes = flag(adb, 1, "eyes", "low_agreement", 0.8)
    f_g1 = flag(adb, 1, "glasses", "models_disagree", 0.7)
    f_g2 = flag(adb, 1, "glasses", "low_agreement", 0.6)
    f_mouth = flag(adb, 1, "mouth", "low_agreement", 0.7)
    now = time.time()
    out = review.answer_face(adb, 1, [
        {"check": "eyes", "action": "label", "value": "open"},
        {"check": "glasses", "action": "label", "value": "none"},
        {"check": "mouth", "action": "skip"},
    ], reviewer="me", now=now)
    assert out["labels"] == 2 and out["closed"] == 4 and out["left"] == 0
    assert sorted(out["undo"]["flags"]) == sorted([f_eyes, f_g1, f_g2, f_mouth])
    assert review.queue_counts(adb, min_severity=0)["faces"] == 0
    mouth = adb.query_one("SELECT status, resolved_by FROM review_flags WHERE id = ?", (f_mouth,))
    assert mouth["status"] == "dismissed" and mouth["resolved_by"] == "manual:me"
    assert review.reviewed_since(adb, now - 1) == 1
    # Z — отменить всё по лицу: метки сняты (новыми строками), вопросы снова открыты
    done = review.undo_answers(adb, json.loads(json.dumps(out["undo"])), reviewer="me", now=now + 1)
    assert done["labels"] == 2 and done["flags"] == 4
    assert adb.query_one("SELECT COUNT(*) AS n FROM review_flags WHERE status = 'open'")["n"] == 4
    current = adb.query_all("SELECT value FROM manual_labels WHERE superseded_by IS NULL")
    assert [r["value"] for r in current] == [None, None]
    assert adb.query_one("SELECT COUNT(*) AS n FROM manual_labels")["n"] == 4  # история цела
    # повторная отмена ничего не ломает
    assert review.undo_answers(adb, out["undo"], reviewer="me", now=now + 2) == \
        {"labels": 0, "flags": 0, "constraints": 0, "decisions": 0}


def test_not_a_face_excludes_and_closes_other_questions(adb):
    f_det = flag(adb, 2, "face_detection", "detectors_disagree", 0.9)
    flag(adb, 2, "eyes", "models_disagree", 0.7)
    now = time.time()
    out = review.answer_face(adb, 2, [{"check": "face_detection", "action": "no"}], reviewer="me", now=now)
    assert out["excluded"] and out["left"] == 0
    assert adb.query_one("SELECT 1 AS x FROM excluded_faces WHERE face_id = 2") is not None
    assert adb.query_one("SELECT status FROM review_flags WHERE id = ?", (f_det,))["status"] == "resolved"
    review.undo_answers(adb, out["undo"], reviewer="me", now=now + 1)
    assert adb.query_one("SELECT 1 AS x FROM excluded_faces WHERE face_id = 2") is None
    assert adb.query_one("SELECT COUNT(*) AS n FROM review_flags WHERE status = 'open'")["n"] == 2


def test_photo_not_suitable_dismisses_rest(adb):
    flag(adb, 1, "eyes", "models_disagree", 0.7)
    flag(adb, 1, "mouth", "models_disagree", 0.7)
    out = review.answer_face(adb, 1, [{"check": "relevance", "action": "label", "value": "irrelevant"}],
                             reviewer="me", now=time.time(), dismiss_rest=True)
    assert out["left"] == 0 and out["closed"] == 2
    assert adb.query_one("SELECT value FROM effective_attributes WHERE face_id = 1 AND attribute = 'relevance'")[
        "value"] == "irrelevant"


def test_identity_question_belongs_to_new_face_and_writes_constraint(adb):
    with adb.transaction():
        adb.execute("INSERT INTO persons (person_id, n_faces, best_face_id) VALUES (5, 2, 1)")
    fid = flag(adb, None, "identity", "identity_disagree", 0.7, pair=(1, 3), person_id=5)
    data = review.list_face_queue(adb)
    assert [i["face_id"] for i in data["items"]] == [3]  # лицо 1 — лучший кадр, вопрос у нового
    q = data["items"][0]["questions"][0]
    assert q["kind"] == "identity" and q["other_face"] == 1 and q["key"] == f"identity:{fid}"
    now = time.time()
    out = review.answer_face(adb, 3, [{"check": "identity", "action": "no", "flag_id": fid}], reviewer="me", now=now)
    c = adb.query_one("SELECT * FROM manual_face_constraints")
    assert c["kind"] == "different_person" and out["left"] == 0
    review.undo_answers(adb, out["undo"], reviewer="me", now=now + 1)
    assert adb.query_one("SELECT superseded_by FROM manual_face_constraints")["superseded_by"] == c["id"]
    assert adb.query_one("SELECT status FROM review_flags WHERE id = ?", (fid,))["status"] == "open"


def test_bad_answers_change_nothing(adb):
    flag(adb, 1, "eyes", "models_disagree", 0.7)
    with pytest.raises(ValueError):
        review.answer_face(adb, 1, [{"check": "eyes", "action": "skip"},
                                    {"check": "eyes", "action": "label", "value": "squint"}],
                           reviewer="me", now=time.time())
    assert adb.query_one("SELECT status FROM review_flags")["status"] == "open"  # транзакция откатилась
    with pytest.raises(KeyError):
        review.answer_face(adb, 99, [], reviewer="me", now=time.time())


def test_confirm_batch_undo_whole_page(adb):
    for face_id in (1, 2):
        predict(adb, face_id, "a", "eyes", {"open": .95, "closed": .05})
    flag(adb, 1, "eyes", "low_agreement", 0.7)
    now = time.time()
    out = review.confirm_batch(adb, [1, 2], "eyes", reviewer="me", now=now)
    assert out["confirmed"] == 2 and len(out["undo"]["flags"]) == 1
    review.undo_answers(adb, out["undo"], reviewer="me", now=now + 1)
    assert adb.query_one("SELECT COUNT(*) AS n FROM effective_attributes WHERE source = 'manual'")["n"] == 0
    assert review.open_flag_count(adb) == 1


def test_source_info_from_collector(adb, tmp_path):
    col = str(tmp_path / "database.sqlite")
    con = sqlite3.connect(col)
    con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, domain TEXT, page_url TEXT, page_title TEXT, "
                "source_url TEXT, source_type TEXT)")
    con.execute("INSERT INTO images VALUES (7, 'example.org', 'https://example.org/p', 'Стр', "
                "'https://example.org/i.jpg', 'website')")
    con.commit()
    con.close()
    flag(adb, 1, "eyes", "models_disagree", 0.7)
    item = review.list_face_queue(adb, collector_path=col)["items"][0]
    assert item["domain"] == "example.org" and item["page_url"] == "https://example.org/p"
    assert review.face_detail(adb, 1, collector_path=col)["page_title"] == "Стр"
    assert review.queue_face(adb, 1, collector_path=col)["n_questions"] == 1


def test_manual_face_waits_for_analysis(adb):
    out = review.add_manual_face(adb, "s", {"x": 10, "y": 10, "w": 40, "h": 40}, reviewer="me", now=1.0)
    assert review.face_detail(adb, out["face_id"])["pending_analysis"] is True
    faces = review.image_detail(adb, "s")["faces"]
    assert [bool(f["pending"]) for f in faces if f["face_id"] == out["face_id"]] == [True]


def test_sensitive_attributes_stay_out_of_queue(adb, monkeypatch):
    # флаг sensitive заводит другой этап; читаем его через getattr — проверяем на подмене
    monkeypatch.setitem(review.ATTRIBUTES, "skin_tone",
                        SimpleNamespace(name="skin_tone", kind="categorical", sensitive=True))
    assert review.sensitive_attributes() == ("skin_tone",)
    hidden = flag(adb, 1, "skin_tone", "models_disagree", 0.9)
    flag(adb, 2, "eyes", "models_disagree", 0.7)
    data = review.list_face_queue(adb, min_severity=0)
    assert [i["face_id"] for i in data["items"]] == [2] and data["counts"]["questions"] == 1
    assert review.face_questions(adb, 1) == []
    review.answer_face(adb, 1, [], reviewer="me", now=time.time(), dismiss_rest=True)
    assert adb.query_one("SELECT status FROM review_flags WHERE id = ?", (hidden,))["status"] == "open"


# --- API ------------------------------------------------------------------------------------


@pytest.fixture
def ctx(tmp_path, adb):
    flag(adb, 1, "eyes", "models_disagree", 0.7)
    flag(adb, 1, "mouth", "models_disagree", 0.4)
    return SimpleNamespace(analysis_path=str(tmp_path / "analysis.sqlite"), db_path=str(tmp_path / "none.sqlite"),
                           data_dir=str(tmp_path))


def test_api_queue_answer_undo(ctx):
    status, data = review_api.handle_get("/api/review/queue", {}, ctx)
    assert status == 200 and data["counts"] == {"faces": 1, "questions": 1}
    status, minor = review_api.handle_get("/api/review/queue", {"minor": ["1"]}, ctx)
    assert len(minor["items"][0]["questions"]) == 2
    status, summary = review_api.handle_get("/api/review/summary", {"since": ["0"]}, ctx)
    assert summary["queue"]["faces"] == 1 and summary["today"] == 0 and summary["min_severity"] == 0.6
    body = {"face_id": 1, "answers": [{"check": "eyes", "action": "label", "value": "closed"}]}
    assert review_api.handle_post("/api/review/answer", body, {}, ctx)[0] == 403
    status, out = review_api.handle_post("/api/review/answer", body, HDR, ctx)
    assert status == 200 and out["labels"] == 1
    assert review_api.handle_get("/api/review/queue", {}, ctx)[1]["counts"]["faces"] == 0
    status, done = review_api.handle_post("/api/review/answer/undo", {"undo": out["undo"]}, HDR, ctx)
    assert status == 200 and done["labels"] == 1 and done["flags"] == 1
    status, item = review_api.handle_get("/api/review/queue/face/1", {}, ctx)
    assert status == 200 and [q["key"] for q in item["questions"]] == ["eyes"]
    assert review_api.handle_post("/api/review/answer/undo", {"undo": "x"}, HDR, ctx)[0] == 400
    assert review_api.handle_post("/api/review/answer", {"face_id": 1, "answers": [{"check": "eyes"}]},
                                  HDR, ctx)[0] == 400


def test_api_groups_batch_undo(ctx):
    db = initialize_analysis_database(ctx.analysis_path)
    with db.transaction():
        db.execute("INSERT INTO face_dup_groups (group_key, face_ids_json, size, confident, suggested_keep, "
                   "computed_at) VALUES (1, '[1, 2]', 2, 1, 1, 0)")
    db.close()
    status, out = review_api.handle_post("/api/review/groups/accept", {"group_keys": [1]}, HDR, ctx)
    assert status == 200 and out["group_keys"] == [1]
    status, out = review_api.handle_post("/api/review/groups/undo", {"group_keys": out["group_keys"]}, HDR, ctx)
    assert status == 200 and out["undone"] == 1
    db = initialize_analysis_database(ctx.analysis_path)
    try:
        assert db.query_one("SELECT COUNT(*) AS n FROM excluded_faces")["n"] == 0
    finally:
        db.close()


def test_api_confirm_returns_batch_undo(ctx):
    status, out = review_api.handle_post("/api/review/confirm", {"face_ids": [1], "attribute": "eyes"}, HDR, ctx)
    assert status == 200 and out["confirmed"] == 0 and out["undo"]["labels"] == []
