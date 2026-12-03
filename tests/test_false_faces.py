"""Ложные и отбракованные лица (план улучшений, этап 1): атрибуты и флаги только у годных,
фильтр not_face, флаги детекторов без промахов ближнего плана, порог очереди."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from analysis_fakes import (  # noqa: E402
    FakeClock,
    FakeDetector,
    FakeEmbedder,
    FakeFace,
    FakeWorld,
    photo_like,
    png_bytes,
    store_image,
)
from parser.analysis import detectors as detectors_module  # noqa: E402
from parser.analysis import multimodel as mm  # noqa: E402
from parser.analysis.calibration import finish_recompute, min_labels_for  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.detectors import Detection  # noqa: E402
from parser.analysis.ensemble import FlagSpec  # noqa: E402
from parser.analysis.pipeline import Pipeline, run_analysis  # noqa: E402
from parser.analysis.jobs import JobQueue  # noqa: E402
from parser.analysis.quality import (  # noqa: E402
    CLUSTER_EXCLUDED,
    REASON_NOT_FACE,
    REASON_NOT_PHOTO,
    false_face_reason,
    implausible_landmarks,
    most_severe,
)
from parser.analysis.zoo.base import Prediction  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import ImageRepository, initialize_database  # noqa: E402

GOOD_BOX = (0.35, 0.25, 0.30, 0.40)
GADGET_SCORE = 0.91  # метка «экран гаджета»: разбор лица видит 2 % лица


class FakeParsing:
    """Разбор лица: у «гаджета» лица почти не видно."""

    name = "fake_parsing"
    version = "1"
    attributes = ("visible_pct", "glasses")

    def __init__(self):
        self.calls = []

    def predict(self, ctx):
        self.calls.append(round(ctx.detection.score, 2))
        visible = 2.0 if abs(ctx.detection.score - GADGET_SCORE) < 1e-6 else 95.0
        return [Prediction.numeric("visible_pct", visible, 0.7),
                Prediction.categorical("glasses", {"none": .9, "eyeglasses": .1})]


class FakeAttr:
    """Атрибутная модель, которая запоминает, на каких лицах её звали."""

    name = "fake_attr"
    attributes = ("gender",)

    def __init__(self, version="1"):
        self.version = version
        self.calls = []

    def predict(self, ctx):
        self.calls.append(round(ctx.detection.score, 2))
        return [Prediction.categorical("gender", {"male": .9, "female": .1})]


@pytest.fixture
def env(dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "no-models"))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    monkeypatch.setattr(detectors_module.HaarDetector, "available", classmethod(lambda cls: False))
    db = initialize_database()
    world = FakeWorld()
    yield SimpleNamespace(db=db, repo=ImageRepository(db), world=world, clock=FakeClock(),
                          detector=FakeDetector(world), embedder=FakeEmbedder(world))
    db.close()


def add_photo(env, name, size, seed, faces):
    env.world.add(size, faces)
    return store_image(env.repo, name, png_bytes(photo_like(size[0], size[1], seed)))


def run(env, models, **kwargs):
    return run_analysis(AnalysisConfig(), detector=env.detector, embedder=env.embedder, now=env.clock,
                        log=lambda _m: None, attribute_models=models, **kwargs)


def query(sql, params=()):
    adb = initialize_analysis_database()
    try:
        return [dict(r) for r in adb.query_all(sql, params)]
    finally:
        adb.close()


def test_rejected_faces_get_no_attributes_and_gadget_is_not_face(env):
    add_photo(env, "good", (320, 240), 1, [FakeFace(GOOD_BOX, 0, score=0.95)])
    add_photo(env, "unsure", (310, 230), 2, [FakeFace(GOOD_BOX, 1, score=0.5)])
    add_photo(env, "gadget", (330, 250), 3, [FakeFace(GOOD_BOX, 2, score=GADGET_SCORE)])
    parsing, attr = FakeParsing(), FakeAttr()
    run(env, {"fake_attr": attr, "fake_parsing": parsing})
    # low_confidence — ни одна модель; «гаджет» — только разбор (ворота), дальше не пошёл
    assert sorted(parsing.calls) == [GADGET_SCORE, 0.95] and attr.calls == [0.95]
    faces = {round(f["det_score"], 2): f for f in query(
        "SELECT f.*, fp.person_id FROM faces f LEFT JOIN face_person fp USING (face_id)")}
    assert faces[GADGET_SCORE]["reject_reason"] == REASON_NOT_FACE
    assert faces[GADGET_SCORE]["person_id"] is None  # not_face в кластеры не идёт
    assert faces[0.5]["reject_reason"] == "low_confidence"
    assert faces[0.95]["reject_reason"] is None and faces[0.95]["person_id"] is not None
    rejected = [faces[GADGET_SCORE]["face_id"], faces[0.5]["face_id"]]
    preds = query("SELECT DISTINCT face_id FROM face_attribute_predictions WHERE model_name = 'fake_attr'")
    assert {p["face_id"] for p in preds} == {faces[0.95]["face_id"]}
    assert not query(f"SELECT * FROM review_flags WHERE status = 'open' AND face_id IN ({rejected[0]}, {rejected[1]})")


def test_probes_hook_gets_only_accepted_faces(env, monkeypatch):
    """Зонды (analysis/probes.py, другой модуль) вызываются после атрибутов — только на годных."""
    import sys
    import types

    calls = []
    fake = types.ModuleType("parser.analysis.probes")
    fake.predict_for_faces = lambda db, face_ids, **kw: calls.append((list(face_ids), sorted(kw)))
    monkeypatch.setitem(sys.modules, "parser.analysis.probes", fake)
    import parser.analysis as analysis_pkg
    monkeypatch.setattr(analysis_pkg, "probes", fake, raising=False)
    add_photo(env, "good", (320, 240), 1, [FakeFace(GOOD_BOX, 0, score=0.95)])
    add_photo(env, "gadget", (330, 250), 3, [FakeFace(GOOD_BOX, 2, score=GADGET_SCORE)])
    run(env, {"fake_attr": FakeAttr(), "fake_parsing": FakeParsing()})
    good = query("SELECT face_id FROM faces WHERE reject_reason IS NULL")
    assert sorted(fid for ids, _ in calls for fid in ids) == [g["face_id"] for g in good]
    assert all(kw == ["clip_model", "images", "log", "now"] for _, kw in calls)


def test_face_accepted_later_gets_attributes_and_new_model_only_on_accepted(env):
    add_photo(env, "good", (320, 240), 1, [FakeFace(GOOD_BOX, 0, score=0.95)])
    add_photo(env, "unsure", (310, 230), 2, [FakeFace(GOOD_BOX, 1, score=0.5)])
    run(env, {"fake_attr": FakeAttr()})
    adb = initialize_analysis_database()
    try:
        # новая версия модели — досчитать только там, где есть годные лица
        missing = mm.images_missing_models(adb, {"fake_attr": "2"})
        good_sha = adb.query_one("SELECT sha256 FROM faces WHERE det_score > 0.9")["sha256"]
        assert missing == [good_sha]
        # лицо было отбраковано без атрибутов (not_face), потом человек его вернул —
        # оно попадает в очередь атрибутов само
        adb.execute("UPDATE faces SET reject_reason = 'not_face' WHERE det_score > 0.9")
        adb.execute("DELETE FROM face_attribute_predictions")
        assert mm.images_missing_models(adb, {"fake_attr": "1"}) == []
        adb.execute("UPDATE faces SET reject_reason = NULL WHERE det_score > 0.9")
        assert mm.images_missing_models(adb, {"fake_attr": "1"}) == [good_sha]
    finally:
        adb.close()
    attr = FakeAttr()
    run(env, {"fake_attr": attr}, stages=("attributes",))
    assert attr.calls == [0.95]


def test_flags_of_rejected_faces_are_closed_and_never_opened(env):
    add_photo(env, "good", (320, 240), 1, [FakeFace(GOOD_BOX, 0, score=0.95)])
    run(env, {"fake_attr": FakeAttr()})
    adb = initialize_analysis_database()
    try:
        face_id = int(adb.query_one("SELECT face_id FROM faces")["face_id"])
        now = time.time()
        with adb.transaction():
            mm.sync_flags(adb, face_id=face_id, check="headwear",
                          flags=[FlagSpec("models_disagree", 0.9, "x"), FlagSpec("low_agreement", 0.4, "y")],
                          details={}, now=now)
        rows = {r["reason"]: r for r in adb.query_all("SELECT * FROM review_flags WHERE face_id = ?", (face_id,))}
        assert json.loads(rows["low_agreement"]["details_json"])["priority"] == "low"
        assert "priority" not in json.loads(rows["models_disagree"]["details_json"])
        adb.execute("UPDATE faces SET reject_reason = 'blurry' WHERE face_id = ?", (face_id,))
        finish_recompute(adb, now=now)
        closed = adb.query_all("SELECT status, resolved_by FROM review_flags WHERE face_id = ?", (face_id,))
        assert {(r["status"], r["resolved_by"]) for r in closed} == {("resolved", mm.RESOLVED_REJECTED)}
        with adb.transaction():
            assert mm.sync_flags(adb, face_id=face_id, check="headwear",
                                 flags=[FlagSpec("models_disagree", 0.9, "x")], details={}, now=now) == 0
        assert not adb.query_all("SELECT * FROM review_flags WHERE status = 'open'")
    finally:
        adb.close()


def test_refilter_stored_faces_by_saved_parsing(env):
    """База разобрана до фильтра: годное лицо, по сохранённому разбору — 1 % лица."""
    add_photo(env, "good", (320, 240), 1, [FakeFace(GOOD_BOX, 0, score=0.95)])
    run(env, {"fake_attr": FakeAttr()})
    adb = initialize_analysis_database()
    try:
        face_id = int(adb.query_one("SELECT face_id FROM faces")["face_id"])
        assert adb.query_one("SELECT person_id FROM face_person WHERE face_id = ?", (face_id,))
        with adb.transaction():
            mm.store_predictions(adb, face_id, "parsing_r18", "v", [Prediction.numeric("visible_pct", 1.0)], 1.0)
        pipeline = Pipeline(adb, AnalysisConfig(), JobQueue(adb), data_dir=".", log=lambda _m: None)
        assert pipeline.refilter_false_faces() == 1
        assert pipeline.refilter_false_faces() == 0  # повтор ничего не меняет
        face = adb.query_one("SELECT reject_reason FROM faces WHERE face_id = ?", (face_id,))
        assert face["reject_reason"] == REASON_NOT_FACE
        assert adb.query_one("SELECT person_id FROM face_person WHERE face_id = ?", (face_id,)) is None
    finally:
        adb.close()


def test_logo_with_lone_unsure_detector_is_not_a_face(env):
    """Лицо 54993 (D-098): логотип — «не фото», но его нашёл один детектор из трёх без уверенности.
    Это не лицо вовсе: и при разборе, и у старых строк (reject_reason = not_photo) при повторном проходе."""
    assert most_severe(REASON_NOT_PHOTO, REASON_NOT_FACE) == REASON_NOT_FACE
    assert most_severe(REASON_NOT_PHOTO, "low_confidence") == "low_confidence"
    add_photo(env, "good", (320, 240), 1, [FakeFace(GOOD_BOX, 0, score=0.95)])
    run(env, {"fake_attr": FakeAttr()})
    adb = initialize_analysis_database()
    try:
        face_id = int(adb.query_one("SELECT face_id FROM faces")["face_id"])
        adb.execute("UPDATE faces SET reject_reason = ?, detector = 'consensus', "
                    "detector_version = 'yunet+scrfd+mp_detector_full' WHERE face_id = ?", (REASON_NOT_PHOTO, face_id))
        adb.execute("DELETE FROM face_detections WHERE face_id = ?", (face_id,))
        adb.execute("INSERT INTO face_detections (sha256, face_id, model_name, model_version, x, y, w, h, score, "
                    "computed_at) SELECT sha256, face_id, 'mp_detector_full', 'v', x, y, w, h, 0.52, 0 FROM faces "
                    "WHERE face_id = ?", (face_id,))
        pipeline = Pipeline(adb, AnalysisConfig(), JobQueue(adb), data_dir=".", log=lambda _m: None)
        assert pipeline.refilter_false_faces() == 1
        assert adb.query_one("SELECT reject_reason FROM faces WHERE face_id = ?", (face_id,))["reject_reason"] \
            == REASON_NOT_FACE
        assert pipeline.refilter_false_faces() == 0
    finally:
        adb.close()


def test_false_face_rules():
    cfg = AnalysisConfig()
    assert false_face_reason(cfg, visible_pct=13.0) == REASON_NOT_FACE
    assert false_face_reason(cfg, visible_pct=93.0) is None
    # один детектор из трёх, без уверенности — не лицо; уверенный — лицо
    assert false_face_reason(cfg, found=1, detectors=3, best_score=0.81) == REASON_NOT_FACE
    assert false_face_reason(cfg, found=1, detectors=3, best_score=0.9) is None
    assert false_face_reason(cfg, found=1, detectors=1, best_score=0.75) is None  # профиль fast
    frontal = np.array([[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]], np.float32)
    assert not implausible_landmarks(frontal, 100)
    upside_down = np.array([[30, 80], [70, 80], [50, 60], [35, 40], [65, 40]], np.float32)
    # «вверх ногами» после поворота по линии глаз: глаза справа налево — нос выше глаз
    assert implausible_landmarks(np.array([[30, 40], [70, 40], [50, 30], [35, 80], [65, 80]], np.float32), 100)
    assert implausible_landmarks(np.array([[30, 40], [70, 40], [50, 60], [49, 80], [51, 80]], np.float32), 100)
    assert not implausible_landmarks(None, 100) and upside_down.shape == (5, 2)
    assert REASON_NOT_FACE in CLUSTER_EXCLUDED
    assert most_severe("low_confidence", REASON_NOT_FACE) == REASON_NOT_FACE


def det(x, y, w, h, score=0.9):
    return Detection(x=x, y=y, w=w, h=h, score=score)


def test_short_range_detector_miss_on_distant_face_is_not_a_flag():
    """BlazeFace ближнего плана не видит лицо в 10 % кадра — это не «детекторы расходятся»."""
    small = {"yunet": [det(100, 100, 50, 60)], "scrfd": [det(102, 101, 49, 60)], "mp_detector": []}
    faces = mm.consensus(small, image_size=(1000, 600))
    assert not [f for face in faces for f in face.flags]
    # без размера кадра — по-старому (промах — флаг)
    assert {f.reason for face in mm.consensus(small) for f in face.flags} == {
        "detectors_disagree", "face_count_mismatch"}
    big = {"yunet": [det(100, 100, 200, 240)], "scrfd": [det(102, 101, 198, 240)], "mp_detector": []}
    reasons = {f.reason for face in mm.consensus(big, image_size=(1000, 600)) for f in face.flags}
    assert reasons == {"detectors_disagree", "face_count_mismatch"}


def test_binary_attributes_calibrate_from_25_labels():
    assert min_labels_for("eyes") == 25 and min_labels_for("piercing_visible") == 25
    assert min_labels_for("facial_hair") == 50 and min_labels_for("age_estimate") == 50
    assert min_labels_for("eyes", 10) == 10
    assert mm.REVIEW_MIN_SEVERITY == 0.6


def test_old_detection_flags_are_rechecked_on_stored_boxes(tmp_path):
    """Флаги детекции, поставленные до правила «ближний план», закрываются без новой детекции."""
    from parser.analysis_db import initialize_analysis_database

    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    try:
        with db.transaction():
            db.execute("INSERT INTO analysis_images (sha256, width, height, status) VALUES ('s', 1000, 600, 'done')")
            for fid, (h, reject) in enumerate([(60, None), (240, None), (55, "too_small")], start=1):
                db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, created_at, reject_reason) "
                           "VALUES (?, 's', 100, 100, ?, ?, 0.9, 0, ?)", (fid, h, h, reject))
                for model in ("yunet", "scrfd"):
                    db.execute("INSERT INTO face_detections (sha256, face_id, model_name, model_version, x, y, w, h, "
                               "score, computed_at) VALUES ('s', ?, ?, 'v', 100, 100, ?, ?, 0.9, 0)", (fid, model, h, h))
            # 1 — мелкое лицо (10 % кадра): промах mp_detector не в счёт; 2 — крупное: флаг остаётся
            for fid, h in ((1, 60), (2, 240)):
                db.execute("INSERT INTO review_flags (face_id, attribute_or_check, reason, severity, details_json, "
                           "status, created_at) VALUES (?, 'face_detection', 'detectors_disagree', 0.9, ?, 'open', 0)",
                           (fid, json.dumps({"text": "yunet: лицо 0.90, scrfd: лицо 0.90; mp_detector: лица нет",
                                             "models": {"yunet": {"score": 0.9, "box": [100, 100, h, h]}}})))
            db.execute("INSERT INTO review_flags (face_id, attribute_or_check, reason, severity, details_json, status, "
                       "created_at) VALUES (1, 'face_detection', 'face_count_mismatch', 0.6, ?, 'open', 0)",
                       (json.dumps({"text": "yunet: 3 лиц(а), scrfd: 3 лиц(а), mp_detector: 1 лиц(а)"}),))
        # годные: мелкое (промах прощён) и крупное (mp его нашёл бы) — mp не нашёл крупное → расхождение
        assert mm.recheck_detection_flags(db, now=1.0) == 1
        left = {(r["face_id"], r["reason"]) for r in db.query_all(
            "SELECT face_id, reason FROM review_flags WHERE status = 'open'")}
        assert left == {(2, "detectors_disagree"), (1, "face_count_mismatch")}
        assert mm.recheck_detection_flags(db, now=2.0) == 0
    finally:
        db.close()


def test_analysis_run_rechecks_old_detection_flags(env):
    """Перепроверка старых флагов при запуске анализа: время — число (раньше падало на самой функции)."""
    add_photo(env, "good", (320, 240), 1, [FakeFace(GOOD_BOX, 0, score=0.95)])
    run(env, {"fake_attr": FakeAttr()})
    adb = initialize_analysis_database()
    with adb.transaction():
        adb.execute("INSERT INTO analysis_images (sha256, width, height, status) VALUES ('old', 1000, 600, 'done')")
        adb.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, created_at) "
                    "VALUES (900, 'old', 100, 100, 60, 60, 0.9, 0)")
        for model in ("yunet", "scrfd"):
            adb.execute("INSERT INTO face_detections (sha256, face_id, model_name, model_version, x, y, w, h, score, "
                        "computed_at) VALUES ('old', 900, ?, 'v', 100, 100, 60, 60, 0.9, 0)", (model,))
        adb.execute("INSERT INTO review_flags (face_id, attribute_or_check, reason, severity, details_json, status, "
                    "created_at) VALUES (900, 'face_detection', 'detectors_disagree', 0.9, ?, 'open', 0)",
                    (json.dumps({"text": "yunet: лицо 0.90, scrfd: лицо 0.90; mp_detector: лица нет"}),))
    adb.close()
    run(env, {"fake_attr": FakeAttr()})
    [flag] = query("SELECT status, resolved_at FROM review_flags WHERE face_id = 900")
    assert flag["status"] == "resolved" and isinstance(flag["resolved_at"], float)
