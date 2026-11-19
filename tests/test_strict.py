"""Строгий отбор (D-057): размер лица, «как на паспорт», «живое лицо», ручное решение по отсеянному."""

from __future__ import annotations

import dataclasses
import json
import os

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from analysis_fakes import FakeFace  # noqa: E402
from parser.analysis import passport, strict  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.detectors import Detection  # noqa: E402
from parser.analysis.pipeline import relevance_reason  # noqa: E402
from parser.analysis.quality import (REASON_MANUAL_REJECTED, REASON_NOT_LIVE, REASON_PASSPORT,  # noqa: E402
                                     REASON_TOO_SMALL, size_reason)
from parser.analysis.zoo import icao  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from test_analysis_pipeline import add_photo, faces_of, run  # noqa: E402
from test_analysis_pipeline import env as env  # noqa: E402,F401  (фикстура конвейера)

STRICT = AnalysisConfig(min_face_height_px=400)


def det(h: float, w: float | None = None, score: float = 0.95) -> Detection:
    return Detection(x=10.0, y=10.0, w=w or h * 0.78, h=h, score=score)


# --- размер ------------------------------------------------------------------------------------


def test_size_rule_is_on_by_default_400():
    import parser.analysis.config as config_module

    assert config_module.MIN_FACE_FRAME_PX == 0  # в тестах выключено conftest-ом
    source = open(config_module.__file__, encoding="utf-8").read()
    # владелец (D-084): по умолчанию кадр лица от 400 px по высоте; высота самого лица — не отбор, фильтр
    assert "MIN_FACE_FRAME_PX = 400" in source
    assert "MIN_FACE_HEIGHT_PX = 0" in source


FRAME = AnalysisConfig(min_face_frame_px=400, min_face_height_px=0)


def test_frame_height_is_crop_frame_height():
    from parser.analysis.folders import frame_height

    # рамка 300 px: запас 40 % (по 20 % сверху и снизу), край не дальше 30 % лица, 3:4 → 437 px
    assert frame_height({"x": 10, "y": 10, "w": 234, "h": 300}, FRAME) == pytest.approx(437, abs=1)
    # широкая рамка другого детектора раздвигает кадр (но не дальше 30 % лица)
    wide = {"x": 10, "y": 10, "w": 234, "h": 300, "boxes": [("yunet", 0, -20, 260, 360)]}
    assert frame_height(wide, FRAME) > frame_height({"x": 10, "y": 10, "w": 234, "h": 300}, FRAME)
    assert frame_height(wide, FRAME) <= 300 * 1.6 / 0.75 + 1


def test_size_reason_uses_frame_height():
    # кадр — решает он; высота самого лица (0 — выключена) не мешает
    assert size_reason(FRAME, det(300), 2000, 2000) is None  # кадр ≈ 437 px
    assert size_reason(FRAME, det(250), 2000, 2000) == REASON_TOO_SMALL  # кадр ≈ 364 px
    assert size_reason(FRAME, dataclasses.replace(det(300), frame_height_px=399.0), 2000, 2000) == REASON_TOO_SMALL
    assert size_reason(FRAME, dataclasses.replace(det(300), face_height_px=200.0), 2000, 2000) is None
    assert size_reason(AnalysisConfig(min_face_frame_px=0, min_face_height_px=0), det(120), 1000, 1000) is None


def test_refilter_stores_frame_height_and_applies_threshold(tmp_path):
    from parser.analysis.jobs import JobQueue

    db, fid = _db_with_face(tmp_path, None, h=250.0)
    try:
        out = strict.refilter(db, FRAME, JobQueue(db), 5.0)
        row = db.query_one("SELECT frame_height_px, reject_reason FROM faces WHERE face_id = ?", (fid,))
        assert row["frame_height_px"] == pytest.approx(200 * 1.4 / 0.75, abs=1)  # ширина 200 → кадр 3:4 and row["reject_reason"] == REASON_TOO_SMALL
        assert out["too_small"] == 1 and out["frames"] == 1
        # порог ниже — лицо вернулось; высота кадра уже в базе — не пишется снова
        out = strict.refilter(db, AnalysisConfig(min_face_frame_px=300, min_face_height_px=0), JobQueue(db), 6.0)
        assert out["returned"] == 1 and out["frames"] == 0
        assert db.query_one("SELECT reject_reason FROM faces WHERE face_id = ?", (fid,))["reject_reason"] is None
    finally:
        db.close()


def test_size_reason_uses_measured_face_height():
    from parser.analysis.face_height import BOX_FACTOR

    # измерена (линия волос — подбородок, D-078): решает она, не рамка
    assert size_reason(STRICT, dataclasses.replace(det(300), face_height_px=399.0), 2000, 2000) == REASON_TOO_SMALL
    assert size_reason(STRICT, dataclasses.replace(det(380), face_height_px=400.0), 2000, 2000) is None
    # не измерена — рамка × поправка (рамка идёт от подбородка почти до линии волос)
    assert size_reason(STRICT, det(400 / BOX_FACTOR - 1), 2000, 2000) == REASON_TOO_SMALL
    assert size_reason(STRICT, det(400 / BOX_FACTOR + 0.5), 2000, 2000) is None
    # шире, чем выше, — всё равно мерится высота
    assert size_reason(STRICT, dataclasses.replace(det(390, w=500), face_height_px=390.0), 2000, 2000) \
        == REASON_TOO_SMALL
    assert size_reason(AnalysisConfig(min_face_height_px=0), det(120), 1000, 1000) is None


def test_relevance_reason_rejects_small_face_at_detection():
    bgr = np.random.default_rng(0).integers(0, 255, (1200, 1200, 3), dtype=np.uint8)  # «фото»: шум, не заливка
    assert relevance_reason(STRICT, det(300), bgr) == REASON_TOO_SMALL
    assert relevance_reason(STRICT, det(450), bgr) is None
    assert relevance_reason(STRICT, dataclasses.replace(det(450), face_height_px=350.0), bgr) == REASON_TOO_SMALL


# --- паспорт ----------------------------------------------------------------------------------------


def test_passport_hard_and_soft_violations():
    clean = passport.FaceInputs(numbers={"eye_openness": 0.9, "mouth_openness": 0.02, "icao_dark": 0.0,
                                         "icao_bright": 0.0, "icao_illumination": 85.0, "icao_luminance": 50.0})
    assert passport.assess(clean).compliant and not passport.assess(clean).violations
    closed = passport.FaceInputs(numbers={"eye_openness": 0.2})
    assert [v.code for v in passport.assess(closed).hard] == ["eyes_closed"]
    smile = passport.FaceInputs(attributes={"expression": ("smile", 0.9), "glasses": ("eyeglasses", 0.9)},
                                numbers={"eye_openness": 0.9})
    verdict = passport.assess(smile)
    assert verdict.compliant and {v.code for v in verdict.warnings} == {"smile", "eyeglasses"}
    scream = passport.FaceInputs(numbers={"mouth_openness": 0.7})
    assert [v.code for v in passport.assess(scream).hard] == ["mouth_wide_open"]
    dark = passport.FaceInputs(numbers={"icao_dark": 45.0, "icao_illumination": 10.0})
    assert {v.code for v in passport.assess(dark).hard} == {"too_dark", "side_light"}
    shades = passport.FaceInputs(attributes={"glasses": ("sunglasses", 0.8), "face_mask": ("medical_mask", 0.9)})
    assert {v.code for v in passport.assess(shades).hard} == {"sunglasses", "face_mask"}
    assert not passport.assess(passport.FaceInputs()).assessed


def _aligned(value: int = 150) -> np.ndarray:
    img = np.full((616, 616, 3), value, np.uint8)
    cv2.ellipse(img, (308, 345), (98, 118), 0, 0, 360, (120, 150, 190), -1)  # «кожа» в эллипсе лица
    return img


def test_icao_measures_on_synthetic_faces():
    even = icao.measure(_aligned())
    assert even["icao_illumination"] > 95 and even["icao_dark"] == 0 and even["icao_bright"] == 0
    assert even["icao_colour"] == 100.0  # BGR (120,150,190): a*, b* в диапазоне кожи
    assert even["icao_background"] > 95  # однотонный фон
    side = _aligned().astype(np.float32)
    side[:, :308] *= 0.15
    side = icao.measure(side.astype(np.uint8))
    assert side["icao_illumination"] < passport.ILLUMINATION_HARD
    dark = icao.measure((_aligned() * 0.1).astype(np.uint8))
    assert dark["icao_dark"] > passport.DARK_HARD
    gray = cv2.cvtColor(cv2.cvtColor(_aligned(), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert icao.measure(gray)["icao_colour"] < passport.COLOUR_WARN  # ч/б — неестественный цвет кожи
    noisy = np.random.default_rng(1).integers(0, 255, (616, 616, 3), dtype=np.uint8)  # пёстрый фон
    cv2.ellipse(noisy, (308, 345), (98, 118), 0, 0, 360, (120, 150, 190), -1)
    assert icao.measure(noisy)["icao_background"] < passport.BACKGROUND_WARN


# --- ручное решение --------------------------------------------------------------------------------


def test_final_reason():
    assert strict.final_reason(REASON_TOO_SMALL, strict.ACCEPT) is None
    assert strict.final_reason("duplicate", strict.ACCEPT) == "duplicate"
    assert strict.final_reason(None, strict.REJECT) == REASON_MANUAL_REJECTED
    assert strict.final_reason(REASON_PASSPORT, strict.REJECT) == REASON_PASSPORT
    assert strict.final_reason(REASON_NOT_LIVE, None) == REASON_NOT_LIVE


def _db_with_face(tmp_path, reason=None, h=300.0):
    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    db.execute("INSERT INTO analysis_images (sha256, path, width, height, status) VALUES ('s', 'p', 1000, 1000, 'done')")
    db.execute("INSERT INTO faces (sha256, x, y, w, h, det_score, detector, reject_reason, created_at) "
               "VALUES ('s', 10, 10, ?, ?, 0.95, 'consensus', ?, 1)", (h * 0.8, h, reason))
    return db, int(db.query_one("SELECT face_id FROM faces")["face_id"])


def test_selection_accept_reject_and_undo(tmp_path):
    db, fid = _db_with_face(tmp_path, REASON_TOO_SMALL)
    try:
        out = strict.set_selection(db, fid, strict.ACCEPT, reviewer="t", now=10.0)
        assert out["reject_reason"] is None and strict.manual_selection(db, fid) == strict.ACCEPT
        jobs = {r["stage"] for r in db.query_all("SELECT stage FROM analysis_jobs WHERE status = 'pending'")}
        assert {"attributes", "pose", "quality"} <= jobs  # моделей у лица не было — досчитать
        out = strict.set_selection(db, fid, None, reviewer="t", now=11.0)
        assert out["reject_reason"] == REASON_TOO_SMALL  # снятое «всё же годное» возвращает отказ
        db.execute("UPDATE faces SET reject_reason = NULL WHERE face_id = ?", (fid,))
        assert strict.set_selection(db, fid, strict.REJECT, reviewer="t", now=12.0)["reject_reason"] \
            == REASON_MANUAL_REJECTED
        assert strict.set_selection(db, fid, None, reviewer="t", now=13.0)["reject_reason"] is None
        history = db.query_all("SELECT value, superseded_by FROM manual_labels WHERE attribute = 'selection' ORDER BY id")
        assert len(history) == 4 and sum(r["superseded_by"] is None for r in history) == 1
        db.execute("UPDATE faces SET reject_reason = 'duplicate' WHERE face_id = ?", (fid,))
        with pytest.raises(ValueError):
            strict.set_selection(db, fid, strict.ACCEPT, reviewer="t", now=14.0)
    finally:
        db.close()


def test_refilter_applies_new_size_threshold(tmp_path):
    from parser.analysis.jobs import JobQueue

    db, fid = _db_with_face(tmp_path, None, h=300.0)
    try:
        queue = JobQueue(db)
        assert strict.refilter(db, STRICT, queue, 5.0)["too_small"] == 1
        assert db.query_one("SELECT reject_reason FROM faces")["reject_reason"] == REASON_TOO_SMALL
        assert strict.refilter(db, STRICT, queue, 6.0) == {"too_small": 0, "returned": 0, "requeued": 0, "frames": 0}
        lower = AnalysisConfig(min_face_height_px=200)
        assert strict.refilter(db, lower, queue, 7.0)["returned"] == 1
        assert db.query_one("SELECT reject_reason FROM faces")["reject_reason"] is None
        # ручное решение refilter не трогает
        strict.set_selection(db, fid, strict.ACCEPT, reviewer="t", now=8.0)
        assert strict.refilter(db, STRICT, queue, 9.0)["too_small"] == 0
    finally:
        db.close()


def test_not_live_score_and_strict_reasons(tmp_path):
    db, fid = _db_with_face(tmp_path, None, h=500.0)
    try:
        for model, real in (("clip_b16", 0.2), ("clip_b32", 0.4)):
            db.execute("INSERT INTO face_attribute_predictions (face_id, attribute, value, raw_scores_json, model_name, "
                       "model_version, computed_at) VALUES (?, 'face_realness', 'drawing', ?, ?, 'v', 1)",
                       (fid, json.dumps({"real": real, "drawing": 1 - real}), model))
        assert strict.not_live_score(db, fid) == pytest.approx(0.7)
        assert strict.strict_reasons(db, fid, AnalysisConfig()) == REASON_NOT_LIVE
        assert strict.strict_reasons(db, fid, AnalysisConfig(not_live_min=0.8)) is None
        db.execute("INSERT INTO face_attribute_predictions (face_id, attribute, value_num, model_name, model_version, "
                   "computed_at) VALUES (?, 'eye_openness', 0.1, 'mp_landmarker', 'v', 2)", (fid,))
        cfg = AnalysisConfig(not_live_min=2.0)
        assert strict.strict_reasons(db, fid, cfg) == REASON_PASSPORT
        assert strict.strict_reasons(db, fid, dataclasses.replace(cfg, passport_filter=False)) is None
    finally:
        db.close()


# --- весь конвейер: порог, ручное «всё же годное», пересчёт ------------------------------------------------


def test_pipeline_size_rule_and_manual_accept(env):  # noqa: F811
    photo = add_photo(env, "big", (400, 300), 2, [FakeFace((0.3, 0.2, 0.4, 0.55), 0)])  # лицо 165 px
    run(env, AnalysisConfig(min_face_height_px=200))
    face = faces_of(photo.sha256)[0]
    assert face["reject_reason"] == REASON_TOO_SMALL
    adb = initialize_analysis_database()
    try:
        strict.set_selection(adb, int(face["face_id"]), strict.ACCEPT, reviewer="t", now=env.clock())
    finally:
        adb.close()
    run(env, AnalysisConfig(min_face_height_px=200))
    assert faces_of(photo.sha256)[0]["reject_reason"] is None  # анализ ручное решение не перетёр
    adb = initialize_analysis_database()
    try:
        strict.set_selection(adb, int(face["face_id"]), None, reviewer="t", now=env.clock())
    finally:
        adb.close()
    run(env, AnalysisConfig(min_face_height_px=200))
    assert faces_of(photo.sha256)[0]["reject_reason"] == REASON_TOO_SMALL
    run(env, AnalysisConfig(min_face_height_px=100))  # порог ниже — лицо возвращается само
    assert faces_of(photo.sha256)[0]["reject_reason"] is None


def test_search_why_and_filters(env):  # noqa: F811
    from parser.analysis.search import Query, search

    photo = add_photo(env, "big", (400, 300), 2, [FakeFace((0.3, 0.2, 0.4, 0.55), 0)])
    cfg = AnalysisConfig(min_face_height_px=200)
    run(env, cfg)
    adb = initialize_analysis_database()
    try:
        res = search(adb, Query(status="rejected"), cfg)
        item = next(it for it in res["items"] if it["sha256"] == photo.sha256)
        # рамка 165 px, точек нет (синтетика) — высота по рамке × 1,05 = 173 px
        assert "173 px по высоте, нужно от 200" in item["why"]
        assert item["size_px"] == pytest.approx(165 * 1.05, abs=1)
        assert res["settings"]["min_face_height_px"] == 200
        assert search(adb, Query(status="rejected", review="unreviewed"), cfg)["total"] == res["total"]
        strict.set_selection(adb, int(item["face_id"]), strict.REJECT, reviewer="t", now=1.0)
        got = search(adb, Query(status="rejected", review="reject"), cfg)["items"]
        assert [it["face_id"] for it in got] == [item["face_id"]] and got[0]["why"].startswith("вы подтвердили отказ")
        assert search(adb, Query(status="all", min_size=180), cfg)["total"] == 0
        assert search(adb, Query(status="all", min_size=170), cfg)["total"] == 1
    finally:
        adb.close()


def test_static_strict_js_is_served():
    from parser.dashboard import server

    static = os.path.join(os.path.dirname(server.__file__), "static")
    assert os.path.isfile(os.path.join(static, "strict.js"))
    html = open(os.path.join(static, "review.html"), encoding="utf-8").read()
    assert '<script src="/static/strict.js"></script>' in html


def test_center_shadow_and_coloured_light():
    """D-083: глазницы/нос/рот темнее лба и щёк при неровном свете; цветной свет; два цвета света."""
    even = icao.measure(_aligned())
    assert even["icao_center_shadow"] > 97 and even["icao_colour_split"] < 1
    img = _aligned()
    for mask in icao.SHADOW_CENTER.values():  # тени под глазами, у носа и рта
        img[mask] = (img[mask] * 0.45).astype(np.uint8)
    shaded = icao.measure(img)
    assert shaded["icao_center_shadow"] < 60
    split = _aligned()
    split[icao.SHADOW_REF["cheek_l"]] = (60, 60, 230)  # красный свет слева
    assert icao.measure(split)["icao_colour_split"] > 30

    def verdict(**n):
        return {v.code for v in passport.assess(passport.FaceInputs(numbers=n)).hard}

    assert "center_shadow" in verdict(icao_center_shadow=70.0, icao_illumination=50.0)
    assert "center_shadow" not in verdict(icao_center_shadow=70.0, icao_illumination=80.0)  # верхний свет, ровно
    assert "coloured_light" in verdict(icao_colour=0.0)
    assert "two_colour_light" in verdict(icao_colour_split=50.0, icao_illumination=30.0)
    warn = passport.assess(passport.FaceInputs(numbers={"icao_center_shadow": 80.0, "icao_illumination": 90.0}))
    assert warn.compliant and {v.code for v in warn.warnings} == {"center_shadow_warn"}


def test_teeth_from_mouth_pixels():
    """D-083: светлое и бесцветное внутри рта — зубы; тёмная внутренность — нет; рот закрыт — нет."""
    from parser.analysis.zoo import teeth

    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = (120, 150, 190)
    lips = np.zeros((200, 200), bool)
    lips[90:110, 60:140] = True
    inner = np.zeros((200, 200), bool)
    inner[96:104, 70:130] = True
    lips &= ~inner
    img[lips] = (90, 80, 170)  # губы: красные
    img[inner] = (235, 235, 235)  # зубы: светлые, без цвета
    share = teeth.teeth_share(img, inner, lips, 80.0)
    assert share > 0.05 and teeth.prediction(share).value == "visible"
    img[inner] = (40, 30, 70)  # открытый рот без зубов: тёмный
    assert teeth.prediction(teeth.teeth_share(img, inner, lips, 80.0)).value == "hidden"
    assert teeth.teeth_share(img, np.zeros_like(inner), lips, 80.0) == 0.0
    assert teeth.teeth_share(img, inner, lips, 10.0) is None  # рот мельче 18 px
    big = passport.FaceInputs(attributes={"expression": ("smile", 0.9), "teeth": ("visible", 0.9)})
    assert {v.code for v in passport.assess(big).warnings} == {"smile"}
    assert "зубы" in passport.assess(big).warnings[0].text
