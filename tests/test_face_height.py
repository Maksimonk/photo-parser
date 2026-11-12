"""D-078: высота лица (линия волос — подбородок), порог 400 px, автоудаление фото без лиц, инвариант групп дублей."""

from __future__ import annotations

import json
import math
import os
import sqlite3

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from analysis_fakes import FakeFace, store_image  # noqa: E402
from parser import config  # noqa: E402
from parser.analysis import face_groups, face_height, photo_base  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from test_analysis_pipeline import GOOD_BOX, add_photo, faces_of, query, run  # noqa: E402
from test_analysis_pipeline import env as env  # noqa: E402,F401  (фикстура конвейера)

SEED = os.path.join(os.path.dirname(__file__), "..", "test_samples", "input", "seed")


# --- геометрия ----------------------------------------------------------------------------------------


def _mesh(top, chin) -> np.ndarray:
    pts = np.zeros((478, 3))
    pts[face_height.TOP], pts[face_height.CHIN] = top, chin
    return pts


def test_height_along_face_axis_with_tilt_and_nod():
    straight = face_height.from_mesh(_mesh((100, 50, 0), (100, 450, 0)))
    assert straight == pytest.approx(400 * face_height.HAIRLINE_FACTOR)
    a = math.radians(30)  # голова наклонена набок: та же длина вдоль оси лица, не по вертикали кадра
    tilted = face_height.from_mesh(_mesh((100 + 400 * math.sin(a), 450 - 400 * math.cos(a), 0), (100, 450, 0)))
    assert tilted == pytest.approx(straight)
    b = math.radians(25)  # кивок: проекция в кадре короче, глубина (z) возвращает длину
    nod = face_height.from_mesh(_mesh((100, 450 - 400 * math.cos(b), -400 * math.sin(b)), (100, 450, 0)))
    assert nod == pytest.approx(straight)
    assert face_height.from_box(300) == pytest.approx(300 * face_height.BOX_FACTOR)
    assert face_height.size_of(None, 200) == pytest.approx(200 * face_height.BOX_FACTOR)
    assert face_height.size_of(412.0, 200) == 412.0
    assert face_height.plausible(460.0, 400.0) and not face_height.plausible(1500.0, 400.0)


def test_meter_on_real_portrait_and_rotated_copy():
    from parser.analysis import models
    from parser.analysis.detectors import YuNetDetector

    lacking = [w for w in ("mp_landmarker", "yunet") if not models.is_available(w)]
    if lacking:
        pytest.skip(f"нет весов {', '.join(lacking)}: python -m scraper models download")
    pytest.importorskip("mediapipe")
    meter = face_height.Meter.create()
    assert meter is not None
    yunet = YuNetDetector(models.model_path("yunet"))
    img = cv2.imread(os.path.join(SEED, "01_frontal.jpg"))
    det = max(yunet.detect(img), key=lambda d: d.score)
    height, src = meter.measure(img, (det.x, det.y, det.w, det.h))
    assert src == face_height.SRC_MESH
    assert 0.9 * det.h < height < 1.3 * det.h  # линия волос — чуть выше верха рамки
    # тот же снимок, повёрнутый на 20°: высота вдоль оси лица почти та же
    h_img, w_img = img.shape[:2]
    rot = cv2.warpAffine(img, cv2.getRotationMatrix2D((w_img / 2, h_img / 2), 20, 1.0), (w_img, h_img))
    det_r = max(yunet.detect(rot), key=lambda d: d.score)
    height_r, src_r = meter.measure(rot, (det_r.x, det_r.y, det_r.w, det_r.h))
    assert src_r == face_height.SRC_MESH and height_r == pytest.approx(height, rel=0.06)
    # точек нет (не лицо) — по рамке
    noise = np.random.default_rng(0).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    assert meter.measure(noise, (100, 100, 150, 180)) == (pytest.approx(180 * face_height.BOX_FACTOR), "box")


# --- конвейер: замер на поиске лиц, порог, пересчёт старых лиц --------------------------------------


class FakeMeter:
    """Высота = рамка × 3 (на синтетике MediaPipe лиц не находит)."""

    def __init__(self):
        self.calls = 0

    def measure(self, bgr, box):
        self.calls += 1
        return float(box[3]) * 3.0, face_height.SRC_MESH


def test_pipeline_measures_height_and_rejects_small_faces(env):  # noqa: F811
    from parser.analysis.search import Query, search

    big = add_photo(env, "big", (400, 300), 2, [FakeFace((0.3, 0.2, 0.4, 0.55), 0)])  # рамка 165 → 495 px
    small = add_photo(env, "small", (320, 240), 1, [FakeFace(GOOD_BOX, 1)])  # рамка 96 → 288 px
    cfg = AnalysisConfig(min_face_height_px=400)
    run(env, cfg, height_meter=FakeMeter())
    [b], [s] = faces_of(big.sha256), faces_of(small.sha256)
    assert b["face_height_px"] == pytest.approx(495, abs=1) and b["face_height_src"] == "mesh"
    assert b["reject_reason"] is None and s["reject_reason"] == "too_small"
    adb = initialize_analysis_database()
    try:
        res = search(adb, Query(status="rejected"), cfg)
        item = next(it for it in res["items"] if it["face_id"] == s["face_id"])
        assert item["why"] == "мелкое лицо: 288 px по высоте, нужно от 400 px"
        assert item["size_px"] == pytest.approx(288, abs=1)
        assert search(adb, Query(status="all", min_size=400), cfg)["total"] == 1
    finally:
        adb.close()


def test_old_faces_are_measured_and_refiltered_without_manual_steps(env):  # noqa: F811
    photo = add_photo(env, "big", (400, 300), 2, [FakeFace((0.3, 0.2, 0.4, 0.55), 0)])
    run(env, AnalysisConfig(min_face_height_px=0))  # как до D-078: без замера, без порога
    [face] = faces_of(photo.sha256)
    assert face["face_height_px"] is None and face["reject_reason"] is None
    meter = FakeMeter()
    meter.measure = lambda bgr, box: (350.0, "mesh")  # по точкам лицо мельче 400 px
    run(env, AnalysisConfig(min_face_height_px=400), height_meter=meter)
    [face] = faces_of(photo.sha256)
    assert face["face_height_px"] == 350.0 and face["reject_reason"] == "too_small" and face["person_id"] is None
    run(env, AnalysisConfig(min_face_height_px=300), height_meter=meter)  # порог ниже — вернулось само
    assert faces_of(photo.sha256)[0]["reject_reason"] is None


# --- инвариант групп «Дубли лиц» ----------------------------------------------------------------------


def test_every_group_has_visible_best_face_after_size_threshold(env):  # noqa: F811
    """Человек на трёх фото; порог 400 px убирает один кадр, затем ещё один — группа не пустеет и не врёт."""
    photos = [add_photo(env, f"p{i}", size, i + 20, [FakeFace((0.3, 0.2, 0.4, 0.55), 7)])
              for i, size in enumerate(((400, 300), (480, 360), (560, 420)))]
    run(env, AnalysisConfig(min_face_height_px=0))
    adb = initialize_analysis_database()
    try:
        [g] = adb.query_all("SELECT * FROM face_dup_groups")
        assert g["size"] == 3 and face_groups.problems(adb, config.data_dir()) == []
    finally:
        adb.close()
    # по высоте: 165×3 = 495 (годно), 198×3 = 594, 231×3 = 693; порог 600 — годно одно лицо
    run(env, AnalysisConfig(min_face_height_px=600), height_meter=FakeMeter())
    adb = initialize_analysis_database()
    try:
        assert face_groups.problems(adb, config.data_dir()) == []
        assert adb.query_all("SELECT * FROM face_dup_groups") == []  # один кадр — не группа
        page = face_groups.people_groups(adb)
        assert page["items"] == []
    finally:
        adb.close()
    reasons = [f["reject_reason"] for p in photos for f in faces_of(p.sha256)]
    assert reasons[:2] == ["too_small", "too_small"] and reasons[2] != "too_small"  # 693 px — не мелкое


def _person_db(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    db.execute("INSERT INTO analysis_images (sha256, path, width, height, status) VALUES ('s', 'p', 1000, 1000, 'done')")
    db.execute("INSERT INTO persons (person_id, n_faces, created_at) VALUES (1, 3, 0)")
    for fid, total in ((1, 0.5), (2, 0.4), (3, 0.9)):
        db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, detector, created_at) "
                   "VALUES (?, 's', 0, 0, 300, 400, 0.9, 'consensus', 0)", (fid,))
        db.execute("INSERT INTO face_person (face_id, person_id, similarity) VALUES (?, 1, 0.9)", (fid,))
        db.execute("INSERT INTO face_quality (face_id, total, sharpness, inter_eye_px) VALUES (?, ?, 80, 120)",
                   (fid, total))
    return db


def test_best_shot_is_the_face_kept_by_human_not_a_hidden_newcomer(tmp_path):
    """Человек оставил кадр 1 и убрал 2; кадр 3 (лучше по баллу) пришёл позже и скрыт правилом «одно лицо».
    Раньше ★ «лучший» стояла на скрытом кадре 3 (группа 5 копии базы)."""
    from parser.analysis.cluster import update_best_shots

    db = _person_db(tmp_path)
    try:
        face_groups._write(db, 1, keep=[1], drop=[2], source="manual", reviewer="M", now=1.0)
        update_best_shots(db, 2.0)
        face_groups.rebuild(db, now=3.0, one_per_person=True)
        update_best_shots(db, 4.0)
        face_groups.rebuild(db, now=5.0, one_per_person=True)
        hidden = {int(r["face_id"]) for r in db.query_all("SELECT face_id FROM excluded_faces")}
        assert hidden == {2, 3}
        assert db.query_one("SELECT best_face_id FROM persons")["best_face_id"] == 1
        assert face_groups.problems(db) == []
        [item] = face_groups.people_groups(db)["items"]
        assert item["best_visible"] and item["faces"][0]["face_id"] == 1 and item["faces"][0]["is_best"]
    finally:
        db.close()


def test_problems_reports_hidden_or_missing_best(tmp_path):
    from parser.analysis.cluster import update_best_shots

    db = _person_db(tmp_path)
    try:
        update_best_shots(db, 1.0)
        face_groups.rebuild(db, now=2.0)
        assert face_groups.problems(db) == []
        assert {p["problem"] for p in face_groups.problems(db, str(tmp_path))} == {"файла снимка лучшего кадра нет"}
        db.execute("DELETE FROM face_person WHERE face_id = 3")  # лучший кадр ушёл из человека
        got = {p["problem"] for p in face_groups.problems(db)}
        assert got == {"кадры ушли из человека"}
    finally:
        db.close()


# --- автоудаление фото без лиц -----------------------------------------------------------------------


def test_auto_delete_no_face_after_analysis_and_restore(env):  # noqa: F811
    from parser.analysis import completeness
    from parser.locks import ProcessLock

    face = add_photo(env, "face", (400, 300), 2, [FakeFace((0.3, 0.2, 0.4, 0.55), 0)])
    empty = add_photo(env, "empty", (330, 250), 3, [])
    small = add_photo(env, "smallface", (360, 270), 4, [FakeFace(GOOD_BOX, 1)])  # лицо есть, но мелкое
    cfg = AnalysisConfig(min_face_height_px=400, auto_delete_no_face=True)
    data = config.data_dir()
    # идёт сбор — удаление откладывается, файлы на месте
    with ProcessLock(config.collector_lock_path(), purpose="collector"):
        summary = run(env, cfg, height_meter=FakeMeter())
    assert summary["no_face_deleted"] == {"deferred": 1, "deleted": 0, "photos": 0, "files": 0}
    assert os.path.isfile(os.path.join(data, empty.path))
    adb = initialize_analysis_database()
    try:
        item = completeness.audit(adb, cfg, collector_path=config.db_path()).get("no_face_delete")
        assert item is not None and item.count == 1
    finally:
        adb.close()
    summary = run(env, cfg, height_meter=FakeMeter())
    res = summary["no_face_deleted"]
    assert res["photos"] == 1 and res["files"] == 1 and res["quarantine"].endswith("-no-face")
    assert not os.path.isfile(os.path.join(data, empty.path))
    assert os.path.isfile(os.path.join(res["quarantine"], empty.path))
    assert os.path.isfile(os.path.join(data, face.path)) and os.path.isfile(os.path.join(data, small.path))
    con = sqlite3.connect(config.db_path())
    status = dict(con.execute("SELECT image_id, download_status FROM images").fetchall())
    con.close()
    assert status[empty.image_id] == "deleted" and status[face.image_id] == status[small.image_id] == "downloaded"
    manifest = json.load(open(os.path.join(res["quarantine"], "manifest.json"), encoding="utf-8"))
    assert "автоматически" in manifest["reason"] and manifest["files"][0]["images"][0]["image_id"] == empty.image_id
    run(env, cfg, height_meter=FakeMeter())  # анализ видит: снимок удалён из сбора
    assert query("SELECT reject_reason FROM analysis_images WHERE sha256 = ?", (empty.sha256,))[0]["reject_reason"] \
        == "source_deleted"
    # вернуть из карантина: файл на месте, строка скачана и помечена — автоудаление её больше не трогает
    back = photo_base.restore_deleted(res["quarantine"], config.db_path(), data_dir=data)
    assert back == {"files": 1, "rows": 1, "missing": 0, "occupied": 0}
    summary = run(env, cfg, height_meter=FakeMeter())
    assert summary["no_face_deleted"]["photos"] == 0
    assert os.path.isfile(os.path.join(data, empty.path))
    assert query("SELECT status, reject_reason FROM analysis_images WHERE sha256 = ?", (empty.sha256,))[0] \
        == {"status": "rejected", "reject_reason": "no_face"}


def test_auto_delete_skips_manual_faces_labels_and_pending(env):  # noqa: F811
    empty = add_photo(env, "empty", (330, 250), 3, [])
    labelled = add_photo(env, "labelled", (340, 260), 5, [FakeFace(GOOD_BOX, 2, score=0.5)])  # только «не лицо»
    plain = add_photo(env, "plain", (350, 270), 6, [FakeFace(GOOD_BOX, 3, score=0.5)])
    later = store_image(env.repo, "later", b"\x89PNG not yet analysed")
    run(env, AnalysisConfig(min_face_height_px=0, auto_delete_no_face=False))
    adb = initialize_analysis_database()
    try:
        [lf] = faces_of(labelled.sha256)
        assert lf["reject_reason"] == "low_confidence"
        adb.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
                    "VALUES (?, 'gender', 'male', 'M', 1)", (lf["face_id"],))
        ids = photo_base.auto_candidates(adb, config.db_path())
    finally:
        adb.close()
    # без лиц: пустое и «только ложное лицо»; размеченное человеком и ещё не разобранное — нет
    assert set(ids) == {empty.image_id, plain.image_id} and later.image_id not in ids
