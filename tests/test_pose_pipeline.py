"""Поза в анализе и по одной функции: этап pose, решение в качестве, папки, --only/--skip, test_samples."""

from __future__ import annotations

import argparse
import csv
import json
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

import pose_fakes  # noqa: E402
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
from parser.analysis import features  # noqa: E402
from parser.analysis.cli import analysis_stages  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.jobs import JobQueue  # noqa: E402
from parser.analysis.pipeline import run_analysis  # noqa: E402
from parser.analysis.pose import backends  # noqa: E402
from parser.analysis.pose.cone import ConeRules  # noqa: E402
from parser.analysis.pose.runtime import PoseFilter  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import ImageRepository, initialize_database  # noqa: E402

BOX = (0.35, 0.25, 0.30, 0.40)


@pytest.fixture
def env(dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "no-models"))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    monkeypatch.setattr(detectors_module.HaarDetector, "available", classmethod(lambda cls: False))
    backends.register("fake_score", "pose_fakes", "FakeByScore", "heuristic")
    pose_fakes.BY_SCORE.clear()
    db = initialize_database()
    world = FakeWorld()
    yield SimpleNamespace(db=db, repo=ImageRepository(db), world=world, clock=FakeClock(),
                          detector=FakeDetector(world), embedder=FakeEmbedder(world))
    db.close()
    backends.BACKENDS.pop("fake_score", None)


def _filter(margin=2.0, uncertain="ask"):
    return PoseFilter(choice_backend="fake_score", ensemble=None, rules=ConeRules(15, 15, margin), conventions={},
                      fallback=[], use_fallback=False, uncertain=uncertain, log=lambda _m: None)


def _query(sql, params=()):
    adb = initialize_analysis_database()
    try:
        return [dict(r) for r in adb.query_all(sql, params)]
    finally:
        adb.close()


def test_pose_stage_rejects_out_of_cone_flags_uncertain_and_manual_label_wins(env):
    # мир подделок различает снимки по размеру — у каждого свой
    for i, (score, size) in enumerate(((0.95, (320, 240)), (0.93, (310, 230)), (0.92, (330, 250)))):
        env.world.add(size, [FakeFace(BOX, i, score=score)])
        store_image(env.repo, f"p{i}", png_bytes(photo_like(size[0], size[1], i + 1)))
    pose_fakes.BY_SCORE.update({0.95: (2.0, 1.0, 0.0, 0.9), 0.93: (40.0, 0.0, 0.0, 0.9), 0.92: (15.5, 0.0, 0.0, 0.9)})
    flt = _filter()
    run = lambda: run_analysis(AnalysisConfig(), detector=env.detector, embedder=env.embedder, now=env.clock,  # noqa: E731
                               log=lambda _m: None, attribute_models={}, pose_filter=flt)
    run()
    faces = {round(f["det_score"], 2): f for f in _query("SELECT * FROM faces")}
    assert faces[0.95]["reject_reason"] is None
    assert faces[0.93]["reject_reason"] == "pose_not_frontal"
    assert faces[0.92]["reject_reason"] is None  # у границы — не отказ, а вопрос человеку
    dec = {r["face_id"]: r for r in _query("SELECT * FROM face_pose_decision")}
    assert dec[faces[0.92]["face_id"]]["decision"] == "uncertain" and dec[faces[0.93]["face_id"]]["cone"] == pytest.approx(40.0)
    assert {r["backend"] for r in _query("SELECT backend FROM face_pose")} == {"fake_score"}
    flag = _query("SELECT * FROM review_flags WHERE status = 'open' AND attribute_or_check = 'head_pose'")
    assert [(f["face_id"], f["reason"]) for f in flag] == [(faces[0.92]["face_id"], "pose_uncertain")]
    # повторный запуск — поза не пересчитывается (та же версия фильтра)
    pose_fakes.BY_SCORE[0.95] = (60.0, 0.0, 0.0, 0.9)
    run()
    assert _query("SELECT reject_reason FROM faces WHERE face_id = ?", (faces[0.95]["face_id"],))[0]["reject_reason"] is None
    # ручная метка «анфас» сильнее моделей: отказ снимается при пересчёте качества
    adb = initialize_analysis_database()
    from parser.analysis.review import set_label

    set_label(adb, faces[0.93]["face_id"], "head_pose", "frontal", reviewer="me", now=1.0)
    JobQueue(adb).requeue([faces[0.93]["sha256"]], "quality")
    adb.close()
    run()
    assert _query("SELECT reject_reason FROM faces WHERE face_id = ?", (faces[0.93]["face_id"],))[0]["reject_reason"] is None


def test_uncertain_is_rejected_without_a_question_by_default(env):
    """«Не уверен» по умолчанию — отказ «не анфас» без вопроса в «Разметке»; подробность — в итоге позы."""
    for i, (score, size) in enumerate(((0.95, (320, 240)), (0.92, (330, 250)))):
        env.world.add(size, [FakeFace(BOX, i, score=score)])
        store_image(env.repo, f"p{i}", png_bytes(photo_like(size[0], size[1], i + 1)))
    pose_fakes.BY_SCORE.update({0.95: (2.0, 1.0, 0.0, 0.9), 0.92: (15.5, 0.0, 0.0, 0.9)})
    run_analysis(AnalysisConfig(), detector=env.detector, embedder=env.embedder, now=env.clock, log=lambda _m: None,
                 attribute_models={}, pose_filter=_filter(uncertain="reject"))
    faces = {round(f["det_score"], 2): f for f in _query("SELECT * FROM faces")}
    assert faces[0.95]["reject_reason"] is None
    assert faces[0.92]["reject_reason"] == "pose_not_frontal"
    dec = _query("SELECT decision, reason FROM face_pose_decision WHERE face_id = ?", (faces[0.92]["face_id"],))[0]
    assert (dec["decision"], dec["reason"]) == ("reject", "pose_uncertain")
    assert not _query("SELECT * FROM review_flags WHERE status = 'open' AND attribute_or_check = 'head_pose'")


def test_pose_filter_off_leaves_faces_alone(env):
    env.world.add((320, 240), [FakeFace(BOX, 0, score=0.93)])
    store_image(env.repo, "p", png_bytes(photo_like(320, 240, 5)))
    pose_fakes.BY_SCORE[0.93] = (40.0, 0.0, 0.0, 0.9)
    cfg = AnalysisConfig()
    cfg.pose_filter = False
    run_analysis(cfg, detector=env.detector, embedder=env.embedder, now=env.clock, log=lambda _m: None,
                 attribute_models={}, pose_filter=_filter())
    assert _query("SELECT reject_reason FROM faces")[0]["reject_reason"] is None
    assert not _query("SELECT * FROM face_pose_decision")


def test_rejected_images_are_not_requeued_for_pose(env):
    """Снимок стал дублем после детекции — этап позы его пропускает, в очередь он больше не встаёт."""
    from parser.analysis.pose import store as pose_store

    env.world.add((320, 240), [FakeFace(BOX, 0, score=0.95)])
    store_image(env.repo, "p", png_bytes(photo_like(320, 240, 5)))
    pose_fakes.BY_SCORE[0.95] = (2.0, 1.0, 0.0, 0.9)
    flt = _filter()
    run_analysis(AnalysisConfig(), detector=env.detector, embedder=env.embedder, now=env.clock,
                 log=lambda _m: None, attribute_models={}, pose_filter=flt)
    adb = initialize_analysis_database()
    try:
        adb.execute("DELETE FROM face_pose_decision")
        assert len(pose_store.images_missing_pose(adb, flt.version())) == 1
        adb.execute("UPDATE analysis_images SET status = 'rejected', reject_reason = 'duplicate'")
        assert pose_store.images_missing_pose(adb, flt.version()) == []
    finally:
        adb.close()


def test_feature_selection_and_stage_mapping():
    assert features.resolve(["pose"]) == (["detect", "pose"], {"pose"})  # зависимость — сама, но не решает
    order, wanted = features.resolve([], ["dedup", "attributes"])
    assert order == ["detect", "pose", "quality"] and wanted == {"detect", "pose", "quality"}
    with pytest.raises(ValueError):
        features.resolve(["nope"])
    ns = lambda **kw: argparse.Namespace(**{"stage": "all", "only": None, "skip": None, **kw})  # noqa: E731
    assert analysis_stages(ns()) == (("all",), None)
    assert analysis_stages(ns(only="pose,quality"))[0] == ("pose", "quality")
    stages, cfg = analysis_stages(ns(skip="dedup"))
    assert "prefilter" in stages and cfg.phash_threshold == -1  # регистрация картинок остаётся, почти-дубли — нет
    with pytest.raises(ValueError):
        analysis_stages(ns(only="pose", stage="quality"))


class _Det:
    """Детектор для прогона по папке: одно лицо по центру, уверенность — из имени файла."""

    tag = "fake"
    models = [object()]

    def __init__(self, cfg, **_kw):
        pass

    def detect(self, bgr):
        from parser.analysis.detectors import Detection

        h, w = bgr.shape[:2]
        score = float(bgr[0, 0, 0]) / 255.0  # первый пиксель кодирует «уверенность»
        lm = np.array([[w * .42, h * .42], [w * .58, h * .42], [w * .5, h * .52], [w * .44, h * .62], [w * .56, h * .62]],
                      np.float32)
        return [(Detection(w * .3, h * .25, w * .4, h * .5, round(score, 2), lm), {})]


def test_samples_harness_writes_parsing_layout_and_reports(dataset, tmp_path, monkeypatch):
    from parser.analysis import samples
    from parser.analysis.features import detect as detect_feature

    monkeypatch.setattr(detect_feature, "FaceDetector", _Det)
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    backends.register("fake_score", "pose_fakes", "FakeByScore", "heuristic")
    try:
        pose_fakes.BY_SCORE.clear()
        pose_fakes.BY_SCORE.update({0.95: (3.0, 2.0, 1.0, 0.9), 0.9: (50.0, 0.0, 0.0, 0.9)})
        src = tmp_path / "input" / "sub"
        src.mkdir(parents=True)
        for name, score in (("front", 0.95), ("profile", 0.9)):
            img = np.asarray(photo_like(400, 400, 3).convert("RGB"))[:, :, ::-1].copy()
            img[0, 0] = [int(score * 255 + 0.5)] * 3
            cv2.imwrite(str(src / f"{name}.png"), img)
        out = tmp_path / "out"
        info = samples.run(str(tmp_path / "input"), str(out), only=["pose"], pose_backend="fake_score",
                           log=lambda _m: None)
    finally:
        backends.BACKENDS.pop("fake_score", None)
    assert info["summary"]["accepted"] == 1 and info["summary"]["rejected"] == 1
    assert (out / "raw" / "sub" / "front.png").is_file()
    assert (out / "faces" / "accepted" / "sub" / "front_face1.jpg").is_file()
    assert (out / "faces" / "rejected" / "pose_not_frontal" / "sub" / "profile_face1.jpg").is_file()
    assert (out / "annotated" / "sub" / "front.jpg").is_file() and (out / "debug" / "sub" / "front_face1.jpg").is_file()
    rows = list(csv.DictReader(open(out / "report.csv", encoding="utf-8-sig")))
    pose = [r for r in rows if r["feature"] == "pose" and r["backend"] == "fake_score" and r["image"].endswith("profile.png")]
    assert pose and float(pose[0]["cone"]) == pytest.approx(50.0) and any(r["decision"] == "reject" for r in pose)
    assert "pose_not_frontal" in (out / "report.html").read_text(encoding="utf-8")
    assert json.load(open(out / "run.json"))["requested"] == ["pose"]
