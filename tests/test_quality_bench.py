"""Порог «непригодно» по оценке качества: порчи, выбор порога, чтение выбора, отказ low_quality в анализе."""

from __future__ import annotations

import time

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from parser.analysis import quality_bench as qb  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.detectors import Detection  # noqa: E402


def _face():
    img = np.full((240, 240, 3), 128, np.uint8)
    cv2.circle(img, (120, 120), 70, (150, 170, 210), -1)
    for x in (95, 145):
        cv2.circle(img, (x, 105), 8, (40, 40, 40), -1)
    lm = np.array([[95, 105], [145, 105], [120, 130], [100, 155], [140, 155]], np.float32)
    return img, Detection(50, 50, 140, 150, 0.99, lm)


def test_degradations_change_the_face_and_keep_size():
    img, det = _face()
    rng = np.random.default_rng(0)
    for name, _label, _text in qb.VARIANTS:
        out = qb._degrade(name, img, det, rng)
        assert out.shape == img.shape and out.dtype == np.uint8
        if name != "clean":
            assert np.abs(out.astype(int) - img.astype(int)).sum() > 0, name
    # маска закрывает низ лица, а не глаза
    masked = qb._degrade("mask", img, det, rng)
    assert np.array_equal(masked[105, 95], img[105, 95]) and not np.array_equal(masked[160, 120], img[160, 120])
    with pytest.raises(ValueError):
        qb._degrade("paint", img, det, rng)


def _rows(n=100):
    rows = []
    rng = np.random.default_rng(1)
    for i in range(n):
        split = "calibration" if i % 2 else "test"
        scores = {"clean": {"fiqa": float(rng.uniform(20, 70)), "sharpness": 30.0}}
        for name, label, _ in qb.VARIANTS[1:]:
            low = label == qb.BAD
            scores[name] = {"fiqa": float(rng.uniform(0, 12) if low else rng.uniform(15, 60)),
                            "sharpness": 5.0 if name.startswith("blur") else 30.0}
        rows.append(qb.Row(f"s{i}", "lfw", split, {}, 5.0, True, 50.0, scores))
    rows.append(qb.Row("turned", "lfw", "calibration", {}, 30.0, False, 50.0, {}))  # не в анфас — не в счёт
    return rows


def test_threshold_keeps_clean_faces_and_catches_bad():
    chosen = qb.choose(_rows(), max_frr=0.03)
    assert 12 <= chosen["threshold"] <= 25  # чистые — от 20: порог до второго снизу чистого лица
    assert chosen["calibration"]["clean_rejected"] <= 0.03
    assert chosen["test"]["caught"]["mask"] == 1.0 and chosen["test"]["caught_bad_mean"] == 1.0
    assert chosen["test"]["caught"]["blur_1"] < 0.5  # лёгкая порча — нейтральная: только в отчёте, не в среднем
    assert qb.choose(_rows(20)) is None  # мало лиц — без вывода


def test_selection_file_and_setting_override(tmp_path, monkeypatch):
    path = tmp_path / "quality_thresholds.yaml"
    monkeypatch.setenv("PHOTO_PARSER_QUALITY_THRESHOLDS", str(path))
    assert qb.threshold(AnalysisConfig()) is None  # выбора нет — без порога
    qb.write_selection({"version": 1, "face_quality_min": 14.5})
    assert qb.threshold(AnalysisConfig()) == 14.5
    assert qb.threshold(AnalysisConfig(min_face_quality=20.0)) == 20.0
    assert qb.threshold(AnalysisConfig(min_face_quality=0.0)) is None  # 0 — выключено
    path.write_text("face_quality_min: [oops", encoding="utf-8")
    assert qb.threshold(AnalysisConfig()) is None  # битый файл — без порога, анализ не падает


def test_low_quality_is_least_severe_and_refilter_requeues(tmp_path, monkeypatch):
    from parser.analysis import search
    from parser.analysis.jobs import JobQueue
    from parser.analysis.pipeline import Pipeline
    from parser.analysis.quality import REJECT_SEVERITY, most_severe
    from parser.analysis_db import initialize_analysis_database

    assert REJECT_SEVERITY[-1] == "low_quality" and most_severe("low_quality", "blurry") == "blurry"
    monkeypatch.setenv("PHOTO_PARSER_QUALITY_THRESHOLDS", str(tmp_path / "q.yaml"))
    qb.write_selection({"version": 1, "face_quality_min": 15.0})
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    now = time.time()
    with db.transaction():
        for sha, fid, reason, fq in (("a", 1, None, 5.0), ("b", 2, None, 40.0), ("c", 3, "low_quality", 40.0),
                                     ("d", 4, "low_quality", 3.0)):
            db.execute("INSERT INTO analysis_images (sha256, status) VALUES (?, 'done')", (sha,))
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, reject_reason, created_at) "
                       "VALUES (?, ?, 0, 0, 90, 90, ?, 0)", (fid, sha, reason))
            db.execute("INSERT INTO face_attribute_ensemble (face_id, attribute, value_num, confidence, computed_at) "
                       "VALUES (?, 'face_quality', ?, 0.8, 0)", (fid, fq))
            db.execute("INSERT INTO face_quality (face_id, sharpness, inter_eye_px, total, computed_at) "
                       "VALUES (?, 30, 50, 0.5, 0)", (fid,))
    queue = JobQueue(db)
    # a — теперь ниже порога, c — поднялся выше: обе на этап качества; b и d уже верны
    assert Pipeline(db, AnalysisConfig(), queue, data_dir=str(tmp_path), now=lambda: now).refilter_low_quality() == 2
    staged = {r["sha256"] for r in db.query_all("SELECT sha256 FROM analysis_jobs WHERE stage = 'quality'")}
    assert staged == {"a", "c"}
    item = next(i for i in search.search(db, search.Query(status="rejected"), AnalysisConfig(), limit=50)["items"]
                if i["face_id"] == 4)
    assert item["why"].startswith("низкое качество лица: 3 из 100, нужно от 15")
    db.close()


def test_single_function_run_decides_low_quality(tmp_path, monkeypatch):
    """Прогон по папке (функция attributes) решает так же, как анализ: оценка ниже порога — low_quality."""
    from parser.analysis.features.attributes import AttributesFeature
    from parser.analysis.features.base import FaceItem, ImageItem, RunContext
    from parser.analysis.zoo.base import Prediction

    monkeypatch.setenv("PHOTO_PARSER_QUALITY_THRESHOLDS", str(tmp_path / "q.yaml"))
    qb.write_selection({"version": 1, "face_quality_min": 14.0})

    class _Fiqa:
        version = "1"

        def __init__(self, value):
            self.value = value

        def predict(self, _ctx):
            return [Prediction.numeric("face_quality", self.value, 0.8)]

    img, det = _face()
    results = {}
    for value in (5.0, 40.0):
        feature = AttributesFeature.__new__(AttributesFeature)
        feature.ctx = RunContext(AnalysisConfig(), {"attributes"}, log=lambda _m: None)
        feature.models = {"crfiqa_s": _Fiqa(value)}
        face = FaceItem(1, (det.x, det.y, det.w, det.h), det.landmarks, 0.99)
        feature.run_face(ImageItem("x.jpg", "x.jpg", img, faces=[face]), face)
        results[value] = (face.results["attributes"].decision, face.results["attributes"].reason)
    assert results[5.0] == ("reject", "low_quality") and results[40.0][1] is None
