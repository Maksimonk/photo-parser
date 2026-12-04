"""Интеграция с настоящими моделями (YuNet + SFace) на публичном портрете NASA.

Сеть не нужна: веса берутся из ``models_dir()``; если их нет — тест
пропускается с подсказкой, как скачать (``python -m scraper models download``).
"""

from __future__ import annotations

import io
import json
import os
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from PIL import Image, ImageEnhance, ImageFilter  # noqa: E402

from analysis_fakes import store_image  # noqa: E402
from parser.analysis import models  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.export import export_best  # noqa: E402
from parser.analysis.pipeline import run_analysis  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import ImageRepository, initialize_database  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "faces", "astronaut.jpg")


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def real_models():
    missing = [name for name in ("yunet", "sface", "arcface") if not models.is_available(name)]
    if missing:
        pytest.skip(
            f"нет весов {', '.join(missing)} в {models.models_dir()}: "
            "python -m scraper models download"
        )


@pytest.fixture
def variants(dataset, real_models, tmp_path, monkeypatch):
    """Исходник + пять испорченных копий в коллекторе. Порядок = порядок image_id."""
    monkeypatch.setenv("PHOTO_PARSER_EXPORT_DIR", str(tmp_path / "export"))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    with open(FIXTURE, "rb") as fh:
        original_bytes = fh.read()
    base = Image.open(io.BytesIO(original_bytes)).convert("RGB")
    db = initialize_database()
    repo = ImageRepository(db)
    stored = {"orig": store_image(repo, "orig", original_bytes, ext="jpg")}
    degraded = {
        "blur": base.filter(ImageFilter.GaussianBlur(3)),
        "down": base.resize((256, 256), Image.Resampling.LANCZOS),
        "rot": base.rotate(8, resample=Image.Resampling.BICUBIC),
        "flip": base.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "bright": ImageEnhance.Brightness(base).enhance(1.6),
    }
    for name, image in degraded.items():
        stored[name] = store_image(repo, name, png(image))
    yield stored
    db.close()


def rows(sql, params=()):
    adb = initialize_analysis_database()
    try:
        return [dict(r) for r in adb.query_all(sql, params)]
    finally:
        adb.close()


def test_real_models_one_person_best_is_undegraded(variants):
    by_sha = {stored.sha256: name for name, stored in variants.items()}
    # почти-дубликаты выключены: нужно сравнить качество всех вариантов
    summary = run_analysis(AnalysisConfig(phash_threshold=-1), log=lambda _m: None)
    assert summary["detector"] == "yunet" and summary["embedder"] == "arcface"
    faces = rows(
        "SELECT f.sha256, f.reject_reason, e.dim AS embedding_dim, fp.person_id, fp.is_best, "
        "q.total, q.exposure_score, q.sharpness FROM faces f "
        "LEFT JOIN face_embeddings e ON e.face_id = f.face_id AND e.model_name = 'arcface' "
        "LEFT JOIN face_person fp ON fp.face_id = f.face_id LEFT JOIN face_quality q ON q.face_id = f.face_id"
    )
    per_image = {}
    for face in faces:
        per_image.setdefault(by_sha[face["sha256"]], []).append(face)
    assert sorted(per_image) == sorted(variants)
    assert all(len(items) == 1 for items in per_image.values()), per_image
    face = {name: items[0] for name, items in per_image.items()}

    assert summary["persons"] == 1
    assert {f["person_id"] for f in faces} == {faces[0]["person_id"]}
    assert all(f["embedding_dim"] == 512 for f in faces)
    best = [name for name, f in face.items() if f["is_best"]]
    assert best in (["orig"], ["flip"]), {n: f["total"] for n, f in face.items()}

    assert face["blur"]["reject_reason"] == "blurry"
    assert face["blur"]["sharpness"] < face["orig"]["sharpness"] / 10
    assert face["bright"]["exposure_score"] < face["orig"]["exposure_score"]
    # явные порчи проигрывают с запасом; лёгкий поворот — почти вровень с исходником
    # (YuNet почти не видит наклон, теряется лишь чуть резкости), поэтому для него
    # проверяем только, что он не стал лучшим кадром (см. best выше)
    for name in ("blur", "down", "bright"):
        assert face[name]["total"] < face["orig"]["total"] - 0.03, name

    result = export_best(log=lambda _m: None)
    assert result["exported"] == 1
    manifest = json.loads(open(result["manifest_json"], encoding="utf-8").read())
    assert by_sha[manifest[0]["sha256"]] in ("orig", "flip")
    assert manifest[0]["n_faces"] == 6


def test_real_variants_dedup_keeps_original(variants):
    summary = run_analysis(AnalysisConfig(), log=lambda _m: None)
    images = {r["sha256"]: r for r in rows("SELECT * FROM analysis_images")}
    orig = variants["orig"].sha256
    for name in ("blur", "down"):
        state = images[variants[name].sha256]
        # копия того же снимка склеена с исходником после прохода (D-076): файл — в карантине
        assert state["reject_reason"] == "merged" and state["near_dup_of"] == orig, name
    # пересвеченная в 1.6 раза копия — уже правка снимка, а не полный дубль (пиксели не сходятся):
    # остаётся фото, а человек на нём — тот же, «один человек — одно лицо» оставит лучшее лицо
    for name in ("orig", "rot", "flip", "bright"):
        assert images[variants[name].sha256]["status"] == "done", name
    assert summary["persons"] == 1


def test_stale_partial_downloads_are_removed(tmp_path):
    """Обрывок загрузки после SIGKILL (pid мёртв) убирается при следующей загрузке."""
    import io

    from parser.analysis.models import ModelSpec, download_model

    body = b"weights"
    import hashlib

    spec = ModelSpec(name="tiny", url="https://example.invalid/tiny.onnx",
                     sha256=hashlib.sha256(body).hexdigest(), filename="tiny.onnx", size=len(body),
                     description="test")
    stale = tmp_path / "tiny.onnx.part-999999999"
    stale.write_bytes(b"half")
    download_model("tiny", directory=str(tmp_path), spec=spec,
                   fetch=lambda url, timeout: io.BytesIO(body), log=lambda m: None)
    assert not stale.exists() and (tmp_path / "tiny.onnx").read_bytes() == body


def test_corrupted_weights_give_model_error(tmp_path, monkeypatch):
    from parser.analysis import models
    from parser.analysis.config import AnalysisConfig
    from parser.analysis.detectors import create_detector

    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path))
    spec = models.get_spec("yunet")
    (tmp_path / spec.filename).write_bytes(b"\0" * spec.size)  # размер совпал, содержимое — нет
    with pytest.raises(models.ModelError):
        create_detector("yunet", AnalysisConfig(), log=lambda m: None)


@pytest.fixture
def zoo_models():
    from parser.analysis.zoo import registry as zoo

    wanted = zoo.select("balanced")
    lacking = sorted({w for name in wanted for w in zoo.ZOO[name].weights if not models.is_available(w)})
    if lacking:
        pytest.skip(f"нет весов {', '.join(lacking)}: python -m scraper models download")


def test_balanced_zoo_ensemble_on_real_models(variants, zoo_models):
    """Профиль balanced на реальных моделях: консенсус детекторов, ответы каждой
    модели отдельно, ансамбль, эмбеддинги трёх моделей, флаги — где спорно."""
    by_sha = {stored.sha256: name for name, stored in variants.items()}
    run_analysis(AnalysisConfig(phash_threshold=-1, profile="balanced"), log=lambda _m: None)
    dets = rows("SELECT DISTINCT model_name FROM face_detections")
    assert {"yunet", "scrfd"} <= {d["model_name"] for d in dets}
    faces = rows("SELECT face_id, sha256, detector FROM faces")
    assert all(f["detector"] == "consensus" for f in faces)
    orig = next(f["face_id"] for f in faces if by_sha[f["sha256"]] == "orig")

    preds = rows("SELECT DISTINCT model_name FROM face_attribute_predictions WHERE face_id = ?", (orig,))
    got = {p["model_name"] for p in preds}
    assert {"genderage", "mp_landmarker", "parsing_r18", "clip_b32", "clip_b16", "cv"} <= got, got

    ens = {r["attribute"]: r for r in rows(
        "SELECT * FROM face_attribute_ensemble WHERE face_id = ?", (orig,))}
    assert ens["gender"]["value"] == "female" and ens["gender"]["n_models"] >= 3
    assert ens["multiple_faces"]["value"] == "no"
    assert ens["face_mask"]["value"] in ("none", "unable_to_identify")
    assert ens["head_pose"]["value"] in ("frontal", "slight_turn", "unable_to_identify")
    assert abs(ens["roll"]["value_num"]) < 10

    effective = rows("SELECT * FROM effective_attributes WHERE face_id = ?", (orig,))
    assert effective and all(e["source"] == "model" for e in effective)

    emb = rows("SELECT DISTINCT model_name FROM face_embeddings")
    assert {"sface", "arcface"} <= {e["model_name"] for e in emb}
    # все варианты — один человек; ни одна модель-эмбеддер не возражает
    identity = rows("SELECT * FROM review_flags WHERE attribute_or_check = 'identity' AND status = 'open'")
    assert identity == [], identity


def test_video_frames_with_faces_become_images_and_one_person(dataset, zoo_models, tmp_path, monkeypatch):
    """Видео: кадры с лицом (портрет и отражённый портрет) — картинки анализа, пустая
    сцена отброшена; все кадры — один человек, одна группа дублей; повторная
    синхронизация кадры не «зачищает» (их нет в коллекторе по построению)."""
    sys.path.insert(0, os.path.dirname(__file__))
    from fixture_site import fixture_video

    from parser.analysis import face_groups
    from parser.videos import store_video

    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    db = initialize_database()
    try:
        store_video(db, body=fixture_video(), url="https://example.com/clip.mp4",
                    page_url="https://example.com/v", content_type="video/mp4", run_id=1)
    finally:
        db.close()
    cfg = AnalysisConfig(video_frame_interval=0.5, profile="balanced")
    summary = run_analysis(cfg, log=lambda _m: None)
    assert summary["sync"]["new_videos"] == 1
    video = rows("SELECT * FROM analysis_videos")[0]
    assert video["status"] == "done" and video["frames_seen"] == 6
    frames = rows("SELECT * FROM analysis_images WHERE source_kind = 'video_frame' ORDER BY frame_ms")
    # 0 и 500 мс — портрет (второй — повтор первого, отброшен), 1000/1500 — пустая сцена,
    # 2000 и 2500 — отражённый портрет (второй — повтор)
    assert [f["frame_ms"] for f in frames] == [0, 2000]
    assert all(f["status"] != "rejected" for f in frames)
    faces = rows("SELECT f.face_id, fp.person_id FROM faces f JOIN face_person fp USING (face_id) "
                 "JOIN analysis_images a ON a.sha256 = f.sha256 WHERE a.source_kind = 'video_frame'")
    assert len(faces) == 2 and len({f["person_id"] for f in faces}) == 1
    adb = initialize_analysis_database()
    try:
        # портрет и его отражение CLIP считает тем же снимком — группа «уверенная»; по умолчанию
        # худший из уверенных скрывается сам (face_dup_auto_remove) — группа в «Скрыто автоматически»
        groups = face_groups.list_groups(adb, section="manual")["items"] + \
            face_groups.list_groups(adb, section="confident")["items"]
        auto = face_groups.list_groups(adb, section="auto")["items"]
        assert groups == [] and len(auto) == 1 and auto[0]["size"] == 2
    finally:
        adb.close()
    again = run_analysis(cfg, stages=("prefilter",), log=lambda _m: None)
    assert again["sync"]["source_deleted"] == 0
    assert rows("SELECT COUNT(*) AS n FROM analysis_images WHERE reject_reason = 'source_deleted'")[0]["n"] == 0


def test_video_frames_below_min_photo_size_are_not_kept(dataset, zoo_models, tmp_path, monkeypatch):
    """Кадр видео мельче порога фото (min_image_width/height) не сохраняется — как и мелкие картинки."""
    sys.path.insert(0, os.path.dirname(__file__))
    from fixture_site import fixture_video

    from parser.analysis import housekeeping
    from parser.videos import store_video

    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    monkeypatch.setattr(housekeeping, "min_size", lambda: (10_000, 10_000))
    db = initialize_database()
    try:
        store_video(db, body=fixture_video(), url="https://example.com/clip.mp4",
                    page_url="https://example.com/v", content_type="video/mp4", run_id=1)
    finally:
        db.close()
    run_analysis(AnalysisConfig(video_frame_interval=0.5, profile="balanced"), log=lambda _m: None)
    assert rows("SELECT * FROM analysis_images WHERE source_kind = 'video_frame'") == []
