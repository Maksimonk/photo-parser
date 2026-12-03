"""Снимки с удалённым фоном (прозрачность) и форматы, которых не читает OpenCV.

Анализ, папки фото и выгрузка читают картинку одним кодом (``decode``): прозрачное —
на сером; картинки, разобранные на прежней (белой) заливке, досчитываются без потери
рамок и ручных меток; AVIF/GIF в папках больше не дают «errors».
"""

from __future__ import annotations

import io
import os
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from PIL import Image  # noqa: E402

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
from parser import config  # noqa: E402
from parser.analysis import alpha, folders  # noqa: E402
from parser.analysis import detectors as detectors_module  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.decode import ALPHA_FILL, ALPHA_FILL_TAG, LEGACY_FILL_TAG  # noqa: E402
from parser.analysis.folders import CropSettings  # noqa: E402
from parser.analysis.pipeline import run_analysis  # noqa: E402
from parser.analysis.zoo.base import Prediction  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import ImageRepository, initialize_database  # noqa: E402

GOOD_BOX = (0.35, 0.25, 0.30, 0.40)


class SeeingAttr:
    """Атрибутная модель: запоминает лицо и цвет левого верхнего угла кадра (там удалён фон)."""

    name = "seeing"
    version = "1"
    attributes = ("gender",)

    def __init__(self):
        self.calls: list[tuple[float, tuple[int, ...]]] = []

    def predict(self, ctx):
        self.calls.append((round(ctx.detection.score, 2), tuple(int(v) for v in ctx.bgr[2, 2])))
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


def cutout_png(size, seed) -> bytes:
    """Портрет с удалённым фоном: слева полоса альфы 0 (под ней чёрное, как у mipt.ru)."""
    rgba = photo_like(size[0], size[1], seed).convert("RGBA")
    clear = Image.new("RGBA", (size[0] // 4, size[1]), (0, 0, 0, 0))
    rgba.paste(clear, (0, 0))
    buf = io.BytesIO()
    rgba.save(buf, "PNG")
    return buf.getvalue()


def run(env, models):
    return run_analysis(AnalysisConfig(), detector=env.detector, embedder=env.embedder, now=env.clock,
                        log=lambda _m: None, attribute_models=models)


def query(sql, params=()):
    adb = initialize_analysis_database()
    try:
        return [dict(r) for r in adb.query_all(sql, params)]
    finally:
        adb.close()


def execute(sql, params=()):
    adb = initialize_analysis_database()
    try:
        adb.execute(sql, params)
    finally:
        adb.close()


def test_cutout_is_measured_and_analysed_on_gray(env):
    env.world.add((320, 240), [FakeFace(GOOD_BOX, 0, score=0.95)])
    cut = store_image(env.repo, "cutout", cutout_png((320, 240), 1))
    env.world.add((300, 220), [FakeFace(GOOD_BOX, 1, score=0.9)])
    plain = store_image(env.repo, "plain", png_bytes(photo_like(300, 220, 2)))
    model = SeeingAttr()
    run(env, {"seeing": model})
    rows = {r["sha256"]: r for r in query("SELECT sha256, alpha_share, alpha_fill FROM analysis_images")}
    assert rows[cut.sha256]["alpha_share"] == pytest.approx(0.25) and rows[cut.sha256]["alpha_fill"] == ALPHA_FILL_TAG
    assert (rows[plain.sha256]["alpha_share"], rows[plain.sha256]["alpha_fill"]) == (0.0, None)
    seen = dict(model.calls)
    assert seen[0.95] == ALPHA_FILL[::-1]  # модель видит серый фон, не чёрный и не белый


def test_legacy_cutout_is_refilled_without_losing_faces_or_labels(env):
    """База до миграции 014: прозрачный снимок разобран на белом — модели досчитываются, рамки те же."""
    env.world.add((320, 240), [FakeFace(GOOD_BOX, 0, score=0.95)])
    cut = store_image(env.repo, "cutout", cutout_png((320, 240), 1))
    env.world.add((300, 220), [FakeFace(GOOD_BOX, 1, score=0.9)])
    store_image(env.repo, "plain", png_bytes(photo_like(300, 220, 2)))
    model = SeeingAttr()
    run(env, {"seeing": model})
    [face] = query("SELECT face_id FROM faces WHERE sha256 = ?", (cut.sha256,))
    execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
            "VALUES (?, 'gender', 'female', 'anna', 1)", (face["face_id"],))
    execute("UPDATE analysis_images SET alpha_share = NULL, alpha_fill = NULL")  # как до замера
    model.calls.clear()
    run(env, {"seeing": model})
    assert [score for score, _ in model.calls] == [0.95]  # только прозрачный снимок, обычный не трогали
    assert query("SELECT face_id FROM faces WHERE sha256 = ?", (cut.sha256,)) == [face]
    assert query("SELECT value FROM manual_labels WHERE face_id = ?", (face["face_id"],)) == [{"value": "female"}]
    [row] = query("SELECT alpha_fill FROM analysis_images WHERE sha256 = ?", (cut.sha256,))
    assert row["alpha_fill"] == ALPHA_FILL_TAG
    model.calls.clear()
    run(env, {"seeing": model})
    assert model.calls == []  # всё досчитано — повтор ничего не делает


def test_legacy_cutout_without_faces_is_detected_again(env):
    """«Лиц нет» на белой заливке — детекция заново (терять нечего: лиц не было)."""
    cut = store_image(env.repo, "cutout", cutout_png((320, 240), 1))
    run(env, {})
    [row] = query("SELECT reject_reason FROM analysis_images WHERE sha256 = ?", (cut.sha256,))
    assert row["reject_reason"] == "no_face"
    execute("UPDATE analysis_images SET alpha_share = NULL, alpha_fill = NULL")
    env.world.add((320, 240), [FakeFace(GOOD_BOX, 0, score=0.95)])  # «на сером лицо нашлось»
    run(env, {})
    assert len(query("SELECT face_id FROM faces WHERE sha256 = ?", (cut.sha256,))) == 1
    [row] = query("SELECT status, alpha_fill FROM analysis_images WHERE sha256 = ?", (cut.sha256,))
    assert row == {"status": "done", "alpha_fill": ALPHA_FILL_TAG}


def test_backfill_marks_legacy_fill_and_skips_jpeg(dataset, tmp_path):
    data = config.data_dir()
    os.makedirs(os.path.join(data, "x"), exist_ok=True)
    with open(os.path.join(data, "x", "c.png"), "wb") as fh:
        fh.write(cutout_png((80, 60), 3))
    cv2.imwrite(os.path.join(data, "x", "p.jpg"), np.zeros((60, 80, 3), np.uint8))
    adb = initialize_analysis_database()
    for sha, rel in (("c", "x/c.png"), ("p", "x/p.jpg"), ("gone", "x/нет.png")):
        adb.execute("INSERT INTO analysis_images (sha256, path, decoded, status) VALUES (?, ?, 1, 'done')", (sha, rel))
    stats = alpha.backfill(adb, data, log=lambda _m: None)
    assert stats == {"measured": 2, "transparent": 1, "unreadable": 1}
    rows = {r["sha256"]: dict(r) for r in adb.query_all("SELECT sha256, alpha_share, alpha_fill, phash FROM analysis_images")}
    assert rows["c"]["alpha_fill"] == LEGACY_FILL_TAG and rows["c"]["phash"]
    assert (rows["p"]["alpha_share"], rows["p"]["alpha_fill"]) == (0.0, None)
    assert rows["gone"]["alpha_share"] is None
    adb.close()


def _encode(image: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    image.save(buf, fmt, **kw)
    return buf.getvalue()


def test_folders_read_avif_gif_and_fill_transparency_gray(dataset, tmp_path):
    """Папки фото: AVIF и GIF (OpenCV их не читает) — без ошибок; вырезанный портрет — на сером."""
    db = initialize_database()
    repo = ImageRepository(db)
    photo = photo_like(320, 240, 5)
    items = [store_image(repo, "avif", _encode(photo, "AVIF"), ext="avif"),
             store_image(repo, "gif", _encode(photo.convert("P"), "GIF"), ext="gif"),
             store_image(repo, "cut", cutout_png((320, 240), 6))]
    db.close()
    adb = initialize_analysis_database(config.analysis_db_path())
    for item in items:
        adb.execute("INSERT INTO analysis_images (sha256, image_id, path, status) VALUES (?, ?, ?, 'done')",
                    (item.sha256, item.image_id, item.path))
        adb.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, created_at) "
                    "VALUES (?, ?, 10, 60, 90, 110, 0.97, 0)", (item.sha256, item.image_id))
    out = str(tmp_path / "photos")
    sync = lambda: folders.sync(adb, data_dir=config.data_dir(), collector_path=config.db_path(),  # noqa: E731
                                out_dir=out, crop=CropSettings(), log=lambda _m: None)
    stats = sync()
    assert stats["errors"] == 0 and stats["faces"] == 3 and stats["annotated"] == 3
    faces_dir = os.path.join(out, "faces", "accepted", "example.com")
    cut_face = adb.query_one("SELECT face_id FROM faces WHERE image_id = ?", (items[2].image_id,))["face_id"]
    cut_name = f"{cut_face}.jpg"  # кроп назван номером лица (D-096)
    crop = cv2.imread(os.path.join(faces_dir, cut_name))
    # кадр начинается левее фото (x0 = −8): там чёрное поле, а прозрачное внутри фото — серое
    assert np.abs(crop[3, 20].astype(int) - 128).max() <= 3  # прозрачное — серое (было чёрное)
    assert crop[3, 2].max() <= 3  # за краем фото — чёрное
    assert sync()["faces"] == 0  # повтор — ничего нового
    # разобрано до замера прозрачности (decoded = 1, alpha_share пуст): кропы на чёрном → пересобрать
    adb.execute("UPDATE analysis_images SET decoded = 1")
    stats = sync()
    assert stats["faces"] == 1 and stats["annotated"] == 1  # только прозрачный снимок
    assert sync()["faces"] == 0
    adb.close()
