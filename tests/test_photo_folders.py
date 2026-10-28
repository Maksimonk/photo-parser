"""Папки для человека: raw (все фото), faces (каждое лицо, кроп как на документы), annotated."""

from __future__ import annotations

import io
import json
import os

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from analysis_fakes import store_image  # noqa: E402
from parser import config  # noqa: E402
from parser.analysis import folders  # noqa: E402
from parser.analysis.folders import CropSettings, crop_box, cut, fit_box  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import ImageRepository, initialize_database  # noqa: E402


def test_id_crop_keeps_face_at_most_60_percent_of_height():
    s = CropSettings()
    x0, y0, x1, y1 = crop_box(400, 300, 100, 120, s)
    assert abs((y1 - y0) - 120 / 0.6) <= 1  # лицо — 60 % высоты кадра
    assert abs((x1 - x0) / (y1 - y0) - 0.75) < 0.01  # 3:4
    assert y0 < 300 and (300 - y0) > (y1 - 420)  # над лицом запаса больше, чем под ним
    assert abs((x0 + x1) / 2 - 450) <= 1  # по центру лица
    # другая доля — другой кадр (параметр настраивается)
    a = crop_box(400, 300, 100, 120, CropSettings(face_height=0.4))
    assert abs((a[3] - a[1]) - 300) <= 1


def test_crop_near_edge_is_shifted_and_big_face_takes_whole_photo():
    from parser.analysis.folders import face_crop

    img = np.full((300, 300, 3), 128, np.uint8)
    s = CropSettings()
    box = crop_box(0, 100, 60, 60, s)  # кадр 75×100 выходит за левый край — сдвиг внутрь
    assert box[0] < 0
    fitted = fit_box(box, 300, 300)
    assert fitted[0] == 0 and fitted[2] - fitted[0] == box[2] - box[0]
    # лицо 280 из 300 (исходник уже обрезан по лицу): 60 % не выполнить — фото целиком
    out, share = face_crop(img, {"x": 10, "y": 10, "w": 280, "h": 280}, s)
    assert out.shape == img.shape and abs(share - 280 / 300) < 1e-9
    # высоты хватает, ширины нет (узкий исходник) — кадр по ширине, порог соблюдён
    narrow = np.full((400, 100, 3), 128, np.uint8)
    out, share = face_crop(narrow, {"x": 20, "y": 150, "w": 60, "h": 90}, s)
    assert share is None and out.shape[1] == 100 and out.shape[0] == 150
    # tight — поле за краем дорисовывается
    tight = cut(img, crop_box(0, 0, 280, 280, CropSettings(mode="tight")), "white")
    assert tight.shape[0] > 300


def test_crop_is_levelled_by_the_eye_line_only_when_it_fits():
    from parser.analysis.folders import eye_angle, face_crop

    img = np.zeros((600, 600, 3), np.uint8)
    # «глаза» — две точки, линия наклонена на 10° по часовой (правый на снимке ниже)
    ex, ey = 260.0, 280.0
    dx, dy = 80 * np.cos(np.radians(10)), 80 * np.sin(np.radians(10))
    pts = [[ex, ey], [ex + dx, ey + dy], [300, 320], [270, 350], [330, 350]]
    for x, y in pts[:2]:
        cv2.circle(img, (int(round(x)), int(round(y))), 6, (255, 255, 255), -1)
    face = {"x": 240, "y": 240, "w": 120, "h": 140, "landmarks_json": json.dumps(pts)}
    assert eye_angle(face) == pytest.approx(10, abs=1e-6)
    assert eye_angle({"landmarks": None}) is None and eye_angle({"landmarks_json": "oops"}) is None
    flat, _ = face_crop(img, face, CropSettings(level=False))
    level, _ = face_crop(img, face, CropSettings())
    assert level.shape == flat.shape and not np.array_equal(level, flat)

    def eye_rows(crop):
        ys, xs = np.nonzero(crop[:, :, 0] > 128)
        left, right = ys[xs < crop.shape[1] / 2], ys[xs >= crop.shape[1] / 2]
        return left.mean(), right.mean()

    lf, rf = eye_rows(flat)
    ll, rl = eye_rows(level)
    assert rf - lf > 10 and abs(rl - ll) < 1.5  # после выпрямления глаза на одной высоте
    # лицо у края: повёрнутый кадр вышел бы за фото — без выпрямления (края не дорисовываются)
    edge = {**face, "x": 0, "y": 240}
    a, _ = face_crop(img, edge, CropSettings(level=False))
    b, _ = face_crop(img, edge, CropSettings())
    assert np.array_equal(a, b)


def test_level_votes_and_edge_frame_is_shifted_not_painted():
    """Наклон — медиана голосов (глаза + оценщики позы); у края кадр сдвигается/сужается, края не рисуются."""
    from parser.analysis.pose import level as lv

    pts = [[100, 100], [100 + 80 * np.cos(np.radians(9)), 100 + 80 * np.sin(np.radians(9))], [140, 140],
           [110, 170], [170, 170]]
    lvl = lv.measure(json.dumps(pts), {"sixdrepnet": 8.4, "sixdrepnet360_lp": 8.7, "insight3d68": 40.0, "bad": 90.0})
    assert set(lvl.votes) == {"глаза", "sixdrepnet", "sixdrepnet360_lp", "insight3d68"}  # 90° — сбой, не голос
    assert lvl.measured == pytest.approx(8.85, abs=0.01) and lvl.wanted == lvl.measured
    assert lv.measure(None, {}).measured is None and lv.measure(None, {"a": 0.5}).wanted is None
    # повёрнутое лицо: глаза ровные, а наклон головы в 3D у оценщиков большой — по линии глаз
    flat = [[100, 100], [180, 100], [140, 140], [110, 170], [170, 170]]
    turned = lv.measure(flat, {"a": 12.5, "b": 15.0, "c": 2.9})
    assert turned.measured == 0.0 and "по линии глаз" in turned.rule and turned.wanted is None
    # голова у верхнего края: кадр «как на документы» с поворотом вышел бы за фото
    img = (np.random.default_rng(0).random((500, 400, 3)) * 255).astype(np.uint8)
    face = (150.0, 50.0, 100.0, 120.0)
    box = (110, 0, 290, 240)
    fitted = lv.fit_rotated(box, face, 9.0, 400, 500)
    assert fitted not in (None, box)  # сдвинут (или сужен), но лицо целиком, с полем
    assert fitted[0] <= 150 - 12 and fitted[1] <= 50 - 12 and fitted[2] >= 250 + 12 and fitted[3] >= 170 + 12
    out, rotated, note = lv.cut(img, box, face, lv.Level(9.0, {"глаза": 9.0}))
    assert rotated == 9.0 and "выпрямлено" in note and "сдвинут" in note
    assert out.shape[:2] == (fitted[3] - fitted[1], fitted[2] - fitted[0])
    _, rotated, note = lv.cut(img, (0, 0, 120, 160), (0.0, 0.0, 100.0, 120.0), lv.Level(9.0, {}))
    assert rotated == 0.0 and "не помещается" in note  # лицо в самом углу — как есть


def _png(w=320, h=240):
    buf = io.BytesIO()
    from PIL import Image

    Image.new("RGB", (w, h), (90, 120, 150)).save(buf, "PNG")
    return buf.getvalue()


def test_sync_writes_raw_faces_and_annotated(dataset, tmp_path):
    db = initialize_database()
    repo = ImageRepository(db)
    team = store_image(repo, "team", _png())
    db.execute("UPDATE images SET alt_text = 'Сборная / 2026' WHERE image_id = ?", (team.image_id,))
    repo_again = lambda: repo  # noqa: E731
    adb = initialize_analysis_database(config.analysis_db_path())
    adb.execute("INSERT INTO analysis_images (sha256, image_id, path, status) VALUES (?, ?, ?, 'done')",
                (team.sha256, team.image_id, team.path))
    faces = [(20, 50, 40, 50, 0.97, None), (120, 50, 40, 50, 0.91, None), (220, 50, 40, 50, 0.88, "blurry"),
             (280, 200, 20, 20, 0.41, "low_confidence")]
    # второй снимок — уже кроп лица: лицо на 92 % высоты
    close = store_image(repo_again(), "closeup", _png(100, 120))
    adb.execute("INSERT INTO analysis_images (sha256, image_id, path, status) VALUES (?, ?, ?, 'done')",
                (close.sha256, close.image_id, close.path))
    adb.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, reject_reason, created_at) "
                "VALUES (?, ?, 5, 5, 90, 110, 0.99, NULL, 0)", (close.sha256, close.image_id))
    db.close()
    for x, y, w, h, score, reason in faces:
        adb.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, reject_reason, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)", (team.sha256, team.image_id, x, y, w, h, score, reason))
    out = str(tmp_path / "photos")
    sync = lambda **kw: folders.sync(adb, data_dir=config.data_dir(), collector_path=config.db_path(),  # noqa: E731
                                     out_dir=out, crop=kw.pop("crop", CropSettings()), log=lambda _m: None, **kw)
    stats = sync()
    assert stats == {"raw": 2, "faces": 4, "annotated": 2, "removed": 0, "errors": 0, "whole_photo": 1, "leveled": 0}
    raw = sorted(os.listdir(os.path.join(out, "raw", "example.com")))
    assert raw[0] == f"{team.image_id:06d}_Сборная_2026.png"  # подпись в имени, «/» убран
    # кроп-исходник: фото целиком и флаг «Нужна проверка»
    # раскладка по решению: годные — faces/accepted/<домен>/
    whole = cv2.imread(os.path.join(out, "faces", "accepted", "example.com", f"{close.image_id:06d}_closeup_face1.jpg"))
    assert whole.shape[:2] == (120, 100)
    flag = adb.query_one("SELECT * FROM review_flags WHERE attribute_or_check = 'face_crop'")
    assert flag["reason"] == "face_fills_frame" and flag["status"] == "open" and "92 %" in flag["details_json"]
    # порог ниже доли лица снят (100 %) — лицо пересобрано кропом, флаг закрыт сам
    stats = sync(crop=CropSettings(face_height=1.0))
    assert stats["whole_photo"] == 0
    assert adb.query_one("SELECT status FROM review_flags WHERE attribute_or_check = 'face_crop'")["status"] == "resolved"
    sync()
    faces_dir = os.path.join(out, "faces", "accepted", "example.com")
    blurry_dir = os.path.join(out, "faces", "rejected", "blurry", "example.com")
    names = sorted(n for n in os.listdir(faces_dir) if "Сборная" in n)
    # 4 рамки, ложное (low_confidence) — не лицо: 3 файла, по одному на человека; размытое — в rejected/blurry
    assert names == [f"{team.image_id:06d}_Сборная_2026_face{n}.jpg" for n in (1, 2)]
    assert os.listdir(blurry_dir) == [f"{team.image_id:06d}_Сборная_2026_face3.jpg"]
    face = cv2.imread(os.path.join(faces_dir, names[0]))
    assert abs(face.shape[0] - 50 / 0.6) <= 2 and abs(face.shape[1] / face.shape[0] - 0.75) < 0.03
    ann = cv2.imread(os.path.join(out, "annotated", "example.com", f"{team.image_id:06d}_Сборная_2026.jpg"))
    assert ann.shape[:2] == (240, 320)
    # повторный запуск — ничего нового
    assert sync() == {"raw": 0, "faces": 0, "annotated": 0, "removed": 0, "errors": 0, "whole_photo": 0, "leveled": 0}
    # другие параметры кропа — лица пересобраны, остальное нет
    stats = sync(crop=CropSettings(mode="tight"))
    assert stats["faces"] == 4 and stats["raw"] == 0 and stats["annotated"] == 0
    tight = cv2.imread(os.path.join(faces_dir, names[0]))
    assert tight.shape[0] == tight.shape[1]
    # чужой файл в папке не трогается; своё устаревшее — убирается
    open(os.path.join(faces_dir, "мой.jpg"), "wb").close()
    adb.execute("DELETE FROM faces WHERE x = 220")
    stats = sync(crop=CropSettings(mode="tight"))
    assert stats["removed"] == 1 and stats["annotated"] == 1  # файл лица 3 убран, рамки перерисованы
    assert "мой.jpg" in os.listdir(faces_dir) and len(os.listdir(faces_dir)) == 4  # 2 лица + крупный план + чужой
    assert os.listdir(blurry_dir) == []
    manifest = json.load(open(os.path.join(out, "faces", ".manifest.json"), encoding="utf-8"))
    assert "мой.jpg" not in str(manifest)
    adb.close()


def test_false_faces_are_not_drawn(dataset, tmp_path):
    """Детектор «увидел» лицо в технике (low_confidence) — фото с рамками не создаётся."""
    db = initialize_database()
    gadget = store_image(ImageRepository(db), "ipad", _png())
    db.close()
    adb = initialize_analysis_database(config.analysis_db_path())
    adb.execute("INSERT INTO analysis_images (sha256, image_id, path, status) VALUES (?, ?, ?, 'done')",
                (gadget.sha256, gadget.image_id, gadget.path))
    adb.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, reject_reason, created_at) "
                "VALUES (?, ?, 40, 10, 200, 200, 0.49, 'low_confidence', 0)", (gadget.sha256, gadget.image_id))
    out = str(tmp_path / "photos")
    stats = folders.sync(adb, data_dir=config.data_dir(), collector_path=config.db_path(), out_dir=out,
                         crop=CropSettings(), log=lambda _m: None)
    assert stats["annotated"] == 0 and stats["faces"] == 0
    assert not os.path.isdir(os.path.join(out, "annotated", "example.com"))
    adb.close()
