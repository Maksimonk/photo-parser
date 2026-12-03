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
from parser.analysis.folders import CropSettings, crop_box  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import ImageRepository, initialize_database  # noqa: E402


def test_id_crop_is_the_models_box_grown_to_3x4_like_a_passport():
    from parser.analysis import frame as fr

    s = CropSettings()
    x0, y0, x1, y1 = crop_box(400, 300, 100, 120, s)
    assert abs((x1 - x0) / (y1 - y0) - 0.75) < 0.01  # 3:4
    # рамка 100×120 +40 % = 140×168; по ширине 3:4 требует 126 — кадр 140×≈187
    assert abs((x1 - x0) - 140) <= 1 and abs((y1 - y0) - 140 / 0.75) <= 1
    assert abs((x0 + x1) / 2 - 450) <= 1  # по центру лица
    assert (300 - y0) > (y1 - 420)  # над лицом запаса больше, чем под подбородком (волосы)
    # другой запас — другой кадр (параметр настраивается)
    a = crop_box(400, 300, 100, 120, CropSettings(expand=0.15))
    assert abs((a[2] - a[0]) - 115) <= 1 and abs((a[3] - a[1]) - 115 / 0.75) <= 1  # +15 %: 115×138 → по ширине
    # общая рамка: детекторы шире/выше итоговой — кадр по самым крайним; чужая рамка — не в счёт
    face = {"x": 400, "y": 300, "w": 100, "h": 120,
            "boxes": [("scrfd", 395, 290, 110, 128), ("mp", 405, 330, 100, 100), ("other", 900, 900, 50, 50)]}
    assert fr.extent(face) == (395, 290, 505, 430)
    big = fr.id_frame(face, expand=0.4)
    assert big.size[0] == round(110 * 1.4) and big.x0 < x0 and big.y0 < y0


def test_margin_does_not_follow_one_much_wider_detector():
    """+40 % от общей рамки, но край кадра — не дальше 30 % размера лица от самого лица."""
    from parser.analysis import frame as fr

    face = {"x": 200, "y": 200, "w": 100, "h": 120, "boxes": [("mp", 170, 170, 160, 180)]}  # один обвёл шире
    assert fr.extent(face) == (170, 170, 330, 350)
    free = fr.id_frame(face, expand=0.4, max_margin=0)  # без предела: 160 × 1.4 = 224 по ширине
    assert free.size[0] == 224
    capped = fr.id_frame(face, expand=0.4, max_margin=0.3)
    # по ширине край — не дальше 30 % лица: 200 − 30 … 300 + 30 → 160, по высоте 3:4
    assert capped.size == (160, 213) and capped.x0 == 170
    # обычное лицо (детекторы согласны) — предел не мешает: тот же кадр, что без него
    calm = {"x": 200, "y": 200, "w": 100, "h": 120, "boxes": [("scrfd", 195, 195, 108, 126)]}
    assert fr.id_frame(calm, expand=0.4) == fr.id_frame(calm, expand=0.4, max_margin=0)
    # настройка — в ключе кропа: сменили предел — лица пересоберутся
    assert CropSettings().key() != CropSettings(max_margin=0.5).key()


@pytest.mark.parametrize("mode", ["trim", "cover", "blur"])
def test_other_faces_in_the_frame_are_hidden_own_face_untouched(mode):
    from parser.analysis import frame as fr
    from parser.analysis.folders import face_crop

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)  # шум: закрытое видно по разбросу
    me = {"face_id": 1, "x": 150, "y": 150, "w": 100, "h": 120}
    child = {"face_id": 2, "x": 230, "y": 250, "w": 40, "h": 48}  # маленькое лицо у плеча — в кадре
    far = {"face_id": 3, "x": 20, "y": 20, "w": 40, "h": 48}  # далеко — не в кадре
    s = CropSettings(others=mode)
    plain, _ = face_crop(img, dict(me), CropSettings(others="off"), others=[child, far])
    face = dict(me)
    hidden, _ = face_crop(img, face, s, others=[child, far])
    assert face["blurred_others"] == 1 and hidden.shape == plain.shape
    frame = folders.crop_frame(me, s)[0]
    cx0, cy0, cx1, cy1 = (int(v) for v in fr.frames_overlap(frame, (250 - 4, 274 - 4, 250 + 4, 274 + 4)))
    seen = hidden[cy0:cy1, cx0:cx1]
    if mode == "blur":
        assert seen.std() < plain[cy0:cy1, cx0:cx1].std() / 3  # черты соседа не различить
    else:  # закрыто сплошь: только серый (cover) и чёрный (подрезано)
        assert set(map(tuple, seen.reshape(-1, 3))) <= {(128, 128, 128), (0, 0, 0)}
    mx, my = 200 - frame.x0, 210 - frame.y0
    assert (hidden[my - 30:my + 30, mx - 30:mx + 30] == plain[my - 30:my + 30, mx - 30:mx + 30]).all()  # своё — как было
    # соседей нет или режим off — кроп как раньше
    alone, _ = face_crop(img, dict(me), s, others=[far])
    assert (alone == plain).all()
    # прозрачный снимок (BGRA): закрывается цвет, прозрачность — нет
    rgba = np.dstack([img, np.where(rng.random((400, 400)) > 0.5, 255, 0).astype(np.uint8)])
    a, _ = face_crop(rgba, dict(me), CropSettings(others="off"), others=[child])
    b, _ = face_crop(rgba, dict(me), s, others=[child])
    assert (a[:, :, 3] == b[:, :, 3]).all() and not (a[:, :, :3] == b[:, :, :3]).all()
    # режим — в ключе кропа: сменили — лица пересоберутся
    assert s.key() != CropSettings(others="off").key()


def test_cheek_to_cheek_neighbour_not_visible_in_crop():
    """Пара щека к щеке (как №626/№627): в кропе нет ни пикселя лица соседа, своё лицо цело."""
    from parser.analysis import frame as fr
    from parser.analysis.folders import face_crop

    img = np.full((400, 600, 3), 90, np.uint8)
    me = {"face_id": 1, "x": 180, "y": 120, "w": 130, "h": 170}
    other = {"face_id": 2, "x": 300, "y": 130, "w": 120, "h": 160}  # рамки чуть заходят друг на друга
    # лица — своим цветом (своё — синее, соседа — красное), волосы соседа — жёлтые над лицом
    cv2.ellipse(img, (245, 205), (65, 85), 0, 0, 360, (255, 0, 0), -1)
    cv2.ellipse(img, (360, 210), (60, 80), 0, 0, 360, (0, 0, 255), -1)
    cv2.ellipse(img, (375, 120), (55, 40), 0, 0, 360, (0, 255, 255), -1)
    cv2.ellipse(img, (245, 205), (65, 85), 0, 0, 360, (255, 0, 0), -1)  # своё лицо — поверх
    for mode in ("trim", "cover", "blur"):
        out, _ = face_crop(img, dict(me), CropSettings(others=mode), others=[other])
        red = (out[:, :, 2] > 200) & (out[:, :, 0] < 60) & (out[:, :, 1] < 60)
        yellow = (out[:, :, 2] > 200) & (out[:, :, 1] > 200) & (out[:, :, 0] < 60)
        # от соседа — разве что отдельные пиксели на сглаженной границе, волос нет совсем
        assert red.sum() < 0.002 * red.size and not yellow.any(), (mode, int(red.sum()))
        blue = (out[:, :, 0] > 200) & (out[:, :, 2] < 60)
        own = int(np.pi * 65 * 85 * 0.97)
        assert blue.sum() >= own, mode  # своё лицо целиком
    # сосед вне кадра — ничего не закрывается
    assert fr.neighbours(folders.crop_frame(me, CropSettings())[0], [dict(other, x=560, y=360, w=20, h=20)], me) == []


def test_frame_is_never_shifted_outside_is_black():
    from parser.analysis.folders import face_crop

    img = np.full((300, 300, 3), 128, np.uint8)
    s = CropSettings()
    box = crop_box(0, 100, 60, 60, s)  # кадр выходит за левый край — не сдвигается
    assert box[0] < 0
    face = {"x": 0, "y": 100, "w": 60, "h": 60}
    out, share = face_crop(img, face, s)
    assert share is None and out.shape[:2] == (box[3] - box[1], box[2] - box[0])
    assert (out[:, 0] == 0).all() and (out[out.shape[0] // 2, -1] == 128).all()  # слева — чёрное, лицо на месте
    assert face["black_fill"] and "чёрная" in face["level_done"][1]
    # лицо во весь исходник (уже кроп): кадр тот же, поля — чёрные (раньше бралось фото целиком)
    out, share = face_crop(img, {"x": 10, "y": 10, "w": 280, "h": 280}, s)
    assert share is None and out.shape[0] > 300 and abs(out.shape[1] / out.shape[0] - 0.75) < 0.01
    # tight — квадрат вокруг головы
    tight, _ = face_crop(img, {"x": 100, "y": 100, "w": 60, "h": 60}, CropSettings(mode="tight"))
    assert tight.shape[0] == tight.shape[1]


def test_crop_is_levelled_by_the_eye_line_even_at_the_edge():
    from parser.analysis.folders import eye_angle, face_crop

    img = np.zeros((600, 600, 3), np.uint8)
    img[:, :, 1] = 90  # фон не чёрный — видно, где залито
    # «глаза» — две точки, линия наклонена на 10° по часовой (правый на снимке ниже)
    ex, ey = 260.0, 280.0
    dx, dy = 80 * np.cos(np.radians(10)), 80 * np.sin(np.radians(10))
    pts = [[ex, ey], [ex + dx, ey + dy], [300, 320], [270, 350], [330, 350]]
    for x, y in pts[:2]:
        cv2.circle(img, (int(round(x)), int(round(y))), 6, (255, 255, 255), -1)
    face = {"x": 240, "y": 240, "w": 120, "h": 140, "landmarks_json": json.dumps(pts)}
    assert eye_angle(face) == pytest.approx(10, abs=1e-6)
    assert eye_angle({"landmarks": None}) is None and eye_angle({"landmarks_json": "oops"}) is None
    flat, _ = face_crop(img, dict(face), CropSettings(level=False))
    level, _ = face_crop(img, dict(face), CropSettings())
    assert level.shape == flat.shape and not np.array_equal(level, flat)

    def eye_rows(crop):
        ys, xs = np.nonzero(crop[:, :, 0] > 128)
        left, right = ys[xs < crop.shape[1] / 2], ys[xs >= crop.shape[1] / 2]
        return left.mean(), right.mean()

    lf, rf = eye_rows(flat)
    ll, rl = eye_rows(level)
    assert rf - lf > 10 and abs(rl - ll) < 1.5  # после выпрямления глаза на одной высоте
    # лицо у края: поворачивается всё равно, кадр тот же, а за краем фото — чёрное
    edge = {**face, "x": 0, "y": 240, "landmarks_json": json.dumps([[x - 240, y] for x, y in pts])}
    a, _ = face_crop(img, dict(edge), CropSettings(level=False))
    b, _ = face_crop(img, edge, CropSettings())
    assert a.shape == b.shape and not np.array_equal(a, b)
    assert edge["level_done"][0] == pytest.approx(10, abs=1e-6) and "чёрная" in edge["level_done"][1]
    assert (b[:, 0, 1] == 0).any()  # чёрное у левого края


def test_level_votes_and_frame_geometry():
    """Наклон — медиана голосов (глаза + оценщики позы); кадр — повёрнутый прямоугольник вокруг центра лица."""
    from parser.analysis import frame as fr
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
    assert lv.decide(lvl) == (lvl.measured, f"выпрямлено на {lvl.measured:+.1f}° (медиана голосов)")
    assert lv.decide(turned)[0] == 0.0 and lv.decide(None)[0] == 0.0
    assert "не поворачиваю" in lv.decide(lv.Level(40.0, {}))[1]
    # углы кадра в осях фото: прямоугольник, повёрнутый по часовой на угол, вокруг центра лица
    frame = fr.Frame(0, 0, 100, 200, 90.0, 50.0, 100.0)
    corners = [tuple(round(v, 6) for v in c) for c in frame.corners()]
    assert corners == [(150.0, 50.0), (150.0, 150.0), (-50.0, 150.0), (-50.0, 50.0)]
    assert not frame.inside(100, 200) and fr.Frame(10, 10, 50, 50).inside(100, 100)
    # чужое лицо в осях кропа (для размытия соседей): без поворота — сдвиг на угол кадра
    assert fr.frames_overlap(fr.Frame(10, 20, 110, 220), (0, 0, 30, 40)) == (0.0, 0.0, 20.0, 20.0)
    assert fr.frames_overlap(fr.Frame(10, 20, 110, 220), (500, 500, 530, 540)) is None
    d = frame.as_dict()
    assert d["angle"] == 90.0 and len(d["corners"]) == 4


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
    assert stats == {"raw": 2, "faces": 4, "annotated": 2, "removed": 0, "errors": 0, "leveled": 0}
    raw = sorted(os.listdir(os.path.join(out, "raw", "example.com")))
    assert raw == sorted([f"{team.image_id}.png", f"{close.image_id}.png"])  # имя — только номер фото (D-096)
    # раскладка по решению: годные — faces/accepted/<домен>/
    # кроп-исходник (лицо во весь снимок): тот же кадр «как на документы», поля за краем — чёрные
    close_fid = adb.query_one("SELECT face_id FROM faces WHERE sha256 = ?", (close.sha256,))["face_id"]
    close_crop = cv2.imread(os.path.join(out, "faces", "accepted", "example.com", f"{close_fid}.jpg"))
    assert close_crop.shape[0] > 120 and abs(close_crop.shape[1] / close_crop.shape[0] - 0.75) < 0.02
    level = adb.query_one("SELECT note FROM face_level WHERE face_id = (SELECT face_id FROM faces WHERE sha256 = ?)",
                          (close.sha256,))
    assert "чёрная" in level["note"]
    # флаг прежних версий «фото целиком» закрывается сам при пересборке лица
    fid = adb.query_one("SELECT face_id FROM faces WHERE sha256 = ?", (close.sha256,))["face_id"]
    adb.execute("INSERT INTO review_flags (face_id, attribute_or_check, reason, severity, status, created_at) "
                "VALUES (?, 'face_crop', 'face_fills_frame', 0.5, 'open', 0)", (fid,))
    stats = sync(crop=CropSettings(expand=0.5))
    assert stats["faces"] == 4
    assert adb.query_one("SELECT status FROM review_flags WHERE attribute_or_check = 'face_crop'")["status"] == "resolved"
    sync()
    faces_dir = os.path.join(out, "faces", "accepted", "example.com")
    blurry_dir = os.path.join(out, "faces", "rejected", "blurry", "example.com")
    team_ids = {r["x"]: r["face_id"] for r in adb.query_all("SELECT x, face_id FROM faces WHERE sha256 = ?",
                                                             (team.sha256,))}
    names = sorted((n for n in os.listdir(faces_dir) if n != f"{close_fid}.jpg"), key=lambda n: int(n[:-4]))
    # 4 рамки, ложное (low_confidence) — не лицо: 3 файла, по одному на человека; размытое — в rejected/blurry;
    # имя кропа — номер лица (face_id)
    assert names == [f"{team_ids[x]}.jpg" for x in (20, 120)]
    assert os.listdir(blurry_dir) == [f"{team_ids[220]}.jpg"]
    face = cv2.imread(os.path.join(faces_dir, names[0]))
    assert abs(face.shape[1] - 40 * 1.4) <= 2 and abs(face.shape[1] / face.shape[0] - 0.75) < 0.03
    ann = cv2.imread(os.path.join(out, "annotated", "example.com", f"{team.image_id}.jpg"))
    assert ann.shape[:2] == (240, 320)
    # повторный запуск — ничего нового
    assert sync() == {"raw": 0, "faces": 0, "annotated": 0, "removed": 0, "errors": 0, "leveled": 0}
    # другие параметры кропа — лица пересобраны, остальное нет
    stats = sync(crop=CropSettings(mode="tight"))
    assert stats["faces"] == 4 and stats["raw"] == 0 and stats["annotated"] == 2  # рамки на фото — кадры кропов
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


def test_deleted_photo_is_skipped_not_reported_unreadable(dataset, tmp_path):
    """Снимок удалён (файл в карантине collector/deleted/): папка лиц его не читает и не ругается."""
    db = initialize_database()
    gone = store_image(ImageRepository(db), "gone", _png())
    db.close()
    os.remove(os.path.join(config.data_dir(), gone.path))  # как перенос в карантин
    adb = initialize_analysis_database(config.analysis_db_path())
    adb.execute("INSERT INTO analysis_images (sha256, image_id, path, status, reject_reason) "
                "VALUES (?, ?, ?, 'rejected', 'source_deleted')", (gone.sha256, gone.image_id, gone.path))
    adb.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, reject_reason, created_at) "
                "VALUES (?, ?, 40, 10, 100, 120, 0.95, 'source_deleted', 0)", (gone.sha256, gone.image_id))
    logs: list[str] = []
    stats = folders.sync(adb, data_dir=config.data_dir(), collector_path=config.db_path(),
                         out_dir=str(tmp_path / "photos"), crop=CropSettings(), log=logs.append)
    assert stats["errors"] == 0 and stats["faces"] == 0 and not [m for m in logs if "не читается" in m]
    adb.close()


def test_crop_is_rebuilt_when_a_neighbour_face_goes_away(dataset, tmp_path):
    db = initialize_database()
    pair = store_image(ImageRepository(db), "pair", _png())
    db.close()
    adb = initialize_analysis_database(config.analysis_db_path())
    adb.execute("INSERT INTO analysis_images (sha256, image_id, path, status) VALUES (?, ?, ?, 'done')",
                (pair.sha256, pair.image_id, pair.path))
    for x, y, w, h in ((100, 60, 80, 100), (180, 140, 40, 48)):  # два лица рядом: каждое в кадре соседа
        adb.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 0.95, 0)", (pair.sha256, pair.image_id, x, y, w, h))
    out = str(tmp_path / "photos")
    sync = lambda: folders.sync(adb, data_dir=config.data_dir(), collector_path=config.db_path(),  # noqa: E731
                                out_dir=out, crop=CropSettings(), log=lambda _m: None)
    assert sync()["faces"] == 2
    manifest = json.load(open(os.path.join(out, "faces", ".manifest.json"), encoding="utf-8"))
    assert all(";hide=" in sig for sig in manifest["files"].values())  # кого размыли — в подписи файла
    assert sync()["faces"] == 0
    # соседа отметили «не лицо» — кроп первого лица пересобран без размытия, файл соседа убран
    adb.execute("UPDATE faces SET reject_reason = 'not_face' WHERE x = 180")
    stats = sync()
    assert stats["faces"] == 1 and stats["removed"] == 1
    manifest = json.load(open(os.path.join(out, "faces", ".manifest.json"), encoding="utf-8"))
    assert len(manifest["files"]) == 1 and ";hide=" not in next(iter(manifest["files"].values()))
    adb.close()


def test_legacy_names_are_renamed_not_rebuilt(dataset, tmp_path):
    """Прежние имена (номер_подпись_faceN) — переименовываются на месте, кроп не пересчитывается."""
    out = tmp_path / "photos"
    faces = out / "faces" / "accepted" / "example.com"
    faces.mkdir(parents=True)
    (faces / "003679_Сборная_face2.jpg").write_bytes(b"crop")
    (faces / "чужой_face1.jpg").write_bytes(b"x")  # не из манифеста — не трогаем
    json.dump({"params": "p", "files": {"accepted/example.com/003679_Сборная_face2.jpg": "41:p:1,2,3,4,0.0"}},
              open(out / "faces" / ".manifest.json", "w", encoding="utf-8"))
    ann = out / "annotated" / "example.com"
    ann.mkdir(parents=True)
    (ann / "003679_Сборная.jpg").write_bytes(b"ann")
    json.dump({"params": "v", "files": {"example.com/003679_Сборная.jpg": "[]"}},
              open(out / "annotated" / ".manifest.json", "w", encoding="utf-8"))

    man = folders._Manifest(str(out / "faces"))
    assert folders._rename_legacy(str(out / "faces"), man, folders._legacy_face_name) == 1
    assert sorted(os.listdir(faces)) == ["41.jpg", "чужой_face1.jpg"] and (faces / "41.jpg").read_bytes() == b"crop"
    assert folders._Manifest(str(out / "faces")).files == {"accepted/example.com/41.jpg": "41:p:1,2,3,4,0.0"}
    man = folders._Manifest(str(out / "annotated"))
    assert folders._rename_legacy(str(out / "annotated"), man, folders._legacy_photo_name) == 1
    assert os.listdir(ann) == ["3679.jpg"]
