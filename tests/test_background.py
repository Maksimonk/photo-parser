"""Фон «как на паспорт» (D-091): линия лица не теряется, фон светлый однородный, две версии кропа."""

from __future__ import annotations

import dataclasses
import os

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from parser.analysis import background as bgm  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402


def _scene(h=400, w=300):
    """Пёстрый фон, «человек» — эллипс головы и плечи, овал лица — 36 точек контура."""
    rng = np.random.default_rng(3)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    person = np.zeros((h, w), np.float32)
    cv2.ellipse(person, (w // 2, int(h * 0.40)), (int(w * 0.36), int(h * 0.34)), 0, 0, 360, 1.0, -1)  # с волосами
    cv2.rectangle(person, (int(w * 0.1), int(h * 0.68)), (int(w * 0.9), h), 1.0, -1)  # плечи — от шеи
    img[person > 0] = (140, 160, 200)
    points = np.zeros((478, 2))
    t = np.linspace(0, 2 * np.pi, len(bgm.FACE_OVAL), endpoint=False)
    for i, idx in enumerate(bgm.FACE_OVAL):
        points[idx] = (w / 2 + 0.2 * w * np.sin(t[i]), h * 0.42 - 0.22 * h * np.cos(t[i]))
    return img, person, points


class FakeTools:
    def __init__(self, person, points, second=None):
        self._person, self._points, self._second = person, points, second

    def person(self, bgr):
        return cv2.resize(self._person, (bgr.shape[1], bgr.shape[0]))

    def parse_person(self, bgr):
        return None if self._second is None else cv2.resize(self._second, (bgr.shape[1], bgr.shape[0]))

    def face_points(self, bgr):
        return self._points


def test_settings_from_config_and_key():
    s = bgm.BgSettings.from_config(AnalysisConfig())
    assert s.mode == "white" and s.color == "#FFFFFF" and 0 < s.blur <= 1 and 0 < s.lighten <= 1
    assert s.parsing and s.check and s.fill and s.trim and s.decontaminate and s.suspicious == "keep"
    assert s.key() != dataclasses.replace(s, mode="blur_white").key()
    assert bgm.parse_color("eee") == "#EEEEEE" and bgm.parse_color("мусор") == "#FFFFFF"
    os.environ["PHOTO_PARSER_FACE_BG"] = "0"  # как в conftest: в тестах выключено
    assert not bgm.BgSettings.from_config(AnalysisConfig()).enabled


@pytest.mark.parametrize("mode", ["blur_white", "white"])
def test_face_line_kept_and_background_light_and_uniform(mode):
    img, person, points = _scene()
    s = dataclasses.replace(bgm.BgSettings(), mode=mode)
    out, info = bgm.passport_version(img, s, FakeTools(person, points))
    assert info["face_line"] == 1.0 and info["face_untouched"]  # внутри линии лица — ни пикселя не изменено
    assert info["bg_std_after"] < info["bg_std_before"] / 5  # пёстрый фон стал однородным
    assert info["bg_light_after"] > 90  # и светлым
    if mode == "white":
        assert info["bg_light_after"] > 99


def test_segmentation_miss_inside_face_does_not_cut_face_line():
    """Сегментация «потеряла» щёку — овал лица по точкам всё равно целиком в маске."""
    img, person, points = _scene()
    holed = person.copy()
    holed[150:200, 90:150] = 0  # дыра в маске внутри лица
    alpha, oval = bgm.person_alpha(img, holed, points)
    assert (alpha[oval > 0] >= 0.999).all()


def test_neighbour_head_and_stray_blobs_become_background():
    img, person, points = _scene()
    blob = person.copy()
    blob[10:60, 10:60] = 1.0  # отдельное пятно «человека» (сосед, мусор) — не связано с лицом
    alpha, _ = bgm.person_alpha(img, blob, points)
    assert alpha[20:50, 20:50].mean() < 0.1
    # сосед слева на уровне головы (его лицо — рамка сбоку): его пиксели — фон, своё тело под головой — своё
    side = person.copy()
    side[100:300, 0:40] = 1.0
    alpha2, oval = bgm.person_alpha(img, side, points, exclude=[(-80, 120, 20, 240)], trim=False)
    assert alpha2[150:250, 0:15].mean() < 0.2
    assert alpha2[350:400, 120:180].mean() > 0.9 and (alpha2[oval > 0] >= 0.999).all()


def test_no_points_still_works_without_face_line_metric():
    img, person, _ = _scene()
    out, info = bgm.passport_version(img, bgm.BgSettings(), FakeTools(person, None))
    assert out.shape == img.shape and info["face_line"] is None and info["face_points"] is False


def test_folders_write_both_versions(dataset, tmp_path, monkeypatch):
    """Папки: исходный кроп в faces/, версия с фоном — faces_bg/ с тем же именем; выключено — faces_bg не растёт."""
    import io

    from PIL import Image

    from analysis_fakes import store_image
    from parser import config
    from parser.analysis import folders
    from parser.analysis.folders import CropSettings
    from parser.analysis_db import initialize_analysis_database
    from parser.db import ImageRepository, initialize_database

    img, person, points = _scene()
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(buf, "PNG")
    db = initialize_database()
    shot = store_image(ImageRepository(db), "portrait", buf.getvalue())
    db.close()
    adb = initialize_analysis_database(config.analysis_db_path())
    adb.execute("INSERT INTO analysis_images (sha256, image_id, path, status) VALUES (?, ?, ?, 'done')",
                (shot.sha256, shot.image_id, shot.path))
    adb.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, reject_reason, created_at) "
                "VALUES (?, ?, 90, 80, 120, 150, 0.97, NULL, 0)", (shot.sha256, shot.image_id))
    monkeypatch.setattr(bgm.Tools, "get", classmethod(lambda cls, log=None: FakeTools(person, points)))
    out = str(tmp_path / "photos")
    s = dataclasses.replace(bgm.BgSettings(), enabled=True)
    sync = lambda bg: folders.sync(adb, data_dir=config.data_dir(), collector_path=config.db_path(),  # noqa: E731
                                   out_dir=out, crop=CropSettings(), log=lambda _m: None, bg=bg)
    stats = sync(s)
    assert stats["faces"] == 1 and stats["faces_bg"] == 1
    plain = [os.path.relpath(os.path.join(d, f), os.path.join(out, "faces"))
             for d, _, fs in os.walk(os.path.join(out, "faces")) for f in fs if f.endswith(".jpg")]
    with_bg = [os.path.relpath(os.path.join(d, f), os.path.join(out, "faces_bg"))
               for d, _, fs in os.walk(os.path.join(out, "faces_bg")) for f in fs if f.endswith(".jpg")]
    assert plain == with_bg  # те же имена в двух папках
    assert sync(s)["faces_bg"] == 0  # ничего не менялось — не пересобирается
    assert sync(dataclasses.replace(s, mode="blur_white"))["faces_bg"] == 1  # сменили режим — только версия с фоном
    assert "faces_bg" not in sync(dataclasses.replace(s, enabled=False))  # выключено — не трогается
    assert os.path.isfile(os.path.join(out, "faces_bg", with_bg[0]))
    adb.close()


@pytest.mark.skipif(not os.path.isfile(os.path.join(os.environ.get("PHOTO_PARSER_MODELS_DIR", "models"),
                                                    "selfie_multiclass_256x256.tflite")),
                    reason="нет модели mp_selfie (python -m scraper models download mp_selfie)")
def test_real_models_load(monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", os.environ.get("PHOTO_PARSER_MODELS_DIR", "models"))
    bgm.Tools._shared, bgm.Tools._failed = None, None
    tools = bgm.Tools.get()
    assert tools is not None
    img, _, _ = _scene()
    assert tools.person(img).shape == img.shape[:2]


def test_second_opinion_restores_lost_hair():
    """Тёмные волосы на тёмном фоне MediaPipe потерял (лицо 28247) — BiSeNet их видит: волосы остаются."""
    img, person, points = _scene()
    lost = person.copy()
    lost[60:200, 170:240] = 0  # «срезанный» бок головы у MediaPipe
    second = person.copy()
    without, _ = bgm.person_alpha(img, lost, points, trim=False)
    with_hair, _ = bgm.person_alpha(img, lost, points, second=second, trim=False)
    assert without[100:160, 200:230].mean() < 0.2 and with_hair[100:160, 200:230].mean() > 0.8


def test_outside_photo_is_background_by_geometry_not_colour():
    """Поле за краем фото — фон; чёрная одежда (тоже 0,0,0) — нет (лицо 737)."""
    from parser.analysis import frame as fr

    img, person, points = _scene()
    img[350:, :] = 0  # чёрный костюм
    frame = fr.Frame(-60, 0, 240, 400)  # кадр левее снимка шириной 300: 60 px поля слева
    outside = bgm.frame_outside(frame, (400, 300, 3))
    assert outside[:, :55].all() and not outside[:, 70:].any()
    alpha, _ = bgm.person_alpha(img, np.maximum(person, (np.arange(300) < 60)[None, :] * 1.0), points,
                                outside=np.pad(outside, ((0, 0), (0, 60)))[:, :300], trim=False)
    assert alpha[:, :50].max() < 0.05  # поле — фон
    assert alpha[360:, 120:180].mean() > 0.9  # костюм — человек


def test_check_cut_flags_straight_cut_and_missing_crown():
    img, person, points = _scene()
    ok = bgm.check_cut(bgm.person_alpha(img, person, points, trim=False)[0], points)
    assert ok["ok"], ok
    cut = person.copy()
    cut[:, 235:] = 0  # бок головы (волосы) срезан прямой, вне овала лица
    bad = bgm.check_cut(bgm.person_alpha(img, cut, points, trim=False)[0], points)
    assert not bad["ok"] and any("несимметрична" in r or "прямой" in r for r in bad["reasons"])
    bald = person.copy()
    bald[:int(points[10][1]) - 3, :] = 0  # над лбом пусто
    top = bgm.check_cut(np.maximum(bald, bgm.oval_mask(bald.shape, points)), points)
    assert any("над лбом" in r for r in top["reasons"])


def test_skip_suspicious_cut():
    s = dataclasses.replace(bgm.BgSettings(), suspicious="skip")
    assert not bgm.acceptable({"check": {"ok": False, "reasons": ["x"]}}, s)
    assert bgm.acceptable({"check": {"ok": True}}, s)
    assert bgm.acceptable({"check": {"ok": False}}, dataclasses.replace(s, suspicious="keep"))
