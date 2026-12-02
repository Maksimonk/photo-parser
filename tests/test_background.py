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
    cv2.ellipse(person, (w // 2, int(h * 0.42)), (int(w * 0.28), int(h * 0.3)), 0, 0, 360, 1.0, -1)
    cv2.rectangle(person, (int(w * 0.1), int(h * 0.75)), (int(w * 0.9), h), 1.0, -1)
    img[person > 0] = (140, 160, 200)
    points = np.zeros((478, 2))
    t = np.linspace(0, 2 * np.pi, len(bgm.FACE_OVAL), endpoint=False)
    for i, idx in enumerate(bgm.FACE_OVAL):
        points[idx] = (w / 2 + 0.2 * w * np.sin(t[i]), h * 0.42 - 0.22 * h * np.cos(t[i]))
    return img, person, points


class FakeTools:
    def __init__(self, person, points):
        self._person, self._points = person, points

    def person(self, bgr):
        return cv2.resize(self._person, (bgr.shape[1], bgr.shape[0]))

    def face_points(self, bgr):
        return self._points


def test_settings_from_config_and_key():
    s = bgm.BgSettings.from_config(AnalysisConfig())
    assert s.mode == "blur_white" and s.color == "#FFFFFF" and 0 < s.blur <= 1 and 0 < s.lighten <= 1
    assert s.key() != dataclasses.replace(s, mode="white").key()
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
    alpha2, _ = bgm.person_alpha(img, person, points, exclude=[(0, 300, 60, 400)])  # голова соседа у плеча
    assert alpha2[320:390, 5:55].mean() < 0.2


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
    assert sync(dataclasses.replace(s, mode="white"))["faces_bg"] == 1  # сменили режим — только версия с фоном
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
