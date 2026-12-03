"""Фон «как на паспорт» (D-091, D-093): человек бит в бит, фон белый, граница чёткая, маска хранится."""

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


class FakeCutter:
    """Как сервис bgremove / BiRefNet: маска по «вероятности» сцены через тот же bgremove.cutout."""

    name, where = "birefnet", "fake"

    def __init__(self, person):
        self.person = person
        self.calls = 0

    def mask(self, bgr, points, neighbours, outside, trim):
        self.calls += 1
        prob = cv2.resize(self.person, (bgr.shape[1], bgr.shape[0]))
        return bgm.cutout.person_mask(prob, points, neighbours=neighbours, outside=outside, trim=trim)[0]


MP = bgm.BgSettings(engine="mediapipe")


def _mask(img, prob, points, **kw):
    return bgm.cutout.person_mask(prob, points, **kw)


def test_settings_from_config_and_key(monkeypatch):
    s = bgm.BgSettings.from_config(AnalysisConfig())
    assert s.mode == "white" and s.color == "#FFFFFF" and s.engine == "auto" and s.mask and not s.service
    assert s.parsing and s.check and s.fill and s.trim and s.suspicious == "keep"
    assert not hasattr(s, "blur") and not hasattr(s, "lighten")  # размытия и осветления больше нет (D-093)
    assert s.key("birefnet") != s.key("mediapipe")  # сменился движок — пересчитать
    assert s.key() == dataclasses.replace(s, service="http://x:1", mask=False).key()  # адрес и маска — не в счёт
    assert bgm.parse_color("eee") == "#EEEEEE" and bgm.parse_color("мусор") == "#FFFFFF"
    monkeypatch.setenv("PHOTO_PARSER_BGREMOVE_KEY", "k-env")
    cfg = AnalysisConfig()
    cfg.face_bg_service = "http://127.0.0.1:8080"
    s2 = bgm.BgSettings.from_config(cfg)
    assert s2.service_key == "k-env" and "k-env" not in repr(s2) and "service_key" not in s2.public()
    monkeypatch.setenv("PHOTO_PARSER_FACE_BG", "0")  # как в conftest: в тестах выключено
    assert not bgm.BgSettings.from_config(AnalysisConfig()).enabled


def test_retired_blur_settings_are_ignored_silently():
    from parser.analysis.config import config_from_dict

    warnings = []
    cfg = config_from_dict({"face_bg_mode": "blur_white", "face_bg_blur": 0.6, "face_bg_lighten": 0.9,
                            "face_bg_decontaminate": True, "face_bg_service": "http://h:8080/"}, warn=warnings.append)
    assert warnings == [] and cfg.face_bg_service == "http://h:8080"
    config_from_dict({"face_bg_service": "ftp://x"}, warn=warnings.append)
    assert warnings and "face_bg_service" in warnings[0]


@pytest.mark.parametrize("engine", ["mediapipe", "cutter"])
def test_person_pixels_untouched_and_background_pure_white(engine):
    """Главное правило владельца: внутри маски ни один пиксель не меняется; фон — ровно белый, без смешивания."""
    img, person, points = _scene()
    cutter = FakeCutter(person) if engine == "cutter" else None
    cut = bgm.passport_version(img, MP, FakeTools(person, points), cutter=cutter)
    m = cut.mask > 0
    assert set(np.unique(cut.mask)) <= {0, 1}  # маска бинарная — граница чёткая
    assert np.array_equal(cut.image[m], img[m])  # человек — бит в бит
    assert (cut.image[~m] == 255).all()  # фон — ровно белый, без «хвостов»
    assert cut.info["person_untouched"] and cut.info["face_untouched"] and cut.info["face_line"] == 1.0
    assert cut.info["engine"].startswith("birefnet" if cutter else "mediapipe")
    assert cut.info["bg_light_after"] > 99 and cut.info["bg_std_after"] < 0.5
    assert set(np.unique(cut.mask_image())) <= {0, 255}  # то, что хранится: чёрно-белый PNG


def test_segmentation_miss_inside_face_does_not_cut_face_line():
    """Сегментация «потеряла» щёку — овал лица по точкам всё равно целиком в маске (и у сервиса)."""
    img, person, points = _scene()
    holed = person.copy()
    holed[150:200, 90:150] = 0  # дыра в маске внутри лица
    mask, oval = _mask(img, holed, points)
    assert (mask[oval > 0] == 1).all()

    class Holey:  # сервис вернул маску с дырой в лице — овал всё равно человек
        name, where = "birefnet", "x"

        def mask(self, bgr, *a):
            return (holed > 0.5).astype(np.uint8)

    cut = bgm.passport_version(img, MP, FakeTools(person, points), cutter=Holey())
    assert (cut.mask[oval > 0] == 1).all() and cut.info["face_untouched"]


def test_neighbour_head_and_stray_blobs_become_background():
    img, person, points = _scene()
    blob = person.copy()
    blob[10:60, 10:60] = 1.0  # отдельное пятно «человека» (сосед, мусор) — не связано с лицом
    mask, _ = _mask(img, blob, points)
    assert mask[20:50, 20:50].mean() < 0.1
    # сосед слева на уровне головы (его лицо — рамка сбоку): его пиксели — фон, своё тело под головой — своё
    side = person.copy()
    side[100:300, 0:40] = 1.0
    mask2, oval = _mask(img, side, points, neighbours=[(-80, 120, 20, 240)], trim=False)
    assert mask2[150:250, 0:15].mean() < 0.2
    assert mask2[350:400, 120:180].mean() > 0.9 and (mask2[oval > 0] == 1).all()


def test_no_points_still_works_without_face_line_metric():
    img, person, _ = _scene()
    cut = bgm.passport_version(img, MP, FakeTools(person, None))
    assert cut.image.shape == img.shape and cut.info["face_line"] is None and cut.info["face_points"] is False


def test_engine_choice(monkeypatch):
    from parser.analysis import models

    bgm._cutters.clear()
    assert bgm.cutter_for(bgm.BgSettings(engine="mediapipe")) is None
    monkeypatch.setattr(models, "is_available", lambda name, directory=None: False)
    assert bgm.cutter_for(bgm.BgSettings(engine="auto")) is None  # нет весов и сервиса — MediaPipe
    svc = bgm.cutter_for(bgm.BgSettings(engine="auto", service="http://127.0.0.1:9", service_key="k"))
    assert svc is not None and svc.where == "http://127.0.0.1:9" and svc.client.key == "k"
    bgm._cutters.clear()


def test_folders_write_both_versions(dataset, tmp_path, monkeypatch):
    """Папки: исходный кроп в faces/, белый фон — faces_bg/, маска — faces_mask/ (те же имена, PNG);
    выключено — не трогаются."""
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
    monkeypatch.setattr(bgm.Tools, "get", classmethod(lambda cls, log=None, **kw: FakeTools(person, points)))
    cutter = FakeCutter(person)
    monkeypatch.setattr(bgm, "cutter_for", lambda s, log=None: None if s.engine == "mediapipe" else cutter)
    out = str(tmp_path / "photos")
    s = dataclasses.replace(bgm.BgSettings(), enabled=True)
    sync = lambda bg: folders.sync(adb, data_dir=config.data_dir(), collector_path=config.db_path(),  # noqa: E731
                                   out_dir=out, crop=CropSettings(), log=lambda _m: None, bg=bg)
    def files(folder, ext):
        root = os.path.join(out, folder)
        return sorted(os.path.splitext(os.path.relpath(os.path.join(d, f), root))[0]
                      for d, _, fs in os.walk(root) for f in fs if f.endswith(ext))

    stats = sync(s)
    assert stats["faces"] == 1 and stats["faces_bg"] == 1 and stats["faces_mask"] == 1 and cutter.calls == 1
    plain = files("faces", ".jpg")
    assert plain == files("faces_bg", ".png") == files("faces_mask", ".png")  # те же имена в трёх папках
    crop = cv2.imread(os.path.join(out, "faces", plain[0] + ".jpg"))
    white = cv2.imread(os.path.join(out, "faces_bg", plain[0] + ".png"))
    mask = cv2.imread(os.path.join(out, "faces_mask", plain[0] + ".png"), cv2.IMREAD_GRAYSCALE)
    assert white.shape == crop.shape and mask.shape == crop.shape[:2] and set(np.unique(mask)) <= {0, 255}
    assert (white[mask == 0] == 255).all() and (mask == 255).any()
    assert sync(s)["faces_bg"] == 0  # ничего не менялось — не пересобирается
    assert sync(dataclasses.replace(s, color="#EBEBEB"))["faces_bg"] == 1  # сменили цвет — только версия с фоном
    assert sync(dataclasses.replace(s, color="#EBEBEB", engine="mediapipe"))["faces_bg"] == 1  # сменили движок
    assert "faces_bg" not in sync(dataclasses.replace(s, enabled=False))  # выключено — не трогается
    assert os.path.isfile(os.path.join(out, "faces_bg", plain[0] + ".png"))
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
    s = dataclasses.replace(MP, trim=False)
    without = bgm.passport_version(img, dataclasses.replace(s, parsing=False), FakeTools(lost, points, second)).mask
    with_hair = bgm.passport_version(img, s, FakeTools(lost, points, second)).mask
    assert without[100:160, 200:230].mean() < 0.2 and with_hair[100:160, 200:230].mean() > 0.8


def test_outside_photo_is_background_by_geometry_not_colour():
    """Поле за краем фото — фон; чёрная одежда (тоже 0,0,0) — нет (лицо 737)."""
    from parser.analysis import frame as fr

    img, person, points = _scene()
    img[350:, :] = 0  # чёрный костюм
    frame = fr.Frame(-60, 0, 240, 400)  # кадр левее снимка шириной 300: 60 px поля слева
    outside = bgm.frame_outside(frame, (400, 300, 3))
    assert outside[:, :55].all() and not outside[:, 70:].any()
    mask, _ = _mask(img, np.maximum(person, (np.arange(300) < 60)[None, :] * 1.0), points,
                    outside=np.pad(outside, ((0, 0), (0, 60)))[:, :300], trim=False)
    assert mask[:, :50].max() == 0  # поле — фон
    assert mask[360:, 120:180].mean() > 0.9  # костюм — человек


def test_check_cut_flags_straight_cut_and_missing_crown():
    img, person, points = _scene()
    ok = bgm.check_cut(_mask(img, person, points, trim=False)[0], points)
    assert ok["ok"], ok
    cut = person.copy()
    cut[:, 235:] = 0  # бок головы (волосы) срезан прямой, вне овала лица
    bad = bgm.check_cut(_mask(img, cut, points, trim=False)[0], points)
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
