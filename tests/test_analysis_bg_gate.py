"""Ревью 4.12: белый фон — только годным лицам, предохранитель сервиса, манифесты папок по ходу."""

from __future__ import annotations

import dataclasses
import io
import json
import os

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from test_background import FakeCutter, FakeTools, _scene  # noqa: E402

from parser.analysis import background as bgm  # noqa: E402


@pytest.fixture
def photos(dataset, tmp_path, monkeypatch):
    """Два лица на снимке-портрете: годное и «мелкое»; модели фона — подставные."""
    from PIL import Image

    from analysis_fakes import store_image
    from parser import config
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
    adb.execute("INSERT INTO faces (face_id, sha256, image_id, x, y, w, h, det_score, reject_reason, created_at) "
                "VALUES (1, ?, ?, 90, 80, 120, 150, 0.97, NULL, 0)", (shot.sha256, shot.image_id))
    adb.execute("INSERT INTO faces (face_id, sha256, image_id, x, y, w, h, det_score, reject_reason, created_at) "
                "VALUES (2, ?, ?, 10, 10, 30, 36, 0.97, 'too_small', 0)", (shot.sha256, shot.image_id))
    monkeypatch.setattr(bgm.Tools, "get", classmethod(lambda cls, log=None, **kw: FakeTools(person, points)))
    cutter = FakeCutter(person)
    monkeypatch.setattr(bgm, "cutter_for", lambda s, log=None: None if s.engine == "mediapipe" else cutter)
    out = str(tmp_path / "photos")

    def sync(bg=None, **kw):
        from parser.analysis import folders
        from parser.analysis.folders import CropSettings

        return folders.sync(adb, data_dir=config.data_dir(), collector_path=config.db_path(), out_dir=out,
                            crop=CropSettings(), log=kw.pop("log", lambda _m: None),
                            bg=bg or dataclasses.replace(bgm.BgSettings(), enabled=True), **kw)

    yield type("P", (), {"adb": adb, "out": out, "sync": staticmethod(sync), "cutter": cutter})
    adb.close()


def _bg_files(out):
    root = os.path.join(out, "faces_bg")
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs
                  if f.endswith(".png"))


def test_white_background_only_for_accepted_faces_and_follows_the_face(photos, monkeypatch):
    from parser.analysis import completeness

    monkeypatch.setenv("PHOTO_PARSER_FACE_BG", "1")
    from parser.analysis.config import AnalysisConfig

    stats = photos.sync()
    assert stats["faces"] == 2 and stats["faces_bg"] == 1 and photos.cutter.calls == 1  # только годное
    assert all(p.startswith("accepted") for p in _bg_files(photos.out))
    cfg = dataclasses.replace(AnalysisConfig(), face_bg_enabled=True)
    assert completeness.accepted_without_bg(cfg, photos.out).count == 0
    # критерии сменились: второе лицо стало годным — досчитать (проверка полноты его видит)
    photos.adb.execute("UPDATE faces SET reject_reason = NULL WHERE face_id = 2")
    photos.sync(bg=dataclasses.replace(bgm.BgSettings(), enabled=False))  # кропы переехали, фон выключен
    assert completeness.accepted_without_bg(cfg, photos.out).count == 1
    assert photos.sync()["faces_bg"] == 1 and photos.cutter.calls == 2
    # годное лицо стало негодным: готовый белый фон переносится, а не считается и не стирается
    photos.adb.execute("UPDATE faces SET reject_reason = 'blurry' WHERE face_id = 1")
    stats = photos.sync()
    assert photos.cutter.calls == 2 and stats.get("bg_moved") == 1
    assert len(_bg_files(photos.out)) == 2


def test_unreachable_service_trips_breaker_once_and_defers(photos, monkeypatch):
    from bgremove.client import ServiceError

    clock = [100.0]
    svc = bgm._Service("http://127.0.0.1:9", "secret", clock=lambda: clock[0])
    calls = {"health": 0, "mask": 0}

    def health():
        calls["health"] += 1
        if calls["health"] == 1:
            return {"ok": True}
        raise ServiceError("connection refused")

    def mask(*_a, **_k):
        calls["mask"] += 1
        raise ServiceError("timed out")

    monkeypatch.setattr(svc._probe, "health", health)
    monkeypatch.setattr(svc.client, "mask", mask)
    for _ in range(bgm.SERVICE_FAILS_TO_OPEN - 1):
        with pytest.raises(ServiceError):
            svc.mask(np.zeros((4, 4, 3), np.uint8), None, [], None, True)
    with pytest.raises(bgm.ServiceDown):
        svc.mask(np.zeros((4, 4, 3), np.uint8), None, [], None, True)
    with pytest.raises(bgm.ServiceDown):  # разомкнут: сервис даже не вызывается
        svc.mask(np.zeros((4, 4, 3), np.uint8), None, [], None, True)
    assert calls["mask"] == bgm.SERVICE_FAILS_TO_OPEN
    clock[0] += bgm.SERVICE_PAUSE + 1  # пауза кончилась: короткая проверка /health — не отвечает
    with pytest.raises(bgm.ServiceDown):
        svc.mask(np.zeros((4, 4, 3), np.uint8), None, [], None, True)
    assert calls["mask"] == bgm.SERVICE_FAILS_TO_OPEN and calls["health"] == 2
    # папки: сервис лёг — одна строка в журнал, белый фон отложен, манифест не помечает его сделанным
    photos.adb.execute("UPDATE faces SET reject_reason = NULL WHERE face_id = 2")

    class Down:
        name, where = "birefnet", "svc"

        def __init__(self):
            self.calls = 0

        def mask(self, *a):
            self.calls += 1
            raise bgm.ServiceDown("сервис фона недоступен")

    down = Down()
    monkeypatch.setattr(bgm, "cutter_for", lambda s, log=None: down)
    lines = []
    stats = photos.sync(log=lines.append)
    assert down.calls == 1 and stats["faces_bg"] == 0 and "bg_paused" in stats
    assert sum("сервис фона" in line for line in lines) == 1


def test_manifests_are_saved_while_the_pass_runs(photos, monkeypatch):
    from parser.analysis import folders

    monkeypatch.setattr(folders, "SAVE_EVERY_SECONDS", 0.0)
    real = folders._write_jpeg
    seen = {"n": 0}

    def crash_after_first(path, image):
        real(path, image)
        seen["n"] += 1
        if seen["n"] == 3:  # рамки, первый кроп, второй кроп — обрыв посреди прохода
            raise KeyboardInterrupt

    monkeypatch.setattr(folders, "_write_jpeg", crash_after_first)
    with pytest.raises(KeyboardInterrupt):
        photos.sync()
    monkeypatch.setattr(folders, "_write_jpeg", real)
    # первый кроп уже в манифесте: следующий проход его не пересчитает и не оставит сиротой
    with open(os.path.join(photos.out, "faces", ".manifest.json"), encoding="utf-8") as fh:
        assert len(json.load(fh)["files"]) == 1
    stats = photos.sync()
    assert stats["faces"] == 1 and stats["faces_bg"] == 1  # досчитан только второй кроп и его белый фон


def test_service_key_is_not_written_to_analysis_state(dataset):
    from parser.analysis import completeness
    from parser.analysis.config import AnalysisConfig
    from parser.analysis_db import initialize_analysis_database

    cfg = dataclasses.replace(AnalysisConfig(), face_bg_service_key="TOPSECRET", face_bg_service="http://x")
    assert "face_bg_service_key" not in completeness.settings_digest(cfg)
    db = initialize_analysis_database()
    try:
        with db.transaction():  # отпечаток прежней версии с ключом внутри
            completeness.write_manifest(db, {"fingerprint": {"settings": {"face_bg_service_key": "TOPSECRET",
                                                                          "x": 1}}}, 1.0)
        with db.transaction():
            assert completeness.scrub_secrets(db, 2.0) is True
            assert completeness.scrub_secrets(db, 3.0) is False
        raw = db.query_one("SELECT value_json FROM analysis_state WHERE key = 'manifest'")["value_json"]
        assert "TOPSECRET" not in raw and '"x": 1' in raw
    finally:
        db.close()
