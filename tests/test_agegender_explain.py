"""Разбор возраста и пола в карточке лица, отчёт исследования (дашборд и ``agegender report``)."""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from parser.analysis import agegender, agegender_explain as ae, agegender_report, review  # noqa: E402
from parser.analysis import multimodel as mm  # noqa: E402
from parser.analysis.detectors import Detection  # noqa: E402
from parser.analysis.taxonomy import EnsembleRules  # noqa: E402
from parser.analysis.zoo.base import FaceContext, Prediction  # noqa: E402

LM = [[110.0, 120.0], [170.0, 132.0], [140.0, 150.0], [118.0, 175.0], [162.0, 178.0]]
RULE = """
version: 1
flip: []
mivolo: {margin: 0.2}
age: {members: [mivolo], variants: {mivolo: p}, mode: mean, calibration: {mivolo: [1.0, 0.0]}, weights: {mivolo: 1.0}}
gender: {members: [mivolo], variants: {mivolo: p}, weights: {mivolo: 1.0}, bias: 0.0}
test:
  utkface:
    faces: 100
    выбрано:
      age: {mae: 3.6, bands: {26-35: {n: 40, mae: 3.1, bias: 0.6}, 66-120: {n: 9, mae: 6.9, bias: -5.0}}}
      gender: {balanced_accuracy: 0.99, bands: {26-35: {n: 40, accuracy: 0.995}}}
    сейчас:
      age: {mae: 5.4, bands: {26-35: {n: 40, mae: 3.9, bias: -0.2}}}
      gender: {balanced_accuracy: 0.85, answered: 0.87, bands: {26-35: {n: 40, accuracy: 0.94}}}
    mivolo/p:
      age: {mae: 3.6, bands: {26-35: {n: 40, mae: 3.1}}}
  celeba:
    faces: 50
    выбрано: {gender: {balanced_accuracy: 0.995}}
    сейчас: {gender: {balanced_accuracy: 0.97}}
"""


class Fake:
    """Модель возраста и пола: ответ по тому, зеркальный ли кадр (левая половина ярче)."""

    def __init__(self, name, direct, mirrored, margin=0.2):
        self.name, self.version, self.margin = name, f"{name}-v", margin
        self.answers = {"p": direct, "f": mirrored}

    def predict(self, ctx):
        h, w = ctx.bgr.shape[:2]
        flipped = ctx.bgr[:, : w // 2].mean() < ctx.bgr[:, w // 2:].mean()
        male, age = self.answers["f" if flipped else "p"]
        return [Prediction.categorical("gender", {"male": male, "female": 1 - male}),
                Prediction.numeric("age_estimate", age, 0.8)]


@pytest.fixture
def world(tmp_path, monkeypatch):
    path = tmp_path / "age_gender_selected.yaml"
    path.write_text(RULE, encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_AGE_GENDER", str(path))
    data = tmp_path / "data"
    data.mkdir()
    img = np.full((300, 280, 3), 100, np.uint8)
    img[:, :140] = 160  # левая половина ярче: по ней заглушки отличают отражение
    cv2.imwrite(str(data / "a.png"), img)
    db = initialize(tmp_path)
    now = time.time()
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, path, width, height, status) VALUES ('s', 'a.png', 280, 300, 'done')")
        db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, landmarks_json, created_at) "
                   "VALUES (1, 's', 90, 90, 100, 120, 0.95, ?, 0)", (json.dumps(LM),))
    with db.transaction():
        mm.store_predictions(db, 1, "mivolo", "v", [Prediction.categorical("gender", {"male": .9, "female": .1}),
                                                   Prediction.numeric("age_estimate", 30.0, .8)], now)
        mm.store_predictions(db, 1, "fairface", "v", [Prediction.categorical("gender", {"male": .3, "female": .7}),
                                                     Prediction.numeric("age_estimate", 45.0, .5)], now)
        mm.recompute_ensemble(db, 1, EnsembleRules(), now)
    yield db, str(data), str(tmp_path / "cache")
    db.close()


def initialize(tmp_path):
    from parser.analysis_db import initialize_analysis_database

    return initialize_analysis_database(str(tmp_path / "analysis.sqlite"))


def test_stored_shows_models_rule_and_honest_accuracy(world):
    db, data, cache = world
    out = ae.explain(db, 1, data_dir=data, cache_dir=cache)
    assert [m["name"] for m in out["models"]] == ["mivolo", "fairface"]  # MiVOLO — первой
    assert out["models"][0]["male"] == pytest.approx(0.9) and out["models"][1]["group"] == "36-50"
    # итог — по правилу (MiVOLO), а не средним: модели спорят о поле
    assert out["effective"] == {"gender": "male", "gender_source": "model", "age": 30.0, "age_source": "model",
                                "age_group": "26-35", "age_group_source": "model"}
    assert out["rule"]["applied"] and "итог — ответ mivolo" in out["rule"]["text"]
    acc = out["accuracy"]
    assert acc["band"] == "26-35" and acc["age_mae"] == 3.1 and acc["gender_accuracy"] == 0.995
    assert "ошибка ±3.1 года" in acc["text"] and "99.5 %" in acc["text"]
    assert "live" not in out and ae.explain(db, 99, data_dir=data, cache_dir=cache) is None


def test_manual_label_beats_the_model_and_sets_the_group(world):
    db, data, cache = world
    review.set_label(db, 1, "age_estimate", "70", reviewer="me", now=time.time())
    review.set_label(db, 1, "gender", "female", reviewer="me", now=time.time())
    out = ae.explain(db, 1, data_dir=data, cache_dir=cache)
    assert out["effective"]["gender"] == "female" and out["effective"]["gender_source"] == "manual"
    assert out["effective"]["age"] == 70.0 and out["effective"]["age_group"] == "65+"
    assert out["effective"]["age_group_source"] == "manual_age"
    assert out["accuracy"]["band"] == "66-120" and "молодит на 5.0" in out["accuracy"]["text"]
    # ансамбль (ответ моделей) не трогается — метка только сильнее
    assert out["ensemble"]["gender"] == "male" and out["ensemble"]["age"] == pytest.approx(30.0)
    review.set_label(db, 1, "gender", "unable_to_identify", reviewer="me", now=time.time())
    assert ae.explain(db, 1, data_dir=data, cache_dir=cache)["effective"]["gender"] is None


def test_live_shows_direct_mirrored_and_what_each_model_saw(world):
    db, data, cache = world
    from parser.analysis.zoo.attributes import FairFace

    fair = Fake("fairface", (0.3, 44.0), (0.4, 46.0))
    fair._DLIB_EYES, fair.PADDING = FairFace._DLIB_EYES, FairFace.PADDING
    models = {"mivolo": Fake("mivolo", (0.8, 31.0), (0.7, 33.0)), "fairface": fair,
              "clip_b16": Fake("clip_b16", (0.6, 40.0), (0.6, 40.0))}
    out = ae.explain(db, 1, data_dir=data, cache_dir=cache, live_run=True, models=models)
    live = out["live"]
    mv = live["models"]["mivolo"]
    assert mv["direct"]["age"] == 31.0 and mv["mirrored"]["age"] == 33.0
    assert mv["merged"] == mv["direct"] and "только прямой" in mv["merge_rule"]  # отражения нет в правиле
    # MiVOLO видит рамку с полем 0.2: 90−20 … 190+20 по x, 90−24 … 210+24 по y
    assert mv["seen"] == [[70, 66], [210, 66], [210, 234], [70, 234]]
    assert mv["seen_mirrored"] == [[210, 66], [70, 66], [70, 234], [210, 234]]  # в осях исходного фото
    # FairFace — по глазам: кусок повёрнут (глаза наклонены), не прямоугольник
    poly = np.array(live["models"]["fairface"]["seen"])
    assert poly.shape == (4, 2) and abs(poly[1, 1] - poly[0, 1]) > 5
    assert live["models"]["clip_b16"]["seen"] == [[20, 30], [260, 30], [260, 270], [20, 270]]
    assert live["final"]["gender"] == "male" and live["final"]["age"] == 31.0 and live["final"]["group"] == "26-35"
    assert live["spread"] == {"age": 13.0, "gender_split": True}
    assert len(os.listdir(cache)) == 1  # кэш: повтор — без моделей
    again = ae.explain(db, 1, data_dir=data, cache_dir=cache, live_run=True, models=models)
    assert again["live"] == live


def test_flip_rule_merges_direct_and_mirrored(world, tmp_path, monkeypatch):
    db, data, cache = world
    path = tmp_path / "flip.yaml"
    path.write_text(RULE.replace("flip: []", "flip: [mivolo]"), encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_AGE_GENDER", str(path))
    out = ae.explain(db, 1, data_dir=data, cache_dir=cache, live_run=True,
                     models={"mivolo": Fake("mivolo", (0.8, 31.0), (0.7, 33.0))})
    mv = out["live"]["models"]["mivolo"]
    assert mv["merged"]["age"] == 32.0 and 0.7 < mv["merged"]["male"] < 0.8 and "среднее" in mv["merge_rule"]
    assert out["live"]["final"]["age"] == 32.0


def test_level_context_straightens_the_eyes():
    from parser.analysis.pose.level import eye_line

    img = np.zeros((300, 300, 3), np.uint8)
    det = Detection(100, 100, 80, 100, 0.9, np.array(LM, np.float32))
    angle = eye_line(LM)
    lctx, m = agegender.level_context(FaceContext(img, det), angle)
    assert abs(eye_line(lctx.detection.landmarks.tolist())) < 0.01
    assert lctx.bgr.shape[0] == lctx.bgr.shape[1] == int(np.ceil(100 * 2.2))
    assert (lctx.detection.w, lctx.detection.h) == (80, 100) and m.shape == (2, 3)


def test_report_tables_and_text(world):
    doc = agegender.selection()
    t = agegender_report.tables(doc)
    utk = next(d for d in t["datasets"] if d["key"] == "utkface")
    mae = next(r for r in utk["rows"] if r["label"].startswith("возраст: средняя"))
    assert (mae["was"], mae["now"], mae["better"]) == ("5.40", "3.60", True) and mae["single"][0] == "3.60"
    band = t["bands"][0]["rows"][0]
    assert band["band"] == "26–35" and band["age_was"] == "3.90" and band["gender_now"] == "99.5 %"
    text = agegender_report.text(doc)
    assert "UTKFace" in text and "CelebA" in text and "3.60 ✓" in text and "66+" in text
    assert agegender_report.tables(None) == {"present": False} and "agegender select" in agegender_report.text(None)


def test_cli_report_and_dashboard_api(world, tmp_path):
    from parser.analysis.cli import cmd_agegender
    from parser.dashboard import agegender_api

    lines = []
    assert cmd_agegender(SimpleNamespace(action="report"), out=lines.append) == 0
    assert "было" in lines[0] and "стало" in lines[0]
    db, data, cache = world
    ctx = SimpleNamespace(analysis_path=str(tmp_path / "analysis.sqlite"), data_dir=data)
    code, body = agegender_api.handle_get("/api/agegender/report", {}, ctx)
    assert code == 200 and body["present"]
    code, body = agegender_api.handle_get("/api/agegender/face/1", {}, ctx)
    assert code == 200 and body["effective"]["age"] == 30.0 and "live" not in body
    assert agegender_api.handle_get("/api/agegender/face/x", {}, ctx)[0] == 400
    assert agegender_api.handle_get("/api/agegender/face/77", {}, ctx)[0] == 404
    assert agegender_api.handle_get("/api/review/x", {}, ctx) is None
