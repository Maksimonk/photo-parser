"""Возраст и пол: правило, выбранное на открытых наборах, — сведение в анализе, отражение лица, замер."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from parser.analysis import agegender, agegender_bench as ab  # noqa: E402
from parser.analysis.detectors import Detection  # noqa: E402
from parser.analysis.ensemble import EnsembleResult, ModelVote  # noqa: E402
from parser.analysis.zoo.base import FaceContext, Prediction  # noqa: E402

RULE = """
version: 1
flip: [mivolo]
mivolo: {margin: 0.2}
age:
  members: [mivolo, genderage]
  variants: {mivolo: pf, genderage: p}
  mode: stack
  calibration: {mivolo: [1.0, 0.0], genderage: [0.5, 10.0]}
  weights: {mivolo: 0.75, genderage: 0.25}
  intercept: 1.0
gender:
  members: [mivolo, fairface]
  variants: {mivolo: pf, fairface: p}
  weights: {mivolo: 1.0, fairface: 0.5}
  bias: -0.1
"""


@pytest.fixture
def rule(tmp_path, monkeypatch):
    path = tmp_path / "age_gender_selected.yaml"
    path.write_text(RULE, encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_AGE_GENDER", str(path))
    return path


def _votes(**models):
    votes = {}
    for name, (male, age) in models.items():
        votes.setdefault("gender", []).append(ModelVote(name, "", Prediction.categorical(
            "gender", {"male": male, "female": 1 - male})))
        votes.setdefault("age_estimate", []).append(ModelVote(name, "", Prediction.numeric("age_estimate", age, 0.8)))
    return votes


def test_selected_rule_decides_gender_age_and_group(rule):
    assert agegender.selection()["flip"] == ["mivolo"] and agegender.flip_models() == {"mivolo"}
    assert agegender.tag().startswith("ag") and agegender.mivolo_margin(0.4) == 0.2
    votes = _votes(mivolo=(0.2, 30.0), fairface=(0.9, 40.0), genderage=(0.9, 60.0))
    got = agegender.decide(votes)
    # пол: 1·logit(0.2) + 0.5·logit(0.9) − 0.1 = −1.386 + 1.099 − 0.1 < 0 → женщина
    assert got["gender"] == "female" and 0.5 < got["gender_conf"] < 0.7
    # возраст: 1 + 0.75·30 + 0.25·(0.5·60 + 10) = 33.5 (fairface в возрасте не голосует)
    assert got["age"] == pytest.approx(33.5)
    results = {a: EnsembleResult(a) for a in ("gender", "age_estimate", "age_group")}
    results["gender"].value = "unable_to_identify"  # спор моделей — правило всё равно отвечает
    agegender.apply(results, votes)
    assert results["gender"].value == "female" and results["age_estimate"].value_num == pytest.approx(33.5)
    assert results["age_group"].value == "26-35"  # группа — по итоговому возрасту
    # нет ответа участника стека — сведение средним по остальным, без падения
    partial = agegender.decide(_votes(mivolo=(0.9, 30.0)))
    assert partial["gender"] == "male" and partial["age"] == pytest.approx(30.0)


def test_no_rule_keeps_the_old_ensemble(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_AGE_GENDER", str(tmp_path / "нет.yaml"))
    assert agegender.selection() is None and agegender.tag() == "" and agegender.flip_models() == set()
    results = {"gender": EnsembleResult("gender")}
    results["gender"].value = "male"
    agegender.apply(results, _votes(mivolo=(0.1, 20.0)))
    assert results["gender"].value == "male"


@pytest.mark.parametrize("age,group", [(5, "0-12"), (12.9, "0-12"), (13, "13-17"), (17.9, "13-17"), (18, "18-25"),
                                       (35.5, "26-35"), (50.9, "36-50"), (65, "51-65"), (66, "65+")])
def test_age_groups(age, group):
    assert agegender.group_of(age) == group


class _Sided:
    """Модель, отвечающая по стороне лица: прямо — 0.8 «мужчина» и 30 лет, в отражении — 0.4 и 40."""

    name, version, attributes = "fake", "v1", ("gender", "age_estimate", "glasses")

    def predict(self, ctx):
        left = ctx.detection.x < ctx.bgr.shape[1] / 2
        male, age = (0.8, 30.0) if left else (0.4, 40.0)
        return [Prediction.categorical("gender", {"male": male, "female": 1 - male}),
                Prediction.numeric("age_estimate", age, 0.6),
                Prediction.categorical("glasses", {"none": 1.0 if left else 0.0, "eyeglasses": 0.0 if left else 1.0})]


def test_mirrored_model_averages_gender_and_age_only():
    bgr = np.zeros((100, 200, 3), np.uint8)
    det = Detection(10, 20, 50, 60, 0.9, np.array([[20, 40], [45, 40], [33, 55], [22, 65], [44, 65]], np.float32))
    fbgr, fdet = ab.mirrored(bgr, det)
    assert fdet.x == 200 - 60 and fdet.w == 50
    assert fdet.landmarks[0, 0] == pytest.approx(200 - 45) and fdet.landmarks[1, 0] == pytest.approx(200 - 20)
    wrapped = agegender.Mirrored(_Sided())
    assert wrapped.version == "v1+flip" and wrapped.name == "fake"
    preds = {p.attribute: p for p in wrapped.predict(FaceContext(bgr, det))}
    male = 1 / (1 + math.exp(-(math.log(0.8 / 0.2) + math.log(0.4 / 0.6)) / 2))
    assert preds["gender"].scores["male"] == pytest.approx(male)
    assert preds["age_estimate"].value_num == pytest.approx(35.0)
    assert preds["glasses"].value == "none"  # остальные признаки — только по прямому лицу


def test_metrics_and_search_pick_the_better_model():
    rng = np.random.default_rng(3)
    items, ans = [], ab.Answers()
    for i in range(300):
        age = float(rng.integers(1, 90))
        male = bool(i % 2)
        sid = f"utkface:{i}"
        good = [0.9 if male else 0.1, age + rng.normal(0, 3), 0.8]
        bad = [0.6 if male else 0.45, 0.7 * age + 20 + rng.normal(0, 4), 0.5]  # «старит» молодых, смещён
        ans.got[sid] = {"good": {"p": good, "f": good}, "bad": {"p": bad, "f": bad}}
        items.append(ab.Item("utkface", sid, lambda: b"", age=age, gender="male" if male else "female",
                             split="select" if i < 200 else "test"))
    found = ab.search(items, ans, ["good", "bad"], log=lambda _m: None)
    assert "good" in found["age_rule"].members and "good" in found["gender_rule"].members
    # поправка «плохой» модели по выборочной части снимает её смещение
    rule = ab.fit_age([ans.got[it.sid] for it in items[:200]], np.array([it.age for it in items[:200]]),
                      members=["bad"], variants={"bad": "p"}, mode="mean", calibrate=True)
    a, b = rule.calib["bad"]
    assert 1.2 < a < 1.5 and b < -15  # растягивает сжатую шкалу (наклон чуть меньше 1/0.7 — шум в ответах)
    raw = ab.age_metrics([it.age for it in items[200:]], [ans.got[it.sid]["bad"]["p"][1] for it in items[200:]])
    fixed = ab.age_metrics([it.age for it in items[200:]], [rule.apply(ans.got[it.sid]) for it in items[200:]])
    assert fixed["mae"] < raw["mae"] * 0.6 and abs(fixed["bias"]) < 2
    tests = ab.evaluate(items, ans, ["good", "bad"], found["variants"], found["age_rule"], found["gender_rule"])
    chosen = tests["utkface"]["выбрано"]
    assert chosen["age"]["mae"] < tests["utkface"]["bad/p"]["age"]["mae"]
    assert chosen["gender"]["balanced_accuracy"] == 1.0
    m = ab.age_metrics([10, 20, (30, 39)][:2], [12.0, 26.0])
    assert m["mae"] == 4.0 and m["cs5"] == 0.5
    assert ab.age_metrics([(30, 39), (40, 49)], [35.0, 55.0]) == {"n": 2, "inside": 0.5, "mae_to_bin": 2.501}


def test_utkface_split_is_stable():
    assert ab.utk_split("26_0_1_2017.jpg.chip.jpg") == ab.utk_split("26_0_1_2017.jpg.chip.jpg")
    shares = [ab.utk_split(f"{i}_0_0_x.jpg") for i in range(2000)]
    assert 0.35 < shares.count("train") / 2000 < 0.45 and 0.15 < shares.count("select") / 2000 < 0.25


def test_mivolo_network_shape():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from parser.analysis.zoo import mivolo

    net = mivolo._build(torch).eval()
    x = torch.from_numpy(np.stack([np.concatenate([mivolo.to_input(np.full((50, 40, 3), 128, np.uint8)),
                                                   mivolo.to_input(None)])]).astype(np.float32))
    with torch.no_grad():
        assert tuple(net(x).shape) == (1, 3)
    assert mivolo.letterbox(np.zeros((50, 100, 3), np.uint8)).shape == (384, 384, 3)
