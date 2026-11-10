"""Чувствительные атрибуты: тон кожи (Монк, ITA°), цвет глаз, этническая принадлежность."""

from __future__ import annotations

import os

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from parser.analysis import models  # noqa: E402
from parser.analysis.ensemble import ModelVote, combine  # noqa: E402
from parser.analysis.taxonomy import (  # noqa: E402
    ATTRIBUTE_LABELS,
    ATTRIBUTES,
    SENSITIVE_ATTRIBUTES,
    value_labels,
)
from parser.analysis.zoo import appearance  # noqa: E402
from parser.analysis.zoo.base import Prediction  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "faces", "astronaut.jpg")


def hex_bgr(h):
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def test_sensitive_attributes_are_marked_labelled_and_never_critical():
    assert SENSITIVE_ATTRIBUTES == {"skin_tone", "skin_ita", "eye_color", "ethnicity", "ethnic_group", "skin_group"}
    for name in SENSITIVE_ATTRIBUTES:
        assert not ATTRIBUTES[name].critical and name in ATTRIBUTE_LABELS
    assert ATTRIBUTE_LABELS["skin_tone"] == "Тон кожи (шкала Монка)"
    assert ATTRIBUTE_LABELS["ethnicity"].startswith("Этническая принадлежность (по внешности")
    assert set(ATTRIBUTES["eye_color"].values) >= {"brown", "blue", "unclear"}
    assert value_labels("eye_color")["blue"] and ATTRIBUTES["eye_color"].min_inter_eye == 60
    assert not any(ATTRIBUTES[a].sensitive for a in ATTRIBUTES if a not in SENSITIVE_ATTRIBUTES)


def test_sensitive_attributes_never_raise_flags():
    votes = [ModelVote("a", "v", Prediction.categorical("ethnicity", {"white": .95, "black": .05})),
             ModelVote("b", "v", Prediction.categorical("ethnicity", {"black": .95, "white": .05}))]
    r = combine("ethnicity", votes)
    assert r.flags == []
    for o in ("occlusion", "skin_tone", "eye_color", "ethnicity"):
        assert ATTRIBUTES[o].kind == "categorical"


@pytest.mark.parametrize("index", [1, 5, 9])
def test_skin_tone_recovers_monk_swatch_under_neutral_light(index):
    swatch = appearance.MONK_HEX[index]
    crop = np.full((60, 60, 3), hex_bgr(swatch), np.uint8)
    crop = np.clip(crop.astype(int) + np.random.default_rng(index).integers(-3, 4, crop.shape), 0, 255).astype(np.uint8)
    frame = np.full((200, 200, 3), 128, np.uint8)  # серый кадр: баланс белого ничего не меняет
    frame[70:130, 70:130] = crop
    mask = np.ones((60, 60), bool)
    preds = {p.attribute: p for p in appearance.skin_tone(crop, mask, frame)}
    assert preds["skin_tone"].value == str(index + 1)
    assert preds["skin_ita"].value_num is not None


def test_skin_ita_orders_light_to_dark_and_rejects_bad_light():
    def ita(hexcode):
        crop = np.full((40, 40, 3), hex_bgr(hexcode), np.uint8)
        frame = np.full((100, 100, 3), 128, np.uint8)
        return next(p for p in appearance.skin_tone(crop, np.ones((40, 40), bool), frame)
                    if p.attribute == "skin_ita").value_num

    values = [ita(h) for h in appearance.MONK_HEX[1:9:2]]
    assert values == sorted(values, reverse=True)  # светлее — больше ITA°
    white = np.full((40, 40, 3), 255, np.uint8)
    assert appearance.skin_tone(white, np.ones((40, 40), bool), white)[0].null_reason == "poor_lighting"
    gray = np.full((40, 40, 3), 140, np.uint8)
    assert appearance.skin_tone(gray, np.ones((40, 40), bool), gray)[0].null_reason == "no_color"
    tiny = appearance.skin_tone(gray, np.zeros((40, 40), bool), gray)
    assert tiny[0].null_reason == "too_small"


def test_eye_color_from_iris_ring():
    def iris(bgr):
        crop = np.full((80, 80, 3), (190, 200, 210), np.uint8)
        cv2.circle(crop, (40, 40), 12, bgr, -1)
        cv2.circle(crop, (40, 40), 4, (10, 10, 10), -1)  # зрачок
        cv2.circle(crop, (36, 36), 2, (255, 255, 255), -1)  # блик
        return appearance.eye_color(crop, [((40.0, 40.0), 12.0)])

    assert iris((150, 110, 70)).value == "blue"  # BGR: синеватая радужка
    assert iris((20, 40, 80)).value in ("brown", "dark_brown")
    assert appearance.eye_color(np.zeros((10, 10, 3), np.uint8), []).null_reason == "too_small"


def _weights(name):
    if not models.is_available(name):
        pytest.skip(f"нет весов {name}: python -m scraper models download")


def test_real_parsing_gives_skin_tone_on_portrait():
    _weights("parsing_r18")
    _weights("yunet")
    from parser.analysis.detectors import YuNetDetector
    from parser.analysis.zoo.attributes import FaceParsing
    from parser.analysis.zoo.base import FaceContext

    img = cv2.imread(FIXTURE)
    det = max(YuNetDetector(models.model_path("yunet")).detect(img), key=lambda d: d.score)
    preds = {p.attribute: p for p in FaceParsing("parsing_r18", models.model_path("parsing_r18"))
             .predict(FaceContext(img, det))}
    assert preds["skin_tone"].value in {str(i) for i in range(1, 7)}
    assert preds["skin_ita"].value_num > 0
    assert preds["occlusion"].value == "none"


def test_real_fairface_exposes_ethnicity_from_same_pass():
    _weights("fairface")
    _weights("yunet")
    pytest.importorskip("torch")
    from parser.analysis.detectors import YuNetDetector
    from parser.analysis.zoo.attributes import FairFace
    from parser.analysis.zoo.base import FaceContext

    img = cv2.imread(FIXTURE)
    det = max(YuNetDetector(models.model_path("yunet")).detect(img), key=lambda d: d.score)
    preds = {p.attribute: p for p in FairFace(models.model_path("fairface")).predict(FaceContext(img, det))}
    eth = preds["ethnicity"]
    assert eth.value in ATTRIBUTES["ethnicity"].values and abs(sum(eth.scores.values()) - 1) < 1e-6
    assert preds["gender"].value == "female"
