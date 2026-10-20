"""Ансамбль без шума (план улучшений, этап 1): семьи моделей, веса по умолчанию,
размер лица и поворот, политика флагов."""

from __future__ import annotations

from parser.analysis.ensemble import FaceGeometry, ModelVote, combine
from parser.analysis.taxonomy import ATTRIBUTES, LOGIC_VERSION, UNABLE, EnsembleRules
from parser.analysis.zoo.base import Prediction


def vote(model, attr, scores=None, num=None, conf=1.0):
    if num is not None:
        return ModelVote(model, "v1", Prediction.numeric(attr, num, conf))
    return ModelVote(model, "v1", Prediction.categorical(attr, scores))


def test_clip_vs_clip_is_one_voter_and_never_flags():
    """Два CLIP спорят между собой — это один голос «clip», флага нет."""
    votes = [vote("clip_b32", "glasses", {"sunglasses": .9, "none": .1}),
             vote("clip_b16", "glasses", {"none": .9, "sunglasses": .1})]
    r = combine("glasses", votes)
    assert not r.flags and r.n_models == 2
    assert {c.get("family") for c in r.contributing} == {"clip"}


def test_family_counts_once_against_another_model():
    """Разбор R18 + R34 — один голос: вдвоём они не перевешивают третью модель вдвое."""
    votes = [vote("parsing_r18", "glasses", {"none": .9, "eyeglasses": .1}),
             vote("parsing_r34", "glasses", {"none": .9, "eyeglasses": .1}),
             vote("other", "glasses", {"eyeglasses": .9, "none": .1})]
    r = combine("glasses", votes)
    assert abs(r.agreement - 0.5) < 1e-6  # два голоса по весу 1, а не 2:1
    assert r.flags and "parsing (parsing_r18+parsing_r34)" in r.flags[0].text


def test_default_weights_silence_biased_clip():
    """CLIP-B32 не голосует за пирсинг/тату/глаза; B16 и genderage — за возрастную группу."""
    r = combine("piercing_visible", [vote("clip_b32", "piercing_visible", {"yes": .95, "no": .05}),
                                     vote("parsing_r18", "piercing_visible", {"no": .9, "yes": .1})])
    assert r.value == "no" and not r.flags and r.n_models == 1
    r = combine("age_group", [vote("clip_b16", "age_group", {"0-12": .9, "26-35": .1}),
                              vote("genderage", "age_group", {"36-50": .9, "26-35": .1}),
                              vote("fairface", "age_group", {"26-35": .8, "18-25": .2})])
    assert r.value == "26-35" and r.n_models == 1


def test_lighting_decided_by_cv_clip_only_breaks_ties():
    r = combine("lighting", [vote("cv", "lighting", {"even": .9, "uneven": .1}),
                             vote("clip_b16", "lighting", {"overexposed": .95, "even": .05})])
    assert r.value == "even" and not r.flags  # совещательный голос спора не поднимает


def test_geometric_pose_superseded_by_3d_model():
    r = combine("yaw", [vote("geometric5", "yaw", num=40.0), vote("landmark3d68", "yaw", num=5.0)])
    assert r.value_num == 5.0 and not r.flags and r.n_models == 1
    # без 3D-модели геометрия голосует
    assert combine("yaw", [vote("geometric5", "yaw", num=40.0)]).value_num == 40.0


def test_small_face_and_turned_head_do_not_vote():
    votes = [vote("a", "eyes", {"closed": .95, "open": .05}), vote("b", "eyes", {"open": .95, "closed": .05})]
    small = combine("eyes", votes, geometry=FaceGeometry(inter_eye=30.0, yaw=0.0))
    assert small.value == UNABLE and not small.flags and small.n_models == 0
    assert {c["null_reason"] for c in small.contributing} == {"too_small"}
    turned = combine("eyes", votes, geometry=FaceGeometry(inter_eye=80.0, yaw=-60.0))
    assert {c["null_reason"] for c in turned.contributing} == {"pose"} and not turned.flags
    # пол виден и на лице 30 px
    gender = combine("gender", [vote("a", "gender", {"male": .9, "female": .1})],
                     geometry=FaceGeometry(inter_eye=30.0))
    assert gender.value == "male"
    big = combine("eyes", votes, geometry=FaceGeometry(inter_eye=80.0, yaw=10.0))
    assert big.flags  # крупное фронтальное лицо — спор остаётся спором


def test_non_critical_unable_raises_no_flag():
    """Татуировка: модели спорят до «не определить» — человек не нужен (атрибут некритичный)."""
    r = combine("tattoo_visible", [vote("a", "tattoo_visible", {"yes": .9, "no": .1}),
                                   vote("b", "tattoo_visible", {"no": .9, "yes": .1})])
    assert r.value == UNABLE and not r.flags
    # критичный (очки) — флаг остаётся
    r = combine("glasses", [vote("a", "glasses", {"sunglasses": .9, "none": .1}),
                            vote("b", "glasses", {"none": .9, "sunglasses": .1})])
    assert r.value == UNABLE and r.flags


def test_expression_mouth_lighting_are_not_critical():
    assert not any(ATTRIBUTES[a].critical for a in ("expression", "mouth", "lighting"))
    r = combine("mouth", [vote("only", "mouth", {"open": .55, "closed": .45})])
    assert r.value == UNABLE and not r.flags


def test_numeric_family_and_advisory_genderage():
    """Возраст: CLIP-B16 молчит, genderage совещательный — его выброс флага не даёт."""
    votes = [vote("genderage", "age_estimate", num=60.0), vote("fairface", "age_estimate", num=30.0),
             vote("clip_b32", "age_estimate", num=32.0), vote("clip_b16", "age_estimate", num=10.0)]
    r = combine("age_estimate", votes)
    assert 29.0 <= r.value_num <= 40.0 and not r.flags and r.n_models == 3


def test_coarse_neutral_voter_for_expression():
    """Модель «нейтрально / не нейтрально» сравнивается на этом уровне."""
    r = combine("expression", [vote("ofiq_expression", "expression", {"neutral": .1, "~neutral": .9}),
                               vote("mp_landmarker", "expression", {"smile": .8, "neutral": .1, "other": .1})])
    assert r.value == "smile" and r.agreement == 1.0 and not r.flags


def test_probe_is_an_independent_heavier_voter():
    """Зонд (probe_*) — своя семья, не clip; вес — probe_weight (поверх явных весов — явные)."""
    rules = EnsembleRules()
    assert rules.family("probe_facial_hair") == "probe" and rules.weight("facial_hair", "probe_facial_hair") == 2.0
    assert EnsembleRules(model_weights={"probe_x": 0.5}).weight("eyes", "probe_x") == 0.5
    assert EnsembleRules.from_dict({**rules.to_dict(), "probe_weight": 3.0}).probe_weight == 3.0
    r = combine("facial_hair", [vote("clip_b32", "facial_hair", {"none": .6, "beard": .4}),
                                vote("probe_facial_hair", "facial_hair", {"beard": .9, "none": .1})])
    assert r.value == "beard" and {c.get("family") for c in r.contributing} == {"clip", "probe"}


def test_saved_rules_get_logic_version_and_defaults():
    old = EnsembleRules.from_dict({"version": "calibrated-20261001-120000",
                                   "attribute_weights": {"facial_hair": {"clip_b32": 1.5}}})
    assert old.version.endswith(LOGIC_VERSION)
    assert old.weight("facial_hair", "clip_b32") == 1.5  # калибровка поверх умолчаний
    assert old.weight("eyes", "clip_b32") == 0.0  # умолчание кода
    assert old.family("clip_b16") == "clip"
    assert EnsembleRules.from_dict(old.to_dict()).version == old.version
