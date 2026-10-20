"""Ансамбль: голосование, согласие, конфликты, флаги ручной проверки."""

from __future__ import annotations

from parser.analysis.ensemble import ModelVote, combine
from parser.analysis.taxonomy import UNABLE, EnsembleRules
from parser.analysis.zoo.attributes import COARSE_NOT_NONE
from parser.analysis.zoo.base import Prediction


def vote(model, attr, scores=None, num=None, conf=1.0):
    if num is not None:
        return ModelVote(model, "v1", Prediction.numeric(attr, num, conf))
    return ModelVote(model, "v1", Prediction.categorical(attr, scores))


def test_agreeing_models_give_confident_value_without_flags():
    r = combine("glasses", [vote("a", "glasses", {"none": .9, "eyeglasses": .1}),
                            vote("b", "glasses", {"none": .8, "sunglasses": .2})])
    assert r.value == "none" and r.confidence > .8 and r.agreement == 1.0 and not r.flags


def test_strong_conflict_is_unable_and_flagged():
    """«CLIP-A: sunglasses 0.86, Parsing: no glasses 0.81» из задания."""
    r = combine("glasses", [vote("clip_b32", "glasses", {"sunglasses": .86, "none": .14}),
                            vote("parsing_r18", "glasses", {"none": .81, "sunglasses": .19})])
    assert r.value == UNABLE
    assert [f.reason for f in r.flags] == ["models_disagree"]
    assert "clip_b32: sunglasses 0.86" in r.flags[0].text


def test_moderate_conflict_keeps_winner_and_flags():
    r = combine("eyes", [vote("a", "eyes", {"open": .95, "closed": .05}),
                         vote("b", "eyes", {"open": .95, "closed": .05}),
                         vote("c", "eyes", {"closed": .75, "open": .25})])
    assert r.value == "open" and r.flags[0].reason == "models_disagree"


def test_coarse_model_compared_at_none_vs_any_level():
    """Разбор лица видит «есть головной убор», CLIP — «шапка»: это согласие."""
    r = combine("headwear", [vote("parsing", "headwear", {"none": .1, COARSE_NOT_NONE: .9}),
                             vote("clip", "headwear", {"hat": .8, "none": .1, "cap": .1})])
    assert r.value == "hat" and r.agreement == 1.0 and not r.flags
    r = combine("headwear", [vote("parsing", "headwear", {"none": .95, COARSE_NOT_NONE: .05}),
                             vote("clip", "headwear", {"helmet": .9, "none": .1})])
    assert r.flags and r.flags[0].reason == "models_disagree"


def test_low_confidence_becomes_unable_and_single_critical_model_flags():
    r = combine("glasses", [vote("only", "glasses", {"none": .4, "eyeglasses": .35, "sunglasses": .25})])
    assert r.value == UNABLE
    assert [f.reason for f in r.flags] == ["single_model_low_conf"]


def test_numeric_spread_and_magnitude():
    r = combine("yaw", [vote("a", "yaw", num=10.0), vote("b", "yaw", num=-12.0)])
    assert not r.flags  # модули 10 и 12 — согласны (знаки моделей не выверены)
    r = combine("yaw", [vote("a", "yaw", num=5.0), vote("b", "yaw", num=40.0)])
    assert r.flags[0].reason == "numeric_spread"
    r = combine("age_estimate", [vote("a", "age_estimate", num=30.0), vote("b", "age_estimate", num=33.0)])
    assert abs(r.value_num - 31.5) < 0.01 and not r.flags


def test_numeric_single_outlier_does_not_call_a_human():
    """genderage «старит» старое фото: трое согласны, один против — медиана, без флага."""
    votes = [vote("genderage", "age_estimate", num=58.0), vote("fairface", "age_estimate", num=33.0),
             vote("clip_b32", "age_estimate", num=29.0), vote("clip_b16", "age_estimate", num=30.0)]
    r = combine("age_estimate", votes)
    assert 29.0 <= r.value_num <= 33.0 and not r.flags
    # а настоящий спор (двое на двое) — флаг
    votes = [vote("a", "age_estimate", num=60.0), vote("b", "age_estimate", num=58.0),
             vote("c", "age_estimate", num=29.0), vote("d", "age_estimate", num=30.0)]
    assert [f.reason for f in combine("age_estimate", votes).flags] == ["numeric_spread"]
    # три мнения, все разные — флаг
    votes = [vote("a", "face_quality", num=10.0), vote("b", "face_quality", num=45.0),
             vote("c", "face_quality", num=80.0)]
    assert combine("face_quality", votes).flags


def test_weighted_median():
    from parser.analysis.ensemble import weighted_median

    assert weighted_median([1, 2, 3], [1, 1, 1]) == 2
    assert weighted_median([1, 2, 3, 4], [1, 1, 1, 1]) == 2.5
    assert weighted_median([1, 10], [3, 1]) == 1


def test_weights_from_rules_change_the_winner():
    votes = [vote("a", "gender", {"male": .7, "female": .3}), vote("b", "gender", {"female": .72, "male": .28})]
    assert combine("gender", votes, EnsembleRules(model_weights={"a": 3.0})).value in ("male", UNABLE)
    assert combine("gender", votes, EnsembleRules(model_weights={"b": 3.0})).value in ("female", UNABLE)


def test_null_predictions_are_listed_but_not_counted():
    votes = [vote("a", "eyes", {"open": .9, "closed": .1}),
             ModelVote("b", "v1", Prediction("eyes", null_reason="face_too_small"))]
    r = combine("eyes", votes)
    assert r.n_models == 1 and len(r.contributing) == 2 and r.value == "open"


def test_lone_dissenter_ranks_below_even_split():
    split = combine("eyes", [vote("a", "eyes", {"open": .95, "closed": .05}),
                             vote("b", "eyes", {"closed": .95, "open": .05})])
    lone = combine("eyes", [vote("a", "eyes", {"open": .95, "closed": .05}),
                            vote("b", "eyes", {"open": .95, "closed": .05}),
                            vote("c", "eyes", {"closed": .95, "open": .05})])
    assert split.flags and lone.flags
    assert lone.flags[0].severity < split.flags[0].severity
