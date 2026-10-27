"""Поза головы: конус, интерфейс оценщиков, ансамбли, метрики, автовыбор, фильтр в работе."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

import pose_fakes  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.pose import backends  # noqa: E402
from parser.analysis.pose.benchmark import Record, Sample, evaluate, split_of  # noqa: E402
from parser.analysis.pose.cone import (  # noqa: E402
    KEEP,
    REASON_CONE,
    REASON_ROLL,
    REASON_UNCERTAIN,
    REASON_UNKNOWN,
    REJECT,
    UNCERTAIN,
    ConeRules,
    angle_between,
    cone_angle,
    decide,
)
from parser.analysis.pose.ensemble import AGREEMENT, MEDIAN, WEIGHTED, EnsembleSpec, combine  # noqa: E402
from parser.analysis.pose.runtime import PoseFilter  # noqa: E402
from parser.analysis.pose.selector import (  # noqa: E402
    Objective,
    fit_convention,
    read_selection,
    select,
    to_document,
    write_selection,
)
from parser.analysis.pose.types import Convention, PoseEstimate, PoseInput  # noqa: E402

# --- конус -------------------------------------------------------------------------------------


def _rx(a):
    a = math.radians(a)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def _ry(b):
    b = math.radians(b)
    return np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])


def _rz(g):
    g = math.radians(g)
    return np.array([[math.cos(g), -math.sin(g), 0], [math.sin(g), math.cos(g), 0], [0, 0, 1]])


def _true_angle(r):
    """Угол между осью лица (z модели) после поворота r и осью камеры."""
    forward = r @ np.array([0.0, 0.0, 1.0])
    return math.degrees(math.acos(max(-1.0, min(1.0, forward[2]))))


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (15, 0), (0, 15), (10, 10), (12, -9), (-30, 25), (60, 40)])
def test_cone_formula_matches_rotation_for_any_order_and_roll(yaw, pitch):
    expected = cone_angle(yaw, pitch)
    for roll in (0, 20, -35):
        assert _true_angle(_rz(roll) @ _ry(yaw) @ _rx(pitch)) == pytest.approx(expected, abs=1e-6)
        assert _true_angle(_rz(roll) @ _rx(pitch) @ _ry(yaw)) == pytest.approx(expected, abs=1e-6)
        assert _true_angle(_ry(yaw) @ _rx(pitch) @ _rz(roll)) == pytest.approx(expected, abs=1e-6)


def test_box_corners_exceed_the_cone():
    """Отдельные пороги по осям пропустили бы yaw = pitch = 15° (угол ≈ 21°) — конус нет."""
    assert cone_angle(15, 15) == pytest.approx(21.06, abs=0.05)
    assert decide(15, 15, 0, ConeRules()).decision == REJECT
    assert decide(10.6, 10.6, 0, ConeRules()).decision == KEEP  # θ ≈ 14.97°
    assert angle_between((0, 0), (15, 0)) == pytest.approx(15.0)


def test_decide_reasons():
    rules = ConeRules(max_cone=15, max_roll=15, margin=3, max_spread=10)
    assert decide(0, 0, 0, rules).decision == KEEP
    assert decide(0, 0, 20, rules) == decide(1, 1, -20, rules)
    assert decide(0, 0, 20, rules).reason == REASON_ROLL
    assert decide(25, 0, 0, rules).reason == REASON_CONE
    assert decide(16, 0, 0, rules).reason == REASON_UNCERTAIN  # 12–18° — полоса у границы
    assert decide(0, 0, 0, rules, spread=12).reason == REASON_UNCERTAIN  # оценщики спорят
    assert decide(None, 0, 0, rules) .reason == REASON_UNKNOWN
    assert decide(0, 0, 40, ConeRules(max_roll=None)).decision == KEEP  # roll не проверяется
    assert ConeRules.from_dict(rules.to_dict()) == rules


def test_convention_variants():
    assert len(set(Convention.all())) == 48
    c = Convention(perm=(1, 0, 2), sign_yaw=-1, sign_pitch=1, sign_roll=-1)
    assert c.apply(10, 20, 30) == (-20, 10, -30)
    assert Convention(perm=(0, 2, 1), sign_pitch=-1).apply(10, 20, 30) == (10, -30, 20)  # pitch/roll переставлены
    assert Convention.from_dict(c.to_dict()) == c
    assert Convention.from_dict({"swap": True}).perm == (1, 0, 2)  # старый формат файла выбора


# --- интерфейс оценщика ------------------------------------------------------------------------


@pytest.fixture
def fakes():
    for name in ("fake_a", "fake_b", "fake_c"):
        backends.register(name, "pose_fakes", "Fake" + name[-1].upper(), "heuristic")
    pose_fakes.ANSWERS.clear()
    pose_fakes.LOADS.clear()
    yield pose_fakes.ANSWERS
    for name in ("fake_a", "fake_b", "fake_c"):
        backends.BACKENDS.pop(name, None)


def _inp():
    return PoseInput(np.zeros((100, 100, 3), np.uint8), (30, 30, 40, 40), None)


def test_backend_interface_lazy_load_errors_and_convention(fakes):
    b = backends.create("fake_a")
    fakes["fake_a"] = (10.0, -5.0, 2.0, 0.9)
    e1, e2 = b.estimate(_inp()), b.estimate(_inp())
    assert pose_fakes.LOADS["fake_a"] == 1  # загрузка — один раз, при первом лице
    assert (e1.yaw, e1.pitch, e1.roll, e1.confidence) == (10.0, -5.0, 2.0, 0.9) and e1.ok and e2.ok
    assert e1.cone == pytest.approx(cone_angle(10, -5)) and e1.runtime_ms >= 0
    b.convention = Convention(perm=(1, 0, 2), sign_yaw=-1)
    e = b.estimate(_inp())
    assert (e.yaw, e.pitch) == (5.0, 10.0)
    fakes["fake_a"] = RuntimeError("boom")
    e = b.estimate(_inp())
    assert not e.ok and "boom" in e.error and e.cone is None  # исключение — в ответ, не наружу
    fakes["fake_a"] = None
    assert backends.create("fake_a").estimate(_inp()).error == "no_pose"


def test_backend_without_weights_reports_reason(monkeypatch):
    from parser.analysis import models

    monkeypatch.setattr(models, "is_available", lambda name, directory=None: False)
    e = backends.create("mediapipe").estimate(_inp())
    assert not e.ok and "нет весов" in e.error


def test_heuristic_and_pnp_on_synthetic_landmarks():
    from parser.analysis.quality import project_model

    for yaw, pitch in ((0, 0), (20, 0), (-25, 0), (0, 15), (12, -10)):
        pts = project_model(yaw, pitch, 5.0, image_size=(640, 480), center=(320, 240))
        inp = PoseInput(np.zeros((480, 640, 3), np.uint8), (260, 170, 120, 150), pts)
        for name in ("heuristic5", "pnp5"):
            e = backends.create(name).estimate(inp)
            assert e.ok, (name, e.error)
            assert e.yaw == pytest.approx(yaw, abs=6) and e.pitch == pytest.approx(pitch, abs=8), (name, yaw, pitch, e)
            assert e.roll == pytest.approx(5.0, abs=2)


# --- ансамбли ----------------------------------------------------------------------------------


def _est(name, yaw, pitch, roll=0.0, ms=1.0):
    return PoseEstimate(name, yaw, pitch, roll, 0.8, ms)


def test_ensembles():
    ests = {"a": _est("a", 0, 0), "b": _est("b", 10, 0), "c": _est("c", 30, 0)}
    med = combine(EnsembleSpec(MEDIAN, ("a", "b", "c")), ests)
    assert med.yaw == 10 and med.spread == pytest.approx(30) and med.runtime_ms == 3.0
    w = combine(EnsembleSpec(WEIGHTED, ("a", "b", "c"), {"a": (3, 1, 1), "b": (1, 1, 1), "c": (0, 1, 1)}), ests)
    assert w.yaw == pytest.approx(2.5)
    agree = EnsembleSpec(AGREEMENT, ("a", "b", "c"))
    e = combine(agree, ests)
    assert decide(e.yaw, e.pitch, e.roll, ConeRules(max_spread=12), spread=e.spread).decision == UNCERTAIN
    lonely = combine(EnsembleSpec(MEDIAN, ("a", "x")), {"a": ests["a"], "x": PoseEstimate.failed("x", "no")})
    assert not lonely.ok  # ответил один из двух при min_members = 2
    assert EnsembleSpec.from_dict(agree.to_dict()).name == agree.name


# --- метрики и автовыбор ------------------------------------------------------------------------


def _samples(n=200, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        yaw, pitch = rng.uniform(-40, 40), rng.uniform(-25, 25)
        out.append(Sample(f"s{i}", "", float(yaw), float(pitch), float(rng.uniform(-10, 10)), (0, 0, 1, 1),
                          np.zeros((5, 2))))
    return out


def test_metrics_counts_uncertain_and_failures_as_not_accepted():
    samples = _samples(4)
    for s, (y, p) in zip(samples, ((0, 0), (5, 5), (30, 0), (14, 0)), strict=True):
        s.yaw, s.pitch = y, p
    ests = [_est("x", 1, 0), PoseEstimate.failed("x", "no"), _est("x", 2, 0), _est("x", 14, 1)]
    m = evaluate(samples, ests, ConeRules(margin=2))
    # s0 keep✓, s1 сбой (в конусе → fn), s2 keep при истинных 30° → fp, s3 у границы → uncertain (fn)
    assert (m.tp, m.fp, m.fn, m.failures) == (1, 1, 2, 1) and m.uncertain == pytest.approx(0.25)
    assert m.precision == 0.5 and m.recall == pytest.approx(1 / 3)


def test_split_is_stable():
    assert split_of("image00002") == split_of("image00002")
    shares = [split_of(f"image{i:05d}") for i in range(2000)]
    assert 0.4 < shares.count("val") / len(shares) < 0.6


def test_selector_fits_conventions_and_picks_the_accurate_variant(tmp_path):
    samples = _samples(300)
    rng = np.random.default_rng(7)
    records = {"good": {}, "noisy": {}, "swapped": {}}
    for s in samples:
        records["good"][s.sample_id] = Record(s.sample_id, "good", s.yaw + rng.normal(0, 2), s.pitch + rng.normal(0, 2),
                                              s.roll, 0.9, 5.0, None)
        records["noisy"][s.sample_id] = Record(s.sample_id, "noisy", s.yaw + rng.normal(0, 12),
                                               s.pitch + rng.normal(0, 12), s.roll, 0.9, 1.0, None)
        # модель в «своих» осях: yaw и pitch переставлены, знак yaw другой
        records["swapped"][s.sample_id] = Record(s.sample_id, "swapped", s.pitch + rng.normal(0, 3),
                                                 -s.yaw + rng.normal(0, 3), s.roll, 0.9, 2.0, None)
    conv = fit_convention(samples, records["swapped"])
    assert conv.perm == (1, 0, 2) and conv.apply(1, 2, 0)[:2] == (-2, 1)  # приведено обратно
    rules = ConeRules(max_cone=15, max_roll=15)
    result = select(samples, records, rules=rules, objective=Objective(), log=lambda _m: None)
    assert result.best.metrics.f_beta > 0.85
    assert "noisy" not in (result.best.backend or "") and result.ranking[0] is result.best
    assert result.fallback[0] in ("good", "swapped") and result.fallback[-1] == "noisy"
    doc = to_document(result, rules=rules, objective=Objective(), dataset={"name": "synthetic"})
    path = write_selection(doc, str(tmp_path / "pose_selected.yaml"))
    back = read_selection(path)
    assert back["choice"]["name"] == result.best.name and back["conventions"]["swapped"]["perm"] == [1, 0, 2]


# --- фильтр в работе ---------------------------------------------------------------------------


def test_runtime_uses_selection_override_and_fallback(fakes):
    cfg = AnalysisConfig()
    selection = {"choice": {"kind": "single", "name": "fake_a", "backend": "fake_a", "rules": {"margin": 0}},
                 "fallback": ["fake_b"], "conventions": {"fake_a": {"sign_yaw": -1}}}
    fakes.update({"fake_a": (-5.0, 0.0, 1.0, 0.9), "fake_b": (40.0, 0.0, 0.0, 0.9)})
    f = PoseFilter.from_config(cfg, selection=selection, log=lambda _m: None)
    out = f.evaluate(_inp())
    assert out.final.yaw == 5.0 and out.decision.decision == KEEP and not out.fallback  # соглашение применено
    fakes["fake_a"] = None  # выбранный не ответил → следующий по рейтингу
    out = f.evaluate(_inp())
    assert out.fallback and out.used.startswith("fake_b") and out.decision.reason == REASON_CONE
    forced = PoseFilter.from_config(cfg, override="fake_b", selection=selection, log=lambda _m: None)
    assert forced.choice_backend == "fake_b"
    with pytest.raises(ValueError):
        PoseFilter.from_config(cfg, override="nope", selection=selection, log=lambda _m: None)
    ens = {"choice": {"kind": "ensemble", "name": "e",
                      "ensemble": {"mode": "agreement", "members": ["fake_a", "fake_b", "fake_c"], "combine": "median"},
                      "rules": {"margin": 3, "max_spread": 10}}, "fallback": []}
    fakes.update({"fake_a": (0.0, 0.0, 0.0, 0.9), "fake_b": (1.0, 0.0, 0.0, 0.9), "fake_c": (30.0, 0.0, 0.0, 0.9)})
    out = PoseFilter.from_config(cfg, selection=ens, log=lambda _m: None).evaluate(_inp())
    assert out.decision.reason == REASON_UNCERTAIN and out.final.spread == pytest.approx(30)
    cfg.pose_max_spread = 40.0  # настройка сильнее выбора
    out = PoseFilter.from_config(cfg, selection=ens, log=lambda _m: None).evaluate(_inp())
    assert out.decision.decision == KEEP
    all_f = PoseFilter.from_config(cfg, override="all", selection=selection, log=lambda _m: None)
    assert "fake_c" in all_f.extra and "fake_c" in all_f.evaluate(_inp()).estimates


def test_one_se_rule_prefers_simpler_indistinguishable_variant():
    """Ансамбль чуть лучше по валидации, но в пределах шума — берётся одиночный оценщик."""
    samples = _samples(400, seed=3)
    rng = np.random.default_rng(11)
    records = {n: {} for n in ("a", "b", "c")}
    for s in samples:
        # ошибка почти общая у всех (как у моделей, обученных на одних данных): ансамбль не лучше одиночки
        common = rng.normal(0, 3, 2)
        for n in ("a", "b", "c"):
            dy, dp = common + rng.normal(0, 0.3, 2)
            records[n][s.sample_id] = Record(s.sample_id, n, s.yaw + dy, s.pitch + dp, s.roll, 0.9, 1.0, None)
    rules = ConeRules(max_cone=15, max_roll=15)
    plain = select(samples, records, rules=rules, one_se=False, log=lambda _m: None)
    chosen = select(samples, records, rules=rules, one_se=True, log=lambda _m: None)
    assert chosen.best.se_gap is not None and chosen.best.se_gap <= 1.0
    assert chosen.best.kind == "single" and chosen.best.rules.margin == 0
    assert chosen.best.score >= plain.best.score - 0.05  # не хуже лучшего больше чем на шум
    assert chosen.ranking[0] is chosen.best


def test_guard_turns_a_gross_single_model_miss_into_uncertain(fakes):
    """Страховка: выбранный оценщик говорит «анфас», независимый видит профиль → uncertain."""
    cfg = AnalysisConfig()
    sel = {"choice": {"kind": "single", "name": "fake_a+guard", "backend": "fake_a", "rules": {"margin": 0},
                      "guard": {"backend": "fake_b", "max_cone": 30}}, "fallback": []}
    fakes.update({"fake_a": (5.0, 0.0, 0.0, 0.9), "fake_b": (70.0, 0.0, 0.0, 0.9)})
    f = PoseFilter.from_config(cfg, selection=sel, log=lambda _m: None)
    out = f.evaluate(_inp())
    assert out.decision.reason == REASON_UNCERTAIN and out.final.guard_cone == pytest.approx(70)
    fakes["fake_b"] = (20.0, 0.0, 0.0, 0.9)  # страховка видит 20° < 30° — не вмешивается
    assert f.evaluate(_inp()).decision.decision == KEEP
    forced = PoseFilter.from_config(cfg, override="fake_a", selection=sel, log=lambda _m: None)
    assert forced.guard is None  # заданный вручную оценщик — без страховки
    assert decide(5, 0, 0, ConeRules(guard_max=30), guard_cone=50).decision == UNCERTAIN


def test_required_weights_follow_the_selection():
    from parser.analysis.pose.runtime import required_weights

    sel = {"choice": {"kind": "ensemble", "name": "e", "rules": {},
                      "ensemble": {"mode": "median", "members": ["ddfa", "sixdrepnet360_lp"]},
                      "guard": {"backend": "whenet", "max_cone": 30}},
           "fallback": ["insight3d68", "mediapipe", "hopenet"]}
    w = required_weights(AnalysisConfig(), selection=sel)
    assert set(w) == {"ofiq_pose", "pose_6drepnet360_lp", "pose_whenet", "landmark3d68", "mp_landmarker"}
    off = AnalysisConfig()
    off.pose_filter = False
    assert required_weights(off, selection=sel) == {}
