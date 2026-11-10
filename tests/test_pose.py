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
    resolve,
)
from parser.analysis.pose.ensemble import AGREEMENT, MEDIAN, MEDIAN_CONE, WEIGHTED, EnsembleSpec, combine  # noqa: E402
from parser.analysis.pose.mirror import merge, mirror_input, unmirror  # noqa: E402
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


def test_shift_moves_the_decision_threshold_and_uncertain_policy():
    assert decide(16, 0, 0, ConeRules()).decision == REJECT
    assert decide(16, 0, 0, ConeRules(shift=1.5)).decision == KEEP  # порог решения 16.5°
    assert decide(14, 0, 0, ConeRules(shift=-1.5)).decision == REJECT
    rules = ConeRules(shift=-1.5, margin=1)
    assert ConeRules.from_dict(rules.to_dict()) == rules and rules.threshold == 13.5
    unsure = decide(0, 0, 0, ConeRules(max_spread=5), spread=9)
    assert resolve(unsure, "ask") == unsure
    assert (resolve(unsure, "reject").decision, resolve(unsure, "reject").reason) == (REJECT, REASON_UNCERTAIN)
    assert resolve(decide(0, 0, 0, ConeRules()), "reject").decision == KEEP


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
    vote = combine(EnsembleSpec(MEDIAN_CONE, ("a", "b", "c")), ests)
    assert vote.yaw == 10 and vote.spread == pytest.approx(30)
    lonely = combine(EnsembleSpec(MEDIAN, ("a", "x")), {"a": ests["a"], "x": PoseEstimate.failed("x", "no")})
    assert not lonely.ok  # ответил один из двух при min_members = 2
    assert EnsembleSpec.from_dict(agree.to_dict()).name == agree.name


def test_median_cone_never_invents_a_frontal_pose():
    """Двое из трёх видят поворот 20° (один — по yaw, другой — по pitch): медиана по осям даёт
    0° («анфас», которого не видел никто), медиана по конусу — 20° (большинство)."""
    ests = {"a": _est("a", 20, 0), "b": _est("b", 0, 20), "c": _est("c", 0, 0)}
    axes = combine(EnsembleSpec(MEDIAN, ("a", "b", "c")), ests)
    vote = combine(EnsembleSpec(MEDIAN_CONE, ("a", "b", "c")), ests)
    assert axes.cone == pytest.approx(0) and vote.cone == pytest.approx(20)
    assert decide(vote.yaw, vote.pitch, vote.roll, ConeRules()).decision == REJECT
    pair = combine(EnsembleSpec(MEDIAN_CONE, ("a", "c")), ests)
    assert pair.cone == pytest.approx(20)  # чётное число — верхняя из средних (осторожнее)


def test_mirror_input_and_merge():
    img = np.zeros((50, 100, 3), np.uint8)
    img[:, :10] = 255
    lm = np.array([[30, 20], [50, 20], [40, 30], [32, 40], [48, 40]], np.float64)
    m = mirror_input(PoseInput(img, (10, 5, 40, 40), lm))
    assert m.box == (50, 5, 40, 40) and m.bgr[0, -1, 0] == 255 and m.bgr[0, 0, 0] == 0
    # порядок «как на снимке»: первый глаз — снова левый на снимке
    assert m.landmarks5.tolist() == [[50, 20], [70, 20], [60, 30], [52, 40], [68, 40]]
    back = unmirror(PoseEstimate("x", -6.0, 4.0, -3.0, 0.9, 1.0))
    assert (back.yaw, back.pitch, back.roll) == (6.0, 4.0, 3.0)
    close = merge(PoseEstimate("x", 10.0, 2.0, 1.0, 0.8, 1.0), PoseEstimate("x", 14.0, 4.0, 3.0, 0.6, 2.0))
    assert (close.yaw, close.pitch, close.roll) == (12.0, 3.0, 2.0) and close.runtime_ms == 3.0
    far = merge(PoseEstimate("x", 5.0, 0.0, 0.0, 0.8, 1.0), PoseEstimate("x", 30.0, 0.0, 0.0, 0.6, 1.0))
    assert far.yaw == 30.0 and far.spread == pytest.approx(25)  # расходятся — берётся осторожный ответ
    one = merge(PoseEstimate.failed("x", "no"), PoseEstimate("x", 3.0, 0.0, 0.0, 0.6, 1.0))
    assert one.ok and one.yaw == 3.0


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


def test_tolerance_band_is_neither_an_error_nor_a_miss():
    samples = _samples(4)
    for s, (y, p) in zip(samples, ((10, 0), (16.5, 0), (25, 0), (17, 0)), strict=True):
        s.yaw, s.pitch = y, p
    ests = [_est("x", 10, 0), _est("x", 14, 0), _est("x", 14, 0), _est("x", 30, 0)]
    strict = evaluate(samples, ests, ConeRules())
    assert (strict.tp, strict.fp, strict.fn, strict.near) == (1, 2, 0, 0)
    loose = evaluate(samples, ests, ConeRules(), tolerance=3)
    # 16.5° принято — не ошибка (нейтральная полоса), 17° отклонено — не пропуск
    assert (loose.tp, loose.fp, loose.fn, loose.near) == (1, 1, 0, 1)
    assert loose.precision == 0.5


def test_load_biwi_reads_rotation_and_projects_the_head(tmp_path):
    import cv2

    from parser.analysis.pose.benchmark import find_biwi, load_biwi

    rec = tmp_path / "01"
    rec.mkdir()
    (rec / "rgb.cal").write_text("500 0 320\n0 500 240\n0 0 1\n\n0 0 0 0\n\n1 0 0\n0 1 0\n0 0 1\n\n0 0 0\n\n640 480\n")
    a = math.radians(30)
    for number, rot in ((10, np.eye(3)), (15, np.eye(3)),
                        (20, np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]))):
        body = "\n".join(" ".join(f"{v:.6f}" for v in row) for row in rot) + "\n\n0 0 1000\n"
        (rec / f"frame_{number:05d}_pose.txt").write_text(body)
        cv2.imwrite(str(rec / f"frame_{number:05d}_rgb.png"), np.zeros((480, 640, 3), np.uint8))
    assert find_biwi(str(tmp_path)) == str(tmp_path)
    samples = load_biwi(str(tmp_path), step=10)
    assert [s.sample_id for s in samples] == ["biwi01_00010", "biwi01_00020"]  # 15 — не кратен шагу
    assert samples[0].cone == pytest.approx(0, abs=1e-6) and samples[1].cone == pytest.approx(30, abs=1e-3)
    x, y, w, h = samples[0].gt_box
    assert (x + w / 2, y + h / 2) == pytest.approx((320, 240)) and w == pytest.approx(75)
    assert samples[0].split == "test" and samples[0].gt_landmarks5 is None


def test_align_signs_follows_the_estimator():
    from parser.analysis.pose.commands import align_signs

    samples = _samples(6)
    for s, (y, p) in zip(samples, ((20, 12), (-25, -15), (30, 20), (-20, 14), (15, -12), (2, 1)), strict=True):
        s.yaw, s.pitch = y, p
    ests = [_est("x", -s.yaw, s.pitch) for s in samples]  # у оценщика yaw с другим знаком
    assert align_signs(samples, ests) == ["yaw"]
    assert [s.yaw for s in samples][:2] == [-20, 25]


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
    # разброс теперь в допуске, но fake_c видит 30°: единогласия нет (D-062) — «поворот неясен»
    assert out.decision.decision == REJECT and out.decision.reason == REASON_UNCERTAIN
    cfg.pose_unanimous = False  # как до D-062: решает большинство
    out = PoseFilter.from_config(cfg, selection=ens, log=lambda _m: None).evaluate(_inp())
    assert out.decision.decision == KEEP
    all_f = PoseFilter.from_config(cfg, override="all", selection=selection, log=lambda _m: None)
    assert "fake_c" in all_f.extra and "fake_c" in all_f.evaluate(_inp()).estimates


def test_selector_tries_the_mirror_pass_and_writes_it(tmp_path):
    """Ответы по отражению с независимым шумом: варианты с зеркалом есть в рейтинге, выбор записывает флаг."""
    samples = _samples(300, seed=5)
    rng = np.random.default_rng(9)
    records, mirrors = {"a": {}, "b": {}}, {"a": {}, "b": {}}
    for s in samples:
        for n, noise in (("a", 4.0), ("b", 6.0)):
            records[n][s.sample_id] = Record(s.sample_id, n, s.yaw + rng.normal(0, noise), s.pitch + rng.normal(0, noise),
                                             s.roll, 0.9, 1.0, None)
            # отражённый кадр: yaw и roll с другим знаком
            mirrors[n][s.sample_id] = Record(s.sample_id, n, -s.yaw + rng.normal(0, noise),
                                             s.pitch + rng.normal(0, noise), -s.roll, 0.9, 1.0, None)
    rules = ConeRules(max_cone=15, max_roll=15)
    result = select(samples, records, rules=rules, mirrors=mirrors, one_se=False, log=lambda _m: None)
    names = [c.name for c in result.ranking]
    assert any(c.mirror for c in result.ranking) and any("+mirror" in n for n in names)
    best_plain = max(c.score for c in result.ranking if c.kind == "single" and not c.mirror and c.backend == "a")
    best_mirror = max(c.score for c in result.ranking if c.kind == "single" and c.mirror and c.backend == "a")
    assert best_mirror >= best_plain - 0.01  # усреднение с отражением шум не увеличивает
    doc = to_document(result, rules=rules, objective=Objective(), dataset={"name": "synthetic"})
    assert doc["choice"]["mirror"] == result.best.mirror and "shift" in doc["choice"]["rules"]
    assert Objective.from_dict(doc["objective"]).tolerance == Objective().tolerance


def test_runtime_mirror_pass_and_uncertain_policy(fakes):
    """Выбор с отражением: подделка не видит картинку, поэтому её «отражённый» ответ расходится с
    прямым (yaw меняет знак) — берётся осторожный; «не уверен» → отказ, при ask — вопрос."""
    cfg = AnalysisConfig()
    sel = {"choice": {"kind": "single", "name": "fake_a+mirror", "backend": "fake_a", "mirror": True,
                      "rules": {"margin": 0, "shift": 0}}, "fallback": []}
    fakes["fake_a"] = (2.0, 1.0, 0.0, 0.9)
    f = PoseFilter.from_config(cfg, selection=sel, log=lambda _m: None)
    assert f.mirror and "mirror1" in f.version()
    out = f.evaluate(_inp())
    assert out.final.yaw == pytest.approx(0.0) and out.decision.decision == KEEP  # 2° и −2°: среднее
    fakes["fake_a"] = (12.0, 0.0, 0.0, 0.9)
    assert f.evaluate(_inp()).final.spread == pytest.approx(24)
    ens = {"choice": {"kind": "ensemble", "name": "e", "rules": {"margin": 0, "max_spread": 10},
                      "ensemble": {"mode": "agreement", "members": ["fake_a", "fake_b"], "combine": "median_cone"}},
           "fallback": []}
    fakes.update({"fake_a": (0.0, 0.0, 0.0, 0.9), "fake_b": (30.0, 0.0, 0.0, 0.9)})
    out = PoseFilter.from_config(cfg, selection=ens, log=lambda _m: None).evaluate(_inp())
    assert (out.decision.decision, out.decision.reason) == (REJECT, REASON_UNCERTAIN)
    cfg.pose_uncertain = "ask"
    out = PoseFilter.from_config(cfg, selection=ens, log=lambda _m: None).evaluate(_inp())
    assert out.decision.decision == UNCERTAIN


def test_rotate_input_turns_the_frame_around_the_face():
    from parser.analysis.pose.real import rotate_input

    img = np.zeros((100, 100, 3), np.uint8)
    lm = np.array([[40, 50], [60, 50], [50, 55], [44, 62], [56, 62]], np.float64)
    r = rotate_input(PoseInput(img, (30, 30, 40, 40), lm), 90)
    assert r.box == (30, 30, 40, 40) and r.bgr.shape == img.shape
    eyes = r.landmarks5[1] - r.landmarks5[0]
    assert abs(eyes[0]) < 1e-6 and abs(abs(eyes[1]) - 20) < 1e-6  # линия глаз стала вертикальной
    assert np.allclose(np.linalg.norm(r.landmarks5[:2] - 50, axis=1), 10)  # центр лица на месте


def test_check_counts_decisions_that_flip_on_a_mirror(tmp_path):
    """Оценщик, который «видит» поворот по яркости половин: на отражении решение меняется — проверка это ловит."""
    import cv2

    from parser.analysis.pose.check import report, run_check
    from parser.analysis.pose.real import Face

    backends.register("fake_lb", "pose_fakes", "FakeLeftBright", "heuristic")
    try:
        img = np.zeros((120, 160, 3), np.uint8)
        img[:, :80] = 200
        path = tmp_path / "face.png"
        cv2.imwrite(str(path), img)
        flt = PoseFilter(choice_backend="fake_lb", ensemble=None, rules=ConeRules(), conventions={}, fallback=[],
                         use_fallback=False, log=lambda _m: None)
        faces = [Face(1, str(path), (50, 30, 60, 60), None, 0.9), Face(2, str(tmp_path / "nope.png"), (0, 0, 9, 9),
                                                                         None, 0.9)]
        result = run_check(flt, faces, ["fake_lb"], log=lambda _m: None)
    finally:
        backends.BACKENDS.pop("fake_lb", None)
    d = result["filter"]
    assert (d["faces"], d["unreadable"], d["keep"], d["flip_mirror"], d["flip_far"]) == (1, 1, 0, 1, 1)
    row = result["backends"][0]
    assert row["answered"] == "1/1" and row["mirror_med"] == pytest.approx(20) and row["rotate_med"] == 0
    assert "решение меняется от отражения: 1" in report(result)


def test_real_stability_counts_flips_away_from_the_border():
    from parser.analysis.pose.real import VIEWS, stability

    # лицо 0 — анфас везде; 1 — 30° прямо, 5° в повёрнутом кадре (неустойчиво); 2 — у границы (не в счёт)
    cones = [{v: 5 for v in VIEWS}, {"direct": 30, "mirror": 30, "rot+": 5, "rot-": 30},
             {"direct": 14, "mirror": 16, "rot+": 14, "rot-": 14}]
    per_view = {"a": {v: [_est("a", c[v], 0) for c in cones] for v in VIEWS}}
    st = stability(per_view, None, ConeRules())
    assert (st.n, st.keep, st.unstable, st.failed) == (3, 2, 1, 0)
    # ансамбль, где один участник молчит на лице 0: итог держится на двоих — «кто-то молчит»
    per_view["b"] = {v: [PoseEstimate.failed("b", "no"), _est("b", 30, 0), _est("b", 14, 0)] for v in VIEWS}
    per_view["c"] = {v: [_est("c", 5, 0), _est("c", 30, 0), _est("c", 14, 0)] for v in VIEWS}
    st = stability(per_view, EnsembleSpec(MEDIAN_CONE, ("a", "b", "c")), ConeRules())
    assert st.failed == 1 and st.keep == 2 and st.unstable == 0  # большинство держит лицо 1 за поворот


def test_selector_drops_backends_silent_on_your_photos():
    """На AFLW оценщик хорош, но на ваших фото молчит на половине лиц — в выбор он не попадает."""
    from parser.analysis.pose.real import VIEWS, RealSet, _rid

    samples = _samples(300, seed=21)
    rng = np.random.default_rng(4)
    records = {"silent": {}, "steady": {}}
    for s in samples:
        records["silent"][s.sample_id] = Record(s.sample_id, "silent", s.yaw + rng.normal(0, 1), s.pitch + rng.normal(0, 1),
                                                s.roll, 0.9, 1.0, None)
        records["steady"][s.sample_id] = Record(s.sample_id, "steady", s.yaw + rng.normal(0, 3),
                                                s.pitch + rng.normal(0, 3), s.roll, 0.9, 1.0, None)
    keys = [f"f{i}" for i in range(20)]
    real = {"silent": {}, "steady": {}}
    for i, k in enumerate(keys):
        for v in VIEWS:
            for m in (False, True):
                real["steady"][_rid(k, v, m)] = Record(_rid(k, v, m), "steady", (-1 if m else 1) * 3.0, 0.0, 0.0, 0.9,
                                                       1.0, None)
                err = "no_pose" if i % 2 else None
                real["silent"][_rid(k, v, m)] = Record(_rid(k, v, m), "silent", None if err else 3.0, None if err else 0.0,
                                                       None, 0.9, 1.0, err)
    logs: list[str] = []
    result = select(samples, records, rules=ConeRules(), real=RealSet(keys, real), log=logs.append)
    assert all("silent" not in c.name for c in result.ranking)
    assert result.best.backend == "steady" and result.best.real is not None and result.best.real.failed == 0
    assert any("silent 50%" in line for line in logs)
    doc = to_document(result, rules=ConeRules(), objective=Objective(), dataset={"name": "synthetic"})
    assert doc["choice"]["real"]["faces"] == 20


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
