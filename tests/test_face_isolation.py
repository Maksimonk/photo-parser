"""Одно лицо в кадре (D-063): модели анализируют целевое лицо, соседи закрыты, ответы пересчитываются.

Жалоба владельца: лица №626/№627 щека к щеке — MediaPipe, искавший лицо в кропе с запасом сам,
клал 478 точек на соседа. Теперь соседние лица закрываются перед моделями, MediaPipe берёт лицо
на месте целевой рамки, а ответы таких лиц пишутся с версией «+iso» и пересчитываются сами.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from analysis_fakes import (  # noqa: E402
    FakeClock,
    FakeDetector,
    FakeEmbedder,
    FakeFace,
    FakeWorld,
    photo_like,
    png_bytes,
    store_image,
)
from parser.analysis import detectors as detectors_module  # noqa: E402
from parser.analysis import isolate as iso  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.pipeline import run_analysis  # noqa: E402
from parser.analysis.pose import backends  # noqa: E402
from parser.analysis.pose.backends.base import PoseBackend  # noqa: E402
from parser.analysis.pose.backends.landmark_models import pick_landmarks  # noqa: E402
from parser.analysis.pose.cone import ConeRules  # noqa: E402
from parser.analysis.pose.runtime import PoseFilter  # noqa: E402
from parser.analysis.zoo.base import Prediction  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import ImageRepository, initialize_database  # noqa: E402

SIZE = (640, 480)
LEFT = (0.25, 0.30, 0.20, 0.30)  # пара щека к щеке
RIGHT = (0.44, 0.31, 0.19, 0.29)
FAR = (0.85, 0.70, 0.12, 0.18)  # далеко: соседей у него нет
SEEN: list[tuple[float, bool]] = []  # (уверенность лица, сосед закрыт серым) — что видел оценщик позы


def _center(box):
    return int((box[0] + box[2] / 2) * SIZE[0]), int((box[1] + box[3] / 2) * SIZE[1])


def _gray(bgr, box) -> bool:
    x, y = _center(box)
    return bool((bgr[y - 2:y + 3, x - 2:x + 3] == 128).all())


def _other_of(score):
    return {0.95: RIGHT, 0.94: LEFT}.get(round(score, 2))


class SeeingPose(PoseBackend):
    """Оценщик позы для теста: запоминает, закрыт ли сосед на его снимке."""

    name = "seeing_pose"
    family = "heuristic"
    version = "1"

    def _load(self) -> None:
        pass

    def _predict(self, inp):
        other = _other_of(inp.det_score)
        SEEN.append((round(inp.det_score, 2), other is not None and _gray(inp.bgr, other)))
        return 0.0, 0.0, 0.0, 0.9


class SeeingAttr:
    """Атрибутная модель для теста: запоминает, закрыт ли сосед на снимке её лица."""

    name = "seeing"
    version = "1"
    attributes = ("gender",)

    def __init__(self):
        self.calls: list[tuple[float, bool]] = []

    def predict(self, ctx):
        other = _other_of(ctx.detection.score)
        self.calls.append((round(ctx.detection.score, 2), other is not None and _gray(ctx.bgr, other)))
        return [Prediction.categorical("gender", {"male": .9, "female": .1})]


# --- выбор лица MediaPipe и закрытие соседей ------------------------------------------------------


def _mesh(cx, cy, r, n=20):
    """«Точки MediaPipe» (доли кропа 100×100) — кольцо вокруг (cx, cy)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [SimpleNamespace(x=(cx + r * np.cos(t)) / 100, y=(cy + r * np.sin(t)) / 100) for t in a]


def test_mediapipe_takes_the_face_at_the_target_box_or_refuses():
    target = (40, 30, 30, 40)  # x, y, w, h в пикселях кропа 100×100
    neighbour, own = _mesh(85, 50, 15), _mesh(55, 50, 15)
    assert pick_landmarks([neighbour, own], target, 100, 100) == 1  # сосед первым — берётся своё
    assert pick_landmarks([own, neighbour], target, 100, 100) == 0
    assert pick_landmarks([neighbour], target, 100, 100) is None  # нашёл только соседа — отказ
    assert pick_landmarks([], target, 100, 100) is None


def test_isolate_covers_neighbour_keeps_own_face():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (SIZE[1], SIZE[0], 3), dtype=np.uint8)
    faces = [{"face_id": i, "x": b[0] * SIZE[0], "y": b[1] * SIZE[1], "w": b[2] * SIZE[0], "h": b[3] * SIZE[1]}
             for i, b in enumerate((LEFT, RIGHT, FAR))]
    me, other, far = faces
    out, n = iso.isolate(img, me, [other, far])
    assert n == 1 and out is not img and iso.tag(n) == iso.ISO_TAG
    assert _gray(out, RIGHT) and not _gray(img, RIGHT)  # сосед закрыт (на копии)
    cx, cy = _center(LEFT)
    assert (out[cy - 40:cy + 40, cx - 40:cx + 40] == img[cy - 40:cy + 40, cx - 40:cx + 40]).all()  # своё — как было
    alone, n = iso.isolate(img, far, [me, other])
    assert n == 0 and alone is img and iso.tag(n) == ""  # соседей нет — тот же снимок
    dup = dict(me, face_id=9, x=me["x"] + 3)  # повторная рамка того же лица — не сосед
    assert iso.neighbours(me, [dup]) == []


# --- в анализе ----------------------------------------------------------------------------------------


@pytest.fixture
def env(dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "no-models"))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    monkeypatch.setattr(detectors_module.HaarDetector, "available", classmethod(lambda cls: False))
    backends.register("seeing_pose", os.path.splitext(os.path.basename(__file__))[0], "SeeingPose", "heuristic")
    SEEN.clear()
    db = initialize_database()
    world = FakeWorld()
    yield SimpleNamespace(db=db, repo=ImageRepository(db), world=world, clock=FakeClock(),
                          detector=FakeDetector(world), embedder=FakeEmbedder(world))
    db.close()
    backends.BACKENDS.pop("seeing_pose", None)


def _query(sql, params=()):
    adb = initialize_analysis_database()
    try:
        return [dict(r) for r in adb.query_all(sql, params)]
    finally:
        adb.close()


def test_models_see_only_their_face_and_answers_are_recomputed_once(env):
    env.world.add(SIZE, [FakeFace(LEFT, 0, score=0.95), FakeFace(RIGHT, 1, score=0.94), FakeFace(FAR, 2, score=0.93)])
    store_image(env.repo, "pair", png_bytes(photo_like(SIZE[0], SIZE[1], 5)))
    flt = PoseFilter(choice_backend="seeing_pose", ensemble=None, rules=ConeRules(15, 15, 2.0), conventions={},
                     fallback=[], use_fallback=False, uncertain="ask", log=lambda _m: None)
    model = SeeingAttr()

    def run(cfg=None):
        run_analysis(cfg or AnalysisConfig(), detector=env.detector, embedder=env.embedder, now=env.clock,
                     log=lambda _m: None, attribute_models={"seeing": model}, pose_filter=flt)

    run()
    by_score = {round(f["det_score"], 2): f["face_id"] for f in _query("SELECT face_id, det_score FROM faces")}
    assert len(by_score) == 3
    # оценщик позы и атрибутная модель видели снимок с закрытым соседом
    assert sorted(s for s in SEEN if s[0] in (0.95, 0.94)) == [(0.94, True), (0.95, True)]
    assert sorted(c for c in model.calls if c[0] in (0.95, 0.94)) == [(0.94, True), (0.95, True)]
    versions = {r["face_id"]: r["model_version"] for r in _query(
        "SELECT face_id, model_version FROM face_attribute_predictions WHERE model_name = 'seeing'")}
    assert versions[by_score[0.95]] == versions[by_score[0.94]] == "1" + iso.ISO_TAG
    assert versions.get(by_score[0.93], "1") == "1"  # лицо без соседей — версия как была
    pose = {r["face_id"]: r["filter_version"] for r in _query("SELECT face_id, filter_version FROM face_pose_decision")}
    assert pose[by_score[0.95]] == flt.version() + iso.ISO_TAG and pose[by_score[0.93]] == flt.version()
    # повторный анализ: ответы на нынешнем входе — ничего не пересчитывается
    calls, seen = len(model.calls), len(SEEN)
    run()
    assert len(model.calls) == calls and len(SEEN) == seen
    # закрытие выключено: ответы «+iso» устарели — пересчитаны без него
    run(AnalysisConfig(face_isolate_models=False))
    assert len(model.calls) > calls and len(SEEN) > seen
    assert not any(c[1] for c in model.calls[calls:]) and not any(s[1] for s in SEEN[seen:])
    pose = {r["face_id"]: r["filter_version"] for r in _query("SELECT face_id, filter_version FROM face_pose_decision")}
    assert pose[by_score[0.95]] == flt.version()


# --- настоящий MediaPipe на двух настоящих лицах щека к щеке (без весов — пропуск) -------------------

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test_samples", "input", "seed")


def _points(bgr):
    """Точки лиц MediaPipe на снимке (в пикселях), чтобы найти рамки лиц образцов."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    from parser.analysis import models

    net = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=models.model_path("mp_landmarker")), num_faces=1))
    res = net.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(bgr[:, :, ::-1])))
    h, w = bgr.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]])


def _pair():
    """Два лица из test_samples бок о бок, щека к щеке; рамки лиц — по точкам MediaPipe."""
    parts, boxes, x = [], [], 0
    for name in ("01_frontal.jpg", "03_slight_turn.jpg"):
        img = cv2.imread(os.path.join(SAMPLES, name))
        pts = _points(img)
        scale = 200.0 / float(np.ptp(pts[:, 1]))
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        (x0, y0), (x1, y1) = pts.min(axis=0) * scale, pts.max(axis=0) * scale
        top, left = max(0, int(y0) - 120), max(0, int(x0) - 6)
        cut = img[top:int(y1) + 80, left:int(x1) + 6]
        parts.append(cut)
        boxes.append((x + x0 - left, y0 - top, x1 - x0, y1 - y0))
        x += cut.shape[1]
    height = max(p.shape[0] for p in parts)
    parts = [cv2.copyMakeBorder(p, 0, height - p.shape[0], 0, 0, cv2.BORDER_REPLICATE) for p in parts]
    return np.hstack(parts), boxes


def test_real_mediapipe_points_land_on_the_target_face():
    pytest.importorskip("mediapipe")
    from parser.analysis import models
    from parser.analysis.pose.types import PoseInput

    if not models.is_available("mp_landmarker") or not os.path.isdir(SAMPLES):
        pytest.skip("нет весов MediaPipe Face Landmarker или test_samples")
    bgr, boxes = _pair()
    faces = [{"face_id": i, "x": b[0], "y": b[1], "w": b[2], "h": b[3]} for i, b in enumerate(boxes)]
    mesh = backends.create("mediapipe")
    assert mesh.ensure_loaded() is None

    def center(inp):
        return np.asarray(inp.cache["explain"]["mediapipe"]["points"]).mean(axis=0)

    for me, other in ((faces[0], faces[1]), (faces[1], faces[0])):
        box = (me["x"], me["y"], me["w"], me["h"])
        inside = lambda c, f=me: f["x"] <= c[0] <= f["x"] + f["w"] and f["y"] <= c[1] <= f["y"] + f["h"]  # noqa: E731
        image, covered = iso.isolate(bgr, me, [other])
        assert covered == 1
        inp = PoseInput(image, box, None)
        e = mesh.estimate(inp)
        assert e.ok, e.error
        assert inside(center(inp))  # точки — на целевом лице
        # и без закрытия соседа: из найденных лиц берётся то, что на месте рамки (или отказ)
        inp = PoseInput(bgr, box, None)
        e = mesh.estimate(inp)
        assert inside(center(inp)) if e.ok else e.error == "other_face"
