"""Видимость лица по зонам (D-075): синтетика (перекрытие, ракурс, итог) и живые модели на портрете."""

from __future__ import annotations

import math
import os

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from parser.analysis import visibility as vis  # noqa: E402
from parser.analysis.visibility import _C  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "faces", "astronaut.jpg")


# --- синтетический разбор: овал кожи с глазами, носом, губами и ушами ---------------------------------

def _ellipse(cx, cy, a, b, n=48):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], axis=1)


ZONES = {
    "face_oval": _ellipse(200, 200, 110, 140),
    "right_eye": _ellipse(150, 160, 25, 12),  # глаз человека справа — на снимке слева
    "left_eye": _ellipse(250, 160, 25, 12),
    "mouth": _ellipse(200, 280, 40, 16),
    "right_nostril": np.array([[200, 215], [175, 220], [178, 238], [200, 240]], float),
    "left_nostril": np.array([[200, 215], [225, 220], [222, 238], [200, 240]], float),
    "right_ear": _ellipse(80, 200, 14, 35),
    "left_ear": _ellipse(320, 200, 14, 35),
}


def _labels():
    seg = np.full((400, 400), _C["background"], np.uint8)
    paint = [("face_oval", "skin"), ("right_eye", "r_eye"), ("left_eye", "l_eye"), ("mouth", "u_lip"),
             ("right_nostril", "nose"), ("left_nostril", "nose"), ("right_ear", "r_ear"), ("left_ear", "l_ear")]
    for zone, cls in paint:
        cv2.fillPoly(seg, [np.round(ZONES[zone]).astype(np.int32)], int(_C[cls]))
    return seg


def _grid(seg, occ=None):
    return vis.Grid(seg, 0.0, 0.0, 1.0, occ=occ)


def _all(grid):
    return {z: vis.measure_zone(grid, z, poly, face_width=220.0) for z, poly in ZONES.items()}


def test_clean_synthetic_face_is_fully_visible():
    res = _all(_grid(_labels()))
    for zone, r in res.items():
        assert r.visible is not None and r.visible >= 95, (zone, r)
    total, key = vis.summary(res)
    assert total >= 95 and key >= 95


def test_rectangle_over_mouth_lowers_mouth_and_oval_only():
    seg = _labels()
    seg[255:310, 140:260] = _C["cloth"]  # «микрофон» поперёк рта
    res = _all(_grid(seg))
    assert res["mouth"].visible < 10
    assert res["mouth"].main_occluder == "object"
    assert res["face_oval"].visible < 95
    for zone in ("left_eye", "right_eye", "left_nostril", "right_nostril", "left_ear", "right_ear"):
        assert res[zone].visible >= 95, zone
    total, key = vis.summary(res)
    assert key < 10 and total < 90


def test_object_parsed_as_lips_is_caught_by_occlusion_mask():
    """Разбор «дорисовал» губы на предмете — маска перекрытий OFIQ говорит «закрыто»."""
    seg = _labels()
    occ = np.ones_like(seg)
    occ[255:310, 140:260] = 0
    assert vis.measure_zone(_grid(seg), "mouth", ZONES["mouth"]).visible >= 95
    assert vis.measure_zone(_grid(seg, occ), "mouth", ZONES["mouth"]).visible < 10


def test_palm_parsed_as_skin_over_mouth_is_not_visible():
    """Ладонь, которую разбор назвал кожей: «лица» в зоне хватает, а губ нет."""
    seg = _labels()
    cv2.fillPoly(seg, [np.round(ZONES["mouth"]).astype(np.int32)], int(_C["skin"]))
    r = vis.measure_zone(_grid(seg), "mouth", ZONES["mouth"])
    assert r.visible < 10 and r.main_occluder == "skin"


def test_hair_over_ear_and_far_out_of_frame():
    seg = _labels()
    cv2.fillPoly(seg, [np.round(ZONES["left_ear"]).astype(np.int32)], int(_C["hair"]))
    r = vis.measure_zone(_grid(seg), "left_ear", ZONES["left_ear"], face_width=220.0)
    assert r.visible < 10 and r.main_occluder == "hair"
    gone = vis.measure_zone(_grid(seg), "right_ear", ZONES["right_ear"] - [150, 0], face_width=220.0)
    assert gone.visible is None and gone.null_reason == vis.OUT_OF_FRAME


def test_dark_glasses_hide_eyes_clear_glasses_do_not():
    seg = _labels()
    for zone in ("left_eye", "right_eye"):
        cv2.fillPoly(seg, [np.round(ZONES[zone]).astype(np.int32)], int(_C["eye_g"]))
    gray = np.full(seg.shape, 180, np.uint8)
    clear = vis.Grid(seg, 0, 0, 1.0, gray=gray)
    assert vis.measure_zone(clear, "left_eye", ZONES["left_eye"]).visible >= 95
    dark = gray.copy()
    dark[seg == _C["eye_g"]] = 30
    r = vis.measure_zone(vis.Grid(seg, 0, 0, 1.0, gray=dark), "left_eye", ZONES["left_eye"])
    assert r.visible < 10 and r.main_occluder == "glasses"


# --- ракурс: синтетическая голова из точек MediaPipe ----------------------------------------------------

def _head_points(yaw_deg: float) -> np.ndarray:
    """Голова в 3D (px; z меньше — ближе к камере), повёрнутая вокруг вертикали; yaw > 0 — нос к
    левому краю кадра (правая щека человека уходит от камеры)."""
    p = np.zeros((478, 3))
    base = {234: (-70, 0, 0), 454: (70, 0, 0), 10: (0, -95, -20), 152: (0, 95, -20), 1: (0, 20, -70),
            2: (0, 35, -55), 105: (-35, -45, -45), 334: (35, -45, -45),
            33: (-50, -20, -35), 133: (-15, -20, -45), 159: (-32, -26, -45), 145: (-32, -14, -45),
            263: (50, -20, -35), 362: (15, -20, -45), 386: (32, -26, -45), 374: (32, -14, -45)}
    t = math.radians(yaw_deg)
    rot = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    for i, xyz in base.items():
        p[i] = rot @ np.array(xyz, float)
    p[:, 0] += 200
    p[:, 1] += 200
    return p


def test_head_yaw_and_far_side_from_points():
    front = vis.head_from_points(_head_points(0))
    assert front.yaw < 3 and front.far is None
    turned = vis.head_from_points(_head_points(40))
    assert 35 < turned.yaw < 45
    # нос к левому краю кадра: дальняя — правая сторона человека (на снимке слева)
    assert turned.far == "right"
    assert vis.head_from_points(_head_points(-40)).far == "left"


def test_turned_head_far_ear_is_hidden_by_pose_not_occluded():
    head = vis.head_from_points(_head_points(40))
    assert vis.pose_hidden("right_ear", head) and not vis.pose_hidden("left_ear", head)
    assert not vis.pose_hidden("right_eye", head)  # 40° — дальний глаз ещё виден
    assert not vis.pose_hidden("mouth", head)
    front = vis.head_from_points(_head_points(10))
    assert not any(vis.pose_hidden(z, front) for z in vis.ZONES)
    results = {z: vis.ZoneResult(z, 100.0) for z in vis.ZONES}
    results["right_ear"] = vis.ZoneResult("right_ear", null_reason=vis.POSE_HIDDEN)
    preds = {p.attribute: p for p in vis.predictions(results)}
    assert preds["vis_right_ear"].value_num is None and preds["vis_right_ear"].null_reason == "pose_hidden"
    assert preds["vis_total"].value_num == 100.0  # не видное по ракурсу в итог не идёт


def test_ear_polygon_sits_beside_the_cheek_between_brow_and_nose():
    p = _head_points(0)
    for zone, cheek in (("left_ear", 454), ("right_ear", 234)):
        poly = vis.ear_polygon(p, zone)
        c = poly.mean(axis=0)
        outward = 1 if zone == "left_ear" else -1
        assert (c[0] - p[cheek, 0]) * outward > 0  # снаружи от края овала
        assert p[[105, 334], 1].mean() - 5 < c[1] < p[2, 1] + 5  # между бровью и основанием носа
    near = vis.ear_polygon(_head_points(40), "left_ear")
    span = lambda q: q[:, 0].max() - q[:, 0].min()  # noqa: E731
    assert span(near) > span(vis.ear_polygon(p, "left_ear"))  # ближнее ухо при повороте видно шире


def test_summary_weights_and_key_min():
    res = {z: vis.ZoneResult(z, 100.0) for z in vis.ZONES}
    res["mouth"] = vis.ZoneResult("mouth", 0.0)
    res["left_ear"] = vis.ZoneResult("left_ear", 0.0)
    total, key = vis.summary(res)
    assert total == pytest.approx(100 * (1 - 0.15 - 0.05), abs=0.1)
    assert key == 0.0
    res["mouth"] = vis.ZoneResult("mouth", 100.0)
    assert vis.summary(res)[1] == 100.0  # ухо под волосами — не «главная зона»


def test_taxonomy_and_registry_know_the_zones():
    from parser.analysis.taxonomy import ATTRIBUTES
    from parser.analysis.zoo import registry

    for attr in vis.ATTRIBUTES:
        assert ATTRIBUTES[attr].kind == "numeric" and ATTRIBUTES[attr].value_range == (0.0, 100.0)
    assert "face_zones" in registry.select("fast")
    assert registry.ZOO["face_zones"].weights == ("mp_landmarker", "parsing_r18")


# --- живые модели на портрете -------------------------------------------------------------------------

@pytest.fixture
def zone_model():
    from parser.analysis import models
    from parser.analysis.zoo import registry

    lacking = [w for w in (*registry.ZOO["face_zones"].weights, "yunet") if not models.is_available(w)]
    if lacking:
        pytest.skip(f"нет весов {', '.join(lacking)}: python -m scraper models download")
    pytest.importorskip("mediapipe")
    pytest.importorskip("onnxruntime")
    return registry.ZOO["face_zones"].factory()


def _face(img):
    from parser.analysis import models
    from parser.analysis.detectors import YuNetDetector
    from parser.analysis.zoo.base import FaceContext

    det = max(YuNetDetector(models.model_path("yunet")).detect(img), key=lambda d: d.score)
    return FaceContext(img, det)


def test_portrait_zones_visible_and_covered_mouth_drops(zone_model):
    img = cv2.imread(FIXTURE)
    clean = {p.attribute: p for p in zone_model.predict(_face(img))}
    for zone in vis.KEY_ZONES:
        assert clean[vis.ATTR[zone]].value_num >= 85, (zone, clean[vis.ATTR[zone]])
    ctx = _face(img)
    res, head, polys, grid = zone_model.analyse(ctx)
    mouth = polys["mouth"]
    # с запасом 12 px: при 6 px разбор лица на этой искусственной полосе неустойчив — сдвиг кропа на
    # 1 px (квадратный кроп, ревью 4.12 п. 8) менял видимость рта 73 → 54 → 13
    x0, y0 = mouth.min(axis=0) - 12
    x1, y1 = mouth.max(axis=0) + 12
    covered = img.copy()
    # тёмный «микрофон» поперёк рта — с ручкой до края кадра (предмет заходит на лицо снаружи)
    covered[int(y0):int(y1), int(x0):] = (40, 40, 40)
    got = {p.attribute: p for p in zone_model.predict(_face(covered))}
    assert got["vis_mouth"].value_num < 50
    assert got["vis_key_min"].value_num < 50
    assert got["vis_left_eye"].value_num >= 85 and got["vis_right_eye"].value_num >= 85


def test_zone_model_reuses_mesh_and_parsing_from_face_cache(zone_model):
    from parser.analysis.zoo.zones import MESH_KEY

    ctx = _face(cv2.imread(FIXTURE))
    zone_model.predict(ctx)
    assert MESH_KEY in ctx._cache and "seg:parsing_r18" in ctx._cache
    points = ctx._cache[MESH_KEY][0]
    ctx._cache[MESH_KEY] = (points + [3.0, 0.0, 0.0], None)  # кэш берётся как есть, MediaPipe не зовётся
    assert zone_model.points(ctx)[0][0, 0] == pytest.approx(points[0, 0] + 3.0)


def test_cover_keeps_only_spots_entering_from_outside():
    seg = _labels()
    occ = np.ones_like(seg)
    occ[seg == _C["background"]] = 0  # вне лица OFIQ говорит «не лицо»
    occ[150:170, 190:210] = 0  # пятно OFIQ посреди лица (ложное)
    seg[230:240, 150:160] = _C["background"]  # «дыра фона» разбора посреди щеки (ложная)
    occ[255:310, 140:400] = 0  # «микрофон» от края кадра до рта
    grid = _grid(seg, occ)
    inside = cv2.erode(grid.mask(ZONES["face_oval"]).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    cover = vis.attached_cover(vis.covered_pixels(grid), inside)
    assert not cover[160, 200] and not cover[235, 155]  # внутренние пятна сняты
    assert cover[280, 200]  # предмет снаружи — остался
    grid.cover = cover
    r = vis.measure_zone(grid, "mouth", ZONES["mouth"])
    assert r.visible < 20 and r.main_occluder == "object"
    assert vis.measure_zone(grid, "right_eye", ZONES["right_eye"]).visible >= 95


# --- «Найдено»: фильтр «Видимость лица не ниже … %» и колонка таблицы -----------------------------------

def test_found_filter_and_column_by_zone_visibility(tmp_path):
    import time

    from parser.analysis import multimodel as mm
    from parser.analysis import search
    from parser.analysis.config import AnalysisConfig
    from parser.analysis.taxonomy import EnsembleRules
    from parser.analysis.zoo.base import Prediction
    from parser.analysis_db import initialize_analysis_database

    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    now = time.time()
    # лицо 1 — чистое, 2 — микрофон у рта, 3 — ещё не посчитано
    zones = {1: {"total": 99.0, "key_min": 97.0, "mouth": 100.0}, 2: {"total": 85.0, "key_min": 23.0, "mouth": 23.0}}
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        for fid in (1, 2, 3):
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, created_at) "
                       "VALUES (?, 's', 0, 0, 90, 90, 0.9, ?)", (fid, float(fid)))
            db.execute("INSERT INTO face_pose_decision (face_id, filter_version, used, fallback, yaw, pitch, roll, "
                       "cone, spread, confidence, decision, reason, computed_at) "
                       "VALUES (?, 'v', 'ens', 0, 1, 1, 1, 3, 1, 0.9, 'keep', NULL, ?)", (fid, now))
    for fid, z in zones.items():
        with db.transaction():
            preds = [Prediction.numeric(f"vis_{k}", v, 0.7) for k, v in z.items()]
            mm.store_predictions(db, fid, "face_zones", "v", preds, now)
            mm.recompute_ensemble(db, fid, EnsembleRules(), now)

    def found(**params):
        res = search.search(db, search.Query.from_params({k: str(v) for k, v in params.items()}), AnalysisConfig(),
                            limit=100)
        return {i["face_id"]: i for i in res["items"]}

    assert sorted(found()) == [1, 2, 3]
    assert sorted(found(vis_min=90)) == [1]  # итог
    assert sorted(found(vis_min=80)) == [1, 2]
    assert sorted(found(vis_min=50, vis_zone="key_min")) == [1]
    assert sorted(found(vis_min=50, vis_zone="mouth")) == [1]
    row = found()[2]
    assert row["vis_total"] == 85.0 and row["vis_key_min"] == 23.0 and row["vis_worst"] == "mouth"
    assert found()[3]["vis_total"] is None
    with pytest.raises(ValueError):
        search.Query.from_params({"vis_min": "50", "vis_zone": "nose"})
    db.close()


def test_card_live_zones_endpoint_draws_and_caches(zone_model, tmp_path):
    """«Показать зоны» в карточке: посчитано сейчас, картинка и зоны; повтор — из кэша на диске."""
    import json
    import shutil
    import time
    from types import SimpleNamespace

    from parser.analysis_db import initialize_analysis_database
    from parser.dashboard import review_api

    os.makedirs(tmp_path / "raw")
    shutil.copy(FIXTURE, tmp_path / "raw" / "a.jpg")
    det = _face(cv2.imread(FIXTURE)).detection
    path = str(tmp_path / "analysis.sqlite")
    db = initialize_analysis_database(path)
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status, path) VALUES ('s', 'done', 'raw/a.jpg')")
        db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, landmarks_json, created_at) "
                   "VALUES (1, 's', ?, ?, ?, ?, 0.9, ?, ?)",
                   (det.x, det.y, det.w, det.h, json.dumps([list(map(float, p)) for p in det.landmarks]), time.time()))
    db.close()
    ctx = SimpleNamespace(analysis_path=path, db_path=str(tmp_path / "none.sqlite"), data_dir=str(tmp_path))
    status, out = review_api.handle_get("/api/review/zones/1", {}, ctx)
    assert status == 200, out
    assert out["image"].startswith("data:image/jpeg;base64,") and out["key_min"] >= 85
    assert set(out["zones"]) == set(vis.ZONES)
    assert os.listdir(tmp_path / "zones_explain")
    assert review_api.handle_get("/api/review/zones/1", {}, ctx)[1] == out
    assert review_api.handle_get("/api/review/zones/9", {}, ctx)[0] == 404


def test_zone_model_goes_off_with_the_models_it_rests_on():
    """Выключили точки MediaPipe или разбор — видимость по зонам тоже выключена (и её веса не качаются)."""
    from parser.analysis.zoo import registry

    assert "face_zones" in registry.select("fast", task="attributes")
    for off in ("mp_landmarker", "parsing_r18"):
        assert "face_zones" not in registry.select("max", disable=[off])
        assert "face_zones" not in registry.select("max", task="attributes", disable=[off])


def test_best_shot_score_uses_zone_visibility_total():
    """Лучший кадр (D-076): видимость — итог по зонам, если он есть, иначе прежний visible_pct."""
    from parser.analysis import face_score

    assert face_score.visibility_value({"vis_total": 85.0, "visible_pct": 100.0, "vis_mouth": 23.0}) == (0.85, "vis_total")
    assert face_score.visibility_value({"visible_pct": 100.0}) == (1.0, "visible_pct")
    assert "vis_total" in face_score.VISIBILITY_ATTRS_SQL
