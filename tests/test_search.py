"""Вкладка «Найдено»: строгость поворота, «почти анфас», причины словами, ручная поправка позы, выгрузка."""

from __future__ import annotations

import time

import pytest

from parser.analysis import multimodel as mm
from parser.analysis import review, search
from parser.analysis.config import AnalysisConfig
from parser.analysis.pose import store as pose_store
from parser.analysis.taxonomy import EnsembleRules
from parser.analysis.zoo.base import Prediction
from parser.analysis_db import initialize_analysis_database

CFG = AnalysisConfig()

# face_id: (reject_reason, cone, yaw, pitch, roll, резкость, px между глазами, pose_reason)
FACES = {
    1: (None, 5.0, 4.0, -3.0, 2.0, 40.0, 60.0, None),  # анфас
    2: (None, 13.0, -12.0, 5.0, 1.0, 30.0, 45.0, None),  # годно, но не при строгости 12°
    3: ("pose_not_frontal", 17.0, 16.0, -6.0, 3.0, 30.0, 50.0, "pose_not_frontal"),  # почти анфас
    4: ("pose_not_frontal", 17.0, 17.0, 0.0, 2.0, 5.0, 50.0, "pose_not_frontal"),  # почти, но размыто
    5: ("pose_not_frontal", 17.0, 17.0, 0.0, 20.0, 30.0, 50.0, "pose_not_frontal"),  # почти, но завалено набок
    6: ("pose_not_frontal", 25.0, -25.0, 0.0, 1.0, 30.0, 50.0, "pose_not_frontal"),  # далеко
    7: ("low_confidence", None, None, None, None, 30.0, 50.0, None),  # не лицо
    8: (None, 6.0, 1.0, 6.0, 1.0, 30.0, 70.0, None),  # годно, скрыто дублем
    9: ("pose_not_frontal", 11.0, 8.0, 8.0, 1.0, 30.0, 40.0, "pose_uncertain"),  # оценщики спорят
    10: ("pose_tilted", 6.0, 2.0, 2.0, 15.4, 30.0, 40.0, "pose_tilted"),
    11: ("too_small", 4.0, 1.0, 1.0, 1.0, 30.0, 9.0, None),
}


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    now = time.time()
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        for fid, (reason, cone, yaw, pitch, roll, sharp, eye, pose_reason) in FACES.items():
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, reject_reason, created_at) "
                       "VALUES (?, 's', 0, 0, 90, 90, 0.9, ?, ?)", (fid, reason, float(fid)))
            db.execute("INSERT INTO face_quality (face_id, sharpness, inter_eye_px, total, computed_at) "
                       "VALUES (?, ?, ?, ?, ?)", (fid, sharp, eye, 1.0 - fid / 100, now))
            if cone is not None:
                db.execute("INSERT INTO face_pose_decision (face_id, filter_version, used, fallback, yaw, pitch, roll, "
                           "cone, spread, confidence, decision, reason, computed_at) "
                           "VALUES (?, 'v', 'ens', 0, ?, ?, ?, ?, 2.0, 0.9, ?, ?, ?)",
                           (fid, yaw, pitch, roll, cone, "keep" if reason is None else "reject", pose_reason, now))
        db.execute("INSERT INTO face_dup_face_decisions (face_id, group_key, decision, source, reviewer, created_at) "
                   "VALUES (8, 'g1', 'drop', 'auto', 'auto', ?)", (now,))
    for fid, gender in ((1, "female"), (2, "male"), (3, "female")):
        with db.transaction():
            mm.store_predictions(db, fid, "m", "v1", [Prediction.categorical("gender", {gender: .95})], now)
            mm.recompute_ensemble(db, fid, EnsembleRules(), now)
    yield db
    db.close()


def ids(db, **params):
    res = search.search(db, search.Query.from_params({k: str(v) for k, v in params.items()}), CFG, limit=100)
    return sorted(i["face_id"] for i in res["items"])


def test_strictness_narrows_and_loosens_the_cone(adb):
    assert ids(adb) == [1, 2]  # 15° как в анализе; скрытый дублем — не в годных
    assert ids(adb, max_cone=12) == [1]
    # мягче: «почти анфас» — только отклонённые одним поворотом (размытое, заваленное — нет)
    # «не уверен» (оценщики спорят) — тоже отказ одним поворотом: при смягчении берётся по оценке
    assert ids(adb, max_cone=18) == [1, 2, 3, 9]
    assert ids(adb, max_cone=25) == [1, 2, 3, 6, 9]
    # «все»: поворот не важен — годные и отклонённые только поворотом
    assert ids(adb, angle="any") == ids(adb, max_cone="any") == [1, 2, 3, 6, 9]
    assert ids(adb, angle="8") == [1]
    # «больше 8° / 15°» — разбор того, что отсёк поворот (годные и «почти анфас»)
    assert ids(adb, angle="gt8") == [2, 3, 6, 9] and ids(adb, angle=">15") == [3, 6]
    # у отклонённых угол — просто условие на конус
    assert ids(adb, status="rejected", angle="gt15") == [3, 4, 5, 6]
    assert ids(adb, status="all", angle="8") == [1, 8, 10, 11]
    res = search.search(adb, search.Query.from_params({"max_cone": "18"}), CFG)
    assert {i["face_id"]: i["status"] for i in res["items"]} == {1: "good", 2: "good", 3: "near", 9: "near"}
    assert res["total"] == 4


def test_attributes_and_facets(adb):
    assert ids(adb, a_gender="female") == [1]
    assert ids(adb, a_gender="female", max_cone=18) == [1, 3]
    res = search.search(adb, search.Query.from_params({"a_gender": "female", "max_cone": "18"}), CFG)
    # счётчики признака — без его собственного фильтра: видно, сколько мужчин можно найти
    assert res["facets"]["gender"] == {"female": 2, "male": 1}
    assert res["items"][0]["attributes"]["gender"] == "female"


def test_rejected_view_hides_false_faces_unless_asked(adb):
    rejected = ids(adb, status="rejected")
    assert 7 not in rejected and {3, 4, 5, 6, 8, 9, 10, 11} <= set(rejected)
    assert ids(adb, status="rejected", reason="low_confidence") == [7]
    assert ids(adb, status="rejected", reason="dup_hidden") == [8]
    assert ids(adb, status="rejected", reason="pose_uncertain") == [9]
    res = search.search(adb, search.Query.from_params({"status": "rejected"}), CFG)
    assert res["reasons"]["low_confidence"] == 1 and res["reasons"]["pose_not_frontal"] == 4


def test_keyset_pages_cover_everything_once(adb):
    seen, after = [], None
    while True:
        res = search.search(adb, search.Query(status="all"), CFG, sort="frontal", after=after, limit=3)
        seen += [i["face_id"] for i in res["items"]]
        after = res["next"]
        if not after:
            break
    assert sorted(seen) == ids(adb, status="all") and len(seen) == len(set(seen))


def test_why_speaks_plain_words(adb):
    res = search.search(adb, search.Query(status="all"), CFG, limit=100)
    why = {i["face_id"]: i["why"] for i in res["items"]}
    assert why[1] is None
    assert why[6] == "голова повёрнута на 25° (вправо), допустимо до 15°"
    assert why[4].endswith("ещё и размыто")
    assert "наклонена набок на 20°" in why[5]
    assert why[8] == "скрыто как дубль: у человека есть лицо лучше"
    assert why[9] == "поворот неясен — анфас не подтверждён: оценщики позы расходятся на 2°"
    assert why[10] == "голова наклонена набок на 15.4°, допустимо до 15°"  # у границы — с десятой
    # межглазье убрано (D-083): прежний отказ — по размеру рамки
    assert why[11] == "мелкое лицо: 90 px — меньше 5 % кадра или по прежнему порогу"
    near = search.search(adb, search.Query.from_params({"max_cone": "18"}), CFG)
    near_why = {i["face_id"]: i["why"] for i in near["items"]}
    assert near_why[3] == "за порогом 15°: голова повёрнута на 17° (влево и вверх)"
    assert near_why[9] == "поворот неясен: оценщики позы расходятся на 2°; голова повёрнута на 11° (влево и вниз)"
    assert search.direction(0.0, 0.0) == "" and search.direction(-9.0, 7.0) == "вправо и вниз"


def test_manual_pose_label_takes_effect_at_once_and_undo_restores(adb):
    review.set_label(adb, 3, "head_pose", "frontal", reviewer="me", now=time.time())
    assert adb.query_one("SELECT reject_reason FROM faces WHERE face_id = 3")["reject_reason"] is None
    assert ids(adb) == [1, 2, 3]
    review.undo_label(adb, 3, "head_pose", reviewer="me", now=time.time())
    assert adb.query_one("SELECT reject_reason FROM faces WHERE face_id = 3")["reject_reason"] == "pose_not_frontal"
    # «анфас» на размытом: остаётся отказ, но уже «размыто»
    review.set_label(adb, 4, "head_pose", "frontal", reviewer="me", now=time.time())
    assert adb.query_one("SELECT reject_reason FROM faces WHERE face_id = 4")["reject_reason"] == "blurry"
    # «не анфас» на годном — сразу отказ; тяжелее позы (мелкое) метка не трогает
    review.set_label(adb, 1, "head_pose", "slight_turn", reviewer="me", now=time.time())
    assert ids(adb) == [2]
    assert search.search(adb, search.Query(status="all"), CFG, limit=100)["items"][0]["why"] == \
        "вы отметили: не анфас"
    assert pose_store.apply_manual(adb, 11, CFG) == "too_small"


def test_user_drop_has_its_own_reason(adb):
    res = review.answer_face(adb, 2, [{"check": "face_detection", "action": "no"}], reviewer="me", now=time.time())
    assert res["excluded"] and ids(adb) == [1]
    assert ids(adb, status="rejected", reason="user_dropped") == [2]
    item = next(i for i in search.search(adb, search.Query(status="rejected"), CFG, limit=100)["items"]
                if i["face_id"] == 2)
    assert item["why"] == "вы убрали: не выгружать (файл остаётся)"


def test_angle_sql_for_export(adb):
    sql, params = search.angle_ids_sql(18.0, CFG)
    assert sorted(r["face_id"] for r in adb.query_all(sql, params)) == [1, 2, 3, 9]
    sql, params = search.angle_ids_sql(12.0, CFG)
    assert [r["face_id"] for r in adb.query_all(sql, params)] == [1]


def test_face_card_gets_angle_and_reason(adb):
    card = review.face_detail(adb, 6)
    assert card["found"]["status"] == "rejected" and card["found"]["direction"] == "вправо"
    assert card["found"]["why"] == "голова повёрнута на 25° (вправо), допустимо до 15°"
    assert review.face_detail(adb, 1)["found"]["status"] == "good"


def test_table_csv_has_every_face_with_turn_axes(adb):
    raw = b"".join(search.table_csv(adb, search.Query(status="all"), CFG)).decode("utf-8-sig")
    lines = raw.strip().splitlines()
    assert lines[0].startswith("лицо №;статус;почему не в годных;поворот от камеры")
    row6 = next(x for x in lines[1:] if x.startswith("6;")).split(";")
    assert row6[1] == "не годно" and row6[3] == "25.0" and row6[4] == "-25.0"
    assert len(lines) - 1 == len(ids(adb, status="all"))


def test_header_count_matches_found_tab(adb, tmp_path, monkeypatch):
    """Шапка, «Сейчас» и значок «Найдено» считают годных ровно как «Лица → Годные»."""
    import sqlite3

    from parser import overview
    from parser.analysis import criteria

    monkeypatch.setenv("PHOTO_PARSER_CRITERIA", str(tmp_path / "criteria.json"))

    def both():
        total = search.search(adb, search.Query(), CFG, limit=1)["total"]
        good, pending = adb.query_one(criteria.good_count_sql())
        conn = sqlite3.connect(adb.path)
        try:
            assert overview._good_faces(conn) == (good, pending)  # noqa: SLF001
        finally:
            conn.close()
        return total, good, pending

    assert both() == (2, 2, 0)
    # лицо нашли, а поворот ещё ждёт анализа (сбор шёл без анализа в фоне, анализ остановили на полпути):
    # раньше шапка считала его годным, «Лица» — нет
    now = time.time()
    with adb.transaction():
        adb.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, reject_reason, created_at) "
                    "VALUES (20, 's', 0, 0, 90, 90, 0.9, NULL, ?)", (now,))
        adb.execute("INSERT INTO analysis_jobs (sha256, stage, status, attempts, created_at, updated_at) "
                    "VALUES ('s', 'pose', 'pending', 0, ?, ?)", (now, now))
    assert both() == (2, 2, 1)
    # «Критерии годных» владельца: годно по вердикту — и отклонённое правилами анализа (3), и не годное (1)
    criteria.save({"good": {"enabled": True, "values": {}}})
    with adb.transaction():
        for fid, good in ((1, 0), (2, 1), (3, 1)):
            adb.execute("INSERT INTO face_verdicts (face_id, good, why, drop_match, criteria_key, computed_at) "
                        "VALUES (?, ?, NULL, 0, 'k', ?)", (fid, good, now))
    assert both() == (2, 2, 1)
    assert ids(adb) == [2, 3]
