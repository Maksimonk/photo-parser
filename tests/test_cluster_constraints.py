"""Ручные решения о личности — жёсткие ограничения при любой кластеризации (ревью 2026-12-04, п. 1).

«Другой человек» не сливается никогда, «один человек» — заранее, перенесённое лицо остаётся там, куда
его перенёс человек; без разметки кластеризация полностью автоматическая.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from parser.analysis import cluster as C  # noqa: E402
from parser.analysis import review  # noqa: E402
from parser.analysis import video_tracks as vt  # noqa: E402
from parser.analysis.embedders import l2_normalize, to_blob  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402

DIM = 16


def axis(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def near(base: np.ndarray, rng, scale: float = 0.05) -> np.ndarray:
    return l2_normalize(base + rng.normal(size=DIM).astype(np.float32) * scale)


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    yield db
    db.close()


def add_face(db, sha, vector, *, model="sface", total=0.5, reason=None):
    db.execute("INSERT OR IGNORE INTO analysis_images (sha256, image_id, path, status) VALUES (?, 1, 'x.jpg', 'done')",
               (sha,))
    face_id = int(db.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, reject_reason, created_at) "
                             "VALUES (?, 1, 0, 0, 10, 10, 0.9, ?, 0)", (sha, reason)).lastrowid)
    db.execute("INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
               "VALUES (?, ?, 'v1', ?, ?, 0)", (face_id, model, int(vector.size), to_blob(vector)))
    db.execute("INSERT INTO face_quality (face_id, total, inter_eye_px) VALUES (?, ?, 40)", (face_id, total))
    return face_id


def members(db) -> dict[int, int]:
    return {int(r["face_id"]): int(r["person_id"]) for r in db.query_all("SELECT face_id, person_id FROM face_person")}


def constraint(db, a, b, kind, at=1.0):
    db.execute("INSERT INTO manual_face_constraints (face_a, face_b, kind, reviewer, created_at) VALUES (?, ?, ?, 't', ?)",
               (a, b, kind, at))


# --- сведение решений -----------------------------------------------------------------------------


def test_constraints_newest_decision_wins_and_pins_group_faces():
    cons = C.IdentityConstraints.build(
        {1: 10, 2: 10, 3: 20},
        [(4, 5, "same_person"), (4, 5, "different_person"),  # новое «один» сильнее старого «разные»
         (6, 7, "different_person"), (6, 7, "same_person"),  # новое «разные» сильнее старого «один»
         (1, 3, "same_person")])  # лица разных ручных персон — «один человек» не применяется
    assert cons.members(1) == {1, 2} and cons.label(2) == 10
    assert cons.cannot(1, 3) and cons.cannot(2, 3)  # разные ручные персоны
    assert cons.members(4) == {4, 5} and not cons.cannot(4, 5)
    assert cons.cannot(6, 7) and cons.members(6) == {6}
    assert not C.IdentityConstraints()  # без разметки — пусто


def test_average_linkage_and_greedy_obey_manual_links():
    rng = np.random.default_rng(0)
    a, b = axis(1), axis(2)
    vectors = np.vstack([near(a, rng), near(a, rng), near(a, rng), near(b, rng), near(b, rng)])
    groups = [f"img{i}" for i in range(5)]
    for run in (lambda **kw: C.average_linkage(vectors, groups, 0.4, **kw),
                lambda **kw: C.greedy_cluster(vectors, groups, 0.4, **kw)):
        assert sorted(map(len, run())) == [2, 3]  # без разметки — как раньше
        apart = run(cannot_link=[(0, 2)])
        assert not any({0, 2} <= set(c) for c in apart)  # «другой человек» не слился
        together = run(must_link=[[0, 3]])
        assert any({0, 3} <= set(c) for c in together)  # «один человек» слит, хоть модели и против
        excl = run(exclusive=[0, 1])
        assert not any({0, 1} <= set(c) for c in excl)  # лица разных ручных персон


def test_recluster_keeps_not_same_person_and_moved_face(adb):
    """Сценарий из ревью: 3 лица одной персоны → «это другой человек» для f3 → перекластеризация."""
    rng = np.random.default_rng(1)
    a = axis(1)
    f1, f2, f3 = (add_face(adb, f"s{i}", near(a, rng)) for i in range(3))
    C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    C.update_best_shots(adb, 2.0)
    assert len(set(members(adb).values())) == 1
    with adb.transaction():
        constraint(adb, f3, f1, "different_person")
    new = review.move_faces(adb, [f3], None, reviewer="t", now=3.0)
    before = members(adb)
    assert before[f3] == new != before[f1]
    for max_faces in (100, 1):  # средняя связь и жадный путь
        C.recluster_all(adb, 0.4, max_faces=max_faces, now=4.0)
        after = members(adb)
        assert after[f3] == new  # номер персоны, куда перенёс человек, сохранён
        assert after[f1] == after[f2] != after[f3]


def test_merge_persons_survives_recluster_and_leaves_no_empty_person(adb):
    rng = np.random.default_rng(2)
    a, b = axis(1), axis(2)
    fa = [add_face(adb, f"a{i}", near(a, rng)) for i in range(2)]
    fb = [add_face(adb, f"b{i}", near(b, rng)) for i in range(2)]
    C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    C.update_best_shots(adb, 2.0)
    m = members(adb)
    keep, other = m[fa[0]], m[fb[0]]
    assert keep != other
    review.merge_persons(adb, keep, other, reviewer="t", now=3.0)
    # персона «other» убрана, а не висит с n_faces=1 и чужим лучшим кадром
    assert adb.query_one("SELECT * FROM persons WHERE person_id = ?", (other,)) is None
    assert set(members(adb).values()) == {keep}
    person = adb.query_one("SELECT n_faces, best_face_id FROM persons WHERE person_id = ?", (keep,))
    assert person["n_faces"] == 4 and person["best_face_id"] in fa + fb
    C.recluster_all(adb, 0.4, max_faces=100, now=4.0)
    assert set(members(adb).values()) == {keep}  # объединение пережило перекластеризацию
    assert adb.query_one("SELECT COUNT(*) AS n FROM persons")["n"] == 1


def test_manual_person_recreated_with_same_number(adb):
    rng = np.random.default_rng(3)
    f1 = add_face(adb, "x1", near(axis(3), rng))
    with adb.transaction():
        adb.execute("INSERT INTO manual_person_assignments (face_id, person_id, reviewer, created_at) "
                    "VALUES (?, 77, 't', 0)", (f1,))
    C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    assert members(adb) == {f1: 77}
    assert adb.query_one("SELECT n_faces FROM persons WHERE person_id = 77")["n_faces"] == 1


def test_incremental_plan_respects_manual_decisions(adb):
    rng = np.random.default_rng(4)
    a = axis(1)
    f1, f2 = add_face(adb, "p1", near(a, rng)), add_face(adb, "p2", near(a, rng))
    C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    person = members(adb)[f1]
    vec = near(a, rng)
    new = add_face(adb, "p3", vec)
    index = C.PersonIndex.load(adb, model="sface")
    plan = C.plan_image(adb, [new], vec.reshape(1, -1), index, 0.4, model="sface")
    assert plan[0].person_id == person  # без разметки — как раньше
    with adb.transaction():
        constraint(adb, new, f2, "different_person")
    plan = C.plan_image(adb, [new], vec.reshape(1, -1), index, 0.4, model="sface")
    assert plan[0].person_id is None  # в персону с «другим человеком» не идёт
    # «один человек» с лицом далёкой персоны — туда, хоть сходство и ниже порога
    other = add_face(adb, "q1", near(axis(5), rng))
    C.recluster_all(adb, 0.4, max_faces=100, now=2.0)
    index = C.PersonIndex.load(adb, model="sface")
    far = near(axis(6), rng)
    lone = add_face(adb, "q2", far)
    with adb.transaction():
        constraint(adb, lone, other, "same_person", at=2.0)
    plan = C.plan_image(adb, [lone], far.reshape(1, -1), index, 0.4, model="sface")
    assert plan[0].person_id == members(adb)[other]


def test_merge_tracks_leaves_manually_moved_face(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    try:
        for i, sha in enumerate(("f1", "f2", "f3"), 1):
            db.execute("INSERT INTO analysis_images (sha256, status, source_kind, video_sha256, frame_ms) "
                       "VALUES (?, 'done', 'video_frame', 'vid', ?)", (sha, i * 400))
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, created_at) VALUES (?, ?, 100, 100, 100, 120, 0)",
                       (i, sha))
        for pid in (1, 2):
            db.execute("INSERT INTO persons (person_id, n_faces, created_at, updated_at) VALUES (?, 0, 0, 0)", (pid,))
        for fid, pid in ((1, 1), (2, 1), (3, 2)):
            db.execute("INSERT INTO face_person (face_id, person_id, similarity, assigned_at) VALUES (?, ?, 1, 0)",
                       (fid, pid))
        # человек сам перенёс лицо 3 в персону 2 — след его не возвращает
        db.execute("INSERT INTO manual_person_assignments (face_id, person_id, reviewer, created_at) "
                   "VALUES (3, 2, 't', 0)")
        tr = vt.Tracker()
        for ms in (400, 800, 1200):
            tr.update(ms, [vt.Sighting(ms, (102.0, 101.0, 100.0, 120.0), 0.5, 0.9)])
        with db.transaction():
            vt.store(db, "vid", tr.tracks, {400: "f1", 800: "f2", 1200: "f3"})
        assert vt.merge_tracks(db, now=1.0) == {"tracks": 1, "moved": 0}
        assert members(db) == {1: 1, 2: 1, 3: 2}
    finally:
        db.close()


def test_gender_split_skips_same_person_group(adb):
    from parser.analysis import identity_guard

    rng = np.random.default_rng(5)
    f1, f2 = add_face(adb, "g1", near(axis(1), rng)), add_face(adb, "g2", near(axis(1), rng))
    C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    for face, gender in ((f1, "male"), (f2, "female")):
        adb.execute("INSERT INTO face_attribute_ensemble (face_id, attribute, value, confidence, agreement_score, "
                    "n_models, rule_version, computed_at) VALUES (?, 'gender', ?, 0.99, 1.0, 3, 'r', 0)", (face, gender))
    assert identity_guard.plan_split(adb)  # без разметки — разделил бы
    with adb.transaction():
        constraint(adb, f1, f2, "same_person")
    assert identity_guard.plan_split(adb) == []


# --- согласие моделей ниже основного порога (ArcFace 0.2444–0.30) -----------------------------------


def pair_vectors(cos: float) -> tuple[np.ndarray, np.ndarray]:
    a = axis(0)
    b = (cos * axis(0) + float(np.sqrt(1 - cos * cos)) * axis(1)).astype(np.float32)
    return a, b


@pytest.fixture
def lfw_thresholds(tmp_path, monkeypatch):
    path = tmp_path / "identity_thresholds.yaml"
    path.write_text("version: 1\nmodels:\n  arcface: {threshold: 0.2444}\n  sface: {threshold: 0.3425}\n"
                    "  facenet: {threshold: 0.4144}\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_IDENTITY_THRESHOLDS", str(path))
    return path


def two_faces(db, arc: float, others: dict[str, float]) -> tuple[int, int]:
    a, b = pair_vectors(arc)
    fa, fb = add_face(db, "c1", a, model="arcface"), add_face(db, "c2", b, model="arcface")
    for model, cos in others.items():
        va, vb = pair_vectors(cos)
        for face, vec in ((fa, va), (fb, vb)):
            db.execute("INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
                       "VALUES (?, ?, 'v1', ?, ?, 0)", (face, model, DIM, to_blob(vec)))
    return fa, fb


@pytest.mark.parametrize("arc, others, merged", [
    (0.35, {}, True),  # выше основного порога — как раньше, вторые модели не нужны
    (0.27, {"sface": 0.5, "facenet": 0.5}, True),  # серая зона, обе согласны
    (0.27, {"sface": 0.5, "facenet": 0.3}, False),  # FaceNet против
    (0.27, {"sface": 0.5}, False),  # нет второй модели — по нижнему порогу не сливать
    (0.20, {"sface": 0.9, "facenet": 0.9}, False),  # ниже LFW-порога ArcFace — никогда
])
def test_gray_zone_merges_only_with_consensus(adb, lfw_thresholds, arc, others, merged):
    fa, fb = two_faces(adb, arc, others)
    for max_faces in (100, 1):
        C.recluster_all(adb, 0.30, max_faces=max_faces, now=1.0, model="arcface")
        m = members(adb)
        assert (m[fa] == m[fb]) is merged
    # инкрементально — то же правило
    with adb.transaction():
        adb.execute("DELETE FROM face_person WHERE face_id = ?", (fb,))
        C.refresh_persons(adb, [m[fa]], 2.0, model="arcface")
    index = C.PersonIndex.load(adb, model="arcface")
    _, vb = pair_vectors(arc)
    plan = C.plan_image(adb, [fb], vb.reshape(1, -1), index, 0.30, model="arcface")
    assert (plan[0].person_id == m[fa]) is merged


def test_settings_change_triggers_full_recluster(adb, lfw_thresholds, tmp_path):
    import os
    from types import SimpleNamespace

    cfg = SimpleNamespace(cluster_embedder="arcface", threshold_for=lambda _m: 0.30)
    assert C.recluster_reason(adb, cfg, now=0.0) is None  # пустая база — пересобирать нечего
    two_faces(adb, 0.27, {"sface": 0.5, "facenet": 0.5})
    C.recluster_all(adb, 0.30, max_faces=100, now=1.0, model="arcface")
    assert C.recluster_reason(adb, cfg, now=2.0) is None  # отпечаток записан
    cfg.threshold_for = lambda _m: 0.32
    assert "порог" in C.recluster_reason(adb, cfg, now=3.0)
    cfg.threshold_for = lambda _m: 0.30
    assert C.recluster_reason(adb, cfg, now=3.0) is None
    lfw_thresholds.write_text("models:\n  arcface: {threshold: 0.25}\n  sface: {threshold: 0.3425}\n"
                              "  facenet: {threshold: 0.4144}\n", encoding="utf-8")
    os.utime(lfw_thresholds, (5, 5))  # другое время изменения — файл перечитается
    assert "нижний порог" in C.recluster_reason(adb, cfg, now=4.0)
    # база, где персоны строились до D-NEW (отпечатка нет), — один полный проход
    adb.execute("DELETE FROM analysis_state WHERE key = ?", (C.SETTINGS_KEY,))
    assert C.recluster_reason(adb, cfg, now=5.0)
    assert list((tmp_path / "backups").glob("*pre-identity-recluster*"))  # копия перед разовой пересборкой


def test_new_manual_decision_is_applied_by_next_pass(adb):
    """Ответ «не тот же человек» на флаг пишет только ограничение — следующий проход пересоберёт персоны."""
    from types import SimpleNamespace

    rng = np.random.default_rng(6)
    f1, f2 = add_face(adb, "n1", near(axis(1), rng)), add_face(adb, "n2", near(axis(1), rng))
    cfg = SimpleNamespace(cluster_embedder="sface", threshold_for=lambda _m: 0.4)
    C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    assert C.recluster_reason(adb, cfg, now=2.0) is None
    with adb.transaction():
        constraint(adb, f1, f2, "different_person")
    assert C.manual_violations(adb)["manual_apart_together"] == 1
    assert "ручные решения" in C.recluster_reason(adb, cfg, now=3.0)
    C.recluster_all(adb, 0.4, max_faces=100, now=4.0)
    m = members(adb)
    assert m[f1] != m[f2]
    assert C.recluster_reason(adb, cfg, now=5.0) is None  # выполнено — больше не пересобирает
