"""Личности: «Возможно один человек», перепроверка дублей новой моделью, отпечаток ручных решений,
годность лица ↔ персона (ревью 2026-12-04, раздел 6 и п. 10)."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from parser.analysis import cluster as C  # noqa: E402
from parser.analysis import face_dups, face_groups, review  # noqa: E402
from parser.analysis.embedders import l2_normalize, to_blob  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402

DIM = 16


def axis(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def near(base, rng, scale=0.05):
    return l2_normalize(base + rng.normal(size=DIM).astype(np.float32) * scale)


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    yield db
    db.close()


def add_face(db, sha, vector=None, *, model="sface", reason=None, total=0.5):
    db.execute("INSERT OR IGNORE INTO analysis_images (sha256, image_id, path, status) VALUES (?, 1, 'x.jpg', 'done')",
               (sha,))
    face_id = int(db.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, reject_reason, created_at) "
                             "VALUES (?, 1, 0, 0, 10, 10, 0.9, ?, 0)", (sha, reason)).lastrowid)
    if vector is not None:
        db.execute("INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
                   "VALUES (?, ?, 'v1', ?, ?, 0)", (face_id, model, int(vector.size), to_blob(vector)))
    db.execute("INSERT INTO face_quality (face_id, total, inter_eye_px) VALUES (?, ?, 40)", (face_id, total))
    return face_id


def add_pair(db, a, b, kind, similarity=0.6):
    return int(db.execute("INSERT INTO face_pairs (face_a, face_b, kind, similarity, computed_at) "
                          "VALUES (?, ?, ?, ?, 0)", (min(a, b), max(a, b), kind, similarity)).lastrowid)


def members(db):
    return {int(r["face_id"]): int(r["person_id"]) for r in db.query_all("SELECT face_id, person_id FROM face_person")}


def test_collector_attached_read_only(adb, tmp_path):
    import sqlite3

    from parser.analysis import search

    col = tmp_path / "database.sqlite"
    conn = sqlite3.connect(col)
    conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()
    assert search.attach_collector(adb, str(col))
    assert adb.query_one("SELECT COUNT(*) AS n FROM col.images")["n"] == 0
    if search._uri_attach_supported():  # noqa: SLF001
        with pytest.raises(Exception, match="readonly"):
            adb.execute("INSERT INTO col.images (image_id) VALUES (1)")
    assert not list(tmp_path.glob("file:*"))  # строка URI не стала именем нового файла


def test_merge_candidates_show_split_same_person_pairs_but_not_ones_said_apart(adb):
    rng = np.random.default_rng(0)
    f1, f2 = add_face(adb, "a", near(axis(1), rng)), add_face(adb, "b", near(axis(1), rng))
    C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    pair = add_pair(adb, f1, f2, "same_person")  # найдена, когда лица были в одной персоне
    assert face_groups.merge_candidates(adb)["items"] == []
    review.move_faces(adb, [f2], None, reviewer="t", now=2.0)  # разделили — теперь разные персоны
    items = face_groups.merge_candidates(adb)["items"]
    assert [i["pair_id"] for i in items] == [pair]
    with adb.transaction():
        adb.execute("INSERT INTO manual_face_constraints (face_a, face_b, kind, reviewer, created_at) "
                    "VALUES (?, ?, 'different_person', 't', 3)", (f2, f1))
    assert face_groups.merge_candidates(adb)["items"] == []  # человек уже сказал «разные»


def test_faces_paired_by_old_model_are_searched_again(adb):
    rng = np.random.default_rng(1)
    faces = [add_face(adb, f"s{i}", near(axis(1), rng), model="arcface") for i in range(3)]
    C.recluster_all(adb, 0.3, max_faces=100, now=1.0, model="arcface")
    with adb.transaction():
        for f in faces:  # искались соседями SFace до D-064
            adb.execute("INSERT INTO face_pair_progress (face_id, model_name, computed_at) VALUES (?, 'sface', 0)",
                        (f,))
    assert face_dups.pair_search_backlog(adb, "arcface") == 3
    res = face_dups.update_pairs(adb, now=2.0, primary="arcface", log=lambda _m: None)
    assert res["new_faces"] == 3 and res["pairs"] == 3
    assert {r["model_name"] for r in adb.query_all("SELECT model_name FROM face_pair_progress")} == {"arcface"}
    assert face_dups.pair_search_backlog(adb, "arcface") == 0
    assert face_dups.update_pairs(adb, now=3.0, primary="arcface", log=lambda _m: None)["new_faces"] == 0


def test_undoing_not_same_person_lifts_the_constraint(adb):
    f1, f2 = add_face(adb, "a"), add_face(adb, "b")
    pair = add_pair(adb, f1, f2, "maybe_same")
    face_dups.decide(adb, pair, "not_same_person", reviewer="t", now=1.0)
    assert C.load_identity_constraints(adb).cannot(f1, f2)
    face_dups.undo_last(adb, pair, reviewer="t", now=2.0)
    assert not C.load_identity_constraints(adb).cannot(f1, f2)


def test_manual_decisions_fingerprint_sees_swapped_hidden_face(adb):
    f1, f2 = add_face(adb, "a"), add_face(adb, "b")
    from parser.analysis.history import append_current

    def decide(face, decision, at):
        with adb.transaction():
            append_current(adb, "face_dup_face_decisions", {"face_id": face},
                           {"group_key": 1, "decision": decision, "source": "manual", "reviewer": "t",
                            "created_at": at})

    decide(f1, "keep", 1.0)
    decide(f2, "drop", 1.0)
    before = face_groups.manual_decisions_fingerprint(adb)
    assert face_groups.manual_decisions_fingerprint(adb) == before  # без изменений — тот же
    decide(f1, "drop", 2.0)  # «Сделать лучшим» f2: скрытых столько же, но скрыто другое лицо
    decide(f2, "keep", 2.0)
    assert face_groups.manual_decisions_fingerprint(adb) != before


def test_face_turned_ineligible_leaves_person_and_is_not_best(adb):
    rng = np.random.default_rng(2)
    f1 = add_face(adb, "a", near(axis(1), rng), total=0.9)
    f2 = add_face(adb, "b", near(axis(1), rng), total=0.3)
    C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    C.update_best_shots(adb, 2.0)
    person = members(adb)[f1]
    assert adb.query_one("SELECT best_face_id FROM persons")["best_face_id"] == f1
    with adb.transaction():
        adb.execute("UPDATE faces SET reject_reason = 'not_live' WHERE face_id = ?", (f1,))
        # лучшим кадром негодное лицо не бывает, даже пока оно ещё в персоне
        C.update_best_shots(adb, 3.0)
    assert adb.query_one("SELECT best_face_id FROM persons")["best_face_id"] == f2
    with adb.transaction():
        res = C.sync_eligibility(adb, [f1, f2], 4.0)
    assert res["detached"] == [f1] and res["persons"] == [person]
    assert members(adb) == {f2: person}
    assert C.membership_problems(adb)["ineligible_in_persons"] == 0


def test_face_turned_eligible_is_queued_for_its_person(adb):
    rng = np.random.default_rng(3)
    f1 = add_face(adb, "a", near(axis(1), rng))
    small = add_face(adb, "b", near(axis(1), rng), reason="too_small")
    no_vec = add_face(adb, "c", None, reason="too_small")
    C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    with adb.transaction():
        for sha in ("b", "c"):
            for stage in ("embed", "cluster"):
                adb.execute("INSERT INTO analysis_jobs (sha256, stage, status, attempts, created_at, updated_at) "
                            "VALUES (?, ?, 'done', 1, 0, 0)", (sha, stage))
        adb.execute("UPDATE faces SET reject_reason = NULL WHERE face_id IN (?, ?)", (small, no_vec))
    assert C.membership_problems(adb)["eligible_outside"] == 1
    with adb.transaction():
        assert C.requeue_face(adb, small, now=2.0) == "cluster"  # вектор есть — сразу в кластеризацию
        assert C.requeue_face(adb, no_vec, now=2.0) == "embed"  # вектора нет — сначала его посчитать
        assert C.requeue_face(adb, f1, now=2.0) is None  # уже в персоне
    jobs = {(r["sha256"], r["stage"]): r["status"] for r in adb.query_all("SELECT * FROM analysis_jobs")}
    assert jobs[("b", "cluster")] == "pending" and jobs[("c", "embed")] == "pending"
    assert jobs[("b", "embed")] == "done" and jobs[("c", "cluster")] == "done"
