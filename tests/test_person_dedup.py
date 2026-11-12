"""Один человек — одно лицо (D-064): личность по ArcFace, лучший кадр по качеству и повороту,
остальные снимки человека скрываются сами; ручные решения сильнее."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from parser.analysis import cluster as C  # noqa: E402
from parser.analysis import face_groups  # noqa: E402
from parser.analysis.embedders import to_blob  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    yield db
    db.close()


def unit(seed: int, dim: int = 32) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def add_face(adb, sha, vector, *, fq, cone, iod=80.0, reason=None, embedder="arcface"):
    adb.execute("INSERT OR IGNORE INTO analysis_images (sha256, image_id, path, status) VALUES (?, 1, 'x.jpg', 'done')",
                (sha,))
    face_id = int(adb.execute(
        "INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, reject_reason, "
        "created_at) VALUES (?, 1, 0, 0, 10, 10, 0.9, ?, 0)",
        (sha, reason)).lastrowid)
    # вектор лица — только в face_embeddings (D-067)
    adb.execute("INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
                "VALUES (?, ?, 'v1', ?, ?, 0)", (face_id, embedder, int(vector.size), to_blob(vector)))
    adb.execute("INSERT INTO face_quality (face_id, total, inter_eye_px) VALUES (?, 0.5, ?)", (face_id, iod))
    adb.execute("INSERT INTO face_attribute_ensemble (face_id, attribute, value_num, computed_at) "
                "VALUES (?, 'face_quality', ?, 0)", (face_id, fq))
    adb.execute("INSERT INTO face_pose_decision (face_id, filter_version, cone, roll, decision, computed_at) "
                "VALUES (?, 'v', ?, 0, 'keep', 0)", (face_id, cone))
    return face_id


def hidden(adb) -> set[int]:
    return {int(r["face_id"]) for r in adb.query_all("SELECT face_id FROM excluded_faces")}


def test_best_score_weighs_quality_and_head_turn():
    frontal = C.Member(1, 0.5, None, 80.0, face_quality=40.0, cone=2.0, roll=0.0)
    turned = C.Member(2, 0.5, None, 80.0, face_quality=60.0, cone=18.0, roll=0.0)
    # чуть лучше по качеству, но голова повёрнута почти на порог — выбирается анфас
    assert C.select_best([turned, frontal]) == (1, False)
    score, parts = C.best_score(frontal)
    assert 0 < score <= 1 and set(parts) == {"quality", "pose", "pixels", "blur", "visibility", "roll"}
    # без обученной оценки — общее качество; без конуса — середина
    assert C.best_score(C.Member(3, 0.8, None, None))[1]["quality"] == 0.8


def test_one_face_per_person_hides_the_rest_and_respects_manual(adb):
    a = unit(1)
    rng = np.random.default_rng(0)
    near = lambda: (a + rng.normal(scale=0.05, size=a.size)).astype(np.float32)  # noqa: E731
    best = add_face(adb, "s1", near(), fq=60, cone=3)
    other = add_face(adb, "s2", near(), fq=55, cone=12)  # тот же человек, другой сайт и ракурс
    third = add_face(adb, "s3", near(), fq=20, cone=5)
    b = unit(2)
    b = (b - (b @ a) * a) / np.linalg.norm(b - (b @ a) * a)  # другой человек: вектор поперёк
    stranger = add_face(adb, "s4", b.astype(np.float32), fq=50, cone=4)
    C.recluster_all(adb, 0.30, max_faces=100, now=1.0)
    C.update_best_shots(adb, now=2.0)
    res = face_groups.rebuild(adb, now=3.0, one_per_person=True)
    assert res["person_hidden"] == 2 and hidden(adb) == {other, third}
    assert stranger not in hidden(adb) and best not in hidden(adb)
    # повторный проход ничего не меняет
    assert face_groups.rebuild(adb, now=4.0, one_per_person=True)["person_hidden"] == 0
    # скрытое правилом не мешает выбору лучшего: стало лучше (анфас, качество) — станет лучшим, прежний скроется
    adb.execute("UPDATE face_attribute_ensemble SET value_num = 100 WHERE face_id = ? AND attribute = 'face_quality'",
                (other,))
    adb.execute("UPDATE face_pose_decision SET cone = 0 WHERE face_id = ?", (other,))
    C.update_best_shots(adb, now=5.0)
    face_groups.rebuild(adb, now=6.0, one_per_person=True)
    assert hidden(adb) == {best, third}
    # человек сам оставил лицо — правило его решения не трогает
    face_groups._write(adb, None, keep=[third], drop=[], source="manual", reviewer="me", now=7.0)
    face_groups.rebuild(adb, now=8.0, one_per_person=True)
    assert third not in hidden(adb)


def test_switch_primary_embedder_from_stored_vectors(adb):
    """Персоны собраны SFace, личность теперь ArcFace (векторы уже посчитаны) — пересобрать (D-064)."""
    old = add_face(adb, "e1", unit(5, 16), fq=50, cone=2, embedder="sface")
    arc = unit(6, 32)
    adb.execute("INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
                "VALUES (?, 'arcface', 'v1', 32, ?, 0)", (old, to_blob(arc)))
    person = adb.execute("INSERT INTO persons (n_faces, embedder) VALUES (1, 'sface')").lastrowid
    adb.execute("INSERT INTO face_person (face_id, person_id) VALUES (?, ?)", (old, person))
    assert C.persons_on_other_model(adb, "arcface") == 1
    # векторов выбранной модели нет — личность по той, чьих векторов больше (здесь поровну: по имени)
    assert C.primary_model(adb, "facenet") == "arcface"
    C.recluster_all(adb, 0.3, max_faces=100, now=1.0, model="arcface")
    assert C.persons_on_other_model(adb, "arcface") == 0  # уже переключено
    row = adb.query_one("SELECT p.embedder, p.centroid FROM persons p JOIN face_person fp "
                        "ON fp.person_id = p.person_id WHERE fp.face_id = ?", (old,))
    assert row["embedder"] == "arcface" and len(row["centroid"]) == 32 * 4
