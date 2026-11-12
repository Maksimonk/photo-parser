"""Кластеризация по личности на синтетических эмбеддингах и выбор лучшего кадра."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from parser.analysis import cluster as C  # noqa: E402
from parser.analysis.embedders import from_blob, l2_normalize, to_blob  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402

DIM = 16


def unit(vector) -> np.ndarray:
    return l2_normalize(np.asarray(vector, dtype=np.float32))


def identity(seed: int) -> np.ndarray:
    """Ортогональные «личности»: случайные векторы в 16-мерном пространстве
    бывают похожи (косинус 0.5+), а тест должен быть детерминированно чистым."""
    vector = np.zeros(DIM, dtype=np.float32)
    vector[seed % DIM] = 1.0
    return vector


def noisy(base: np.ndarray, rng, scale: float = 0.12) -> np.ndarray:
    return unit(base + rng.normal(size=DIM) * scale)


def two_identities(per_person: int = 8, outliers: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    a, b = identity(1), identity(2)
    vectors, labels, groups = [], [], []
    for i in range(per_person):
        vectors.append(noisy(a, rng))
        labels.append("A")
        groups.append(f"img-a{i}")
        vectors.append(noisy(b, rng))
        labels.append("B")
        groups.append(f"img-b{i}")
    for i in range(outliers):
        vectors.append(identity(5 + i))
        labels.append(f"noise{i}")
        groups.append(f"img-n{i}")
    return np.vstack(vectors), labels, groups


def partition(clusters, labels):
    return sorted(sorted({labels[i] for i in items}) for items in clusters)


def test_average_linkage_separates_two_identities_and_noise():
    vectors, labels, groups = two_identities()
    clusters = C.average_linkage(vectors, groups, threshold=0.4)
    assert partition(clusters, labels) == [["A"], ["B"], ["noise0"], ["noise1"], ["noise2"]]
    sizes = sorted(len(c) for c in clusters)
    assert sizes == [1, 1, 1, 8, 8]


def test_greedy_cluster_agrees_on_well_separated_data():
    vectors, labels, groups = two_identities(seed=4)
    clusters = C.greedy_cluster(vectors, groups, threshold=0.4)
    assert partition(clusters, labels) == [["A"], ["B"], ["noise0"], ["noise1"], ["noise2"]]


def test_same_image_faces_never_merge():
    rng = np.random.default_rng(1)
    a = identity(1)
    # два почти одинаковых лица на ОДНОЙ картинке (отражение, плакат за спиной)
    vectors = np.vstack([noisy(a, rng, 0.01), noisy(a, rng, 0.01), noisy(a, rng, 0.05)])
    groups = ["same", "same", "other"]
    for clusters in (
        C.average_linkage(vectors, groups, 0.4),
        C.greedy_cluster(vectors, groups, 0.4),
    ):
        for items in clusters:
            assert len({groups[i] for i in items}) == len(items)
        assert len(clusters) == 2


def test_threshold_controls_merging():
    rng = np.random.default_rng(2)
    a = identity(1)
    vectors = np.vstack([noisy(a, rng, 0.6) for _ in range(6)])
    groups = [f"g{i}" for i in range(6)]
    assert len(C.average_linkage(vectors, groups, 0.99)) == 6
    assert len(C.average_linkage(vectors, groups, -1.0)) == 1


def test_person_index_incremental_centroid():
    index = C.PersonIndex()
    a, b = identity(1), identity(2)
    index.add_person(7, a)
    centroid, count = index.preview_member(7, b)
    assert count == 2
    assert centroid == pytest.approx(unit(a + b), abs=1e-6)
    # preview не меняет индекс
    assert index.count(7) == 1
    index.add_member(7, b)
    assert index.centroid(7) == pytest.approx(unit(a + b), abs=1e-6)
    assert float(np.linalg.norm(index.centroid(7))) == pytest.approx(1.0)


def test_person_index_grows_without_losing_rows():
    index = C.PersonIndex()
    for person_id in range(100):
        index.add_person(1000 + person_id, identity(person_id))
    assert len(index) == 100
    sims = index.similarities(np.vstack([identity(3), identity(20)]))
    assert sims.shape == (2, 100)
    # identity(k) повторяется с периодом DIM; argmax берёт первую персону
    assert index.person_ids[int(np.argmax(sims[0]))] == 1003
    assert float(sims[0].max()) == pytest.approx(1.0)
    assert float(sims[0][3 + DIM]) == pytest.approx(1.0)
    assert index.count(1050) == 1


def test_incremental_assignment_joins_or_creates():
    rng = np.random.default_rng(3)
    a, b = identity(1), identity(2)
    index = C.PersonIndex()
    index.add_person(1, a)
    index.add_person(2, b)
    plan = C.assign_image_faces([10, 11], np.vstack([noisy(b, rng), identity(9)]), index, 0.4)
    assert plan[0].face_id == 10 and plan[0].person_id == 2 and plan[0].similarity > 0.8
    assert plan[1].face_id == 11 and plan[1].person_id is None


def test_incremental_assignment_same_image_constraint():
    rng = np.random.default_rng(5)
    a = identity(1)
    index = C.PersonIndex()
    index.add_person(1, a)
    closer = noisy(a, rng, 0.02)
    farther = noisy(a, rng, 0.3)
    plan = C.assign_image_faces([20, 21], np.vstack([farther, closer]), index, 0.4)
    by_face = {p.face_id: p.person_id for p in plan}
    assert by_face[21] == 1  # ближайшее к центроиду лицо забирает персону
    assert by_face[20] is None  # второе лицо той же картинки — другой человек


def test_match_old_ids_keeps_person_numbers():
    clusters = [[0, 1, 2], [3, 4], [5]]
    old = [7, 7, 9, 9, 9, None]
    assert C.match_old_ids(clusters, old) == [7, 9, None]


def test_select_best_prefers_clean_faces():
    members = [
        C.Member(1, 0.9, "blurry", 50.0),
        C.Member(2, 0.7, None, 40.0),
        C.Member(3, 0.6, None, 60.0),
    ]
    # годное раньше отклонённого; среди годных (D-076) — больше пикселей лица (межглазье 60 против 40)
    # весит больше, чем небольшая разница прежнего общего качества
    assert C.select_best(members) == (3, False)
    rejected_only = [C.Member(1, 0.5, "blurry", 50.0), C.Member(2, 0.8, "extreme_pose", 10.0)]
    assert C.select_best(rejected_only) == (1, True)  # только отклонённые — запасной выбор; лицо 120 px, не 24 px
    tie = [C.Member(5, 0.7, None, 30.0), C.Member(4, 0.7, None, 30.0), C.Member(6, 0.7, None, 31.0)]
    assert C.select_best(tie) == (6, False)
    assert C.select_best([]) == (None, False)


# --- на настоящей analysis.sqlite ----------------------------------------------------


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    yield db
    db.close()


def add_face(adb, sha, vector, *, total, reason=None, image_status="done", near_dup=None, model="sface"):
    adb.execute(
        "INSERT OR IGNORE INTO analysis_images (sha256, image_id, path, status, near_dup_of) "
        "VALUES (?, 1, 'x.jpg', ?, ?)",
        (sha, image_status, near_dup),
    )
    cursor = adb.execute(
        "INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, "
        "reject_reason, created_at) VALUES (?, 1, 0, 0, 10, 10, 0.9, ?, 0)",
        (sha, reason),
    )
    face_id = int(cursor.lastrowid)
    # вектор лица — только в face_embeddings (D-067)
    adb.execute(
        "INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
        "VALUES (?, ?, 'v1', ?, ?, 0)",
        (face_id, model, int(np.asarray(vector).size), to_blob(vector)),
    )
    adb.execute(
        "INSERT INTO face_quality (face_id, total, inter_eye_px) VALUES (?, ?, 40)",
        (face_id, total),
    )
    return face_id


def test_recluster_and_best_shots_in_db(adb):
    rng = np.random.default_rng(9)
    a, b = identity(1), identity(2)
    fa1 = add_face(adb, "a1", noisy(a, rng), total=0.6)
    fa2 = add_face(adb, "a2", noisy(a, rng), total=0.9)
    fa3 = add_face(adb, "a3", noisy(a, rng), total=0.95, reason="blurry")
    fb1 = add_face(adb, "b1", noisy(b, rng), total=0.4, reason="extreme_pose")
    excluded = add_face(adb, "b2", noisy(b, rng), total=0.99, reason="low_confidence")
    dup = add_face(adb, "b3", noisy(b, rng), total=0.99, near_dup="b1")

    result = C.recluster_all(adb, 0.4, max_faces=100, now=5.0)
    assert result["faces"] == 4 and result["persons"] == 2
    members = {
        int(r["face_id"]): int(r["person_id"])
        for r in adb.query_all("SELECT face_id, person_id FROM face_person")
    }
    assert set(members) == {fa1, fa2, fa3, fb1}
    assert excluded not in members and dup not in members
    assert members[fa1] == members[fa2] == members[fa3] != members[fb1]

    best = C.update_best_shots(adb, now=6.0)
    assert best == {"persons": 2, "changed": 2, "fallback": 1}
    person_a = adb.query_one("SELECT * FROM persons WHERE person_id = ?", (members[fa1],))
    assert person_a["best_face_id"] == fa2  # blurry fa3 выше по total, но с причиной
    assert person_a["best_fallback"] == 0 and person_a["n_faces"] == 3
    person_b = adb.query_one("SELECT * FROM persons WHERE person_id = ?", (members[fb1],))
    assert person_b["best_face_id"] == fb1 and person_b["best_fallback"] == 1
    flags = {
        int(r["face_id"]): (r["is_best"], r["duplicate_of_person"])
        for r in adb.query_all("SELECT * FROM face_person")
    }
    assert flags[fa2] == (1, 0)
    assert flags[fa1] == (0, 1) and flags[fa3] == (0, 1)
    centroid = from_blob(person_a["centroid"], DIM)
    assert float(np.linalg.norm(centroid)) == pytest.approx(1.0, abs=1e-5)

    # повторно: номера персон сохраняются, лучший кадр тот же, изменений нет
    before = [tuple(r) for r in adb.query_all("SELECT person_id, best_face_id FROM persons ORDER BY 1")]
    C.recluster_all(adb, 0.4, max_faces=100, now=7.0)
    assert C.update_best_shots(adb, now=8.0)["changed"] == 2  # recluster сбросил best — вернули
    after = [tuple(r) for r in adb.query_all("SELECT person_id, best_face_id FROM persons ORDER BY 1")]
    assert after == before
    assert C.update_best_shots(adb, now=9.0)["changed"] == 0


def test_greedy_recluster_path(adb):
    rng = np.random.default_rng(10)
    a, b = identity(1), identity(2)
    for i in range(4):
        add_face(adb, f"a{i}", noisy(a, rng), total=0.5)
        add_face(adb, f"b{i}", noisy(b, rng), total=0.5)
    result = C.recluster_all(adb, 0.4, max_faces=3, now=1.0)
    assert result["method"] == "greedy" and result["persons"] == 2


def test_recluster_ignores_embeddings_of_another_model(adb):
    rng = np.random.default_rng(12)
    a = identity(1)
    for i in range(3):
        add_face(adb, f"a{i}", noisy(a, rng), total=0.5)
    stray = add_face(adb, "other-model", unit(rng.normal(size=8)), total=0.9, model="other")
    result = C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    assert result["faces"] == 3 and result["persons"] == 1
    assert adb.query_one("SELECT * FROM face_person WHERE face_id = ?", (stray,)) is None


def test_detach_faces_updates_person(adb):
    rng = np.random.default_rng(11)
    a = identity(1)
    f1 = add_face(adb, "a1", noisy(a, rng), total=0.5)
    f2 = add_face(adb, "a2", noisy(a, rng), total=0.9)
    C.recluster_all(adb, 0.4, max_faces=100, now=1.0)
    C.update_best_shots(adb, now=2.0)
    [person] = adb.query_all("SELECT * FROM persons")
    assert person["best_face_id"] == f2 and person["n_faces"] == 2
    with adb.transaction():
        touched = C.detach_faces(adb, [f2], now=3.0)
    assert touched == [person["person_id"]]
    person = adb.query_one("SELECT * FROM persons WHERE person_id = ?", (person["person_id"],))
    assert person["n_faces"] == 1
    assert person["best_face_id"] is None  # лучший ушёл — выберет этап best
    vector = from_blob(adb.query_one("SELECT vector FROM face_embeddings WHERE face_id = ?", (f1,))["vector"])
    assert from_blob(person["centroid"]) == pytest.approx(vector, abs=1e-6)
    C.update_best_shots(adb, now=4.0)
    assert adb.query_one("SELECT best_face_id FROM persons")["best_face_id"] == f1


def test_incremental_uses_mean_pairwise_similarity_not_centroid():
    """Ревью: косинус к нормированному центроиду завышен, двойники склеивались.

    Персона из n=30 лиц с внутренним сходством ≈0.5. Новое лицо имеет средний
    косинус к участникам 0.33 (ниже порога 0.40), но к центроиду — выше 0.40.
    """
    import numpy as np

    from parser.analysis.cluster import PersonIndex

    rng = np.random.default_rng(0)
    dim = 128
    core = rng.normal(size=dim)
    core /= np.linalg.norm(core)
    members = []
    for _ in range(30):
        noise = rng.normal(size=dim)
        noise -= noise.dot(core) * core
        noise /= np.linalg.norm(noise)
        v = np.sqrt(0.5) * core + np.sqrt(0.5) * noise
        members.append(v / np.linalg.norm(v))
    index = PersonIndex(dim)
    index.add_person(1, members[0])
    for v in members[1:]:
        index.add_member(1, v)
    noise = rng.normal(size=dim)
    noise -= noise.dot(core) * core
    noise /= np.linalg.norm(noise)
    x = 0.47 * core + np.sqrt(1 - 0.47 ** 2) * noise
    mean_cos = float(np.mean([x.dot(v) for v in members]))
    centroid_cos = float(x.dot(index.centroid(1)))
    assert mean_cos < 0.40 < centroid_cos  # условия опыта
    sim = float(index.similarities(x[None, :])[0, 0])
    assert abs(sim - mean_cos) < 1e-4
