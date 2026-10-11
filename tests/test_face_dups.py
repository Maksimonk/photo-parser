"""Дубли лиц: пары-кандидаты, метрики, решения, откат, лучший кадр."""

from __future__ import annotations

import time

import numpy as np
import pytest

from parser.analysis import face_dups as fd
from parser.analysis.cluster import update_best_shots
from parser.analysis.embedders import l2_normalize, to_blob
from parser.analysis_db import initialize_analysis_database


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    yield db
    db.close()


def _vec(seed: int, base=None, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=128) if base is None else base + rng.normal(size=128) * noise
    return l2_normalize(v.astype(np.float32))


def add_face(db, *, face_id: int, sha: str, person: int, vec: np.ndarray, quality: float,
             phash: str = "0" * 16, iod: float = 60.0) -> None:
    with db.transaction():
        db.execute("INSERT OR IGNORE INTO analysis_images (sha256, status, phash) VALUES (?, 'done', ?)",
                   (sha, phash))
        db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, embedding, embedder, embedding_dim, "
                   "created_at) VALUES (?, ?, 0, 0, 100, 100, ?, 'sface', 128, 0)",
                   (face_id, sha, to_blob(vec)))
        db.execute("INSERT OR IGNORE INTO persons (person_id, n_faces) VALUES (?, 0)", (person,))
        db.execute("INSERT INTO face_person (face_id, person_id) VALUES (?, ?)", (face_id, person))
        db.execute("INSERT INTO face_quality (face_id, total, inter_eye_px) VALUES (?, ?, ?)",
                   (face_id, quality, iod))


def pairs(db):
    return {(r["face_a"], r["face_b"]): dict(r) for r in db.query_all("SELECT * FROM face_pairs")}


def test_same_shot_is_confident_but_waits_for_a_human(adb):
    base = _vec(1)
    add_face(adb, face_id=1, sha="a", person=1, vec=base, quality=0.9, phash="ff00ff00ff00ff00")
    add_face(adb, face_id=2, sha="b", person=1, vec=_vec(2, base, 0.01), quality=0.6,
             phash="ff00ff00ff00ff01")  # пересжатая копия: dHash отличается на 1 бит
    add_face(adb, face_id=3, sha="c", person=2, vec=_vec(3), quality=0.8)  # другой человек
    result = fd.update_pairs(adb, now=time.time(), log=lambda _m: None)
    got = pairs(adb)
    assert set(got) == {(1, 2)} and result["auto_removed"] == 0
    p = got[(1, 2)]
    assert p["kind"] == "near_identical" and p["confident"] == 1 and p["suggestion"] == "keep_a"
    assert p["phash_dist"] == 1 and p["similarity"] > 0.9
    # по умолчанию ничего не скрыто: уверенные — в отдельном списке на подтверждение
    assert fd.excluded_face_ids(adb) == set()
    assert [r["pair_id"] for r in fd.list_pairs(adb, section="confident")] == [p["pair_id"]]
    assert fd.list_pairs(adb, section="manual") == []


def test_auto_remove_hides_worse_and_can_be_rolled_back(adb):
    base = _vec(1)
    add_face(adb, face_id=1, sha="a", person=1, vec=base, quality=0.5)
    add_face(adb, face_id=2, sha="b", person=1, vec=_vec(2, base, 0.01), quality=0.9)
    fd.update_pairs(adb, fd.PairSettings(auto_remove=True), now=time.time(), log=lambda _m: None)
    assert fd.excluded_face_ids(adb) == {1}
    pair_id = fd.list_pairs(adb, section="auto")[0]["pair_id"]
    fd.undo_last(adb, pair_id, reviewer="me", now=time.time())
    assert fd.excluded_face_ids(adb) == set()
    assert fd.list_pairs(adb, section="confident")[0]["pair_id"] == pair_id
    history = adb.query_all("SELECT decision, source FROM face_dup_decisions ORDER BY id")
    assert [(r["decision"], r["source"]) for r in history] == [("keep_b", "auto"), ("undone", "manual")]


def test_faces_of_one_photo_never_pair(adb):
    base = _vec(1)
    add_face(adb, face_id=1, sha="group", person=1, vec=base, quality=0.9)
    add_face(adb, face_id=2, sha="group", person=1, vec=_vec(2, base, 0.01), quality=0.9)
    fd.update_pairs(adb, now=time.time(), log=lambda _m: None)
    assert pairs(adb) == {}


def test_similar_faces_in_two_persons_are_maybe_same(adb):
    base = _vec(1)
    add_face(adb, face_id=1, sha="a", person=1, vec=base, quality=0.9, phash="0f0f0f0f0f0f0f0f")
    add_face(adb, face_id=2, sha="b", person=2, vec=_vec(2, base, 0.06), quality=0.8,
             phash="f0f0f0f0f0f0f0f0")
    fd.update_pairs(adb, now=time.time(), log=lambda _m: None)
    p = pairs(adb)[(1, 2)]
    assert p["kind"] == "maybe_same" and p["suggestion"] == "keep_both" and p["confident"] == 0
    fd.decide(adb, p["pair_id"], "not_same_person", reviewer="me", now=time.time())
    constraint = adb.query_one("SELECT * FROM manual_face_constraints")
    assert constraint["kind"] == "different_person" and {constraint["face_a"], constraint["face_b"]} == {1, 2}


def test_incremental_compares_only_new_faces(adb):
    base = _vec(1)
    add_face(adb, face_id=1, sha="a", person=1, vec=base, quality=0.9, phash="0f0f0f0f0f0f0f0f")
    add_face(adb, face_id=2, sha="b", person=1, vec=_vec(2, base, 0.03), quality=0.7,
             phash="f0f0f0f0f0f0f0f0")
    assert fd.update_pairs(adb, now=time.time(), log=lambda _m: None)["new_faces"] == 2
    assert fd.update_pairs(adb, now=time.time(), log=lambda _m: None)["new_faces"] == 0
    add_face(adb, face_id=3, sha="c", person=1, vec=_vec(3, base, 0.03), quality=0.8,
             phash="00ff00ff00ff00ff")
    again = fd.update_pairs(adb, now=time.time(), log=lambda _m: None)
    assert again["new_faces"] == 1 and set(pairs(adb)) == {(1, 2), (1, 3), (2, 3)}


def test_decisions_drive_best_shot_and_drop_both(adb):
    base = _vec(1)
    add_face(adb, face_id=1, sha="a", person=1, vec=base, quality=0.95, phash="0f0f0f0f0f0f0f0f")
    add_face(adb, face_id=2, sha="b", person=1, vec=_vec(2, base, 0.03), quality=0.7,
             phash="f0f0f0f0f0f0f0f0")
    add_face(adb, face_id=3, sha="c", person=1, vec=_vec(3, base, 0.03), quality=0.6,
             phash="00ff00ff00ff00ff")
    fd.update_pairs(adb, now=time.time(), log=lambda _m: None)
    update_best_shots(adb, time.time())
    assert adb.query_one("SELECT best_face_id FROM persons")["best_face_id"] == 1
    pid = pairs(adb)[(1, 2)]["pair_id"]
    fd.decide(adb, pid, "drop_both", reviewer="me", now=time.time())
    assert fd.excluded_face_ids(adb) == {1, 2}
    update_best_shots(adb, time.time())
    assert adb.query_one("SELECT best_face_id FROM persons")["best_face_id"] == 3
    # ручной лучший кадр побеждает
    with adb.transaction():
        adb.execute("INSERT INTO manual_best_face (person_id, face_id, created_at) VALUES (1, 2, 0)")
    update_best_shots(adb, time.time())
    assert adb.query_one("SELECT best_face_id FROM persons")["best_face_id"] == 2
    counts = fd.counts(adb)
    assert counts["decided"] == 1 and counts["excluded_faces"] == 2


def test_pair_count_grows_linearly_not_quadratically(adb):
    """3000 лиц из 300 человек: пар не больше N·k, и считается быстро."""
    rng = np.random.default_rng(7)
    centers = [l2_normalize(rng.normal(size=128).astype(np.float32)) for _ in range(300)]
    with adb.transaction():
        for i in range(3000):
            person = i % 300
            vec = l2_normalize(centers[person] + rng.normal(size=128).astype(np.float32) * 0.05)
            sha = f"img{i}"
            adb.execute("INSERT INTO analysis_images (sha256, status, phash) VALUES (?, 'done', ?)",
                        (sha, f"{rng.integers(0, 2**63):016x}"))
            adb.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, embedding, embedder, "
                        "embedding_dim, created_at) VALUES (?, ?, 0, 0, 1, 1, ?, 'sface', 128, 0)",
                        (i + 1, sha, to_blob(vec)))
            adb.execute("INSERT OR IGNORE INTO persons (person_id, n_faces) VALUES (?, 0)", (person + 1,))
            adb.execute("INSERT INTO face_person (face_id, person_id) VALUES (?, ?)", (i + 1, person + 1))
    started = time.monotonic()
    result = fd.update_pairs(adb, fd.PairSettings(k=8), now=time.time(), log=lambda _m: None)
    assert result["pairs"] <= 3000 * 8
    assert time.monotonic() - started < 30
    # у каждого лица есть пара внутри своего человека
    linked = {r["face_a"] for r in adb.query_all("SELECT face_a FROM face_pairs WHERE kind != 'maybe_same'")}
    linked |= {r["face_b"] for r in adb.query_all("SELECT face_b FROM face_pairs WHERE kind != 'maybe_same'")}
    assert len(linked) == 3000


def test_knn_large_set_goes_to_child_faiss_and_matches_numpy():
    """FAISS — только в дочернем процессе (две копии libomp с torch на macOS)."""
    import importlib.util
    import sys

    from parser.analysis import knn

    if importlib.util.find_spec("faiss") is None:  # importorskip загрузил бы его сюда
        pytest.skip("faiss не установлен")

    rng = np.random.default_rng(0)
    base = rng.normal(size=(knn.NUMPY_LIMIT + 500, 64)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    sims, idx = knn.search(base, base[:20], 3)
    assert knn.LAST_BACKEND == "faiss-child"
    assert "faiss" not in sys.modules  # в этот процесс FAISS не загружался
    _, ref_idx = knn.numpy_search(base, base[:20], 3)
    assert np.array_equal(idx[:, 0], ref_idx[:, 0]) and list(idx[:, 0]) == list(range(20))
