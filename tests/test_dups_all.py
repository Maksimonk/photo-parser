"""Дубли по всей базе (``scraper dups``): кластеры снимков, пары лиц, возобновление, рост."""

from __future__ import annotations

import json

import numpy as np
import pytest

from parser.analysis import dups_all as da
from parser.analysis.embedders import l2_normalize, to_blob
from parser.analysis_db import initialize_analysis_database
from parser.db import initialize_database

QUIET = {"log": lambda _m: None}


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    yield db
    db.close()


@pytest.fixture
def collector(tmp_path):
    path = str(tmp_path / "database.sqlite")
    db = initialize_database(path)
    yield db, path
    db.close()


def _unit(seed: int, dim: int = 128, base=None, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim) if base is None else base + rng.normal(size=dim) * noise
    return l2_normalize(v.astype(np.float32))


def add_image(db, sha: str, *, phash: str | None = None, w: int = 1000, h: int = 800, clip=None) -> None:
    db.execute("INSERT INTO analysis_images (sha256, status, phash, width, height) VALUES (?, 'done', ?, ?, ?)",
               (sha, phash, w, h))
    if clip is not None:
        db.execute("INSERT INTO image_embeddings (sha256, model_name, model_version, dim, vector, computed_at) "
                   "VALUES (?, 'clip_b32', 'v1', ?, ?, 0)", (sha, clip.size, to_blob(clip)))


def add_face(db, face_id: int, sha: str, *, vec=None, person=None, box=(100, 100, 200, 200), quality=0.8,
             reject=None) -> None:
    db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, reject_reason, created_at) "
               "VALUES (?, ?, ?, ?, ?, ?, ?, 0)", (face_id, sha, *box, reject))
    if vec is not None:  # вектор лица — только в face_embeddings (D-067)
        db.execute("INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
                   "VALUES (?, 'sface', 'v1', ?, ?, 0)", (face_id, vec.size, to_blob(vec)))
    db.execute("INSERT INTO face_quality (face_id, total, inter_eye_px) VALUES (?, ?, 50)", (face_id, quality))
    if person is not None:
        db.execute("INSERT OR IGNORE INTO persons (person_id, n_faces) VALUES (?, 0)", (person,))
        db.execute("INSERT INTO face_person (face_id, person_id) VALUES (?, ?)", (face_id, person))


def add_source(cdb, image_id: int, sha: str, url: str, page: str) -> None:
    domain = page.split("/")[2]
    cdb.execute(
        "INSERT INTO images (image_id, source_url, source_url_key, page_url, page_domain, domain, sha256, "
        "download_status, discovered_at, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, 'downloaded', 'x', 'x', 'x')",
        (image_id, url, url, page, domain, domain, sha))


def clusters(db) -> dict[str, dict]:
    return {r["sha256"]: dict(r) for r in db.query_all("SELECT * FROM image_dup_clusters")}


def pairs(db) -> dict[tuple[int, int], dict]:
    return {(r["face_a"], r["face_b"]): dict(r) for r in db.query_all("SELECT * FROM v_face_pairs")}


def test_image_clusters_by_sha_dhash_and_clip_with_cross_domain(adb, collector):
    cdb, cpath = collector
    clip_a = _unit(1, 512)
    with adb.transaction():
        add_image(adb, "A", phash="ff00ff00ff00ff00", w=2000, h=1600, clip=clip_a)
        add_image(adb, "B", phash="ff00ff00ff00ff03", w=1000, h=800)  # пересжатие: dHash 2 бита
        add_image(adb, "C", phash="0123456789abcdef", w=1200, h=900,
                  clip=_unit(2, 512, clip_a, 0.005))  # подрезка: dHash далеко, CLIP ≈ 1
        add_image(adb, "D", phash="fedcba9876543210", clip=_unit(3, 512))  # другой снимок
        add_image(adb, "E", phash="00000000ffffffff")  # одиночка, но на двух сайтах
        add_image(adb, "F", phash="0000000000000000")  # однотонные заглушки: dHash совпал,
        add_image(adb, "G", phash="0000000000000001")  # но это не связь
    with cdb.transaction():
        add_source(cdb, 1, "A", "https://cdn.a.ru/1.jpg", "https://a.ru/news/1")
        add_source(cdb, 2, "A", "https://cdn.a.ru/1-copy.jpg", "https://a.ru/news/2")
        add_source(cdb, 3, "B", "https://b.com/x.jpg", "https://www.b.com/page")
        add_source(cdb, 4, "C", "https://a.ru/c.jpg", "https://a.ru/news/3")
        add_source(cdb, 5, "D", "https://a.ru/d.jpg", "https://a.ru/news/4")
        add_source(cdb, 6, "E", "https://a.ru/e.jpg", "https://a.ru/news/5")
        add_source(cdb, 7, "E", "https://c.org/e.jpg", "https://c.org/p")
    summary = da.run(adb, collector_path=cpath, **QUIET)
    got = clusters(adb)
    assert set(got) == {"A", "B", "C", "D", "E", "F", "G"}
    assert got["F"]["size"] == got["G"]["size"] == 1
    ids = {sha: got[sha]["cluster_id"] for sha in got}
    assert ids["A"] == ids["B"] == ids["C"] != ids["D"]
    assert got["B"]["canonical_sha"] == "A" and got["A"]["size"] == 3 and got["D"]["size"] == 1
    assert json.loads(got["A"]["domains_json"]) == ["a.ru", "b.com"] and got["A"]["cross_domain"] == 1
    assert json.loads(got["A"]["own_domains_json"]) == ["a.ru"]
    ev_a, ev_b, ev_c = (json.loads(got[s]["evidence"]) for s in "ABC")
    assert ev_a["copies"] == 2 and ev_a["dhash"] == 2 and ev_b["dhash"] == 2 and got["B"]["best_dist"] == 2
    assert ev_c["clip"] >= 0.96 and "dhash" not in ev_c
    assert got["D"]["cross_domain"] == 0 and got["E"]["cross_domain"] == 1 and got["E"]["size"] == 1
    assert summary["images"]["clusters"] == 1 and summary["images"]["cross_domain_clusters"] == 2
    listed = da.list_image_clusters(adb, cross_domain=True)
    assert [c["cluster_id"] for c in listed] == [ids["A"]] and len(listed[0]["members"]) == 3


def test_faces_on_copies_pair_by_box_and_same_person_shots_are_not_stored(adb, collector):
    cdb, cpath = collector
    base = _unit(10)
    with adb.transaction():
        add_image(adb, "A", phash="ff00ff00ff00ff00", w=1000, h=800)
        add_image(adb, "B", phash="ff00ff00ff00ff01", w=500, h=400)  # та же картинка, вдвое меньше
        add_image(adb, "S2", phash="0f0f0f0f0f0f0f0f")  # другой снимок того же человека
        add_image(adb, "X", phash="00ff00ff00ff00ff")  # похожий человек из другой персоны
        add_face(adb, 1, "A", vec=base, person=1, box=(100, 100, 200, 200), quality=0.9)
        add_face(adb, 2, "B", vec=None, box=(50, 50, 100, 100), quality=0.5, reject="duplicate")  # без эмбеддинга
        add_face(adb, 3, "A", vec=_unit(11), person=2, box=(600, 100, 200, 200))  # второй человек на снимке
        add_face(adb, 4, "B", vec=None, box=(300, 50, 100, 100), reject="duplicate")
        add_face(adb, 5, "S2", vec=_unit(12, base=base, noise=0.03), person=1)
        add_face(adb, 6, "X", vec=_unit(13, base=base, noise=0.06), person=3)
        add_face(adb, 7, "B", vec=None, box=(0, 0, 10, 10), reject="low_confidence")  # ложное — не сверяется
    with cdb.transaction():
        add_source(cdb, 1, "A", "https://a.ru/1.jpg", "https://a.ru/p")
        add_source(cdb, 2, "B", "https://b.com/1.jpg", "https://b.com/p")
        add_source(cdb, 3, "S2", "https://a.ru/2.jpg", "https://a.ru/q")
    da.run(adb, collector_path=cpath, **QUIET)
    got = pairs(adb)
    assert got[(1, 2)]["kind"] == "near_identical" and json.loads(got[(1, 2)]["sims_json"])["bbox_iou"] > 0.9
    assert got[(3, 4)]["kind"] == "near_identical"
    assert (1, 4) not in got and (2, 3) not in got and not any(7 in p for p in got)
    assert (1, 5) not in got  # та же персона, другой снимок — покрывает группа персоны
    assert got[(1, 6)]["kind"] == "maybe_same" and got[(1, 6)]["person_b"] == 3
    assert all(p["kind"] != "same_person" for p in got.values())
    group = adb.query_one("SELECT * FROM face_dup_groups WHERE group_key = 1")
    assert json.loads(group["face_ids_json"]) == [1, 5]
    assert json.loads(group["domains_json"]) == ["a.ru"] and group["cross_domain"] == 0
    # никаких решений сами не пишем
    assert adb.query_one("SELECT COUNT(*) AS n FROM face_dup_face_decisions")["n"] == 0


def _synthetic(db, n: int, *, persons: int, start: int = 1, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    centers = [l2_normalize(np.random.default_rng(1000 + p).normal(size=128).astype(np.float32))
               for p in range(persons)]
    with db.transaction():
        for i in range(start, start + n):
            sha = f"img{i}"
            add_image(db, sha, phash=f"{int(rng.integers(0, 2**63)):016x}")
            person = i % persons
            vec = l2_normalize(centers[person] + rng.normal(size=128).astype(np.float32) * 0.05)
            # каждое пятое лицо — без персоны (кластер не взял): тоже сравнивается
            add_face(db, i, sha, vec=vec, person=None if i % 5 == 0 else person + 1)


def test_pair_count_grows_linearly_and_no_same_person_pairs(tmp_path):
    counts = {}
    for n in (1500, 3000):
        db = initialize_analysis_database(str(tmp_path / f"a{n}.sqlite"))
        try:
            _synthetic(db, n, persons=n // 10)
            summary = da.run(db, da.DupSettings(chunk=1000), **QUIET)
            total = sum(da.pair_totals(db).values())
            assert total <= n * 8
            assert summary["faces"]["scanned"] == n
            assert set(da.pair_totals(db)) <= {"near_identical", "maybe_same"}
            assert summary["faces"]["skipped_same_person"] > 0
            counts[n] = total
        finally:
            db.close()
    assert 1.5 <= counts[3000] / max(1, counts[1500]) <= 2.6


def test_incremental_second_run_compares_only_new_faces(adb):
    _synthetic(adb, 600, persons=60)
    first = da.run(adb, da.DupSettings(chunk=250), **QUIET)
    assert first["faces"]["scanned"] == 600 and first["images"]["scanned"] == 600
    again = da.run(adb, **QUIET)
    assert again["faces"]["scanned"] == 0 and again["images"]["scanned"] == 0
    _synthetic(adb, 50, persons=60, start=601, seed=8)
    third = da.run(adb, **QUIET)
    assert third["faces"]["scanned"] == 50 and third["images"]["scanned"] == 50
    assert not third["faces"]["new_pass"]
    # --scope all после завершённого прохода — заново всё
    full = da.run(adb, scope="all", **QUIET)
    assert full["faces"]["new_pass"] and full["faces"]["scanned"] == 650
    # смена параметров — полный проход
    changed = da.run(adb, da.DupSettings(k=4), **QUIET)
    assert changed["faces"]["new_pass"] and changed["faces"]["scanned"] == 650


def test_resume_after_interrupted_chunk_gives_same_result(tmp_path, monkeypatch):
    ref = initialize_analysis_database(str(tmp_path / "ref.sqlite"))
    db = initialize_analysis_database(str(tmp_path / "run.sqlite"))
    try:
        for target in (ref, db):
            _synthetic(target, 3000, persons=300)
        da.run(ref, da.DupSettings(chunk=500), **QUIET)
        calls = {"n": 0}
        real = da._upsert_pairs

        def crashing(conn, rows, now):
            calls["n"] += 1
            real(conn, rows, now)  # строки уже записаны в транзакции…
            if calls["n"] == 3:
                raise KeyboardInterrupt("стоп посреди порции")  # …и откатываются вместе со знаком

        monkeypatch.setattr(da, "_upsert_pairs", crashing)
        with pytest.raises(KeyboardInterrupt):
            da.run(db, da.DupSettings(chunk=500), **QUIET)
        state = da.get_state(db, da.METHOD_FACES)
        assert state["last_face_id"] == 1000 and state["pass_done"] == 0
        # строки откатились вместе со знаком: пар с лицами после знака нет
        assert db.query_one("SELECT COUNT(*) AS n FROM face_pairs WHERE MIN(face_a, face_b) > 1000")["n"] == 0
        monkeypatch.setattr(da, "_upsert_pairs", real)
        resumed = da.run(db, da.DupSettings(chunk=500), **QUIET)
        assert not resumed["faces"]["new_pass"] and resumed["faces"]["scanned"] == 2000
        assert da.get_state(db, da.METHOD_FACES)["pass_done"] == 1

        def rows(conn):
            return sorted((r["face_a"], r["face_b"], r["kind"]) for r in conn.query_all("SELECT * FROM face_pairs"))

        assert rows(db) == rows(ref)
    finally:
        ref.close()
        db.close()


def test_faces_wait_for_unfinished_analysis(adb):
    _synthetic(adb, 20, persons=5)
    with adb.transaction():
        adb.execute("INSERT INTO analysis_jobs (sha256, stage, status) VALUES ('img11', 'embed', 'pending')")
    first = da.run(adb, **QUIET)
    # картинка 11 ещё анализируется: знак остановился перед ней, ничего не потеряно
    assert first["images"]["stalled"] and first["images"]["scanned"] == 10
    assert first["faces"]["scanned"] == 10
    with adb.transaction():
        adb.execute("UPDATE analysis_jobs SET status = 'done'")
    second = da.run(adb, **QUIET)
    assert second["images"]["scanned"] == 10 and second["faces"]["scanned"] == 10


def test_band_index_matches_brute_force():
    rng = np.random.default_rng(3)
    hashes = rng.integers(0, 2**63, size=2000, dtype=np.int64).astype(np.uint64)
    # почти-копии: несколько бит переставлены
    hashes[1000:1100] = hashes[:100] ^ np.uint64(0b1011)
    index = da.BandIndex(np.arange(len(hashes)), hashes, 8)
    for q in (0, 5, 50, 1500):
        got = sorted(index.query(int(hashes[q]), exclude_key=q))
        brute = sorted((j, int(np.bitwise_count(hashes[j] ^ hashes[q]))) for j in range(len(hashes))
                       if j != q and int(np.bitwise_count(hashes[j] ^ hashes[q])) <= 8)
        assert got == brute


def test_faiss_child_path_gives_same_pairs(tmp_path):
    import importlib.util

    if importlib.util.find_spec("faiss") is None:
        pytest.skip("faiss не установлен")
    out = {}
    for name, s in (("numpy", da.DupSettings(chunk=300)),
                    ("faiss", da.DupSettings(chunk=300, faiss_min=100, faiss_batch=700))):
        db = initialize_analysis_database(str(tmp_path / f"{name}.sqlite"))
        try:
            _synthetic(db, 900, persons=90)
            summary = da.run(db, s, **QUIET)
            assert summary["faces"]["backend"] == ("faiss-child" if name == "faiss" else "numpy")
            out[name] = sorted((r["face_a"], r["face_b"]) for r in db.query_all("SELECT * FROM face_pairs"))
        finally:
            db.close()
    assert out["numpy"] == out["faiss"]


def test_confident_duplicates_are_hidden_without_a_person_by_default():
    """По умолчанию решать дубли вручную не нужно: худший из уверенных скрывается сам (откат — кнопкой)."""
    from parser.analysis.config import AnalysisConfig

    assert da.DupSettings.from_config(AnalysisConfig()).auto_remove is True
    assert da.DupSettings.from_config(AnalysisConfig(), auto_remove=False).auto_remove is False


def test_cli_dups(tmp_path, monkeypatch):
    from parser.analysis import cli

    path = str(tmp_path / "analysis.sqlite")
    db = initialize_analysis_database(path)
    try:
        _synthetic(db, 100, persons=10)
    finally:
        db.close()
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_DB", path)
    lines: list[str] = []
    args = cli.build_parser().parse_args(["dups", "--scope", "all", "--chunk", "40"])
    assert cli.cmd_dups(args, out=lines.append) == 0
    assert any("дубли лиц: 100/100" in line for line in lines) and lines[-1].startswith("[+] дубли:")
    again: list[str] = []
    assert cli.cmd_dups(cli.build_parser().parse_args(["dups"]), out=again.append) == 0
    assert "лиц просмотрено 0" in again[-1]
