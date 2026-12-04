"""Разбиение train/val/test без утечки человека: компонента личности целиком в одной части, детерминированно
по seed и стабильно при добавлении новых людей."""

from __future__ import annotations

from collections import Counter

import pytest

from parser.analysis import split
from parser.analysis_db import initialize_analysis_database


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        # 400 людей по 2 лица: лица 2k-1 и 2k — персона k; лица 9001…9003 без персоны
        for person in range(1, 401):
            db.execute("INSERT INTO persons (person_id, n_faces) VALUES (?, 2)", (person,))
            for fid in (2 * person - 1, 2 * person):
                _face(db, fid)
                db.execute("INSERT INTO face_person (face_id, person_id) VALUES (?, ?)", (fid, person))
        for fid in (9001, 9002, 9003):
            _face(db, fid)
    yield db
    db.close()


def _face(db, fid):
    db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, created_at) "
               "VALUES (?, 's', 0, 0, 10, 10, 0.9, 0)", (fid,))


def _pair(db, a, b, agree=1, kind="maybe_same"):
    db.execute("INSERT INTO face_pairs (face_a, face_b, kind, models_agree, computed_at) VALUES (?, ?, ?, ?, 0)",
               (min(a, b), max(a, b), kind, agree))


def test_fractions_parse():
    assert split.SplitSettings.parse("80/10/10").fractions == (0.8, 0.1, 0.1)
    assert split.SplitSettings.parse("8:1:1", seed=5) == split.SplitSettings((0.8, 0.1, 0.1), 5)
    assert split.SplitSettings.parse("0.7,0.15,0.15").fractions == (0.7, 0.15, 0.15)
    assert split.SplitSettings.parse(None) == split.SplitSettings()
    for bad in ("80/20", "a/b/c", "-1/1/1", "0/0/0"):
        with pytest.raises(ValueError):
            split.SplitSettings.parse(bad)


def test_person_whole_in_one_part_and_close_to_fractions(adb):
    ids = [r["face_id"] for r in adb.query_all("SELECT face_id FROM faces")]
    parts, summary = split.assign(adb, ids)
    for person in range(1, 401):
        assert parts[2 * person - 1] == parts[2 * person]
    persons = Counter(parts[2 * p] for p in range(1, 401))
    assert 290 <= persons["train"] <= 350 and 20 <= persons["val"] <= 60 and 20 <= persons["test"] <= 60
    assert summary["seed"] == 0 and summary["fractions"] == {"train": 0.8, "val": 0.1, "test": 0.1}
    assert sum(summary["faces"].values()) == len(ids) and sum(summary["components"].values()) == 403
    # детерминированно; другой seed — другое разбиение
    assert split.assign(adb, ids)[0] == parts
    other = split.assign(adb, ids, split.SplitSettings(seed=1))[0]
    assert other != parts and all(other[2 * p - 1] == other[2 * p] for p in range(1, 401))


def test_linked_persons_share_a_part(adb):
    """Похожи по всем моделям или ручное «один человек» — одна компонента; «другой человек» связь рвёт."""
    _pair(adb, 1, 4)  # персоны 1 и 2: согласие всех моделей
    _pair(adb, 5, 8, agree=0)  # персоны 3 и 4: модели не согласны — не связь
    adb.execute("INSERT INTO manual_face_constraints (face_a, face_b, kind, created_at) "
                "VALUES (10, 9001, 'same_person', 1)")  # персона 5 и лицо без персоны
    _pair(adb, 11, 14)  # персоны 6 и 7 похожи, но человек сказал «другой человек»
    adb.execute("INSERT INTO manual_face_constraints (face_a, face_b, kind, created_at) "
                "VALUES (11, 14, 'different_person', 1)")
    groups = split.face_groups(adb, [1, 2, 3, 4, 5, 8, 9, 10, 9001, 9002, 11, 14])
    assert groups[1] == groups[2] == groups[3] == groups[4] == 1
    assert groups[5] != groups[8]
    assert groups[9] == groups[10] == groups[9001] == 9
    assert groups[9002] == 9002
    assert groups[11] != groups[14]
    # нашлась пара с ключом, где компоненты попали бы в разные части без связи
    settings = split.SplitSettings()
    a, b = next((a, b) for a in range(1, 800, 2) for b in range(a + 2, 800, 2)
                if split.part_of(a, settings) != split.part_of(b, settings))
    _pair(adb, a, b)
    parts, _ = split.assign(adb, [a, a + 1, b, b + 1])
    assert len(set(parts.values())) == 1


def test_new_people_do_not_move_existing(adb):
    ids = [r["face_id"] for r in adb.query_all("SELECT face_id FROM faces")]
    before, _ = split.assign(adb, ids)
    with adb.transaction():
        for person in range(401, 601):
            adb.execute("INSERT INTO persons (person_id, n_faces) VALUES (?, 1)", (person,))
            _face(adb, 10000 + person)
            adb.execute("INSERT INTO face_person (face_id, person_id) VALUES (?, ?)", (10000 + person, person))
    after, _ = split.assign(adb, [r["face_id"] for r in adb.query_all("SELECT face_id FROM faces")])
    assert {f: after[f] for f in ids} == before


def test_old_database_without_tables():
    import sqlite3

    conn = sqlite3.connect(":memory:")
    parts, summary = split.assign(conn, [1, 2])
    assert set(parts) == {1, 2} and summary["components"] and sum(summary["faces"].values()) == 2
