"""Видео: следы лиц по кадрам (D-066) — несколько человек, разрыв следа, лучшие кадры, склейка в персону."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

from parser.analysis import video_tracks as vt  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402


def sight(ms, x, score=0.5):
    return vt.Sighting(ms, (x, 100.0, 100.0, 120.0), score, 0.9)


def test_two_people_get_two_tracks_and_gap_breaks_a_track():
    tr = vt.Tracker()
    for ms in range(0, 400, 40):  # два человека рядом, медленно двигаются
        ids = tr.update(ms, [sight(ms, 50 + ms / 40), sight(ms, 400 - ms / 40)])
        assert ids == [1, 2]
    assert [len(t.sightings) for t in tr.tracks] == [10, 10]
    # левый ушёл из кадра на 2 с — вернулся новым следом; правый остался своим
    assert tr.update(2400, [sight(2400, 60)]) == [3]
    assert tr.update(2440, [sight(2440, 61), sight(2440, 390)]) == [3, 4]


def test_pick_frames_best_per_track_spread_in_time():
    tr = vt.Tracker()
    for ms in range(0, 2000, 40):
        tr.update(ms, [sight(ms, 50, score=ms / 2000)])
    chosen = vt.pick_frames(tr.tracks, 3)
    picked = sorted(chosen)
    assert len(picked) == 3 and picked[-1] == 1960  # лучший — самый поздний (score растёт)
    assert all(b - a >= 300 for a, b in zip(picked, picked[1:], strict=False))  # не почти одинаковые соседние кадры
    assert vt.interval_step(25, 0) == 1 and vt.interval_step(25, 1.0) == 25


def test_merge_tracks_moves_faces_of_one_track_to_one_person(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    try:
        for i, sha in enumerate(("f1", "f2", "f3"), 1):
            db.execute("INSERT INTO analysis_images (sha256, status, source_kind, video_sha256, frame_ms) "
                       "VALUES (?, 'done', 'video_frame', 'vid', ?)", (sha, i * 400))
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, created_at) VALUES (?, ?, 100, 100, 100, 120, 0)",
                       (i, sha))
        for pid in (1, 2):
            db.execute("INSERT INTO persons (person_id, n_faces, created_at, updated_at) VALUES (?, 0, 0, 0)", (pid,))
        # повёрнутая голова на третьем кадре — эмбеддинг отнёс к другому человеку
        for fid, pid in ((1, 1), (2, 1), (3, 2)):
            db.execute("INSERT INTO face_person (face_id, person_id, similarity, assigned_at) VALUES (?, ?, 1, 0)",
                       (fid, pid))
        tr = vt.Tracker()
        for ms in (400, 800, 1200):
            tr.update(ms, [vt.Sighting(ms, (102.0, 101.0, 100.0, 120.0), 0.5, 0.9)])
        with db.transaction():
            vt.store(db, "vid", tr.tracks, {400: "f1", 800: "f2", 1200: "f3"})
        res = vt.merge_tracks(db, now=1.0)
        assert res == {"tracks": 1, "moved": 1}
        assert {r["person_id"] for r in db.query_all("SELECT person_id FROM face_person")} == {1}
    finally:
        db.close()
