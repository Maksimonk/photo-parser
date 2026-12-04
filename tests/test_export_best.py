"""Выгрузка лучших кадров ``best/``: ``--accepted-only`` (по критериям владельца, если включены) и строка
манифеста ``stale = 1`` для персоны, чьи исходники не читаются (файлы прошлой выгрузки сохранены)."""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_export_zip import world as world  # noqa: E402,F401  (фикстура выгрузки)

from parser.analysis import criteria  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.export import export_best  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402


@pytest.fixture
def best_world(world, tmp_path, monkeypatch):
    """Персона 1 — лица 1 и 3 (годные), персона 3 — только лицо 4 («мелкое», отбраковано анализом)."""
    monkeypatch.setenv("PHOTO_PARSER_CRITERIA", str(tmp_path / "criteria.json"))
    db = initialize_analysis_database(world["analysis"])
    with db.transaction():
        db.execute("UPDATE persons SET n_faces = 2, best_face_id = 1 WHERE person_id = 1")
        db.execute("UPDATE persons SET n_faces = 1, best_face_id = 2 WHERE person_id = 2")
        db.execute("INSERT INTO persons (person_id, n_faces, best_face_id) VALUES (3, 1, 4)")
        db.execute("INSERT INTO face_person (face_id, person_id, is_best) VALUES (4, 3, 1)")
    db.close()
    return world


def _run(w, **kw):
    return export_best(AnalysisConfig(), out_dir=w["out"], analysis_db=w["analysis"], collector_db=w["collector"],
                       data_dir=w["data"], log=lambda _m: None, **kw)


def _manifest(w):
    with open(os.path.join(w["out"], "best", "manifest.json"), encoding="utf-8") as fh:
        return {r["person_id"]: r for r in json.load(fh)}


def test_accepted_only_skips_persons_without_good_frame(best_world):
    assert set(_manifest_after(best_world)) == {1, 3}  # без флага — и «наименее плохой» кадр персоны 3
    _run(best_world, accepted_only=True)
    assert set(_manifest(best_world)) == {1}
    # критерии владельца: размер не проверяется — лицо 4 годно, персона 3 выгружается
    criteria.save({"good": {"enabled": True, "values": {"det_score_min": 0.5}}})
    _run(best_world, accepted_only=True)
    assert set(_manifest(best_world)) == {1, 3}


def _manifest_after(w):
    _run(w)
    return _manifest(w)


def test_unreadable_person_keeps_files_and_stale_manifest_row(best_world):
    first = _manifest_after(best_world)
    assert first[3]["stale"] == 0
    os.remove(os.path.join(best_world["data"], "collector", "raw_all", "s2.jpg"))  # исходник лица 4
    result = _run(best_world)
    assert [s["person_id"] for s in result["skipped"]] == [3]
    rows = _manifest(best_world)
    assert rows[3]["stale"] == 1 and rows[3]["face_id"] == 4 and rows[3]["file"] == "3.jpg"
    assert os.path.isfile(os.path.join(best_world["out"], "best", "3.jpg"))
    assert rows[1]["stale"] == 0
