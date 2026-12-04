"""Выгрузка zip: столбец ``split`` (компонента личности целиком в одной части), ``accepted`` — по «Критериям
годных» владельца, манифест воспроизводимости без путей машины."""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_export_zip import QUIET, _csv, _run  # noqa: E402
from test_export_zip import world as world  # noqa: E402,F401  (фикстура выгрузки)

from parser.analysis import criteria, split  # noqa: E402
from parser.analysis import export_zip as ez  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402


@pytest.fixture(autouse=True)
def _criteria_file(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_CRITERIA", str(tmp_path / "criteria.json"))


def _settings_splitting(a: int, b: int) -> split.SplitSettings:
    """seed, при котором компоненты с ключами a и b без связи попали бы в разные части."""
    for seed in range(200):
        s = split.SplitSettings(seed=seed)
        if split.part_of(a, s) != split.part_of(b, s):
            return s
    raise AssertionError("нет такого seed")


def test_split_column_keeps_linked_persons_together(world):
    # персона 1 — лица 1 и 3, персона 2 — лицо 2; лицо 4 — без персоны
    settings = _settings_splitting(1, 2)
    _, zf = _run(world, split=settings)
    rows = {r["face_id"]: r for r in _csv(zf, "faces.csv")}
    assert rows["1"]["split"] == rows["3"]["split"] and rows["1"]["split"] != rows["2"]["split"]
    assert {r["split"] for r in rows.values()} <= set(split.PARTS)
    manifest = json.loads(zf.read("manifest.json"))
    assert manifest["split"]["seed"] == settings.seed
    assert manifest["split"]["fractions"] == {"train": 0.8, "val": 0.1, "test": 0.1}
    assert sum(manifest["split"]["faces"].values()) == 4
    # модели согласны, что лица 1 и 2 — один человек: обе персоны в одной части
    db = initialize_analysis_database(world["analysis"])
    db.execute("INSERT INTO face_pairs (face_a, face_b, kind, models_agree, computed_at) "
               "VALUES (1, 2, 'maybe_same', 1, 0)")
    db.close()
    _, zf = _run(world, split=settings)
    rows = {r["face_id"]: r for r in _csv(zf, "faces.csv")}
    assert rows["1"]["split"] == rows["2"]["split"] == rows["3"]["split"]


def test_accepted_column_follows_owner_criteria_and_fresh_verdicts(world):
    """Критерии включены: ``accepted`` = итог критериев (тот же, что у --accepted-only), вердикты свежие."""
    criteria.save({"good": {"enabled": True, "values": {"det_score_min": 0.5}}})
    # вердикты не считались ни разу — выгрузка пересчитает сама
    _, zf = _run(world)
    rows = {r["face_id"]: r for r in _csv(zf, "faces.csv")}
    # лицо 4 «too_small» по правилам анализа, но критерии размер не проверяют — годно;
    # лицо 2 скрыто дублем — не годно
    assert (rows["1"]["accepted"], rows["2"]["accepted"], rows["3"]["accepted"], rows["4"]["accepted"]) == (
        "1", "0", "1", "1")
    _, only = _run(world, filters=ez.ExportFilters(accepted_only=True))
    assert {r["face_id"] for r in _csv(only, "faces.csv")} == {k for k, r in rows.items() if r["accepted"] == "1"}
    manifest = json.loads(zf.read("manifest.json"))
    assert manifest["accepted_definition"]["source"] == "criteria"
    assert manifest["selection_criteria"]["good"]["values"] == {"det_score_min": 0.5}
    assert manifest["selection_criteria"]["key"] == criteria.key(criteria.load())
    # решение по дублю после пересчёта: выгрузка видит устаревшие вердикты и пересчитывает
    db = initialize_analysis_database(world["analysis"])
    db.execute("INSERT INTO face_dup_face_decisions (face_id, group_key, decision, source, reviewer, created_at) "
               "VALUES (3, 2, 'drop', 'manual', 'anna', 60)")
    db.close()
    _, zf = _run(world, filters=ez.ExportFilters(accepted_only=True))
    assert {r["face_id"] for r in _csv(zf, "faces.csv")} == {"1", "4"}


def test_manifest_reproducible_without_machine_paths(world):
    cfg = AnalysisConfig()
    cfg.face_bg_service_key = "secret-key-2"
    cfg.face_bg_service = "https://bg.example/api"
    result = ez.export_zip(cfg, filters=ez.ExportFilters(), out_dir=world["out"], analysis_db=world["analysis"],
                           collector_db=world["collector"], data_dir=world["data"], **QUIET)
    import zipfile

    zf = zipfile.ZipFile(result["path"])
    raw = zf.read("manifest.json").decode()
    manifest = json.loads(raw)
    assert manifest["databases"] == {"analysis": "analysis.sqlite", "collector": "database.sqlite"}
    assert os.path.dirname(world["analysis"]) not in raw and os.path.expanduser("~") + "/" not in raw
    assert "secret-key-2" not in raw and "bg.example" not in raw
    cl = manifest["clustering"]
    assert cl["embedder"] == cfg.cluster_embedder and cl["threshold"] == cfg.threshold_for(cfg.cluster_embedder)
    assert "person_one_face" in cl and "arcface" in cl["same_person_thresholds"]
    versions = manifest["algorithm_versions"]
    assert versions["split"] == split.ALGO_VERSION and versions["crop"] >= 4 and versions["analysis_code"]
    assert manifest["settings"]["analysis"]["cluster_embedder"] == cfg.cluster_embedder
    assert not any(k.startswith("face_bg_service") for k in manifest["settings"]["analysis"])
    assert manifest["split"]["seed"] == 0 and manifest["selection_criteria"]["good"]["enabled"] is False


def test_cli_split_flags(world, monkeypatch):
    from parser.analysis import cli

    monkeypatch.setenv("PHOTO_PARSER_DATA_DIR", world["data"])
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_DB", world["analysis"])
    parser = cli.build_parser()
    args = parser.parse_args(["export", "--zip", "--out", world["out"], "--split", "70/20/10", "--split-seed", "7"])
    args.db = world["collector"]
    assert cli.cmd_export(args, out=lambda _m: None) == 0
    import zipfile

    name = [n for n in os.listdir(world["out"]) if n.endswith(".zip")][0]
    manifest = json.loads(zipfile.ZipFile(os.path.join(world["out"], name)).read("manifest.json"))
    assert manifest["split"]["seed"] == 7 and manifest["split"]["fractions"] == {"train": 0.7, "val": 0.2, "test": 0.1}
    bad = parser.parse_args(["export", "--zip", "--split", "50/50"])
    assert cli.cmd_export(bad, out=lambda _m: None) == 2
