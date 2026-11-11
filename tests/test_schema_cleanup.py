"""Чистка схем баз (D-067): автоархив старых ответов, миграции сбора 004+ и анализа 017+."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from analysis_fakes import (  # noqa: E402
    FakeClock,
    FakeDetector,
    FakeEmbedder,
    FakeFace,
    FakeWorld,
    photo_like,
    png_bytes,
    store_image,
)
from parser.analysis import detectors as detectors_module  # noqa: E402
from parser.analysis.config import AnalysisConfig  # noqa: E402
from parser.analysis.pipeline import run_analysis  # noqa: E402
from parser.analysis.zoo.base import Prediction  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import ImageRepository, initialize_database  # noqa: E402

GOOD_BOX = (0.35, 0.25, 0.30, 0.40)


class Gender:
    name = "gender-fake"
    attributes = ("gender",)

    def __init__(self, version: str):
        self.version = version

    def predict(self, ctx):
        return [Prediction.categorical("gender", {"male": .9, "female": .1})]


@pytest.fixture
def env(dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "no-models"))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    monkeypatch.setattr(detectors_module.HaarDetector, "available", classmethod(lambda cls: False))
    db = initialize_database()
    world = FakeWorld()
    yield SimpleNamespace(db=db, repo=ImageRepository(db), world=world, clock=FakeClock(),
                          detector=FakeDetector(world), embedder=FakeEmbedder(world))
    db.close()


def run(env, models):
    return run_analysis(AnalysisConfig(), detector=env.detector, embedder=env.embedder, now=env.clock,
                        log=lambda _m: None, attribute_models=models)


def rows(sql, params=()):
    adb = initialize_analysis_database()
    try:
        return [dict(r) for r in adb.query_all(sql, params)]
    finally:
        adb.close()


def test_superseded_predictions_are_archived_after_each_pass(env):
    """Новая версия модели посчитана — старый ответ уходит в prediction_archive сам (не вручную)."""
    env.world.add((320, 240), [FakeFace(GOOD_BOX, 0, score=0.95)])
    store_image(env.repo, "one", png_bytes(photo_like(320, 240, 1)))
    run(env, {"gender-fake": Gender("1")})
    assert {r["model_version"] for r in rows("SELECT model_version FROM face_attribute_predictions")} == {"1"}
    env.clock.advance(10)
    summary = run(env, {"gender-fake": Gender("2")})
    assert summary.get("archived_predictions") == 1
    assert {r["model_version"] for r in rows("SELECT model_version FROM face_attribute_predictions")} == {"2"}
    archived = rows("SELECT model_version FROM prediction_archive")
    assert [r["model_version"] for r in archived] == ["1"]
    assert "archived_predictions" not in run(env, {"gender-fake": Gender("2")})  # повтор — нечего переносить
