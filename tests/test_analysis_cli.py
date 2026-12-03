"""Настройки анализа, реестр моделей (без сети) и подкоманды CLI."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys

import pytest

from parser.analysis import models
from parser.analysis.cli import build_parser, cmd_analyze, cmd_export, cmd_models, main, register
from parser.analysis.config import (
    DEFAULT_WEIGHTS,
    AnalysisConfig,
    export_dir,
    load_config,
    lock_path,
    models_dir,
    project_root,
    settings_path,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- настройки ---------------------------------------------------------------


def test_defaults_without_settings_file(dataset):
    assert not os.path.exists(settings_path())
    cfg = load_config()
    assert cfg == AnalysisConfig()
    assert cfg.min_side == 64 and cfg.phash_threshold == 6 and cfg.min_det_score == 0.7
    assert cfg.weights == DEFAULT_WEIGHTS


def test_settings_file_overrides_and_merges(dataset):
    path = settings_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "min_side": 128,
                "cluster_threshold": "0.5",
                "cartoon_filter": "false",
                "weights": {"pose": 1.0, "bogus": 3},
                "unknown_key": 1,
                "max_attempts": "много",
            },
            fh,
        )
    warnings: list[str] = []
    cfg = load_config(warn=warnings.append)
    assert cfg.min_side == 128
    assert cfg.cluster_threshold == 0.5
    assert cfg.cartoon_filter is False
    assert cfg.weights["pose"] == 1.0
    assert cfg.weights["sharpness"] == DEFAULT_WEIGHTS["sharpness"]
    assert "bogus" not in cfg.weights
    assert cfg.max_attempts == AnalysisConfig().max_attempts
    text = "\n".join(warnings)
    assert "unknown_key" in text and "bogus" in text and "max_attempts" in text


def test_broken_settings_file_falls_back_to_defaults(dataset):
    path = settings_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("{not json")
    warnings: list[str] = []
    assert load_config(warn=warnings.append) == AnalysisConfig()
    assert warnings


def test_paths(dataset, monkeypatch, tmp_path):
    assert project_root() == ROOT
    monkeypatch.delenv("PHOTO_PARSER_MODELS_DIR", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_EXPORT_DIR", raising=False)
    assert models_dir() == os.path.join(ROOT, "models")
    assert export_dir() == os.path.join(ROOT, "export")
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "m"))
    monkeypatch.setenv("PHOTO_PARSER_EXPORT_DIR", str(tmp_path / "e"))
    assert models_dir() == str(tmp_path / "m")
    assert export_dir() == str(tmp_path / "e")
    assert lock_path() == os.path.join(str(dataset), "database", "run", "analysis.lock")
    assert settings_path() == os.path.join(str(dataset), "database", "analysis_settings.json")


# --- модели --------------------------------------------------------------------


PAYLOAD = b"fake onnx weights" * 1000
SPEC = models.ModelSpec(
    name="tiny",
    url="https://example.invalid/tiny.onnx",
    sha256=hashlib.sha256(PAYLOAD).hexdigest(),
    filename="tiny.onnx",
    size=len(PAYLOAD),
    description="тест",
)


def fake_fetch(payload: bytes):
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(payload)

    fetch.calls = calls
    return fetch


def test_registry_is_pinned():
    for name in ("yunet", "sface"):
        spec = models.get_spec(name)
        assert spec.url.startswith("https://github.com/opencv/opencv_zoo/")
        assert len(spec.sha256) == 64
        assert spec.filename.endswith(".onnx")
    with pytest.raises(models.ModelError):
        models.get_spec("nope")


def test_download_verifies_and_renames_atomically(tmp_path):
    fetch = fake_fetch(PAYLOAD)
    path = models.download_model("tiny", directory=str(tmp_path), fetch=fetch, spec=SPEC, log=lambda _m: None)
    assert open(path, "rb").read() == PAYLOAD
    assert os.listdir(tmp_path) == ["tiny.onnx"]
    # повторно не качает: файл на месте и sha256 совпадает
    models.download_model("tiny", directory=str(tmp_path), fetch=fetch, spec=SPEC, log=lambda _m: None)
    assert len(fetch.calls) == 1


def test_download_with_wrong_hash_leaves_nothing(tmp_path):
    with pytest.raises(models.ModelError) as info:
        models.download_model(
            "tiny", directory=str(tmp_path), fetch=fake_fetch(b"tampered"), spec=SPEC, log=lambda _m: None
        )
    assert "sha256" in str(info.value)
    assert os.listdir(tmp_path) == []


def test_download_network_error_is_model_error(tmp_path):
    def broken(url, timeout):
        raise OSError("connection refused")

    with pytest.raises(models.ModelError):
        models.download_model("tiny", directory=str(tmp_path), fetch=broken, spec=SPEC, log=lambda _m: None)
    assert os.listdir(tmp_path) == []


def test_availability_checks_size(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path))
    assert not models.is_available("yunet")
    (tmp_path / models.get_spec("yunet").filename).write_bytes(b"short")
    assert not models.is_available("yunet")
    assert not models.verify_model("yunet")
    rows = {row["name"]: row for row in models.list_models()}
    assert {"yunet", "sface", "scrfd", "arcface", "clip_b32"} <= set(rows)
    assert rows["yunet"]["present"] is False


# --- CLI ----------------------------------------------------------------------------


def test_register_adds_subcommands_to_foreign_parser():
    parser = argparse.ArgumentParser(prog="main.py")
    sub = parser.add_subparsers(dest="command")
    register(sub)
    args = parser.parse_args(
        [
            "analyze",
            "--stage",
            "detect",
            "--limit",
            "5",
            "--recluster",
            "--download-models",
            "--detector",
            "haar",
            "--batch",
            "3",
            "--max-attempts",
            "2",
        ]
    )
    assert args.func is cmd_analyze
    assert (args.stage, args.limit, args.recluster, args.download_models) == ("detect", 5, True, True)
    assert (args.detector, args.batch, args.max_attempts) == ("haar", 3, 2)
    assert parser.parse_args(["export", "--out", "/tmp/x"]).func is cmd_export
    models_args = parser.parse_args(["models", "download", "sface"])
    assert models_args.func is cmd_models and models_args.name == "sface"
    with pytest.raises(SystemExit):
        parser.parse_args(["analyze", "--stage", "everything"])


def test_models_list_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path))
    assert main(["models", "list"]) == 0
    out = capsys.readouterr().out
    assert "yunet" in out and "sface" in out and str(tmp_path) in out


def test_analyze_command_without_models(dataset, tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from parser.analysis import detectors

    monkeypatch.setattr(detectors.HaarDetector, "available", classmethod(lambda cls: False))
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "models"))
    from parser.db import initialize_database

    initialize_database().close()
    # профиль fast: без моделей из кэша библиотек (CLIP, FaceNet) — их импорт запомнил бы
    # путь кэша huggingface на весь процесс тестов
    assert main(["analyze", "--json", "--profile", "fast"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["detector"] is None and summary["embedder"] is None
    assert "models download yunet" in summary["stages"]["detect"]["note"]
    assert not os.path.exists(tmp_path / "models")  # молча ничего не качали


def test_analyze_json_stdout_stays_json_on_job_errors(dataset, tmp_path, monkeypatch, capsys):
    """--json: в stdout только JSON; ошибки заданий и предупреждения — в stderr."""
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from analysis_fakes import photo_like, png_bytes, store_image

    from parser.analysis import pipeline
    from parser.db import ImageRepository, initialize_database

    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "no-models"))
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"unknown_key": 1}), encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(settings))
    db = initialize_database()
    try:
        store_image(ImageRepository(db), "boom", png_bytes(photo_like(320, 240, 1)))
    finally:
        db.close()

    def broken_decoder(_body):
        raise RuntimeError("сбой декодера")

    monkeypatch.setattr(pipeline, "decode", broken_decoder)
    assert main(["analyze", "--json", "--stage", "prefilter"]) == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["stages"]["prefilter"]["failed"] == 1
    assert "analysis_job" in captured.err and "сбой декодера" in captured.err
    assert "unknown_key" in captured.err  # предупреждения не теряются


def test_export_command_on_empty_analysis(dataset, tmp_path, capsys):
    pytest.importorskip("numpy")
    from parser.db import initialize_database

    initialize_database().close()
    assert main(["export", "--out", str(tmp_path / "out")]) == 0
    manifest = json.loads((tmp_path / "out" / "best" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == []


def test_detector_choice_without_weights(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from parser.analysis import detectors

    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(detectors.HaarDetector, "available", classmethod(lambda cls: False))
    cfg = AnalysisConfig()
    for choice in ("auto", "yunet"):
        made = detectors.create_detector(choice, cfg, log=lambda _m: None)
        assert made.detector is None
        assert "models download yunet" in made.message
    # явный --detector haar без каскадов — понятная ошибка, а не молчаливый пропуск
    from parser.analysis.models import ModelError

    with pytest.raises(ModelError, match="Хаара"):
        detectors.create_detector("haar", cfg, log=lambda _m: None)
    with pytest.raises(ValueError):
        detectors.create_detector("dlib", cfg)


def test_haar_availability_matches_opencv_build():
    cv2 = pytest.importorskip("cv2")
    from parser.analysis.detectors import HaarDetector

    if not hasattr(cv2, "CascadeClassifier"):
        assert HaarDetector.available() is False
        with pytest.raises(RuntimeError):
            HaarDetector()


def test_download_models_flag_failure_is_reported(dataset, tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "models"))
    calls = []

    def refuse(name, **kwargs):
        calls.append(name)
        raise models.ModelError(f"нет сети для {name}")

    monkeypatch.setattr(models, "download_model", refuse)
    from parser.db import initialize_database

    initialize_database().close()
    assert main(["analyze", "--download-models"]) == 1
    assert calls == ["yunet"]
    assert "нет сети для yunet" in capsys.readouterr().out


def test_locked_analysis_exits_before_touching_models(dataset, tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    from parser import config
    from parser.analysis.lock import analysis_lock

    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "models"))
    calls = []
    monkeypatch.setattr(models, "download_model", lambda name, **kw: calls.append(name))
    with analysis_lock(lock_path(config.analysis_db_path())):
        assert main(["analyze", "--download-models"]) == 2
    assert calls == []
    assert "анализ уже запущен" in capsys.readouterr().out


def test_scraper_cli_reads_dotenv_for_analysis_commands(tmp_path, monkeypatch, capsys):
    """``python -m scraper models|analyze|export`` видит .env так же, как run."""
    from parser import cli as scraper_cli

    models_from_env = tmp_path / "models-from-env"
    env_file = tmp_path / "project.env"
    env_file.write_text(f"PHOTO_PARSER_MODELS_DIR={models_from_env}\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_ENV", str(env_file))
    # setenv + delenv: monkeypatch уберёт и то, что допишет load_dotenv
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", "unused")
    monkeypatch.delenv("PHOTO_PARSER_MODELS_DIR")
    assert scraper_cli.main(["models", "list"]) == 0
    assert str(models_from_env) in capsys.readouterr().out


def test_scraper_cli_db_flag_reaches_analyze_and_export(dataset, tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from analysis_fakes import photo_like, png_bytes, store_image

    from parser import cli as scraper_cli
    from parser import config
    from parser.analysis_db import initialize_analysis_database
    from parser.db import ImageRepository, initialize_database

    def default_rows() -> int:
        # analysis.sqlite по умолчанию (data/database) создаёт сам коллектор — он должен остаться пустым
        adb = initialize_analysis_database(config.analysis_db_path())
        try:
            return int(adb.query_one("SELECT COUNT(*) AS n FROM analysis_images")["n"])
        finally:
            adb.close()

    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "no-models"))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    custom = tmp_path / "elsewhere" / "collector.sqlite"
    db = initialize_database(str(custom))
    try:
        store_image(ImageRepository(db), "custom", png_bytes(photo_like(320, 240, 1)))
    finally:
        db.close()

    code = scraper_cli.main(["--db", str(custom), "analyze", "--stage", "prefilter", "--json"])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["collector_db"] == str(custom)
    # analysis.sqlite по умолчанию — рядом с базой из --db, а не в data/database
    assert summary["analysis_db"] == str(tmp_path / "elsewhere" / "analysis.sqlite")
    assert summary["sync"]["units"] == 1
    assert default_rows() == 0

    out = tmp_path / "out"
    assert scraper_cli.main(["--db", str(custom), "export", "--out", str(out)]) == 0
    capsys.readouterr()
    assert json.loads((out / "best" / "manifest.json").read_text(encoding="utf-8")) == []
    assert default_rows() == 0

    # явный PHOTO_PARSER_ANALYSIS_DB важнее «рядом с --db»
    explicit = tmp_path / "explicit" / "analysis.sqlite"
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_DB", str(explicit))
    assert scraper_cli.main(["--db", str(custom), "analyze", "--stage", "prefilter", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["analysis_db"] == str(explicit)


def test_build_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_standalone_entry_point_puts_collector_on_path(tmp_path):
    env = dict(os.environ)
    env["PHOTO_PARSER_MODELS_DIR"] = str(tmp_path)
    env.pop("PYTHONPATH", None)
    script = os.path.join(ROOT, "code", "collector", "parser", "analysis", "__main__.py")
    result = subprocess.run(
        [sys.executable, script, "models", "list"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "yunet" in result.stdout
