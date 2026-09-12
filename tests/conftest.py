"""Shared fixtures: every test gets its own dataset root and SQLite file."""

from __future__ import annotations

import io
import os

import pytest

from parser.db import Database, ImageRepository, RunRepository, initialize_database


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """Изолированный корень датасета: прод-база в data/ не задействована."""
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("PHOTO_PARSER_DATA_DIR", str(root))
    monkeypatch.delenv("PHOTO_PARSER_DB", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_RAW_ALL", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_BLOCKLIST", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_CAPTCHA", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_SETTINGS", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_ANALYSIS_DB", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_ERRORS", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_CONSOLE", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_ACTIVITY", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_QUEUE", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_DASHBOARD_PORT", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_DASHBOARD_LOCK", raising=False)
    # тесты CLI не должны поднимать HTTP: порт и поток мешают параллельному pytest
    monkeypatch.setenv("PHOTO_PARSER_DASHBOARD", "0")
    return root


@pytest.fixture
def db(dataset) -> Database:
    database = initialize_database()
    yield database
    database.close()


@pytest.fixture
def images(db) -> ImageRepository:
    return ImageRepository(db)


@pytest.fixture
def runs(db) -> RunRepository:
    return RunRepository(db)


def make_png(width: int = 8, height: int = 6, color=(200, 30, 30)) -> bytes:
    """Настоящий PNG, чтобы probe() возвращал реальные width/height."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()
