"""Фото меньше 300 × 300 не собираются и не хранятся; ширина и высота — отдельные настройки, 0 — выключить."""

from __future__ import annotations

import io

import pytest

from parser import imageinfo, settings
from parser.storage import ImageStore

Image = pytest.importorskip("PIL.Image")


def _jpeg(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 90, 60)).save(buf, "JPEG")
    return buf.getvalue()


def test_default_is_300_by_300_and_env_override(monkeypatch):
    monkeypatch.delenv("PHOTO_PARSER_MIN_IMAGE_SIZE", raising=False)
    assert settings.default_min_image_size() == (300, 300)
    monkeypatch.setenv("PHOTO_PARSER_MIN_IMAGE_SIZE", "640x480")
    assert settings.default_min_image_size() == (640, 480)
    monkeypatch.setenv("PHOTO_PARSER_MIN_IMAGE_SIZE", "0x0")
    assert settings.default_min_image_size() == (0, 0)
    specs = {s.key: s for s in settings.SETTING_SPECS}
    assert specs["min_image_width"].default == "300" and specs["min_image_height"].default == "300"


def test_validate_checks_width_and_height_separately():
    assert imageinfo.validate(_jpeg(300, 300), min_width=300, min_height=300).ok
    small = imageinfo.validate(_jpeg(299, 800), min_width=300, min_height=300)
    assert not small.ok and small.reason == "too_small" and small.row_status is None  # строки в базе нет
    assert not imageinfo.validate(_jpeg(800, 299), min_width=300, min_height=300).ok
    assert imageinfo.validate(_jpeg(800, 299), min_width=300, min_height=0).ok  # высоту не проверять
    assert imageinfo.validate(_jpeg(100, 100)).ok  # по умолчанию функции — без порога


def test_store_does_not_keep_small_photos(dataset):
    from parser.db import ImageRepository, initialize_database

    db = initialize_database()
    store = ImageStore(run_no=1, images=ImageRepository(db), min_width=300, min_height=300)
    kw = dict(page_url="https://a.ru/", status=200, content_type="image/jpeg", frame_url=None,
              etag=None, last_modified=None)
    assert store.add(url="https://a.ru/small.jpg", body=_jpeg(200, 400), **kw) is None
    assert store.skipped_small == 1 and store.last_reject == "too_small"
    assert store.add(url="https://a.ru/big.jpg", body=_jpeg(400, 400), **kw) is not None
    store.flush()
    rows = db.query_all("SELECT source_url FROM images")
    assert [r["source_url"] for r in rows] == ["https://a.ru/big.jpg"]
    db.close()
