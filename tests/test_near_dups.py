"""D-128: дополнительная проверка дублей по фото одного сайта и пропуск уже сохранённых адресов."""

from __future__ import annotations

import io
import json
import os
import random

import pytest

from parser import config, near_dups
from parser.network_capture import NetworkImageCapture
from parser.storage import ImageStore


def photo(width: int, height: int, *, seed: int = 1, quality: int = 90) -> bytes:
    """Синтетическое «фото» 4:3 (пятна и размытие — dHash информативный), уменьшенное до width × height."""
    from PIL import Image, ImageDraw, ImageFilter

    rnd = random.Random(seed)
    base = Image.new("RGB", (800, 600), (rnd.randint(0, 255),) * 3)
    draw = ImageDraw.Draw(base)
    for _ in range(40):
        x0, y0 = rnd.randint(0, 760), rnd.randint(0, 560)
        draw.ellipse([x0, y0, x0 + rnd.randint(20, 300), y0 + rnd.randint(20, 300)],
                     fill=(rnd.randint(0, 255), rnd.randint(0, 255), rnd.randint(0, 255)))
    base = base.filter(ImageFilter.GaussianBlur(3))
    image = base if (width, height) == (800, 600) else base.resize((width, height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def add(store, body, url, page="https://example.com/p1"):
    return store.add(body=body, url=url, page_url=page, content_type="image/jpeg", status=200)


def files(root: str) -> list[str]:
    return sorted(os.path.join(b, n) for b, _d, names in os.walk(root) for n in names if not n.startswith("."))


def test_neighbors_cover_two_bits():
    near = near_dups.neighbors("00000000000000ff")
    assert len(near) == 1 + 64 + 64 * 63 // 2
    assert near[0] == "00000000000000ff" and len(set(near)) == len(near)
    assert all(near_dups.distance("00000000000000ff", h) <= 2 for h in near)
    assert near_dups.neighbors("not-hex") == []


def test_flat_hash_is_not_compared():
    assert not near_dups.informative("0000000000000000")
    assert not near_dups.informative("ffffffffffffffff")
    assert near_dups.informative("0f0f0f0f0f0f0f0f")


def test_smaller_copy_of_site_photo_is_a_duplicate_without_a_file(dataset, images):
    store = ImageStore(run_no=1, images=images, min_width=0, min_height=0)
    first = add(store, photo(800, 600), "https://cdn.example.com/full.jpg")
    assert first is not None
    small = add(store, photo(400, 300, quality=75), "https://cdn.example.com/full.jpg?w=400",
                page="https://example.com/p2")
    store.flush()
    assert small is None
    assert len(files(config.raw_all_dir())) == 1  # второй копии нет
    original = images.find_by_url("https://cdn.example.com/full.jpg")
    row = images.find_by_url("https://cdn.example.com/full.jpg?w=400")
    assert row["download_status"] == "duplicate"
    assert row["duplicate_of"] == original["image_id"]
    # путь и sha256 — найденного: анализ (группировка по sha256) не разберёт один файл дважды
    assert row["sha256"] == original["sha256"] and row["path"] == original["path"]
    meta = json.loads(row["metadata_json"])["near_duplicate"]
    assert meta["of"] == original["image_id"] and meta["width"] == 400 and meta["sha256"] != original["sha256"]
    assert store.skipped_near_duplicates == 1 and store.skipped_duplicates == 1


def test_larger_copy_is_saved_and_old_one_stays(dataset, images):
    store = ImageStore(run_no=1, images=images, min_width=0, min_height=0)
    add(store, photo(400, 300), "https://cdn.example.com/small.jpg")
    big = add(store, photo(800, 600), "https://cdn.example.com/big.jpg", page="https://example.com/p2")
    store.flush()
    assert big is not None
    assert images.find_by_url("https://cdn.example.com/small.jpg")["download_status"] == "downloaded"
    assert images.find_by_url("https://cdn.example.com/big.jpg")["download_status"] == "downloaded"
    assert len(files(config.raw_all_dir())) == 2


def test_other_photo_other_site_and_switch_are_saved(dataset, images, monkeypatch):
    store = ImageStore(run_no=1, images=images, min_width=0, min_height=0)
    add(store, photo(800, 600), "https://cdn.example.com/a.jpg")
    other = add(store, photo(400, 300, seed=7), "https://cdn.example.com/b.jpg")
    elsewhere = add(store, photo(400, 300), "https://cdn.other.org/a.jpg", page="https://other.org/p")
    monkeypatch.setenv(near_dups.ENV_SWITCH, "0")
    off = add(store, photo(400, 300, quality=60), "https://cdn.example.com/a-small.jpg")
    store.flush()
    assert other is not None and elsewhere is not None and off is not None
    assert store.skipped_near_duplicates == 0


def test_same_dhash_but_other_pixels_is_not_a_duplicate(tmp_path):
    """Подтверждение по пикселям: совпал dHash, а картинки разные — не дубль."""
    new = photo(400, 300, seed=3)
    stored = tmp_path / "stored.jpg"
    stored.write_bytes(photo(800, 600, seed=11))
    from parser import imageinfo

    phash = imageinfo.dhash(new)

    class FakeDb:
        def query_all(self, sql, params):
            return [{"image_id": 5, "path": "stored.jpg", "source_url": "u", "source_url_key": "u",
                     "format": "jpeg", "width": 800, "height": 600, "sha256": "x" * 64, "phash": phash,
                     "file_size": 1}]

    assert near_dups.find(FakeDb(), body=new, domain="example.com", phash=phash, width=400, height=300,
                          data_dir=str(tmp_path)) is None
    stored.write_bytes(photo(800, 600, seed=3))
    match = near_dups.find(FakeDb(), body=new, domain="example.com", phash=phash, width=400, height=300,
                           data_dir=str(tmp_path))
    assert match is not None and match.new_not_larger and match.mean_diff <= near_dups.MAX_MEAN_DIFF


def test_other_aspect_is_not_a_duplicate(tmp_path):
    from PIL import Image

    body = photo(800, 600)
    crop = Image.open(io.BytesIO(body)).crop((100, 0, 700, 600))  # квадратное превью
    buf = io.BytesIO()
    crop.save(buf, format="JPEG")
    assert not near_dups.same_aspect(600, 600, 800, 600)
    assert near_dups.same_aspect(400, 300, 800, 600)


# --- адрес уже сохранён: тело не читается (повторная прокрутка после падения страницы) ---------------


class FakeResponse:
    def __init__(self, url, body=b"", status=200, content_type="image/jpeg"):
        self.url = url
        self.status = status
        self.headers = {"content-type": content_type}
        self._body = body
        self.frame = None
        self.body_calls = 0

    def body(self) -> bytes:
        self.body_calls += 1
        return self._body


def test_known_url_is_not_read_again_but_counted_and_linked_to_page(dataset, images):
    store = ImageStore(run_no=1, images=images, min_width=0, min_height=0)
    capture = NetworkImageCapture(store, page_url="https://example.com/feed")
    first = FakeResponse("https://cdn.example.com/1.jpg", body=photo(800, 600))
    capture._on_response(first)
    store.flush()
    image_id = images.find_by_url("https://cdn.example.com/1.jpg")["image_id"]
    assert store.known_url_image("https://cdn.example.com/1.jpg") == image_id
    assert store.known_url_image("https://cdn.example.com/none.jpg") is None

    # страница упала и открылась снова (новый перехват): уже сохранённое фото — без чтения тела
    again = NetworkImageCapture(store, page_url="https://example.com/feed")
    repeat = FakeResponse("https://cdn.example.com/1.jpg", body=photo(800, 600))
    again._on_response(repeat)
    assert repeat.body_calls == 0
    assert again.page_known == 1 and again.page_duplicates == 1  # для правила лент — «уже собранное»
    assert "https://cdn.example.com/1.jpg" in again.seen_urls
    # на другой странице — вхождение записано, строка та же
    other = NetworkImageCapture(store, page_url="https://example.com/other")
    other._on_response(FakeResponse("https://cdn.example.com/1.jpg", body=photo(800, 600)))
    pages = {r["page_url"] for r in images.db.query_all(
        "SELECT page_url FROM image_occurrences WHERE image_id = ?", (image_id,))}
    assert pages == {"https://example.com/feed", "https://example.com/other"}
    assert images.count() == 1
    store.close()


def test_known_url_with_missing_file_is_read_again(dataset, images):
    store = ImageStore(run_no=1, images=images, min_width=0, min_height=0)
    add(store, photo(800, 600), "https://cdn.example.com/2.jpg")
    store.flush()
    row = images.find_by_url("https://cdn.example.com/2.jpg")
    os.remove(os.path.join(config.data_dir(), row["path"]))
    fresh = ImageStore(run_no=2, images=images, min_width=0, min_height=0)
    assert fresh.known_url_image("https://cdn.example.com/2.jpg") is None
    capture = NetworkImageCapture(fresh, page_url="https://example.com/p")
    response = FakeResponse("https://cdn.example.com/2.jpg", body=photo(800, 600))
    capture._on_response(response)
    assert response.body_calls == 1
    fresh.close()
    store.close()


@pytest.mark.parametrize("status", [404, 204])
def test_known_check_does_not_touch_error_responses(dataset, images, status):
    store = ImageStore(run_no=1, images=images, min_width=0, min_height=0)
    calls = []
    store.known_url_image = lambda url: calls.append(url)  # type: ignore[method-assign]
    capture = NetworkImageCapture(store, page_url="https://example.com/p")
    capture._on_response(FakeResponse("https://cdn.example.com/x.jpg", status=status))
    assert calls == []
