"""Загрузка моделей: зеркала, докачка после обрыва, проверка pickle; новые эвристики зоопарка."""

from __future__ import annotations

import hashlib
import io
import os

import numpy as np
import pytest

from parser.analysis import models
from parser.analysis.zoo.attributes import AGE_GROUPS, FairFace, color_mode, rebin_age
from parser.analysis.zoo.fiqa import ofiq_scale

PAYLOAD = b"weights" * 5000


def _spec(**kw):
    base = dict(name="tiny", url="https://primary.invalid/w.bin", sha256=hashlib.sha256(PAYLOAD).hexdigest(),
                filename="sub/w.bin", size=len(PAYLOAD), description="тест")
    base.update(kw)
    return models.ModelSpec(**base)


def test_mirror_is_used_when_primary_serves_something_else(tmp_path):
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        # основной адрес отдаёт страницу вместо файла (как Google Drive при лимите)
        return io.BytesIO(b"<html>quota exceeded</html>" if "primary" in url else PAYLOAD)

    spec = _spec(mirrors=("https://mirror.invalid/w.bin",))
    path = models.download_model("tiny", directory=str(tmp_path), fetch=fetch, spec=spec, log=lambda _m: None)
    assert open(path, "rb").read() == PAYLOAD
    assert calls == ["https://primary.invalid/w.bin", "https://mirror.invalid/w.bin"]
    assert sorted(os.listdir(tmp_path / "sub")) == ["w.bin"]


def test_unpinned_hash_is_refused(tmp_path):
    spec = _spec(sha256="")
    with pytest.raises(models.ModelError, match="не закреплён"):
        models.download_model("tiny", directory=str(tmp_path), fetch=lambda u, t: io.BytesIO(PAYLOAD),
                              spec=spec, log=lambda _m: None)
    assert os.listdir(tmp_path / "sub") == []


class _Flaky(io.BytesIO):
    """Отдаёт часть данных и рвёт соединение."""

    def __init__(self, data: bytes, cut: int, status: int):
        super().__init__(data)
        self.cut, self.status = cut, status

    def read(self, n=-1):
        if self.tell() >= self.cut:
            if self.cut < len(self.getbuffer()):
                raise ConnectionResetError("reset by peer")
            return b""
        return super().read(min(n, self.cut - self.tell()) if n and n > 0 else self.cut - self.tell())


def test_broken_download_resumes_from_offset(tmp_path, monkeypatch):
    offsets = []

    def fake_default(url, timeout, offset=0):
        offsets.append(offset)
        if offset == 0:
            return _Flaky(PAYLOAD, cut=10_000, status=200)
        return _Flaky(PAYLOAD[offset:], cut=len(PAYLOAD), status=206)

    monkeypatch.setattr(models, "_default_fetch", fake_default)
    path = models.download_model("tiny", directory=str(tmp_path), spec=_spec(), log=lambda _m: None)
    assert open(path, "rb").read() == PAYLOAD
    assert offsets == [0, 10_000]


def test_server_without_ranges_restarts_from_zero(tmp_path, monkeypatch):
    offsets = []

    def fake_default(url, timeout, offset=0):
        offsets.append(offset)
        if len(offsets) == 1:
            return _Flaky(PAYLOAD, cut=10_000, status=200)
        return _Flaky(PAYLOAD, cut=len(PAYLOAD), status=200)  # Range проигнорирован

    monkeypatch.setattr(models, "_default_fetch", fake_default)
    path = models.download_model("tiny", directory=str(tmp_path), spec=_spec(), log=lambda _m: None)
    assert open(path, "rb").read() == PAYLOAD


def test_torch_pickle_with_code_is_rejected(tmp_path):
    torch = pytest.importorskip("torch")
    good, bad = io.BytesIO(), io.BytesIO()
    torch.save({"fc.weight": torch.zeros(2, 2)}, good)
    torch.save({"fc.weight": torch.zeros(2, 2), "evil": _Evil()}, bad)
    for payload, ok in ((good.getvalue(), True), (bad.getvalue(), False)):
        spec = _spec(sha256=hashlib.sha256(payload).hexdigest(), size=len(payload), torch_pickle=True)
        fetch = lambda u, t, p=payload: io.BytesIO(p)  # noqa: E731
        if ok:
            models.download_model("tiny", directory=str(tmp_path), fetch=fetch, spec=spec, log=lambda _m: None)
            assert os.path.isfile(tmp_path / "sub" / "w.bin")
        else:
            os.remove(tmp_path / "sub" / "w.bin")
            with pytest.raises(models.ModelError, match="weights_only"):
                models.download_model("tiny", directory=str(tmp_path), fetch=fetch, spec=spec,
                                      log=lambda _m: None)
            assert not os.path.exists(tmp_path / "sub" / "w.bin")


class _Evil:
    """Объект в pickle: weights_only его не откроет (и не исполнит)."""


def test_registry_entries_are_pinned():
    for name, spec in models.REGISTRY.items():
        if spec.library:
            continue
        assert len(spec.sha256) == 64 and spec.size > 0, name
        if spec.archive_sha256 or spec.member:
            assert len(spec.archive_sha256) == 64 and spec.member, name
    assert models.get_spec("fairface").mirrors  # Drive бывает недоступен — есть копия с тем же sha256
    assert all(models.get_spec(n).torch_pickle for n in ("fairface", "crfiqa_s", "crfiqa_l"))


# --- эвристики ----------------------------------------------------------------------


def _gradient():
    x = np.linspace(30, 230, 200, dtype=np.float32)
    gray = np.tile(x, (150, 1))
    return gray


def test_color_mode_black_white_toned_color():
    gray = _gradient()
    bw = np.dstack([gray] * 3).astype(np.uint8)
    assert color_mode(bw).value == "black_and_white"
    # сепия: классическая матрица тонирования поверх серого
    sepia = np.dstack([gray * 0.75, gray * 0.95, gray * 1.08]).clip(0, 255).astype(np.uint8)  # BGR
    assert color_mode(sepia).value == "toned"
    rng = np.random.default_rng(1)
    colorful = rng.integers(0, 255, (150, 200, 3), dtype=np.uint8)
    assert color_mode(colorful).value == "color"
    # шум JPEG на ч/б снимке — всё ещё ч/б
    noisy = (bw.astype(np.int16) + rng.integers(-2, 3, bw.shape)).clip(0, 255).astype(np.uint8)
    assert color_mode(noisy).value == "black_and_white"


def test_rebin_age_preserves_probability():
    probs = np.array([0, 0, 0.1, 0.5, 0.3, 0.1, 0, 0, 0])
    out = rebin_age(probs, FairFace.AGE_BINS)
    assert set(out) == set(AGE_GROUPS)
    assert abs(sum(out.values()) - 1.0) < 1e-6
    assert max(out, key=out.get) in ("18-25", "26-35")
    old = rebin_age(np.array([0, 0, 0, 0, 0, 0, 0, 0, 1.0]), FairFace.AGE_BINS)
    assert old["65+"] > 0.99


def test_ofiq_scale_matches_reference_sigmoid():
    assert round(ofiq_scale(23.0, 23.0, 2.6)) == 50
    assert ofiq_scale(40.0, 23.0, 2.6) > 99 and ofiq_scale(5.0, 23.0, 2.6) < 1
    assert ofiq_scale(-1e6, 23.0, 2.6) == 0.0
