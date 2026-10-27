"""Открытые наборы для выбора моделей: загрузка со сверкой sha256, безопасная распаковка, готовность."""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
import zipfile

import pytest

from parser.analysis import datasets
from parser.analysis.datasets import DataFile, DatasetError, DatasetSpec


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _tgz_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


def _register(monkeypatch, spec: DatasetSpec) -> None:
    monkeypatch.setitem(datasets.REGISTRY, spec.name, spec)


def test_download_extracts_only_wanted_files_inside_the_folder(cache, monkeypatch):
    blob = _zip_bytes({"01/frame_00005_rgb.png": b"img", "01/frame_00006_rgb.png": b"skip",
                       "01/rgb.cal": b"cal", "../evil.txt": b"x", "01/frame_00005_depth.bin": b"depth"})
    labels = b"pairs"
    spec = DatasetSpec("toy", "Игрушечный", (
        DataFile("https://example.test/a.zip", hashlib.sha256(blob).hexdigest(), len(blob), "a.zip", extract="zip",
                 keep=r"^\d\d/(rgb\.cal|frame_\d*[05]_rgb\.png)$|evil"),
        DataFile("https://example.test/p.txt", hashlib.sha256(labels).hexdigest(), len(labels), "pairs.txt")),
        license="тест", purpose="тест")
    _register(monkeypatch, spec)
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(blob if url.endswith(".zip") else labels)

    root = datasets.download_dataset("toy", fetch=fetch, log=lambda _m: None)
    files = sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)
    # ../evil.txt совпал с фильтром, но за пределы папки не вышел; архив после распаковки удалён
    assert files == [".ready.json", "01/frame_00005_rgb.png", "01/rgb.cal", "pairs.txt"]
    assert not (cache / "evil.txt").exists() and not (cache / "datasets" / "evil.txt").exists()
    assert datasets.is_ready("toy") and len(calls) == 2
    datasets.download_dataset("toy", fetch=fetch, log=lambda _m: None)
    assert len(calls) == 2  # готовый набор повторно не качается
    # сменился состав (версия) — набор снова не готов
    _register(monkeypatch, DatasetSpec("toy", "Игрушечный", spec.files, license="тест", purpose="тест", version="2"))
    assert not datasets.is_ready("toy")


def test_tgz_and_checksum_mismatch(cache, monkeypatch):
    blob = _tgz_bytes({"lfw/Ann/Ann_0001.jpg": b"a", "lfw/readme.txt": b"r"})
    good = DatasetSpec("tgz", "tgz", (DataFile("https://example.test/l.tgz", hashlib.sha256(blob).hexdigest(),
                                               len(blob), "l.tgz", extract="tgz", keep=r"^lfw/[^/]+/[^/]+\.jpg$"),),
                       license="тест", purpose="тест")
    _register(monkeypatch, good)
    root = datasets.download_dataset("tgz", fetch=lambda url, timeout: io.BytesIO(blob), log=lambda _m: None)
    assert os.path.isfile(os.path.join(root, "lfw", "Ann", "Ann_0001.jpg"))
    assert not os.path.exists(os.path.join(root, "lfw", "readme.txt"))
    bad = DatasetSpec("bad", "bad", (DataFile("https://example.test/x.bin", "0" * 64, 3, "x.bin"),),
                      license="тест", purpose="тест")
    _register(monkeypatch, bad)
    with pytest.raises(DatasetError, match="sha256"):
        datasets.download_dataset("bad", fetch=lambda url, timeout: io.BytesIO(b"abc"), log=lambda _m: None)
    assert not datasets.is_ready("bad") and not os.path.exists(os.path.join(datasets.dataset_dir("bad"), "x.bin"))


def test_registry_pins_every_file_and_cli_lists(cache, capsys):
    for spec in datasets.REGISTRY.values():
        for f in spec.files:
            assert len(f.sha256) == 64 and f.size > 0 and f.url.startswith("https://"), (spec.name, f.filename)
    from parser.analysis import cli

    args = cli.build_parser().parse_args(["datasets", "list"])
    lines: list[str] = []
    assert cli.cmd_datasets(args, out=lines.append) == 0
    assert sum("[нет ]" in line for line in lines) == len(datasets.REGISTRY)
    assert datasets.dataset_dir("aflw2000").endswith(os.path.join("pose_gt", "aflw2000"))
