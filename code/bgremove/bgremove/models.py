"""Веса сегментации: где лежат, откуда скачать, как проверить (sha256), D-093.

BiRefNet-portrait (Zheng Peng и др., «Bilateral Reference for High-Resolution Dichotomous Image
Segmentation», CAAI AIR 2024) — модель, дообученная на портретах: волосы, плечи, одежда. Лицензия MIT.
ONNX из релиза автора: вход ``input_image`` 1×3×1024×1024 (RGB, нормировка ImageNet), выход
``output_image`` 1×1×1024×1024 — логиты «передний план».
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import urllib.request
from typing import Callable, Optional

ENV_DIR = "BGREMOVE_MODELS_DIR"


@dataclasses.dataclass(frozen=True)
class Weights:
    name: str
    url: str
    sha256: str
    size: int
    filename: str
    license: str
    description: str
    input_size: int = 1024


BIREFNET_PORTRAIT = Weights(
    name="birefnet_portrait",
    url="https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-portrait-epoch_150.onnx",
    sha256="1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99",
    size=972_666_916,
    filename="BiRefNet-portrait-epoch_150.onnx",
    license="MIT",
    description="BiRefNet-portrait: отделение человека от фона (волосы, плечи), 1024×1024",
)

WEIGHTS = {BIREFNET_PORTRAIT.name: BIREFNET_PORTRAIT}
DEFAULT = BIREFNET_PORTRAIT.name


def models_dir(directory: Optional[str] = None) -> str:
    return directory or os.environ.get(ENV_DIR) or os.path.join(os.getcwd(), "models")


def path(name: str = DEFAULT, directory: Optional[str] = None) -> str:
    return os.path.join(models_dir(directory), WEIGHTS[name].filename)


def present(name: str = DEFAULT, directory: Optional[str] = None) -> bool:
    """Файл на месте и нужного размера (полная проверка sha256 — ``verify``, она долгая)."""
    p = path(name, directory)
    return os.path.isfile(p) and os.path.getsize(p) == WEIGHTS[name].size


def sha256_of(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(name: str = DEFAULT, directory: Optional[str] = None) -> bool:
    return present(name, directory) and sha256_of(path(name, directory)) == WEIGHTS[name].sha256


def download(name: str = DEFAULT, directory: Optional[str] = None, *, log: Callable[[str], None] = print,
             timeout: float = 60.0) -> str:
    """Скачать веса (если их нет) во временный файл, проверить размер и sha256, затем переименовать."""
    spec = WEIGHTS[name]
    target = path(name, directory)
    if verify(name, directory):
        log(f"[=] {spec.name}: уже есть, sha256 совпадает")
        return target
    os.makedirs(os.path.dirname(target), exist_ok=True)
    part = f"{target}.part-{os.getpid()}"
    log(f"[*] {spec.name}: скачиваю {spec.size / 1e6:.0f} МБ ({spec.license}) — {spec.url}")
    h = hashlib.sha256()
    got = 0
    try:
        req = urllib.request.Request(spec.url, headers={"User-Agent": "bgremove/1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as out:  # noqa: S310 — свой URL
            for chunk in iter(lambda: resp.read(1 << 20), b""):
                out.write(chunk)
                h.update(chunk)
                got += len(chunk)
        if got != spec.size or h.hexdigest() != spec.sha256:
            raise RuntimeError(f"{spec.name}: скачано {got} байт, sha256 {h.hexdigest()} — не совпадает с ожидаемым")
        os.replace(part, target)
    finally:
        if os.path.exists(part):
            os.remove(part)
    log(f"[+] {spec.name}: {target} (sha256 {spec.sha256})")
    return target


__all__ = ["Weights", "WEIGHTS", "DEFAULT", "BIREFNET_PORTRAIT", "models_dir", "path", "present", "verify",
           "download", "sha256_of"]
