"""Реестр весов моделей: откуда качать, какой sha256 ожидать, куда положить.

Веса в git не коммитятся (``models/`` и ``*.onnx`` в .gitignore). Скачивание —
только явной командой (``models download`` или ``analyze --download-models``):
анализ никогда не ходит в сеть молча.

Файл сначала пишется во временный ``.part`` рядом с целевым, sha256 сверяется
по ходу чтения, и только совпавший файл атомарно переименовывается на место.
Оборванная или подменённая загрузка не оставляет «почти модель».
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from typing import IO, Callable, Optional

from .config import models_dir

_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    sha256: str
    filename: str
    size: int
    description: str


REGISTRY: dict[str, ModelSpec] = {
    "yunet": ModelSpec(
        name="yunet",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        filename="face_detection_yunet_2023mar.onnx",
        size=232_589,
        description="детектор лиц YuNet (OpenCV Zoo, MIT), 5 точек лица",
    ),
    "sface": ModelSpec(
        name="sface",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        filename="face_recognition_sface_2021dec.onnx",
        size=38_696_353,
        description="эмбеддинги лиц SFace (OpenCV Zoo, Apache-2.0), 128 чисел",
    ),
}


class ModelError(RuntimeError):
    """Модель не найдена в реестре, не скачалась или не прошла проверку."""


def get_spec(name: str) -> ModelSpec:
    try:
        return REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(REGISTRY))
        raise ModelError(f"неизвестная модель {name!r}; есть: {known}") from exc


def model_path(name: str, directory: Optional[str] = None) -> str:
    return os.path.join(directory or models_dir(), get_spec(name).filename)


def is_available(name: str, directory: Optional[str] = None) -> bool:
    """Файл на месте и нужного размера. Полный sha256 — ``verify_model``."""
    path = model_path(name, directory)
    try:
        return os.path.getsize(path) == get_spec(name).size
    except OSError:
        return False


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(name: str, directory: Optional[str] = None) -> bool:
    path = model_path(name, directory)
    if not os.path.isfile(path):
        return False
    return file_sha256(path) == get_spec(name).sha256


def download_hint(name: str) -> str:
    """Готовая команда для терминала: что запустить, чтобы модель появилась."""
    return f"python -m scraper models download {name}"


def _default_fetch(url: str, timeout: float) -> IO[bytes]:
    # urllib сам берёт HTTPS_PROXY/HTTP_PROXY из окружения
    request = urllib.request.Request(url, headers={"User-Agent": "photo-parser-analysis"})
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310 — URL из реестра


def download_model(
    name: str,
    *,
    directory: Optional[str] = None,
    timeout: float = 60.0,
    force: bool = False,
    fetch: Optional[Callable[[str, float], IO[bytes]]] = None,
    spec: Optional[ModelSpec] = None,
    log: Callable[[str], None] = print,
) -> str:
    """Скачать модель во временный файл, сверить sha256, атомарно переименовать.

    Уже скачанная и совпадающая по sha256 модель повторно не качается.
    ``fetch``/``spec`` подменяются в тестах (без сети).
    """
    spec = spec or get_spec(name)
    target_dir = directory or models_dir()
    os.makedirs(target_dir, exist_ok=True)
    target = os.path.join(target_dir, spec.filename)
    if not force and os.path.isfile(target) and file_sha256(target) == spec.sha256:
        log(f"[=] модель {spec.name} уже на месте: {target}")
        return target
    _remove_stale_parts(target)
    part = f"{target}.part-{os.getpid()}"
    digest = hashlib.sha256()
    size = 0
    log(f"[*] скачиваю {spec.name}: {spec.url}")
    try:
        with (fetch or _default_fetch)(spec.url, timeout) as response, open(part, "wb") as out:
            while True:
                chunk = response.read(_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
                size += len(chunk)
            out.flush()
            os.fsync(out.fileno())
        actual = digest.hexdigest()
        if actual != spec.sha256:
            raise ModelError(
                f"sha256 не совпал для {spec.name}: ожидали {spec.sha256}, "
                f"получили {actual} ({size} байт) — файл отброшен"
            )
        os.replace(part, target)
        _fsync_dir(target_dir)
    except ModelError:
        _remove_quietly(part)
        raise
    except Exception as exc:  # noqa: BLE001 — сеть/диск: понятное сообщение вместо трейса
        _remove_quietly(part)
        raise ModelError(f"не удалось скачать {spec.name}: {type(exc).__name__}: {exc}") from exc
    log(f"[+] модель {spec.name}: {target} ({size} байт, sha256 ok)")
    return target


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _remove_stale_parts(target: str) -> None:
    """Обрывки прошлых загрузок (`<target>.part-<pid>`), чей процесс уже мёртв."""
    directory, base = os.path.split(target)
    prefix = f"{base}.part-"
    try:
        names = os.listdir(directory or ".")
    except OSError:
        return
    for name in names:
        if not name.startswith(prefix):
            continue
        try:
            pid = int(name[len(prefix):])
        except ValueError:
            continue
        if pid != os.getpid() and not _pid_alive(pid):
            _remove_quietly(os.path.join(directory, name))


def _fsync_dir(directory: str) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def list_models(directory: Optional[str] = None) -> list[dict[str, object]]:
    """Сводка для ``models list``: что есть в реестре и что уже лежит на диске."""
    rows: list[dict[str, object]] = []
    for name, spec in sorted(REGISTRY.items()):
        rows.append(
            {
                "name": name,
                "filename": spec.filename,
                "path": model_path(name, directory),
                "present": is_available(name, directory),
                "size": spec.size,
                "sha256": spec.sha256,
                "description": spec.description,
            }
        )
    return rows
