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
    task: str = ""  # detect | embed | landmarks | attributes | parsing | clip
    license: str = ""
    non_commercial: bool = False  # веса только для некоммерческих исследований
    # член архива: url — сам архив (sha256 архива — archive_sha256), filename —
    # куда положить член ``member`` (его sha256/size — sha256/size)
    archive_sha256: str = ""
    member: str = ""
    # веса, которые хранит сама библиотека (open_clip / facenet-pytorch) в ./.cache
    library: str = ""  # "" | open_clip | facenet
    library_args: tuple[str, ...] = ()


_BUFFALO_L = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
_BUFFALO_L_SHA = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
_INSIGHTFACE_LICENSE = (
    "код MIT; предобученные веса InsightFace — только некоммерческие исследования"
)


def _buffalo(name: str, member: str, sha: str, size: int, task: str, description: str) -> ModelSpec:
    return ModelSpec(
        name=name, url=_BUFFALO_L, sha256=sha, filename=f"buffalo_l/{member}", size=size,
        description=description, task=task, license=_INSIGHTFACE_LICENSE,
        non_commercial=True, archive_sha256=_BUFFALO_L_SHA, member=member,
    )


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
        description="детектор лиц YuNet (OpenCV Zoo), 5 точек лица",
        task="detect",
        license="MIT",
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
        description="эмбеддинги лиц SFace (OpenCV Zoo), 128 чисел",
        task="embed",
        license="Apache-2.0",
    ),
    "scrfd": _buffalo("scrfd", "det_10g.onnx",
                      "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
                      16_923_827, "detect", "детектор лиц SCRFD-10G (InsightFace buffalo_l), 5 точек"),
    "arcface": _buffalo("arcface", "w600k_r50.onnx",
                        "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
                        174_383_860, "embed", "эмбеддинги ArcFace R50 (WebFace600K), 512 чисел"),
    "genderage": _buffalo("genderage", "genderage.onnx",
                          "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
                          1_322_532, "attributes", "пол и возраст (InsightFace)"),
    "landmark3d68": _buffalo("landmark3d68", "1k3d68.onnx",
                             "df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc",
                             143_607_619, "landmarks", "3D-ориентиры 68 точек и поза (InsightFace)"),
    "landmark2d106": _buffalo("landmark2d106", "2d106det.onnx",
                              "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf",
                              5_030_888, "landmarks", "2D-ориентиры 106 точек: глаза, рот (InsightFace)"),
    "mp_detector": ModelSpec(
        name="mp_detector",
        url=("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"),
        sha256="b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
        filename="blaze_face_short_range.tflite",
        size=229_746,
        description="детектор лиц MediaPipe BlazeFace (ближний план)",
        task="detect",
        license="Apache-2.0",
    ),
    "mp_landmarker": ModelSpec(
        name="mp_landmarker",
        url=("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task"),
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        filename="face_landmarker.task",
        size=3_758_596,
        description="MediaPipe Face Landmarker: 478 точек, радужка, blendshapes, поза",
        task="landmarks",
        license="Apache-2.0",
    ),
    "parsing_r18": ModelSpec(
        name="parsing_r18",
        url="https://github.com/yakhyo/face-parsing/releases/download/v0.0.1/resnet18.onnx",
        sha256="0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f",
        filename="face_parsing_resnet18.onnx",
        size=53_205_364,
        description="разбор лица BiSeNet ResNet18 (CelebAMask-HQ, 19 классов)",
        task="parsing",
        license="MIT (yakhyo/face-parsing); обучен на CelebAMask-HQ — некоммерческое",
        non_commercial=True,
    ),
    "parsing_r34": ModelSpec(
        name="parsing_r34",
        url="https://github.com/yakhyo/face-parsing/releases/download/v0.0.1/resnet34.onnx",
        sha256="5b805bba7b5660ab7070b5a381dcf75e5b3e04199f1e9387232a77a00095102e",
        filename="face_parsing_resnet34.onnx",
        size=93_632_554,
        description="разбор лица BiSeNet ResNet34 (CelebAMask-HQ, 19 классов)",
        task="parsing",
        license="MIT (yakhyo/face-parsing); обучен на CelebAMask-HQ — некоммерческое",
        non_commercial=True,
    ),
    "clip_b32": ModelSpec(
        name="clip_b32", url="hf://timm/vit_base_patch32_clip_224.openai", sha256="",
        filename="", size=0, task="clip", license="MIT (OpenAI CLIP)",
        description="CLIP ViT-B/32 (OpenAI) — zero-shot атрибуты, эмбеддинг картинки",
        library="open_clip", library_args=("ViT-B-32", "openai"),
    ),
    "clip_b16": ModelSpec(
        name="clip_b16", url="hf://laion/CLIP-ViT-B-16-laion2B-s34B-b88K", sha256="",
        filename="", size=0, task="clip", license="MIT (OpenCLIP, LAION-2B)",
        description="CLIP ViT-B/16 (LAION-2B) — второе независимое мнение zero-shot",
        library="open_clip", library_args=("ViT-B-16", "laion2b_s34b_b88k"),
    ),
    "facenet": ModelSpec(
        name="facenet", url="https://github.com/timesler/facenet-pytorch/releases",
        sha256="", filename="", size=0, task="embed",
        license="MIT (код); веса VGGFace2 — исследовательские",
        non_commercial=True,
        description="эмбеддинги FaceNet InceptionResnetV1 (VGGFace2), 512 чисел",
        library="facenet", library_args=("vggface2",),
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


def _library_present(spec: ModelSpec) -> bool:
    """Веса в кэше библиотеки (./.cache): open_clip — снимок HuggingFace, facenet — .pt."""
    from .config import cache_dir

    root = cache_dir()
    if spec.library == "open_clip":
        repo = spec.url.removeprefix("hf://").replace("/", "--")
        snaps = os.path.join(root, "huggingface", "hub", f"models--{repo}", "snapshots")
        try:
            return any(
                f.endswith((".safetensors", ".bin"))
                for d in os.listdir(snaps)
                for f in os.listdir(os.path.join(snaps, d))
            )
        except OSError:
            return False
    if spec.library == "facenet":
        ckpt = os.path.join(root, "torch", "checkpoints")
        try:
            return any(spec.library_args[0] in f for f in os.listdir(ckpt))
        except OSError:
            return False
    return False


def is_available(name: str, directory: Optional[str] = None) -> bool:
    """Файл на месте и нужного размера (или веса в кэше библиотеки)."""
    spec = get_spec(name)
    if spec.library:
        return _library_present(spec)
    path = model_path(name, directory)
    try:
        return os.path.getsize(path) == spec.size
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
    if get_spec(name).library:
        return is_available(name, directory)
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
    if spec.library:
        return _download_library(spec, log=log)
    if spec.archive_sha256:
        return _download_member(spec, target_dir, timeout=timeout, force=force, fetch=fetch, log=log)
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


def _fetch_verified(url: str, sha256: str, target: str, *, timeout: float,
                    fetch: Optional[Callable[[str, float], IO[bytes]]], label: str,
                    log: Callable[[str], None]) -> int:
    """Скачать ``url`` в ``target`` через ``.part`` со сверкой sha256. Вернуть размер."""
    _remove_stale_parts(target)
    part = f"{target}.part-{os.getpid()}"
    digest = hashlib.sha256()
    size = 0
    log(f"[*] скачиваю {label}: {url}")
    try:
        with (fetch or _default_fetch)(url, timeout) as response, open(part, "wb") as out:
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
        if actual != sha256:
            raise ModelError(f"sha256 не совпал для {label}: ожидали {sha256}, получили {actual}")
        os.replace(part, target)
    except ModelError:
        _remove_quietly(part)
        raise
    except Exception as exc:  # noqa: BLE001
        _remove_quietly(part)
        raise ModelError(f"не удалось скачать {label}: {type(exc).__name__}: {exc}") from exc
    return size


def _download_member(spec: ModelSpec, target_dir: str, *, timeout: float, force: bool,
                     fetch: Optional[Callable[[str, float], IO[bytes]]],
                     log: Callable[[str], None]) -> str:
    """Член архива (buffalo_l.zip): архив сверяется целиком, член — своим sha256."""
    import zipfile

    target = os.path.join(target_dir, spec.filename)
    if not force and os.path.isfile(target) and file_sha256(target) == spec.sha256:
        log(f"[=] модель {spec.name} уже на месте: {target}")
        return target
    downloads = os.path.join(target_dir, "_downloads")
    os.makedirs(downloads, exist_ok=True)
    archive = os.path.join(downloads, os.path.basename(spec.url))
    if not (os.path.isfile(archive) and file_sha256(archive) == spec.archive_sha256):
        _fetch_verified(spec.url, spec.archive_sha256, archive, timeout=max(timeout, 600.0),
                        fetch=fetch, label=os.path.basename(spec.url), log=log)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    part = f"{target}.part-{os.getpid()}"
    digest = hashlib.sha256()
    try:
        with zipfile.ZipFile(archive) as zf, zf.open(spec.member) as src, open(part, "wb") as out:
            while True:
                chunk = src.read(_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if digest.hexdigest() != spec.sha256:
            raise ModelError(f"sha256 не совпал для {spec.name} в архиве — файл отброшен")
        os.replace(part, target)
    except ModelError:
        _remove_quietly(part)
        raise
    except Exception as exc:  # noqa: BLE001
        _remove_quietly(part)
        raise ModelError(f"не удалось извлечь {spec.name}: {type(exc).__name__}: {exc}") from exc
    # все члены этого архива на месте — сам архив больше не нужен
    siblings = [s for s in REGISTRY.values() if s.archive_sha256 == spec.archive_sha256]
    if all(is_available(s.name, target_dir) for s in siblings):
        _remove_quietly(archive)
    log(f"[+] модель {spec.name}: {target} (sha256 ok)")
    return target


def _download_library(spec: ModelSpec, *, log: Callable[[str], None]) -> str:
    """Веса, которые хранит сама библиотека: сеть разрешена только здесь."""
    from .config import apply_cache_env, cache_dir

    if _library_present(spec):
        log(f"[=] модель {spec.name} уже в кэше: {cache_dir()}")
        return cache_dir()
    apply_cache_env(offline=False)
    log(f"[*] скачиваю {spec.name} ({spec.description}) в {cache_dir()}")
    try:
        if spec.library == "open_clip":
            import open_clip

            open_clip.create_model_and_transforms(spec.library_args[0], pretrained=spec.library_args[1])
        elif spec.library == "facenet":
            from facenet_pytorch import InceptionResnetV1

            InceptionResnetV1(pretrained=spec.library_args[0])
    except ImportError as exc:
        raise ModelError(
            f"{spec.name}: нет библиотеки ({exc}); pip install -r requirements-analysis-full.txt"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"не удалось скачать {spec.name}: {type(exc).__name__}: {exc}") from exc
    finally:
        apply_cache_env(offline=True)
    log(f"[+] модель {spec.name}: в кэше {cache_dir()}")
    return cache_dir()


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
                "task": spec.task,
                "license": spec.license,
                "non_commercial": spec.non_commercial,
                "filename": spec.filename or f"{spec.library}:{'/'.join(spec.library_args)}",
                "path": model_path(name, directory),
                "present": is_available(name, directory),
                "size": spec.size,
                "sha256": spec.sha256,
                "description": spec.description,
            }
        )
    return rows
