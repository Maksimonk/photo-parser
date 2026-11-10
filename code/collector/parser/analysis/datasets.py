"""Открытые размеченные наборы для выбора и подстройки моделей — вместо ручной разметки.

Как веса моделей (``models.py``): адрес и запасные адреса, sha256 закреплён, загрузка через
``.part`` с докачкой и сверкой, атомарная замена. Наборы — в ``<cache>/datasets/<имя>/``
(AFLW2000-3D — в прежнем ``<cache>/pose_gt/aflw2000/``), в git не попадают. Архив
распаковывается (только нужные файлы, пути из архива проверяются — ничего за пределы папки
набора), после распаковки удаляется; готовность — файл ``.ready.json`` с версией набора.

Качает ``python -m scraper datasets download`` и шаг обновления (``main.py --upgrade``); анализ
сам в сеть не ходит. Лицензии — исследовательские (см. ``license``): наборы только для
замеров, в выгрузку и в git не попадают.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
import time
import zipfile
from dataclasses import dataclass
from typing import Callable, Optional

from .config import cache_dir

READY = ".ready.json"


@dataclass(frozen=True)
class DataFile:
    url: str
    sha256: str
    size: int
    filename: str  # куда скачать (внутри папки набора)
    mirrors: tuple[str, ...] = ()
    extract: str = ""  # "" — оставить как есть | zip | tgz
    keep: str = ""  # регулярное выражение путей внутри архива, которые распаковать ("" — все)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    files: tuple[DataFile, ...]
    license: str
    purpose: str
    version: str = "1"  # сменился состав — набор считается не готовым и скачивается заново
    dirname: str = ""  # папка внутри кэша (по умолчанию datasets/<name>)

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


_HF = "https://huggingface.co/datasets"

REGISTRY: dict[str, DatasetSpec] = {
    "aflw2000": DatasetSpec(
        "aflw2000", "AFLW2000-3D",
        (DataFile("https://web.archive.org/web/20230320064003id_/http://www.cbsr.ia.ac.cn/users/xiangyuzhu/"
                  "projects/3DDFA/Database/AFLW2000-3D.zip",
                  "252bc35274d65ff27b6e573aa96c2f4c116ad88452cc984fb882258c0ed6e2d8", 87_413_900,
                  "AFLW2000-3D.zip", extract="zip"),),
        license="только академическое использование (производная от AFLW)",
        purpose="поза головы: выбор оценщика (валидация) и отчёт (отложенный тест)",
        dirname=os.path.join("pose_gt", "aflw2000")),
    "biwi": DatasetSpec(
        "biwi", "BIWI Kinect Head Pose",
        # копия оригинального архива ETH (data.vision.ee.ethz.ch отвечает 403): 24 записи, 15 678
        # кадров; берётся каждый 5-й кадр (RGB + поза) и калибровка RGB-камеры, глубина — нет
        tuple(DataFile(f"{_HF}/ZihanWang1029/BIWI/resolve/main/BIWI/{name}", sha, size, name, extract="zip",
                       keep=r"^\d\d/(rgb\.cal|frame_\d*[05]_(rgb\.png|pose\.txt))$")
              for name, sha, size in (
                  ("BK-1.zip", "f5c8ec5db0f5276209b67f9dceba35d92594f9f306c18877c674c5f852ffdc6f", 2_736_601_059),
                  ("BK-2.zip", "60628453951ad387d1c6fb36b15721622cafdc06c19023c3dfc5d441e85b2ae4", 3_252_734_751))),
        license="только некоммерческие исследования (ETH Zürich; ссылка на Fanelli et al., IJCV 2013)",
        purpose="поза головы: второй независимый тест фильтра «анфас» (поза — с датчика глубины)"),
    "lfw": DatasetSpec(
        "lfw", "Labeled Faces in the Wild",
        (DataFile("https://ndownloader.figshare.com/files/5976018",
                  "055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0", 180_566_744, "lfw.tgz",
                  extract="tgz", keep=r"^lfw/[^/]+/[^/]+\.jpg$"),
         DataFile("https://ndownloader.figshare.com/files/5976006",
                  "ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592", 155_335, "pairs.txt")),
        license="исследования (UMass Amherst)",
        purpose="порог «тот же человек» у эмбеддеров — для дублей и персон"),
    "fairface": DatasetSpec(
        "fairface", "FairFace (валидация, поле 0.25)",
        (DataFile(f"{_HF}/HuggingFaceM4/FairFace/resolve/main/0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet",
                  "d0cfac2888356b3d3fa3d837bc30961d8c860934e4c5df862e8cb87812bfa137", 63_189_799,
                  "validation.parquet"),),
        license="CC BY 4.0",
        purpose="возраст, пол; этническая группа по внешности — замер (D-058: метки читает только demographics)"),
    "fairface_train": DatasetSpec(
        "fairface_train", "FairFace (обучающая часть, 1-й из 2 файлов, поле 0.25)",
        # половина обучающей части (43 тыс. лиц из 86 744) — хватает на линейные головы по
        # эмбеддингам; валидацию FairFace головы не видят
        (DataFile(f"{_HF}/HuggingFaceM4/FairFace/resolve/main/0.25/train-00000-of-00002-d405faba4f4b9b85.parquet",
                  "acebfc4a735050d0ee618b3c690ad91e1b11bcc25151f398f06990bc15e99d06", 250_030_031,
                  "train.parquet"),),
        license="CC BY 4.0 (Kärkkäinen & Joo, WACV 2021)",
        purpose="этническая группа по внешности: обучение голов по эмбеддингам (demographics select)"),
    "celeba": DatasetSpec(
        "celeba", "CelebA (выровненные лица, 40 признаков)",
        tuple(DataFile(f"{_HF}/flwrlabs/celeba/resolve/main/img_align%2Bidentity%2Battr/{part}", sha, size,
                       part.split("-")[0] + ".parquet")
              for part, sha, size in (
                  ("valid-00000-of-00003.parquet", "d4bbce4bdd8c2bff49a3546cbe2e18bd2bd7312d2ebd95efd29aed6ba5df05db",
                   387_827_665),
                  ("test-00000-of-00003.parquet", "c22a47cdec9e5b36b004c6af906ab6d49066e52a27e74440b55eae3dd9c8d44a",
                   391_177_633))),
        license="только некоммерческие исследования (CUHK MMLab)",
        purpose="очки, головной убор, рот, улыбка, борода, макияж, размытость: точность моделей вместо ручных меток"),
    "utkface": DatasetSpec(
        "utkface", "UTKFace (выровненные лица 200×200, точный возраст 0–116 и пол)",
        # официальная ссылка авторов (susanqq.github.io/UTKFace) больше не работает — копия архива
        # «Aligned & Cropped Faces» на Hugging Face (23 708 лиц; возраст и пол — в имени файла)
        (DataFile(f"{_HF}/py97/UTKFace-Cropped/resolve/e80f21fb21fa3631380c3cb634b79be3ac2f4cba/UTKFace.tar.gz",
                  "2c0655397b498e81b82d685ee74bee8c2e4364a5897caf3afec6ea48929024a7", 106_634_631,
                  "UTKFace.tar.gz", extract="tgz", keep=r"\.jpg$"),),
        license="только некоммерческие исследования (Zhang, Song, Qi, CVPR 2017)",
        purpose="возраст и пол: выбор ансамбля, обучение голов по эмбеддингам, отложенный тест"),
    "cacd": DatasetSpec(
        "cacd", "CACD (8000 фото знаменитостей, точный возраст)",
        # выборка из Cross-Age Celebrity Dataset (bcsiriuschen.github.io/CARC): возраст — в имени файла
        (DataFile(f"{_HF}/34data/CACD/resolve/14e436ef7156b33b1003b7c6668f7dbb43a272b9/data.parquet",
                  "459cd7b6c167d330f2ac8b0933d860b3229e0239c6b378f5034b0e02b0fb4545", 189_161_435,
                  "data.parquet"),),
        license="только некоммерческие исследования (Chen, Chen, Hsu, ECCV 2014)",
        purpose="возраст: независимый тест на взрослых публичных людях (ближе всего к собираемой базе)"),
}


class DatasetError(RuntimeError):
    pass


def get_spec(name: str) -> DatasetSpec:
    if name not in REGISTRY:
        raise DatasetError(f"нет набора {name!r}: есть {', '.join(REGISTRY)}")
    return REGISTRY[name]


def dataset_dir(name: str) -> str:
    spec = get_spec(name)
    return os.path.join(cache_dir(), spec.dirname or os.path.join("datasets", spec.name))


def is_ready(name: str) -> bool:
    """Набор скачан и распакован текущей версии (по файлу готовности)."""
    try:
        with open(os.path.join(dataset_dir(name), READY), encoding="utf-8") as fh:
            info = json.load(fh)
    except (OSError, ValueError):
        return False
    spec = get_spec(name)
    return info.get("version") == spec.version and info.get("files") == {f.filename: f.sha256 for f in spec.files}


def _safe_target(root: str, member: str) -> Optional[str]:
    """Путь распаковки внутри ``root`` или None (абсолютный путь, ``..`` — не распаковывать)."""
    norm = os.path.normpath(member)
    if os.path.isabs(norm) or norm.startswith("..") or norm in (".", ""):
        return None
    target = os.path.join(root, norm)
    if not os.path.abspath(target).startswith(os.path.abspath(root) + os.sep):
        return None
    return target


def _extract(archive: str, kind: str, root: str, keep: str, log: Callable[[str], None]) -> int:
    """Распаковать нужные обычные файлы архива в ``root`` (ссылки и устройства — нет)."""
    pattern = re.compile(keep) if keep else None
    count = 0
    if kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if info.is_dir() or (pattern is not None and not pattern.search(info.filename)):
                    continue
                target = _safe_target(root, info.filename)
                if target is None:
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                count += 1
    elif kind == "tgz":
        with tarfile.open(archive, "r:gz") as tf:
            for info in tf:
                if not info.isfile() or (pattern is not None and not pattern.search(info.name)):
                    continue
                target = _safe_target(root, info.name)
                if target is None:
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                src = tf.extractfile(info)
                if src is None:
                    continue
                with src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                count += 1
    else:
        raise DatasetError(f"неизвестный архив: {kind}")
    log(f"[*] набор: из {os.path.basename(archive)} распаковано файлов: {count}")
    return count


def download_dataset(name: str, *, force: bool = False, timeout: float = 120.0,
                     fetch: Optional[Callable] = None, log: Callable[[str], None] = print) -> str:
    """Скачать (со сверкой sha256), распаковать, отметить готовность. Готовый — не трогается."""
    from .models import ModelError, ModelSpec, _fetch_any, file_sha256

    spec = get_spec(name)
    root = dataset_dir(name)
    if not force and is_ready(name):
        log(f"[=] набор {spec.title} уже на месте: {root}")
        return root
    os.makedirs(root, exist_ok=True)
    started = time.monotonic()
    log(f"[*] набор {spec.title}: {spec.size / 1e6:.0f} МБ ({spec.license})")
    for f in spec.files:
        target = os.path.join(root, f.filename)
        fake = ModelSpec(name=f"{name}:{f.filename}", url=f.url, sha256=f.sha256, filename=f.filename,
                         size=f.size, description=spec.title, mirrors=f.mirrors)
        if os.path.isfile(target) and file_sha256(target) == f.sha256:
            log(f"[=] {fake.name}: файл уже скачан, sha256 сходится")
        else:
            try:
                _fetch_any(fake, (f.url, *f.mirrors), f.sha256, target, timeout=timeout, fetch=fetch,
                           label=fake.name, log=log)
            except ModelError as exc:
                raise DatasetError(str(exc)) from exc
        if f.extract:
            _extract(target, f.extract, root, f.keep, log)
            os.remove(target)  # распакованное на месте; архив больше не нужен
    with open(os.path.join(root, READY + ".tmp"), "w", encoding="utf-8") as fh:
        json.dump({"version": spec.version, "files": {f.filename: f.sha256 for f in spec.files},
                   "ready_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, fh, ensure_ascii=False, indent=1)
    os.replace(os.path.join(root, READY + ".tmp"), os.path.join(root, READY))
    log(f"[+] набор {spec.title}: {root} ({time.monotonic() - started:.0f} с)")
    return root


def list_datasets() -> list[dict]:
    return [{"name": s.name, "title": s.title, "ready": is_ready(s.name), "size": s.size, "license": s.license,
             "purpose": s.purpose, "path": dataset_dir(s.name)} for s in REGISTRY.values()]
