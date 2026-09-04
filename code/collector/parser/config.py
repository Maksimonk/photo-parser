"""Project paths and DB location.

Ничего не зашито жёстко: каждый путь можно переопределить переменной окружения
(или ключом в ``.env``, который ``main.py`` подгружает при старте).

    PHOTO_PARSER_DATA_DIR   корень ``data/`` (по умолчанию ./data)
    PHOTO_PARSER_DB         файл SQLite (по умолчанию <data>/database/database.sqlite)
    PHOTO_PARSER_RAW_ALL    накопительная папка (по умолчанию <data>/collector/raw_all)
    PHOTO_PARSER_RUNS       папка прогонов (по умолчанию <data>/collector/raw_run)
    PHOTO_PARSER_ENV        путь к .env (по умолчанию ./.env)
    PHOTO_PARSER_CLEAN_PASSWORD_HASH  хеш пароля для --clean-all
    PHOTO_PARSER_SETTINGS   JSON настроек меню (по умолчанию <data>/database/settings.json)
    PHOTO_PARSER_BLOCKLIST  каталог списков запретов (по умолчанию <data>/database/block)
    PHOTO_PARSER_CAPTCHA    доп. селекторы капчи (по умолчанию <data>/captcha; папка не создаётся сама)

Пути возвращают функции, а не константы: тесты и CLI меняют окружение на ходу.
"""

from __future__ import annotations

import os
import shutil

PARSER_VERSION = "0.3.0"

DEFAULT_DATA_DIR = "data"
COLLECTOR_DIRNAME = "collector"
DATABASE_DIRNAME = "database"
RAW_ALL_DIRNAME = "raw_all"
RUNS_DIRNAME = "raw_run"
SORTED_DIRNAME = "sorted_by_categories"
DB_FILENAME = "database.sqlite"
SETTINGS_FILENAME = "settings.json"
BLOCK_DIRNAME = "block"
CAPTCHA_DIRNAME = "captcha"


def data_root() -> str:
    """``data/``: collector (фото) и database (sqlite / json / block)."""
    return os.environ.get("PHOTO_PARSER_DATA_DIR") or DEFAULT_DATA_DIR


def collector_dir() -> str:
    return os.path.join(data_root(), COLLECTOR_DIRNAME)


def database_dir() -> str:
    return os.path.join(data_root(), DATABASE_DIRNAME)


def data_dir() -> str:
    """Корень датасета: относительные ``images.path`` считаются от ``data/``.

    В БД пишется ``collector/raw_all/0001.jpg``.
    """
    return data_root()


def raw_all_dir() -> str:
    return os.environ.get("PHOTO_PARSER_RAW_ALL") or os.path.join(
        collector_dir(), RAW_ALL_DIRNAME
    )


def runs_dir() -> str:
    return os.environ.get("PHOTO_PARSER_RUNS") or os.path.join(
        collector_dir(), RUNS_DIRNAME
    )


def sorted_dir() -> str:
    return os.path.join(collector_dir(), SORTED_DIRNAME)


def db_path() -> str:
    return os.environ.get("PHOTO_PARSER_DB") or os.path.join(
        database_dir(), DB_FILENAME
    )


def settings_file() -> str:
    return os.environ.get("PHOTO_PARSER_SETTINGS") or os.path.join(
        database_dir(), SETTINGS_FILENAME
    )


def blocklist_path() -> str:
    return os.environ.get("PHOTO_PARSER_BLOCKLIST") or os.path.join(
        database_dir(), BLOCK_DIRNAME
    )


def captcha_dir() -> str:
    """Опциональные CSS капчи. Каталог не создаём: встроенных селекторов достаточно."""
    return os.environ.get("PHOTO_PARSER_CAPTCHA") or os.path.join(
        data_root(), CAPTCHA_DIRNAME
    )


def ensure_data_layout() -> None:
    """Создать пустые каталоги новой раскладки и перенести старые пути, если они ещё на месте."""
    migrate_legacy_layout()
    for directory in (
        raw_all_dir(),
        runs_dir(),
        sorted_dir(),
        database_dir(),
        blocklist_path() if not os.path.isfile(blocklist_path()) else database_dir(),
    ):
        if directory.endswith(".json") or os.path.isfile(directory):
            continue
        os.makedirs(directory, exist_ok=True)


def migrate_legacy_layout() -> None:
    """data/raw_all → data/collector/raw_all и т.п. Существующее не затираем."""
    root = data_root()
    moves = (
        (os.path.join(root, RAW_ALL_DIRNAME), raw_all_dir()),
        (os.path.join(root, RUNS_DIRNAME), runs_dir()),
        (os.path.join(root, DB_FILENAME), db_path()),
        (os.path.join(root, SETTINGS_FILENAME), settings_file()),
        (os.path.join(root, BLOCK_DIRNAME), blocklist_path()),
    )
    for src, dst in moves:
        if not src or not dst:
            continue
        if os.path.abspath(src) == os.path.abspath(dst):
            continue
        if not os.path.exists(src) or os.path.exists(dst):
            continue
        parent = os.path.dirname(os.path.abspath(dst))
        if parent:
            os.makedirs(parent, exist_ok=True)
        shutil.move(src, dst)

    # раньше ошибочно клали пустой captcha внутрь database/
    misplaced = os.path.join(database_dir(), CAPTCHA_DIRNAME)
    if os.path.isdir(misplaced):
        names = os.listdir(misplaced)
        if not names:
            os.rmdir(misplaced)
        elif not os.path.exists(captcha_dir()):
            shutil.move(misplaced, captcha_dir())


def relative_to_dataset(path: str) -> str:
    """Путь для колонки images.path — относительный от корня датасета картинок.

    Абсолютные пути ломают переносимость датасета между машинами, поэтому
    храним `collector/raw_all/00000000000000000001.jpg`, а не абсолютный путь.
    """
    try:
        return os.path.relpath(os.path.abspath(path), os.path.abspath(data_dir()))
    except ValueError:  # другой диск на Windows — оставляем как есть
        return path
