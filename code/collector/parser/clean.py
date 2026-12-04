"""Пароль для опасной команды ``--clean-all`` и сброс датасета.

Пароль хранится в ``.env`` (или в окружении) как хеш + соль: сам секрет в файл
не пишется. Это локальная защита от случайного удаления, не банковский сейф.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import shutil
from getpass import getpass
from typing import Optional

from . import config
from .envfile import env_file_path, load_dotenv, upsert_env_value

CLEAN_PASSWORD_ENV = "PHOTO_PARSER_CLEAN_PASSWORD_HASH"
# формат значения: <salt_hex>$<sha256_hex>
_HASH_SEP = "$"


def _digest(password: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()


def hash_password(password: str, *, salt: Optional[str] = None) -> str:
    salt = salt or secrets.token_hex(16)
    return f"{salt}{_HASH_SEP}{_digest(password, salt)}"


def verify_password(password: str, stored: str) -> bool:
    if not stored or _HASH_SEP not in stored:
        return False
    salt, expected = stored.split(_HASH_SEP, 1)
    if not salt or not expected:
        return False
    return secrets.compare_digest(_digest(password, salt), expected)


def stored_password_hash() -> Optional[str]:
    load_dotenv()
    value = (os.environ.get(CLEAN_PASSWORD_ENV) or "").strip()
    return value or None


def set_clean_password(password: str, *, env_path: Optional[str] = None) -> str:
    """Записать новый хеш пароля в ``.env`` и в окружение текущего процесса."""
    if not password:
        raise ValueError("пароль не может быть пустым")
    path = env_path or env_file_path()
    hashed = hash_password(password)
    upsert_env_value(path, CLEAN_PASSWORD_ENV, hashed)
    os.environ[CLEAN_PASSWORD_ENV] = hashed
    return path


def prompt_new_password() -> str:
    first = getpass("Новый пароль для --clean-all: ")
    second = getpass("Повторите пароль: ")
    if first != second:
        raise ValueError("пароли не совпали")
    if not first:
        raise ValueError("пароль не может быть пустым")
    return first


def ensure_clean_password() -> None:
    """Если пароля нет — показать команду и по Enter сразу задать его."""
    if stored_password_hash() is not None:
        return
    print("[!] Пароль для --clean-all ещё не задан.")
    print("    python main.py --set-clean-password")
    try:
        input("Нажмите Enter, чтобы задать пароль сейчас (Ctrl+C — отмена): ")
    except (EOFError, KeyboardInterrupt) as e:
        raise PermissionError("отменено") from e
    path = set_clean_password(prompt_new_password())
    print(f"[+] Пароль для --clean-all сохранён (хеш) в {path}")


def prompt_and_check_password() -> None:
    """Спросить пароль; при отсутствии — предложить задать; при ошибке — ``PermissionError``."""
    ensure_clean_password()
    stored = stored_password_hash()
    if stored is None:
        raise PermissionError("пароль для --clean-all не задан")
    entered = getpass("Пароль для --clean-all: ")
    if not verify_password(entered, stored):
        raise PermissionError("неверный пароль")


def clean_all_dataset() -> list[str]:
    """Удалить обе SQLite (+ WAL), журналы и raw_all.

    Если на диске ещё лежат старые ``raw_run`` / ``sorted_by_categories``
    (парсер туда больше не пишет) — тоже снести.
    """
    removed: list[str] = []
    for db in (config.db_path(), config.analysis_db_path()):
        for path in (db, f"{db}-wal", f"{db}-shm"):
            if os.path.isfile(path) or os.path.islink(path):
                os.remove(path)
                removed.append(path)

    lock = config.dashboard_lock_path()
    if os.path.isfile(lock) or os.path.islink(lock):
        os.remove(lock)
        removed.append(lock)

    for log_path in (
        config.errors_log_path(),
        config.console_log_path(),
        config.activity_log_path(),
    ):
        if os.path.isfile(log_path) or os.path.islink(log_path):
            os.remove(log_path)
            removed.append(log_path)

    leftover = []
    for name in ("raw_run", "sorted_by_categories"):
        leftover.append(os.path.join(config.collector_dir(), name))
        leftover.append(os.path.join(config.data_root(), name))
    for directory in (config.raw_all_dir(), *leftover):
        if os.path.isdir(directory):
            shutil.rmtree(directory)
            removed.append(directory)
        elif os.path.isfile(directory) or os.path.islink(directory):
            os.remove(directory)
            removed.append(directory)
    return removed


def _dir_volume(path: str) -> tuple[int, int]:
    files = size = 0
    for base, _dirs, names in os.walk(path):
        for name in names:
            try:
                size += os.path.getsize(os.path.join(base, name))
            except OSError:
                continue
            files += 1
    return files, size


def clean_all_leftovers() -> list[tuple[str, str, int, int]]:
    """Что ``--clean-all`` сознательно не трогает: (путь, что это, файлов, байт).

    Карантин удаляется только командой ``scraper quarantine purge`` (решение владельца), папки для
    человека (``photos``) и видео — отдельные данные. Здесь их только перечисляем, чтобы после
    сброса было видно, где ещё лежат файлы.
    """
    from .analysis import config as analysis_config

    candidates = (
        (os.path.join(config.collector_dir(), "deleted"), "карантин (scraper quarantine purge)"),
        (config.orphans_dir(), "файлы без строк в БД (sweep)"),
        (os.path.join(config.collector_dir(), "videos"), "видео"),
        (analysis_config.photos_dir(), "папки для человека (photos)"),
    )
    out = []
    for path, what in candidates:
        if os.path.isdir(path):
            files, size = _dir_volume(path)
            if files:
                out.append((path, what, files, size))
    return out
