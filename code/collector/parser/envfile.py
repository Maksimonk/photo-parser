"""Минимальная работа с ``.env`` без внешних зависимостей.

Значения из файла подставляются в ``os.environ`` только если ключ ещё не задан
в окружении: так можно переопределить пароль/пути на один запуск.
"""

from __future__ import annotations

import os
import re
from typing import Optional

_LINE = re.compile(
    r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$"
)


def env_file_path() -> str:
    return os.environ.get("PHOTO_PARSER_ENV") or os.path.join(os.getcwd(), ".env")


def load_dotenv(path: Optional[str] = None) -> str:
    """Прочитать ``.env`` и дописать недостающие ключи в окружение. Возвращает путь."""
    path = path or env_file_path()
    if not os.path.isfile(path):
        return path
    for key, value in read_env_file(path).items():
        os.environ.setdefault(key, value)
    return path


def read_env_file(path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            match = _LINE.match(line)
            if not match:
                continue
            key, value = match.group(1), match.group(2).strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key] = value
    return values


def upsert_env_value(path: str, key: str, value: str) -> None:
    """Создать или обновить одну переменную, остальные строки файла сохранить."""
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)

    lines: list[str] = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()

    assignment = f"{key}={value}\n"
    replaced = False
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        match = _LINE.match(stripped) if stripped and not stripped.startswith("#") else None
        if match and match.group(1) == key:
            out.append(assignment)
            replaced = True
        else:
            out.append(line if line.endswith("\n") else line + "\n")
    if not replaced:
        if out and not out[-1].endswith("\n"):
            out[-1] += "\n"
        out.append(assignment)

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(out)
