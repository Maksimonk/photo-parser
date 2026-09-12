"""Чтение и запись ``data/database/block/*.txt`` (и старых JSON/каталогов)."""

from __future__ import annotations

import json
import os
import shutil
from typing import Optional

from .. import config, urls
from ..errors import report
from .lists import (
    Blocklist,
    normalize_listed_domain,
    normalize_listed_pattern,
    normalize_listed_url,
    sorted_blocklist_items,
)

LIST_FILES = ("domains", "urls", "patterns")

_FILE_HEADERS = {
    "domains": (
        "# Запрещённые домены — один на строку.\n"
        "# www не нужен: example.com и www.example.com — одно и то же.\n"
        "# Поддомены входят сами: youtube.com закрывает music.youtube.com.\n"
        "# Пустые строки и комментарии (# …) пропускаются.\n"
        "\n"
    ),
    "urls": (
        "# Запрещённые ссылки — один URL на строку.\n"
        "# http/https и слэш в конце не важны: это одна страница.\n"
        "# Пустые строки и комментарии (# …) пропускаются.\n"
        "\n"
    ),
    "patterns": (
        "# Запрещённые шаблоны — регулярные выражения Python, один на строку.\n"
        "# Регистр не важен. Ищутся в URL, в ключе страницы и в домене.\n"
        "# Частичное совпадение; якоря: ^ и $. Пример: /(login|cart)(/|$)\n"
        "# Пустые строки и комментарии (# …) пропускаются.\n"
        "\n"
    ),
}


def blocklist_path() -> str:
    """Каталог списков запретов (или явный JSON, если так задан путь)."""
    return config.blocklist_path()


def _legacy_json_path() -> str:
    return os.path.join(config.data_root(), "blocklist.json")


def _legacy_txt_dir() -> str:
    return os.path.join(config.data_root(), "blocklist")


def _has_list_files(directory: str) -> bool:
    return any(
        os.path.isfile(os.path.join(directory, f"{name}.txt")) for name in LIST_FILES
    )


def _read_list_file(path: str) -> list[str]:
    if not os.path.isfile(path):
        return []
    items: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            items.append(stripped)
    return items


def _write_list_file(path: str, kind: str, items: list[str]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    body = "".join(f"{item}\n" for item in items)
    with open(path, "w", encoding="utf-8") as f:
        f.write(_FILE_HEADERS[kind])
        f.write(body)


def _load_json(path: str) -> Blocklist:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        return Blocklist()
    domains: list[str] = []
    seen_d: set[str] = set()
    for item in raw.get("domains") or []:
        domain = normalize_listed_domain(str(item))
        if domain and domain not in seen_d:
            domains.append(domain)
            seen_d.add(domain)
    url_items: list[str] = []
    seen_u: set[str] = set()
    for item in raw.get("urls") or []:
        url = normalize_listed_url(str(item))
        key = urls.page_url_key(url) if url else ""
        if url and key and key not in seen_u:
            url_items.append(url)
            seen_u.add(key)
    patterns: list[str] = []
    seen_p: set[str] = set()
    for item in raw.get("patterns") or []:
        try:
            pattern = normalize_listed_pattern(str(item))
        except ValueError:
            report("blocklist_pattern", path, f"пропуск некорректного шаблона: {item}")
            continue
        if pattern and pattern not in seen_p:
            patterns.append(pattern)
            seen_p.add(pattern)
    return Blocklist(domains=domains, urls=url_items, patterns=patterns)


def _normalize_loaded_lines(kind: str, lines: list[str], *, source: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        try:
            if kind == "domains":
                item = normalize_listed_domain(line)
                key = item
            elif kind == "urls":
                item = normalize_listed_url(line)
                key = urls.page_url_key(item) if item else ""
            else:
                item = normalize_listed_pattern(line)
                key = item
        except ValueError as e:
            report("blocklist_pattern", source, str(e))
            continue
        if item and key and key not in seen:
            out.append(item)
            seen.add(key)
    return out


def _load_dir(directory: str) -> Blocklist:
    domains = _normalize_loaded_lines(
        "domains",
        _read_list_file(os.path.join(directory, "domains.txt")),
        source="domains.txt",
    )
    url_items = _normalize_loaded_lines(
        "urls",
        _read_list_file(os.path.join(directory, "urls.txt")),
        source="urls.txt",
    )
    patterns = _normalize_loaded_lines(
        "patterns",
        _read_list_file(os.path.join(directory, "patterns.txt")),
        source="patterns.txt",
    )
    return Blocklist(domains=domains, urls=url_items, patterns=patterns)


def load_blocklist(path: Optional[str] = None) -> Blocklist:
    target = path or blocklist_path()
    if os.path.isfile(target):
        return _load_json(target)
    if os.path.isdir(target) and _has_list_files(target):
        return _load_dir(target)
    if path is None:
        old_dir = _legacy_txt_dir()
        if os.path.abspath(old_dir) != os.path.abspath(target) and _has_list_files(old_dir):
            return _load_dir(old_dir)
        legacy = _legacy_json_path()
        if os.path.isfile(legacy):
            return _load_json(legacy)
    return Blocklist()


def save_blocklist(blocklist: Blocklist, path: Optional[str] = None) -> str:
    directory = path or blocklist_path()
    if os.path.isfile(directory) or directory.endswith(".json"):
        payload = {
            "domains": sorted_blocklist_items(blocklist.domains),
            "urls": sorted_blocklist_items(blocklist.urls),
            "patterns": sorted_blocklist_items(blocklist.patterns),
        }
        parent = os.path.dirname(os.path.abspath(directory))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(directory, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        return directory
    os.makedirs(directory, exist_ok=True)
    _write_list_file(
        os.path.join(directory, "domains.txt"),
        "domains",
        sorted_blocklist_items(blocklist.domains),
    )
    _write_list_file(
        os.path.join(directory, "urls.txt"),
        "urls",
        sorted_blocklist_items(blocklist.urls),
    )
    _write_list_file(
        os.path.join(directory, "patterns.txt"),
        "patterns",
        sorted_blocklist_items(blocklist.patterns),
    )
    return directory


def ensure_blocklist_file(path: Optional[str] = None) -> str:
    """Создать каталог и шаблоны файлов, если их ещё нет."""
    directory = path or blocklist_path()
    if os.path.isfile(directory):
        return directory
    os.makedirs(directory, exist_ok=True)
    if _has_list_files(directory):
        return directory
    old_dir = _legacy_txt_dir()
    if os.path.abspath(old_dir) != os.path.abspath(directory) and _has_list_files(old_dir):
        for name in LIST_FILES:
            src = os.path.join(old_dir, f"{name}.txt")
            dst = os.path.join(directory, f"{name}.txt")
            if os.path.isfile(src) and not os.path.isfile(dst):
                shutil.copy2(src, dst)
        return directory
    legacy = _legacy_json_path()
    if os.path.isfile(legacy):
        save_blocklist(_load_json(legacy), directory)
        return directory
    for name in LIST_FILES:
        file_path = os.path.join(directory, f"{name}.txt")
        if not os.path.isfile(file_path):
            _write_list_file(file_path, name, [])
    return directory
