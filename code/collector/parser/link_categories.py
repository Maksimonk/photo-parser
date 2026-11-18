"""Ссылки по категориям (D-083): новостные сайты, госсайты, мероприятия… — вкладка в «Управлении».

Категория — имя и список ссылок или доменов (по одной на строку). Список хранится в
``<data>/database/link_categories.json`` (атомарная запись, копия прежнего — ``.bak``). Из вкладки
категорию можно сразу собрать («Собрать по ссылкам») или поставить на бесконечный парсинг.

Сводка по категории — из базы сбора, только чтение: сколько её доменов уже в базе, страниц
разобрано, картинок собрано. Домены базы без категории — с подсказкой по адресу (``.gov``,
``news``, ``afisha``…): разложить их можно одной кнопкой. Подсказка — правила по адресу, без LLM.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from typing import Any, Iterable, Optional

from . import config, urls

FILENAME = "link_categories.json"
MAX_CATEGORIES = 100
MAX_URLS_PER_CATEGORY = 20_000
MAX_NAME = 80

# категории по умолчанию (пустые): владелец назвал новости, gov и мероприятия
DEFAULTS = (("news", "Новостные сайты"), ("gov", "Госсайты (gov)"), ("events", "Сайты мероприятий"),
            ("other", "Другое"))

# подсказка категории по домену: (id категории, регулярка по домену). Первое совпадение — ответ
_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gov", re.compile(r"(^|\.)(gov|mil|gouv|gob|govt|gosuslugi)(\.|$)|(^|\.)(kremlin|duma|government|"
                       r"mos|mid|minfin|admin|adm|gorod|region|oblast)\.|\.gov\.[a-z]{2,3}$|\.gov$")),
    ("news", re.compile(r"news|novost|ria\.|tass\.|lenta\.|rbc\.|kommersant|izvestia|interfax|vedomosti|"
                        r"gazeta|fontanka|meduza|bbc\.|cnn\.|reuters|apnews|nytimes|guardian|times|daily|"
                        r"press|media|smi|vesti|1tv\.|ntv\.|tvzvezda|life\.ru|mk\.ru|aif\.ru|kp\.ru")),
    ("events", re.compile(r"event|afisha|fest|expo|conf|forum|concert|ticket|timepad|kassir|party|"
                          r"meetup|summit|award|premia|premiya|ceremony")),
)


def path() -> str:
    return os.path.join(config.database_dir(), FILENAME)


def suggest(domain: str) -> Optional[str]:
    """Категория по адресу домена (gov / news / events) или None."""
    d = (domain or "").lower()
    for cat, pattern in _HINTS:
        if pattern.search(d):
            return cat
    return None


def _clean_lines(lines: Iterable[str]) -> list[str]:
    out, seen = [], set()
    for raw in lines:
        line = str(raw or "").strip()
        if not line or line.startswith("#"):
            continue
        key = line.lower().rstrip("/")
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out


def _slug(name: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "cat"
    slug, n = base, 2
    while slug in taken:
        slug, n = f"{base}-{n}", n + 1
    return slug


def normalize(categories: Any) -> list[dict[str, Any]]:
    """Проверить и привести список категорий из запроса; ValueError — понятным текстом."""
    if not isinstance(categories, list):
        raise ValueError("ожидался список категорий")
    if len(categories) > MAX_CATEGORIES:
        raise ValueError(f"категорий больше {MAX_CATEGORIES}")
    out: list[dict[str, Any]] = []
    taken: set[str] = set()
    names: set[str] = set()
    for item in categories:
        if not isinstance(item, dict):
            raise ValueError("категория — объект {name, urls}")
        name = str(item.get("name") or "").strip()[:MAX_NAME]
        if not name:
            raise ValueError("у категории нет имени")
        if name.lower() in names:
            raise ValueError(f"категория «{name}» уже есть")
        names.add(name.lower())
        raw = item.get("urls") or []
        lines = raw.splitlines() if isinstance(raw, str) else list(raw)
        cleaned = _clean_lines(lines)
        if len(cleaned) > MAX_URLS_PER_CATEGORY:
            raise ValueError(f"в «{name}» больше {MAX_URLS_PER_CATEGORY} ссылок")
        cid = str(item.get("id") or "").strip()
        if not re.fullmatch(r"[a-z0-9-]{1,40}", cid) or cid in taken:
            cid = _slug(name, taken)
        taken.add(cid)
        out.append({"id": cid, "name": name, "urls": cleaned})
    return out


def load(file: Optional[str] = None) -> list[dict[str, Any]]:
    file = file or path()
    try:
        with open(file, encoding="utf-8") as fh:
            return normalize(json.load(fh).get("categories") or [])
    except FileNotFoundError:
        return [{"id": cid, "name": name, "urls": []} for cid, name in DEFAULTS]
    except (OSError, ValueError, AttributeError):
        return [{"id": cid, "name": name, "urls": []} for cid, name in DEFAULTS]


def save(categories: Any, file: Optional[str] = None) -> list[dict[str, Any]]:
    cats = normalize(categories)
    file = file or path()
    os.makedirs(os.path.dirname(file), exist_ok=True)
    if os.path.isfile(file):
        shutil.copyfile(file, file + ".bak")  # прежний список — рядом: правка не теряет его
    tmp = file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"categories": cats}, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, file)
    return cats


def domain_of(line: str) -> str:
    text = line.strip()
    if "://" not in text:
        text = "https://" + text
    return urls.normalize_domain(text)


def _db_counts(db_file: str) -> dict[str, dict[str, int]]:
    """Домен → страниц разобрано, картинок собрано (база сбора, только чтение)."""
    if not db_file or not os.path.isfile(db_file):
        return {}
    out: dict[str, dict[str, int]] = {}
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=5)
    try:
        for domain, pages in conn.execute(
                "SELECT domain, COUNT(*) FROM links WHERE status = 'parsed' AND domain IS NOT NULL GROUP BY domain"):
            out.setdefault(urls.normalize_domain("https://" + str(domain)), {"pages": 0, "images": 0})["pages"] += pages
        for domain, n in conn.execute(
                "SELECT domain, COUNT(*) FROM images WHERE download_status IN ('downloaded', 'duplicate') "
                "AND domain IS NOT NULL GROUP BY domain"):
            out.setdefault(urls.normalize_domain("https://" + str(domain)), {"pages": 0, "images": 0})["images"] += n
    except sqlite3.Error:
        return out
    finally:
        conn.close()
    return out


def view(file: Optional[str] = None, db_file: Optional[str] = None, *, limit: Optional[int] = 500) -> dict[str, Any]:
    """Категории со сводкой и домены базы без категории — с подсказкой."""
    cats = load(file)
    counts = _db_counts(db_file if db_file is not None else config.db_path())
    assigned: set[str] = set()
    for cat in cats:
        domains = {domain_of(u) for u in cat["urls"]} - {""}
        assigned |= domains
        known = [counts[d] for d in domains if d in counts]
        cat["stats"] = {"domains": len(domains), "in_db": len(known),
                        "pages": sum(c["pages"] for c in known), "images": sum(c["images"] for c in known)}
    ids = {c["id"] for c in cats}
    loose = sorted(((d, c) for d, c in counts.items() if d and d not in assigned),
                   key=lambda x: (-x[1]["images"], x[0]))
    unassigned = [{"domain": d, **c, "suggest": s if (s := suggest(d)) in ids else None} for d, c in loose[:limit]]
    return {"categories": cats, "unassigned": unassigned, "unassigned_total": len(loose), "path": file or path()}


def assign_suggested(file: Optional[str] = None, db_file: Optional[str] = None) -> dict[str, Any]:
    """Разложить домены базы без категории по подсказке (только те, для кого она есть)."""
    data = view(file, db_file, limit=None)
    by_id = {c["id"]: c for c in data["categories"]}
    moved = 0
    for row in data["unassigned"]:
        cat = by_id.get(row["suggest"] or "")
        if cat is not None:
            cat["urls"].append(row["domain"])
            moved += 1
    if moved:
        save([{"id": c["id"], "name": c["name"], "urls": c["urls"]} for c in data["categories"]], file)
    return {"moved": moved}
