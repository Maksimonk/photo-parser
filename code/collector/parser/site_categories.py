"""Категории сайтов (D-099): 10 категорий владельца, метка у сайта и у ссылки.

Категории — из таблицы владельца «Категории сайтов» (``CATEGORIES``: номер, короткий код, имя,
описание). Метка хранится в базе сбора:

* ``site_categories`` — категория домена и откуда она: ``manual`` (вручную во вкладке «Категории»),
  ``link`` (метка у ссылки при постановке в сбор), ``rules`` (правило по адресу), ``model``
  (локальная модель, ``site_classifier.py``). Источник старше не перезаписывается младшим:
  manual > link > model > rules; ручная правка — всегда.
* ``link_labels`` — метка конкретной ссылки (как её поставили). Ссылка с меткой даёт категорию и
  своему домену, если у домена ещё нет ручной.
* ``site_titles`` — до ``MAX_TITLES`` заголовков страниц домена: по ним размечает модель.

Метка в строке со ссылкой — слово через пробел после адреса: ``https://ria.ru #3`` или
``https://ria.ru #news`` (номер, код или начало имени). Понимают все входы: «Собрать по ссылкам»,
``run``, ``add``, ``queue.txt``, бесконечный парсинг; в .xlsx — столбец категории в той же строке.
Категория у сайта, а не у фото: фото относится к категории домена своей страницы.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from . import clock, urls


@dataclass(frozen=True)
class Category:
    code: int
    slug: str
    name: str
    description: str
    aliases: tuple[str, ...] = ()
    hints: str = ""  # слова, по которым модель узнаёт категорию (site_classifier)


CATEGORIES: tuple[Category, ...] = (
    Category(1, "gov", "Государственные и муниципальные сайты",
             "Порталы министерств, ведомств, мэрий, пресс-служб, госреестры, базы госслужащих (Declarator).",
             ("гос", "госсайты", "государственные", "муниципальные"),
             "министерство, правительство, администрация города, ведомство, gov.ru, mos.ru, суд, полиция, налоговая"),
    Category(2, "edu", "Образование и наука",
             "Вузы, школы, колледжи, НИИ, кафедры, страницы преподавателей. Кроме видеолекций (5) и сайтов "
             "научных конференций (9).", ("образование", "наука", "вузы", "science"),
             "университет, институт, академия наук, школа, колледж, научная библиотека, журнал статей, кафедра"),
    Category(3, "news", "Новостные порталы, СМИ",
             "Федеральные и региональные СМИ, агрегаторы, деловые и лайфстайл-издания, глянец.",
             ("новости", "сми", "media"),
             "новости дня, газета, информационное агентство, региональные новости города, журнал, телеканал"),
    Category(4, "social", "Социальные сети, форумы и сайты знакомств, блоги",
             "Паблики, каналы, мессенджеры, LinkedIn, Хабр Карьера, вопросы-ответы и форумы (t-journal, Reddit, "
             "Pikabu), знакомства, личные страницы. Кроме видеохостингов (5).",
             ("соцсети", "форумы", "знакомства", "блоги", "forum", "blog"),
             "социальная сеть, мессенджер, форум, знакомства, блог, профиль пользователя"),
    Category(5, "video", "Видеохостинги и стриминговые платформы",
             "YouTube, Rutube, VK Видео, Twitch; сайты онлайн-курсов с записанными лекциями.",
             ("видео", "стриминг", "streaming"),
             "смотреть видео онлайн, канал, трансляции, видеолекции"),
    Category(6, "stock", "Фотостоки и портфолио креаторов",
             "Shutterstock, Unsplash, Pexels, фотоархивы, Behance, сайты фотографов и модельных агентств.",
             ("фотостоки", "фото", "портфолио", "photo"),
             "фотобанк, стоковые фото, фотограф, портфолио, модельное агентство"),
    Category(7, "biz", "Коммерция, услуги и корпоративные команды",
             "Магазины, страницы «Наша команда / Врачи», профили на Авито Услуги и Профи, производители.",
             ("коммерция", "услуги", "магазины", "shop", "business"),
             "интернет-магазин, производитель, компания, услуги, смартфоны и техника, бренд, каталог товаров"),
    Category(8, "culture", "Кино, музыка, театр и спорт",
             "Кинопоиск, IMDb, театры, лейблы, лиги и клубы.", ("кино", "музыка", "театр", "спорт", "sport"),
             "фильмы, сериалы, музыка, театр, футбол, хоккей, спортивный клуб, лига"),
    Category(9, "events", "Энциклопедии и массовые мероприятия",
             "Википедия / Викисклад, фотоотчёты марафонов, фестивалей, конференций, фонды, волонтёры, научные "
             "конференции. Кроме СМИ (3).", ("энциклопедии", "мероприятия", "wiki", "фестивали"),
             "википедия, энциклопедия, фестиваль, конференция, олимпиада, соревнования, марафон, фонд, волонтёры"),
    Category(10, "other", "Иные категории", "Архивы фото, нестандартные сайты, нишевые витрины.",
             ("иное", "иные", "другое", "прочее"),
             "документы, сервис, аналитика, хостинг, приложение, разное"),
)
BY_CODE = {c.code: c for c in CATEGORIES}
SOURCES = ("manual", "link", "model", "rules")
_RANK = {"manual": 4, "link": 3, "model": 2, "rules": 1}
SOURCE_LABELS = {"manual": "вручную", "link": "по метке ссылки", "model": "модель", "rules": "правило"}
MAX_TITLES = 8
MAX_TITLE_LEN = 200
# прежние категории вкладки (D-083, файл link_categories.json) → номера
LEGACY_IDS = {"news": 3, "gov": 1, "events": 9, "other": 10}
LEGACY_FILENAME = "link_categories.json"
LEGACY_META_KEY = "link_categories_imported"
DOUBT_BELOW = 0.6  # модель уверена меньше — «сомнительно» во вкладке (замер D-099: верные ~0,75, ошибки ~0,5)


def label(code: Optional[int]) -> str:
    cat = BY_CODE.get(int(code)) if code else None
    return f"{cat.code}. {cat.name}" if cat else ""


def _fold(text: str) -> str:
    return re.sub(r"[^0-9a-zа-я]+", " ", str(text or "").lower().replace("ё", "е")).strip()


def parse_label(token: Any) -> Optional[int]:
    """Номер (``3``, ``#3``, ``03``), код (``news``), синоним или начало имени (``новостные``) → номер."""
    text = str(token or "").strip().lstrip("#").strip()
    if not text:
        return None
    if re.fullmatch(r"\d{1,2}(?:\.0)?", text):
        code = int(float(text))
        return code if code in BY_CODE else None
    m = re.match(r"^(\d{1,2})[.)]\s", text)  # «3. Новостные порталы, СМИ» — как в таблице
    if m and int(m.group(1)) in BY_CODE:
        return int(m.group(1))
    folded = _fold(text)
    if not folded:
        return None
    for cat in CATEGORIES:
        if folded == cat.slug or folded in cat.aliases:
            return cat.code
    for cat in CATEGORIES:  # имя целиком или его начало (от 5 букв)
        name = _fold(cat.name)
        if folded == name or (len(folded) >= 5 and name.startswith(folded)):
            return cat.code
    return None


_TRAILING = re.compile(r"^(.*\S)\s+#(\S+)\s*$")


def split_label(line: str) -> tuple[str, Optional[int]]:
    """``"https://ria.ru #3"`` → (``"https://ria.ru"``, 3). Без метки — (строка, None).

    Метка — последнее слово с ``#`` через пробел: ``#`` внутри адреса (``/#/news``) — часть адреса."""
    text = str(line or "").strip()
    m = _TRAILING.match(text)
    if m:
        code = parse_label(m.group(2))
        if code is not None:
            return m.group(1).strip(), code
    return text, None


def with_label(url: str, code: Optional[int]) -> str:
    return f"{url} #{int(code)}" if code else url


# --- база ----------------------------------------------------------------------------------------


def domain_of(url: str) -> str:
    text = str(url or "").strip()
    if not text:
        return ""
    if "://" not in text:
        text = "https://" + text
    try:
        return urls.normalize_domain(text)
    except Exception:  # noqa: BLE001 — кривой адрес
        return ""


def _has_tables(db: Any) -> bool:
    return db.query_one("SELECT 1 AS x FROM sqlite_master WHERE type = 'table' AND name = 'site_categories'") is not None


def set_site(db: Any, domain: str, code: Optional[int], source: str, *, confidence: Optional[float] = None,
             reason: Optional[str] = None, model: Optional[str] = None) -> bool:
    """Категория домена. ``code=None`` с ``manual`` — снять. Младший источник старший не перезаписывает."""
    domain = domain_of(domain) if "/" in domain or ":" in domain else (domain or "").strip().lower()
    if not domain or source not in _RANK:
        return False
    row = db.query_one("SELECT category, source FROM site_categories WHERE domain = ?", (domain,))
    if row is not None and source != "manual" and _RANK.get(row["source"], 0) > _RANK[source]:
        return False
    if code is None:
        if source != "manual":
            return False
        db.execute("DELETE FROM site_categories WHERE domain = ?", (domain,))
        return row is not None
    if int(code) not in BY_CODE:
        raise ValueError(f"нет категории {code}")
    db.execute(
        "INSERT INTO site_categories (domain, category, source, confidence, reason, model, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(domain) DO UPDATE SET category = excluded.category, "
        "source = excluded.source, confidence = excluded.confidence, reason = excluded.reason, "
        "model = excluded.model, updated_at = excluded.updated_at",
        (domain, int(code), source, confidence, (reason or "")[:300] or None, model, clock.stamp()))
    return True


def set_link(db: Any, url: str, code: int, *, source: str = "link") -> bool:
    """Метка ссылки (как поставили) и категория её домена (если у домена нет ручной)."""
    try:
        stored = urls.stored_http_url(url if "://" in url else f"https://{url}")
    except Exception:  # noqa: BLE001
        return False
    key = urls.page_url_key(stored)
    domain = domain_of(stored)
    if not key or int(code) not in BY_CODE:
        return False
    db.execute(
        "INSERT INTO link_labels (url_key, url, domain, category, source, updated_at) VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(url_key) DO UPDATE SET url = excluded.url, category = excluded.category, "
        "source = excluded.source, updated_at = excluded.updated_at",
        (key, stored, domain, int(code), source, clock.stamp()))
    if domain:
        set_site(db, domain, int(code), "link", reason=f"метка ссылки {stored}"[:300])
    return True


def record_labels(db: Any, labelled: Iterable[tuple[str, Optional[int]]]) -> int:
    """Метки из строк ввода (адрес, номер) — одной транзакцией. Возвращает, сколько записано."""
    items = [(u, c) for u, c in labelled if c]
    if not items or not _has_tables(db):
        return 0
    n = 0
    with db.transaction():
        for url, code in items:
            n += bool(set_link(db, url, int(code)))
    return n


def split_lines(lines: Iterable[str], db: Any = None) -> list[str]:
    """Строки ввода → адреса без меток; метки (если есть ``db``) записываются."""
    out: list[str] = []
    labelled: list[tuple[str, Optional[int]]] = []
    for raw in lines:
        url, code = split_label(raw)
        out.append(url)
        if code:
            labelled.append((url, code))
    if db is not None and labelled:
        record_labels(db, labelled)
    return out


def note_title(db: Any, domain: str, title: Optional[str]) -> None:
    """Заголовок страницы домена — сигнал для модели (не больше ``MAX_TITLES`` на домен)."""
    text = " ".join(str(title or "").split())[:MAX_TITLE_LEN]
    if not domain or len(text) < 3:
        return
    try:
        row = db.query_one("SELECT COUNT(*) AS n FROM site_titles WHERE domain = ?", (domain,))
        if row is not None and int(row["n"]) >= MAX_TITLES:
            return
        db.execute("INSERT OR IGNORE INTO site_titles (domain, title, seen_at) VALUES (?, ?, ?)",
                   (domain, text, clock.stamp()))
    except sqlite3.Error:
        pass  # старая схема / занято — сигнал не обязателен


def titles_for(db: Any, domain: str) -> list[str]:
    rows = db.query_all("SELECT title FROM site_titles WHERE domain = ? ORDER BY seen_at LIMIT ?",
                        (domain, MAX_TITLES))
    out = [r["title"] for r in rows]
    if len(out) < MAX_TITLES:  # фото уже собраны раньше, чем появилась таблица: заголовки их страниц
        for r in db.query_all("SELECT DISTINCT page_title FROM images WHERE domain = ? AND page_title IS NOT NULL "
                              "LIMIT ?", (domain, MAX_TITLES * 3)):
            text = " ".join(str(r["page_title"] or "").split())[:MAX_TITLE_LEN]
            if text and text not in out:
                out.append(text)
            if len(out) >= MAX_TITLES:
                break
    return out


def sample_paths(db: Any, domain: str, limit: int = 6) -> list[str]:
    """Пути страниц домена (без хоста) — второй сигнал, когда заголовков нет."""
    out = []
    for r in db.query_all("SELECT url FROM links WHERE domain = ? ORDER BY depth, link_id LIMIT ?",
                          (domain, limit * 3)):
        path = re.sub(r"^https?://[^/]+", "", str(r["url"] or "")) or "/"
        if path not in out:
            out.append(path[:120])
        if len(out) >= limit:
            break
    return out


def category_of_url(db: Any, url: str) -> Optional[int]:
    """Метка ссылки, иначе категория её домена."""
    try:
        key = urls.page_url_key(urls.stored_http_url(url))
    except Exception:  # noqa: BLE001
        key = ""
    if key:
        row = db.query_one("SELECT category FROM link_labels WHERE url_key = ?", (key,))
        if row is not None:
            return int(row["category"])
    row = db.query_one("SELECT category FROM site_categories WHERE domain = ?", (domain_of(url),))
    return int(row["category"]) if row is not None else None


# --- правила по адресу ---------------------------------------------------------------------------

# (номер, регулярка по домену): первое совпадение — ответ. Только уверенные случаи: остальное — модели.
_RULES: tuple[tuple[int, re.Pattern[str]], ...] = (
    (5, re.compile(r"(^|\.)(youtube\.com|youtu\.be|rutube\.ru|vkvideo\.ru|twitch\.tv|vimeo\.com|"
                   r"coursera\.org|stepik\.org|ted\.com|plvideo\.ru|smotrim\.ru)$")),
    (4, re.compile(r"(^|\.)(vk\.com|vk\.ru|ok\.ru|t\.me|telegram\.org|facebook\.com|instagram\.com|linkedin\.com|"
                   r"x\.com|twitter\.com|reddit\.com|pikabu\.ru|livejournal\.com|tjournal\.ru|career\.habr\.com|"
                   r"habr\.com|vc\.ru|mamba\.ru|loveplanet\.ru|tinder\.com|badoo\.com|rusdate\.\w+|teletype\.in|"
                   r"tiktok\.com|pinterest\.com|ru\.pinterest\.com|threads\.net|otvet\.mail\.ru|quora\.com)$")),
    (9, re.compile(r"(^|\.)(wikipedia\.org|wikimedia\.org|wikidata\.org|ruwiki\.ru|wiki\.[\w.-]+|[\w-]*wiki\.\w+|"
                   r"timepad\.ru|russiarunning\.com|marathon[\w-]*\.\w+|[\w-]*fest[\w-]*\.\w+)$")),
    (6, re.compile(r"(^|\.)(shutterstock\.com|unsplash\.com|pexels\.com|behance\.net|flickr\.com|depositphotos\.com|"
                   r"istockphoto\.com|gettyimages\.\w+|lori\.ru|pressfoto\.ru|freepik\.com|500px\.com|pixabay\.com|"
                   r"dreamstime\.com|alamy\.com|foto\.mos\.ru|photo[\w-]*\.\w+|[\w-]*foto[\w-]*\.\w+)$")),
    (8, re.compile(r"(^|\.)(kinopoisk\.ru|imdb\.com|kino-teatr\.ru|ivi\.ru|okko\.tv|kion\.ru|uefa\.com|fifa\.com|"
                   r"khl\.ru|premierliga\.ru|sports\.ru|championat\.com|bolshoi\.ru|mariinsky\.ru|"
                   r"[\w-]*theat(?:er|re)[\w-]*\.\w+|[\w-]*teatr[\w-]*\.\w+)$")),
    (7, re.compile(r"(^|\.)(avito\.ru|profi\.ru|ozon\.ru|wildberries\.ru|market\.yandex\.ru|youdo\.com|"
                   r"prodoctorov\.ru|napopravku\.ru|docdoc\.ru|hh\.ru|superjob\.ru)$")),
    (1, re.compile(r"(^|\.)(gov|mil|gouv|gob|govt)(\.[a-z]{2,3})?$|(^|\.)(gosuslugi\.ru|kremlin\.ru|duma\.gov\.ru|"
                   r"government\.ru|declarator\.org|mos\.ru|mid\.ru|minfin\.ru|nalog\.ru|"
                   r"[\w-]*(admin|adm)[\w-]*\.ru)$")),  # gorod, region — так зовутся и городские СМИ
    (2, re.compile(r"(^|\.)(edu|ac\.[a-z]{2}|edu\.[a-z]{2})$|(^|\.)(msu\.ru|spbu\.ru|hse\.ru|mipt\.ru|bmstu\.ru|"
                   r"urfu\.ru|itmo\.ru|ras\.ru|nsu\.ru|kpfu\.ru|tsu\.ru|misis\.ru|mephi\.ru|ranepa\.ru|"
                   r"[\w-]*(univer|universit|institut|academy|akadem|school|shkola|college|kolledzh|gymnas|"
                   r"gimnaz|lyceum|licei)[\w-]*\.\w+)$")),
    (3, re.compile(r"(^|\.)(ria\.ru|tass\.ru|lenta\.ru|rbc\.ru|kommersant\.ru|iz\.ru|izvestia\.ru|interfax\.ru|"
                   r"vedomosti\.ru|gazeta\.ru|fontanka\.ru|meduza\.io|bbc\.\w+|cnn\.com|reuters\.com|apnews\.com|"
                   r"nytimes\.com|theguardian\.com|vesti\.ru|1tv\.ru|ntv\.ru|tvzvezda\.ru|life\.ru|mk\.ru|aif\.ru|"
                   r"kp\.ru|rg\.ru|tvrain\.tv|forbes\.ru|snob\.ru|cosmo\.ru|elle\.ru|vogue\.ru|iphones\.ru|"
                   r"[\w-]*(news|novost|bloknot|gazeta|vesti|smi|times|daily)[\w-]*\.\w+)$")),
)


def suggest(domain: str) -> Optional[int]:
    """Категория по адресу домена (уверенные правила) или None."""
    d = (domain or "").lower().strip(".")
    if d.startswith("www."):
        d = d[4:]
    for code, pattern in _RULES:
        if pattern.search(d):
            return code
    return None


# --- обзор и прежняя вкладка ---------------------------------------------------------------------


def known_domains(db: Any) -> list[str]:
    rows = db.query_all("SELECT DISTINCT domain FROM links WHERE domain IS NOT NULL AND domain != '' "
                        "UNION SELECT domain FROM site_categories")
    return sorted({str(r["domain"]) for r in rows if r["domain"]})


def apply_rules(db: Any, *, domains: Optional[Iterable[str]] = None) -> int:
    """Домены без категории, для которых есть уверенное правило, — категория ``rules``."""
    have = {r["domain"] for r in db.query_all("SELECT domain FROM site_categories")}
    n = 0
    with db.transaction():
        for domain in (domains if domains is not None else known_domains(db)):
            if domain in have:
                continue
            code = suggest(domain)
            if code is not None and set_site(db, domain, code, "rules", confidence=None, reason="по адресу"):
                n += 1
    return n


def import_legacy(db: Any, path: Optional[str] = None) -> int:
    """Списки прежней вкладки (D-083, ``link_categories.json``) → ручные категории доменов, один раз.

    Файл не трогается; что перенесено, отмечается в ``collector_meta``. Категория со своим именем — по
    имени (``parse_label``), не узналась — «Иные» с именем в пояснении."""
    from . import config

    file = path or os.path.join(config.database_dir(), LEGACY_FILENAME)
    try:
        if db.query_one("SELECT value FROM collector_meta WHERE key = ?", (LEGACY_META_KEY,)) is not None:
            return 0
    except sqlite3.Error:
        return 0
    n = 0
    try:
        with open(file, encoding="utf-8") as fh:
            items = json.load(fh).get("categories") or []
    except (OSError, ValueError, AttributeError):
        items = []
    with db.transaction():
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            code = LEGACY_IDS.get(str(item.get("id") or "")) or parse_label(name) or 10
            for line in item.get("urls") or []:
                line = str(line or "").strip()
                if not line or line.startswith("#"):
                    continue
                domain = domain_of(line)
                if domain and set_site(db, domain, code, "manual", reason=f"вкладка «{name}» (D-083)"[:300]):
                    n += 1
        db.execute("INSERT OR REPLACE INTO collector_meta (key, value) VALUES (?, ?)",
                   (LEGACY_META_KEY, f"{clock.stamp()}; доменов {n}"))
    return n


def view(db: Any, *, category: Optional[str] = None, query: str = "", limit: int = 1000) -> dict[str, Any]:
    """Сводка для вкладки: категории со счётчиками и сайты (фильтр: номер, ``none``, ``doubt``, ``all``;
    ``query`` — часть домена)."""
    counts: dict[str, dict[str, int]] = {}
    for r in db.query_all("SELECT domain, SUM(status = 'parsed') AS pages, COUNT(*) AS links FROM links "
                          "WHERE domain IS NOT NULL GROUP BY domain"):
        counts[r["domain"]] = {"pages": int(r["pages"] or 0), "links": int(r["links"] or 0), "images": 0}
    for r in db.query_all("SELECT domain, COUNT(*) AS n FROM images WHERE download_status IN ('downloaded', "
                          "'duplicate') AND domain IS NOT NULL GROUP BY domain"):
        counts.setdefault(r["domain"], {"pages": 0, "links": 0, "images": 0})["images"] = int(r["n"])
    cats = {r["domain"]: dict(r) for r in db.query_all("SELECT * FROM site_categories")}
    stats = {c.code: {"domains": 0, "pages": 0, "images": 0} for c in CATEGORIES}
    sites = []
    for domain in sorted(set(counts) | set(cats)):
        c = counts.get(domain, {"pages": 0, "links": 0, "images": 0})
        row = cats.get(domain)
        code = int(row["category"]) if row else None
        if code in stats:
            stats[code]["domains"] += 1
            stats[code]["pages"] += c["pages"]
            stats[code]["images"] += c["images"]
        sites.append({"domain": domain, **c, "category": code, "source": row["source"] if row else None,
                      "confidence": row["confidence"] if row else None, "reason": row["reason"] if row else None,
                      "suggest": None if row else suggest(domain)})
    doubt = [s for s in sites if s["source"] == "model" and (s["confidence"] or 0) < DOUBT_BELOW]
    pick = sites
    if category == "none":
        pick = [s for s in sites if s["category"] is None]
    elif category == "doubt":
        pick = doubt
    elif category and category.isdigit():
        pick = [s for s in sites if s["category"] == int(category)]
    needle = (query or "").strip().lower()
    if needle:
        pick = [s for s in pick if needle in s["domain"]]
    pick = sorted(pick, key=lambda s: (-s["images"], -s["pages"], s["domain"]))
    labels = db.query_one("SELECT COUNT(*) AS n FROM link_labels")
    return {
        "categories": [{"code": c.code, "slug": c.slug, "name": c.name, "description": c.description,
                        "stats": stats[c.code]} for c in CATEGORIES],
        "sites": pick[:limit], "shown": min(len(pick), limit), "matched": len(pick), "total": len(sites),
        "unlabelled": sum(1 for s in sites if s["category"] is None), "doubtful": len(doubt),
        "suggested": sum(1 for s in sites if s["suggest"] is not None),
        "link_labels": int(labels["n"]) if labels else 0, "sources": SOURCE_LABELS,
    }

