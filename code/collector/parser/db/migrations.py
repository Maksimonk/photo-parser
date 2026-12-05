"""Миграции схемы: только вперёд, учёт в ``schema_migrations``.

История до 2026-10-11 (001–012, переход со старых баз) свёрнута в одну начальную
схему: старых баз больше нет. Новое изменение схемы — новая ``Migration`` в конце
``MIGRATIONS`` (``002_…``), никогда не правка ``001``. База со старой цепочкой
(имена миграций не совпадают) не мигрируется — ``SchemaHistoryMismatch``.

Время: ``*_at TEXT`` — метки ``clock.stamp()`` для людей и дашборда;
``REAL`` — epoch-секунды для машинной логики (аренды, повторы, темп доменов).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from ..clock import stamp
from .connection import Database, DatabaseError


class SchemaTooNew(DatabaseError):
    """База создана более новой версией парсера — старый код её не трогает."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    statements: tuple[str, ...] = ()
    # для перестройки таблицы: нужен свой контроль над PRAGMA и транзакцией
    run: Optional[Callable[[Database], None]] = field(default=None, compare=False)
    # True: run() и запись в schema_migrations — одна транзакция (kill посередине
    # не оставит применённую, но не записанную миграцию)
    atomic: bool = False


class SchemaHistoryMismatch(RuntimeError):
    """В базе записаны миграции, которых этот код не знает (другая цепочка)."""


# --- 001: начальная схема ---------------------------------------------------

# Прогоны сбора. pid/host/heartbeat_at — владелец (сверка «зависших» после kill -9).
_RUNS = """
CREATE TABLE runs (
    run_id              INTEGER PRIMARY KEY,
    status              TEXT    NOT NULL DEFAULT 'running',
    url                 TEXT,
    all_dir             TEXT,
    parser_version      TEXT,
    started_at          TEXT    NOT NULL,
    finished_at         TEXT,
    saved               INTEGER NOT NULL DEFAULT 0,
    skipped_duplicates  INTEGER NOT NULL DEFAULT 0,
    skipped_empty       INTEGER NOT NULL DEFAULT 0,
    capture_errors      INTEGER NOT NULL DEFAULT 0,
    metadata_json       TEXT,
    pid                 INTEGER,
    host                TEXT,
    heartbeat_at        REAL,
    stop_reason         TEXT,
    config_json         TEXT,
    stats_json          TEXT
)
"""

# URL из списков запретов, которые пытались открыть.
_BLOCKED_ATTEMPTS = """
CREATE TABLE blocked_attempts (
    attempt_id       INTEGER PRIMARY KEY,
    run_id           INTEGER REFERENCES runs(run_id) ON DELETE SET NULL,
    url              TEXT    NOT NULL,
    url_key          TEXT    NOT NULL,
    domain           TEXT,
    by_domain        INTEGER NOT NULL DEFAULT 0,
    by_url           INTEGER NOT NULL DEFAULT 0,
    by_pattern       INTEGER NOT NULL DEFAULT 0,
    matched_pattern  TEXT,
    matched_lines    TEXT,
    parsed_anyway    INTEGER NOT NULL DEFAULT 0,
    attempted_at     TEXT    NOT NULL
)
"""

# Картинка = URL. Одно содержимое (sha256) — один «оригинал», остальные —
# duplicate со ссылкой duplicate_of. Сам файл — в image_files.
_IMAGES = """
CREATE TABLE images (
    image_id            INTEGER PRIMARY KEY,
    run_id              INTEGER REFERENCES runs(run_id) ON DELETE SET NULL,
    source_type         TEXT    NOT NULL DEFAULT 'website',
    domain              TEXT,
    page_domain         TEXT,
    image_domain        TEXT,
    source_url          TEXT    NOT NULL,
    source_url_key      TEXT    NOT NULL,
    page_url            TEXT,
    page_title          TEXT,
    path                TEXT,
    format              TEXT,
    file_size           INTEGER,
    width               INTEGER,
    height              INTEGER,
    color_mode          TEXT,
    frame_count         INTEGER,
    sha256              TEXT,
    phash               TEXT,
    phash_algo          TEXT,
    duplicate_of        INTEGER REFERENCES images(image_id),
    frame_url           TEXT,
    discovered_at       TEXT    NOT NULL,
    downloaded_at       TEXT,
    download_status     TEXT    NOT NULL DEFAULT 'pending'
                        CHECK (download_status IN
                            ('pending', 'downloading', 'downloaded', 'duplicate',
                             'failed', 'skipped', 'deleted')),
    download_attempts   INTEGER NOT NULL DEFAULT 0,
    http_status         INTEGER,
    error               TEXT,
    etag                TEXT,
    last_modified       TEXT,
    alt_text            TEXT,
    title               TEXT,
    caption             TEXT,
    metadata_json       TEXT,
    created_at          TEXT    NOT NULL,
    updated_at          TEXT    NOT NULL
)
"""

# Если строку обновили, не тронув updated_at, — проставить самим.
_IMAGES_TOUCH = """
CREATE TRIGGER images_touch_updated_at
AFTER UPDATE ON images FOR EACH ROW
WHEN NEW.updated_at = OLD.updated_at
BEGIN
    UPDATE images
       SET updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
     WHERE image_id = NEW.image_id;
END
"""

# Очередь страниц как очередь заданий: аренда (lease_*), попытки, повтор позже.
# status NULL — ещё не брали.
_LINKS = """
CREATE TABLE links (
    link_id          INTEGER PRIMARY KEY,
    url              TEXT    NOT NULL,
    source_url       TEXT    NOT NULL,
    status           TEXT
                     CHECK (status IS NULL OR status IN
                         ('parsing', 'parsed', 'failed', 'blocked', 'popup_closed',
                          'captcha', 'gone', 'dead', 'robots')),
    url_key          TEXT    NOT NULL,
    domain           TEXT,
    depth            INTEGER NOT NULL DEFAULT 1,
    discovered_at    TEXT    NOT NULL,
    parsed_at        TEXT,
    attempts         INTEGER NOT NULL DEFAULT 0,
    last_error       TEXT,
    http_status      INTEGER,
    final_url        TEXT,
    next_retry_at    REAL,
    lease_owner      TEXT,
    lease_expires_at REAL,
    last_attempt_at  REAL,
    last_run_id      INTEGER
)
"""

# Реестр файлов: один файл на sha256 (сейчас raw_all/<image_id>.<ext>, D-096; раньше raw_all/ab/cd/<sha256>).
_IMAGE_FILES = """
CREATE TABLE image_files (
    sha256        TEXT PRIMARY KEY,
    path          TEXT NOT NULL,
    file_size     INTEGER,
    width         INTEGER,
    height        INTEGER,
    format        TEXT,
    phash         TEXT,
    phash_algo    TEXT,
    first_seen_at TEXT NOT NULL,
    verified_at   REAL
)
"""

# Очередь HTTP-загрузчика: всё, что найдено в DOM, но не скачано браузером.
_DOWNLOADS = """
CREATE TABLE downloads (
    download_id      INTEGER PRIMARY KEY,
    source_url       TEXT    NOT NULL,
    source_url_key   TEXT    NOT NULL UNIQUE,
    page_url         TEXT,
    domain           TEXT,
    kind             TEXT    NOT NULL DEFAULT 'dom',
    status           TEXT    NOT NULL DEFAULT 'pending'
                     CHECK (status IN ('pending', 'in_progress', 'done', 'failed',
                                       'gone', 'skipped', 'dead')),
    attempts         INTEGER NOT NULL DEFAULT 0,
    http_status      INTEGER,
    last_error       TEXT,
    next_retry_at    REAL,
    lease_owner      TEXT,
    lease_expires_at REAL,
    image_id         INTEGER REFERENCES images(image_id) ON DELETE SET NULL,
    sha256           TEXT,
    run_id           INTEGER,
    created_at       REAL    NOT NULL,
    updated_at       REAL    NOT NULL
)
"""

# Домен: robots.txt, выученный темп (AIMD), пауза после 429/503/капчи, счётчики.
_SITES = """
CREATE TABLE sites (
    domain             TEXT PRIMARY KEY,
    base_url           TEXT,
    robots_txt         TEXT,
    robots_status      INTEGER,
    robots_fetched_at  REAL,
    crawl_delay        REAL,
    delay_s            REAL,
    max_concurrency    INTEGER,
    backoff_until      REAL,
    consecutive_errors INTEGER NOT NULL DEFAULT 0,
    captcha_hits       INTEGER NOT NULL DEFAULT 0,
    pages_ok           INTEGER NOT NULL DEFAULT 0,
    pages_failed       INTEGER NOT NULL DEFAULT 0,
    status             TEXT    NOT NULL DEFAULT 'active',
    settings_json      TEXT,
    updated_at         REAL
)
"""

# На каких страницах встречалась картинка (одна картинка — много страниц).
_OCCURRENCES = """
CREATE TABLE image_occurrences (
    image_id      INTEGER NOT NULL REFERENCES images(image_id) ON DELETE CASCADE,
    page_key      TEXT    NOT NULL,
    page_url      TEXT,
    run_id        INTEGER,
    first_seen_at REAL    NOT NULL,
    PRIMARY KEY (image_id, page_key)
) WITHOUT ROWID
"""

_INDEXES = (
    "CREATE INDEX idx_runs_status ON runs(status)",
    "CREATE INDEX idx_blocked_attempts_url_key ON blocked_attempts(url_key)",
    "CREATE INDEX idx_blocked_attempts_domain ON blocked_attempts(domain)",
    "CREATE INDEX idx_blocked_attempts_run ON blocked_attempts(run_id)",
    "CREATE UNIQUE INDEX idx_images_source_url_key ON images(source_url_key)",
    "CREATE INDEX idx_images_domain ON images(domain)",
    "CREATE INDEX idx_images_page_url ON images(page_url)",
    "CREATE INDEX idx_images_sha256 ON images(sha256) WHERE sha256 IS NOT NULL",
    "CREATE INDEX idx_images_download_status ON images(download_status, download_attempts)",
    "CREATE INDEX idx_images_downloaded_at ON images(downloaded_at)",
    "CREATE INDEX idx_images_created_at ON images(created_at)",
    "CREATE INDEX idx_images_dimensions ON images(width, height)",
    "CREATE INDEX idx_images_run ON images(run_id)",
    "CREATE INDEX idx_images_phash ON images(phash) WHERE phash IS NOT NULL",
    "CREATE INDEX idx_images_duplicate_of ON images(duplicate_of) WHERE duplicate_of IS NOT NULL",
    "CREATE INDEX idx_images_needs_phash ON images(image_id) "
    "WHERE phash IS NULL AND download_status = 'downloaded'",
    "CREATE UNIQUE INDEX idx_links_url_key ON links(url_key)",
    "CREATE INDEX idx_links_queue ON links(domain, status, depth)",
    "CREATE INDEX idx_links_retry ON links(status, next_retry_at)",
    "CREATE INDEX idx_links_lease ON links(lease_expires_at) WHERE status = 'parsing'",
    "CREATE INDEX idx_image_files_path ON image_files(path)",
    "CREATE INDEX idx_image_files_phash ON image_files(phash) WHERE phash IS NOT NULL",
    "CREATE INDEX idx_downloads_queue ON downloads(status, next_retry_at)",
    "CREATE INDEX idx_downloads_domain ON downloads(domain, status)",
    "CREATE INDEX idx_occurrences_page ON image_occurrences(page_key)",
)

_001_INITIAL = (
    _RUNS, _BLOCKED_ATTEMPTS, _IMAGES, _IMAGES_TOUCH, _LINKS,
    _IMAGE_FILES, _DOWNLOADS, _SITES, _OCCURRENCES, *_INDEXES,
)

# Видео (режим video_mode=frames): файл collector/videos/<video_id>.<ext> (D-096; раньше videos/ab/cd/<sha256>).
# Кадры с лицами вынимает анализ (стадия video) — здесь только сам файл.
_002_VIDEOS = (
    """
    CREATE TABLE videos (
        video_id        INTEGER PRIMARY KEY,
        source_url      TEXT    NOT NULL,
        source_url_key  TEXT    NOT NULL UNIQUE,
        page_url        TEXT,
        domain          TEXT,
        sha256          TEXT    NOT NULL,
        path            TEXT    NOT NULL,
        file_size       INTEGER,
        content_type    TEXT,
        run_id          INTEGER,
        created_at      REAL    NOT NULL
    )
    """,
    "CREATE INDEX idx_videos_sha ON videos(sha256)",
)



# Копии перед миграциями (``<имя>.v<N>.…``, ``<имя>.pre-<NNN>.…``, ``<имя>.premigrate-v<N>.…``): хранятся
# 3 последние на базу (решение владельца 04.12.2026); ежедневные, перед восстановлением и прочие не трогаются.
KEEP_PRE_MIGRATION = 3
PRE_MIGRATION_RE = r"\.(?:v\d+|pre-\d+|premigrate-v\d+)\.\d{8}T\d{6}Z\.bak"
# стадия 2 обновления: каталог копии, которую только что сделала стадия 1 (база с тех пор не менялась —
# сбор и анализ стоят), — вторая полная копия той же базы не нужна
UPGRADE_BACKUP_ENV = "PHOTO_PARSER_UPGRADE_BACKUP"
REUSE_SECONDS = 600.0
_MADE: dict[str, tuple[str, float]] = {}


def _key(path: str) -> str:
    import os

    return os.path.realpath(os.path.abspath(path))


def remember_backup(db_path: str, backup_path: str) -> None:
    """Эта база только что скопирована (в этом процессе): следующие миграции не копируют её ещё раз."""
    import time

    _MADE[_key(db_path)] = (backup_path, time.monotonic())


def fresh_backup(db_path: str) -> Optional[str]:
    """Свежая проверенная копия этой базы: сделанная в этом процессе за ``REUSE_SECONDS`` или
    копия обновления (``PHOTO_PARSER_UPGRADE_BACKUP``). None — копировать заново."""
    import os
    import time

    made = _MADE.get(_key(db_path))
    if made and os.path.isfile(made[0]) and time.monotonic() - made[1] < REUSE_SECONDS:
        return made[0]
    folder = os.environ.get(UPGRADE_BACKUP_ENV) or ""
    if folder:
        candidate = os.path.join(folder, os.path.basename(db_path))
        if os.path.isfile(candidate) and _key(candidate) != _key(db_path):
            return candidate
    return None


def verified_copy_check(path: str) -> str:
    """``PRAGMA integrity_check`` файла только на чтение (``ok`` — копия цела)."""
    import os
    import pathlib
    import sqlite3

    conn = sqlite3.connect(f"{pathlib.Path(os.path.abspath(path)).as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute("PRAGMA integrity_check").fetchall()
    finally:
        conn.close()
    return "; ".join(str(r[0]) for r in rows)


def prune_pre_migration_backups(db_path: str, keep: int = KEEP_PRE_MIGRATION) -> list[str]:
    """Оставить ``keep`` последних копий перед миграциями этой базы (только по шаблону имени, только
    в ``<каталог базы>/backups/``). Остальные копии (ежедневные, перед восстановлением…) не трогаются."""
    import os
    import re

    folder = os.path.join(os.path.dirname(os.path.abspath(db_path)), "backups")
    if keep <= 0 or not os.path.isdir(folder):
        return []
    pattern = re.compile(re.escape(os.path.basename(db_path)) + PRE_MIGRATION_RE)
    stamp_re = re.compile(r"(\d{8}T\d{6}Z)\.bak$")
    ours = sorted((n for n in os.listdir(folder) if pattern.fullmatch(n)),
                  key=lambda n: stamp_re.search(n).group(1))  # type: ignore[union-attr]
    removed = []
    for name in ours[:-keep]:
        try:
            os.remove(os.path.join(folder, name))
            removed.append(os.path.join(folder, name))
        except OSError:
            pass
    return removed


def clear_stale_tmp(folder: str, prefix: str) -> None:
    """Недописанные ``<имя>.….bak.tmp`` (kill или нехватка места посреди копии) — мусор: убрать."""
    import os

    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        if name.startswith(prefix + ".") and name.endswith(".bak.tmp"):
            try:
                os.remove(os.path.join(folder, name))
            except OSError:
                pass


def has_rows(db: Database) -> bool:
    """Есть ли в базе хоть одна строка данных (служебные таблицы не в счёт)."""
    tables = [r["name"] for r in db.query_all(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
        "AND name NOT IN ('schema_migrations', 'meta_columns')")]
    return any(db.query_one(f'SELECT 1 AS x FROM "{t}" LIMIT 1') is not None for t in tables)


def pre_migration_backup(db: Database, label: str) -> Optional[str]:
    """Копия непустой базы-файла в ``<каталог>/backups/<имя>.<label>.<UTC>.bak``. Возвращает путь.

    ``VACUUM INTO`` во временный ``….bak.tmp`` → ``integrity_check`` → переименование: оборванная
    копия (kill, нет места) не остаётся под видом настоящей. Свежая копия этой базы (этот процесс,
    обновление) не повторяется. Копия не прошла проверку — ``RuntimeError``: без копии не мигрируем.
    """
    import os
    import time

    if not db.path or db.path == ":memory:" or not os.path.isfile(db.path):
        return None
    if not has_rows(db):
        return None
    reuse = fresh_backup(db.path)
    if reuse:
        return reuse
    backups = os.path.join(os.path.dirname(os.path.abspath(db.path)), "backups")
    os.makedirs(backups, exist_ok=True)
    name = os.path.basename(db.path)
    clear_stale_tmp(backups, name)
    stamp_ = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    dest = os.path.join(backups, f"{name}.{label}.{stamp_}.bak")
    tmp = f"{dest}.tmp"
    try:
        db.execute("VACUUM INTO ?", (tmp,))
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        check = verified_copy_check(tmp)
        if check != "ok":
            raise RuntimeError(f"копия {dest} перед миграцией не прошла integrity_check: {check[:200]}")
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    remember_backup(db.path, dest)
    prune_pre_migration_backups(db.path)
    return dest


def analyze(db: Database) -> None:
    """Статистика планировщику (sqlite_stat1); analysis_limit — быстро и на больших базах."""
    db.execute("PRAGMA analysis_limit = 1000")
    db.execute("ANALYZE")


# --- 003: словарь данных, представление «картинка + файл» ----------------------------
# meta_columns — копия parser/data_dictionary.py (пересеивается при открытии, если код
# изменился). v_image_full — частая связка images ⨝ image_files.
_V_IMAGE_FULL = """
    CREATE VIEW IF NOT EXISTS v_image_full AS
    SELECT i.image_id, i.run_id, i.domain, i.page_url, i.source_url, i.download_status,
           i.duplicate_of, i.sha256, f.path AS file_path,
           COALESCE(f.file_size, i.file_size) AS file_size,
           COALESCE(f.width, i.width) AS width, COALESCE(f.height, i.height) AS height,
           COALESCE(f.format, i.format) AS format, COALESCE(f.phash, i.phash) AS phash,
           f.first_seen_at AS file_first_seen_at, f.verified_at AS file_verified_at,
           i.downloaded_at, i.created_at
      FROM images i
      LEFT JOIN image_files f ON f.sha256 = i.sha256
"""


def _003_dictionary_views(db: Database) -> None:
    from .. import data_dictionary

    pre_migration_backup(db, "pre-003")
    with db.transaction():
        db.execute(data_dictionary.META_COLUMNS_SCHEMA)
        db.execute(_V_IMAGE_FULL)
    data_dictionary.sync_meta_columns(db, data_dictionary.COLLECTOR)
    analyze(db)


# --- 004: индексы очереди и путей, время updated_at в формате кода (D-067) -----------------
# Триггер ставил updated_at в ISO (``2026-10-11T21:12:24Z``), код — ``clock.stamp()``
# (``11.10.2026 21:12:24 UTC``): в одной колонке жили два формата. Теперь и триггер пишет
# формат кода, а старые ISO-строки пересчитаны. UPDATE пересчёта триггер не запускает:
# его условие — updated_at не изменился, а здесь он меняется.
STAMP_SQL = "'%d.%m.%Y %H:%M:%S UTC'"  # = clock.DISPLAY_FORMAT для strftime SQLite

_IMAGES_TOUCH_STAMP = f"""
CREATE TRIGGER images_touch_updated_at
AFTER UPDATE ON images FOR EACH ROW
WHEN NEW.updated_at = OLD.updated_at
BEGIN
    UPDATE images
       SET updated_at = strftime({STAMP_SQL}, 'now')
     WHERE image_id = NEW.image_id;
END
"""


def iso_to_stamp_sql(table: str, column: str) -> str:
    """UPDATE: ISO-метки колонки → формат ``clock.stamp`` (неразборчивое остаётся как было)."""
    return (f"UPDATE {table} SET {column} = COALESCE(strftime({STAMP_SQL}, {column}), {column}) "
            f"WHERE {column} LIKE '____-__-__T%'")


_004_STATEMENTS = (
    # очередь страниц «чужие домены» (_next_unparsed_row, domain != ?): порядок depth, link_id
    # без временного B-дерева. Частичный индекс WHERE status IS NULL планировщик не берёт:
    # условие очереди — OR из трёх статусов (проверено EXPLAIN на копии, D-067)
    "CREATE INDEX IF NOT EXISTS idx_links_order ON links(depth, link_id)",
    # photo_base.mark_files_deleted: UPDATE images … WHERE path = ? (D-065) — без полного прохода
    "CREATE INDEX IF NOT EXISTS idx_images_path ON images(path) WHERE path IS NOT NULL",
    "DROP TRIGGER IF EXISTS images_touch_updated_at",
    _IMAGES_TOUCH_STAMP,
    iso_to_stamp_sql("images", "updated_at"),
    # мусорная строка темпа «домена» адреса без хоста (throttle.NO_DOMAIN): её больше не пишут
    "DELETE FROM sites WHERE domain = '?' AND base_url IS NULL AND robots_txt IS NULL",
)


def _004_indexes_time_fix(db: Database) -> None:
    pre_migration_backup(db, "pre-004")
    with db.transaction():
        for statement in _004_STATEMENTS:
            db.execute(statement)
    analyze(db)


# --- 005: лишние колонки (решение владельца, D-067) ----------------------------------------------
# Только писались и не читались: images.color_mode/etag/last_modified/frame_url — переезжают в
# images.metadata_json под теми же ключами (код пишет их туда же, models.METADATA_FIELDS);
# images.frame_count (всегда 1), image_domain (выводится из source_url) — удаляются; page_domain
# совпадал с domain, discovered_at — с created_at (683 из 683 на копии): читатели переведены на
# domain / created_at. runs.metadata_json, sites.settings_json — всегда NULL. ALTER TABLE … DROP
# COLUMN, а не перестройка таблицы: при foreign_keys=ON DROP TABLE images каскадом стёр бы
# image_occurrences.
MOVED_TO_METADATA = ("color_mode", "etag", "last_modified", "frame_url")
_005_DROP = {
    "images": ("frame_count", "image_domain", "page_domain", "discovered_at", *MOVED_TO_METADATA),
    "runs": ("metadata_json",),
    "sites": ("settings_json",),
}


def _table_columns(db: Database, table: str) -> set[str]:
    return {r["name"] for r in db.query_all(f'PRAGMA table_info("{table}")')}


def _005_drop_dead_columns(db: Database) -> None:
    pre_migration_backup(db, "pre-005")
    with db.transaction():
        cols = _table_columns(db, "images")
        moved = [c for c in MOVED_TO_METADATA if c in cols]
        if moved:
            bad = db.query_one("SELECT COUNT(*) AS n FROM images WHERE metadata_json IS NOT NULL "
                               "AND NOT json_valid(metadata_json)")
            if bad and int(bad["n"]):
                raise RuntimeError(f"005: у {bad['n']} строк images metadata_json — не JSON; колонки не тронуты")
            pairs = ", ".join(f"'{c}', {c}" for c in moved)
            # json_patch: ключ со значением NULL не добавляется (а прежнего такого ключа и не было)
            db.execute(f"UPDATE images SET metadata_json = json_patch(COALESCE(metadata_json, '{{}}'), "
                       f"json_object({pairs})) WHERE " + " OR ".join(f"{c} IS NOT NULL" for c in moved))
            for column in moved:
                lost = db.query_one(f"SELECT COUNT(*) AS n FROM images WHERE {column} IS NOT NULL AND "
                                    f"json_extract(metadata_json, '$.{column}') IS NOT {column}")
                if lost and int(lost["n"]):
                    raise RuntimeError(f"005: images.{column} не перенёсся в metadata_json у {lost['n']} строк")
        for table, columns in _005_DROP.items():
            present = _table_columns(db, table)
            for column in columns:
                if column in present:
                    db.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    analyze(db)


# --- 006: пачка «Собрать по ссылкам» и общий темп воркеров на одном сайте (D-072) ------------
# links.batch_id — номер пачки: ваши ссылки и найденное обходом от них в этом прогоне
# (``run --only-given`` не трогает прежний хвост очереди). sites.last_page_at — когда
# последний раз начали грузить страницу домена (любой воркер): crawl-delay на домен целиком.
# sites.solo_since — 429/503/капча: до конца прогона на домене одна страница за раз.
_006_BATCH_SHARED_PACE = (
    "ALTER TABLE links ADD COLUMN batch_id INTEGER",
    "ALTER TABLE sites ADD COLUMN last_page_at REAL",
    "ALTER TABLE sites ADD COLUMN solo_since REAL",
    "CREATE INDEX idx_links_batch ON links(batch_id, status) WHERE batch_id IS NOT NULL",
)


# --- 007: ленты (D-097) -----------------------------------------------------------------------
# Страница-лента (росла при прокрутке, «Показать ещё», «Далее»): дошли ли в прошлый раз до конца.
# Дошли — в следующий раз прокрутка останавливается, когда пошло только уже собранное; не дошли
# (лимит) — крутится глубже. Ленты повторно обходятся вместе со стартовыми страницами (recrawl).
_007_FEED_PAGES = (
    """
    CREATE TABLE feed_pages (
        url_key       TEXT    PRIMARY KEY,
        url           TEXT    NOT NULL,
        reached_end   INTEGER NOT NULL DEFAULT 0,
        stop_reason   TEXT,
        scrolls       INTEGER,
        new_images    INTEGER,
        visits        INTEGER NOT NULL DEFAULT 1,
        updated_at    REAL    NOT NULL
    )
    """,
    # служебные значения базы сбора: crawl_algo — версия алгоритма разбора, на которой страницы разобраны
    "CREATE TABLE collector_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
)


# Категории сайтов (D-099): категория домена и откуда она, метки ссылок, заголовки страниц для модели.
# Только новые таблицы — старые строки не меняются; прежний список вкладки (link_categories.json)
# переносится шагом upgrade / при первом открытии вкладки (site_categories.import_legacy).
_008_SITE_CATEGORIES = (
    """
    CREATE TABLE site_categories (
        domain      TEXT    PRIMARY KEY,
        category    INTEGER NOT NULL CHECK (category BETWEEN 1 AND 10),
        source      TEXT    NOT NULL,
        confidence  REAL,
        reason      TEXT,
        model       TEXT,
        updated_at  TEXT    NOT NULL
    )
    """,
    """
    CREATE TABLE link_labels (
        url_key     TEXT    PRIMARY KEY,
        url         TEXT    NOT NULL,
        domain      TEXT,
        category    INTEGER NOT NULL CHECK (category BETWEEN 1 AND 10),
        source      TEXT    NOT NULL DEFAULT 'link',
        updated_at  TEXT    NOT NULL
    )
    """,
    "CREATE INDEX idx_link_labels_domain ON link_labels(domain)",
    """
    CREATE TABLE site_titles (
        domain   TEXT NOT NULL,
        title    TEXT NOT NULL,
        seen_at  TEXT NOT NULL,
        PRIMARY KEY (domain, title)
    )
    """,
)

# --- 009: кириллические домены — в punycode, не-ASCII пути ключей — в %XX ---------------------------
# ``urls.host_of`` теперь переводит домен в punycode (``сайт.рф`` → ``xn--80aswg.xn--p1ai``), а ключ
# страницы/картинки кодирует не-ASCII символы пути (``/Новости`` → ``/%D0%9D…``): одна страница — один
# ключ, как бы её ни записали. Уже записанные ключи и домены пересчитываются (``urls.rekey`` — без
# исходного адреса). Трогаются только строки с не-ASCII символами (GLOB — быстро и на большой базе);
# повтор ничего не меняет. Совпадение с уже существующим ключом: уникальные ключи не сливаются
# (UPDATE OR IGNORE — строка остаётся со старым ключом), ссылка-дубль в очереди уходит в blocked
# с причиной (обратимо), разобранная — остаётся как была.
_NON_ASCII_GLOB = "'*[^ -~]*'"
# (таблица, колонка, вид): domain — значение целиком домен, key — url_key / page_url_key
_REKEY_COLUMNS = (
    ("links", "domain", "domain"),
    ("sites", "domain", "domain"),
    ("site_categories", "domain", "domain"),
    ("link_labels", "url_key", "key"),
    ("link_labels", "domain", "domain"),
    ("site_titles", "domain", "domain"),
    ("feed_pages", "url_key", "key"),
    ("blocked_attempts", "url_key", "key"),
    ("blocked_attempts", "domain", "domain"),
    ("images", "domain", "domain"),
    ("images", "source_url_key", "key"),
    ("downloads", "domain", "domain"),
    ("downloads", "source_url_key", "key"),
    ("image_occurrences", "page_key", "key"),
    ("videos", "domain", "domain"),
    ("videos", "source_url_key", "key"),
)
REKEY_DUPLICATE_REASON = "дубль ключа после перевода домена в punycode"


def _rekey_links(db: Database) -> int:
    """links.url_key: уникальный; совпадение — ссылка-дубль в очереди → blocked с причиной."""
    from .. import urls

    changed = 0
    rows = db.query_all(f"SELECT link_id, url_key, status FROM links WHERE url_key GLOB {_NON_ASCII_GLOB}")
    for row in rows:
        new = urls.rekey(row["url_key"])
        if not new or new == row["url_key"]:
            continue
        twin = db.query_one("SELECT link_id FROM links WHERE url_key = ?", (new,))
        if twin is None:
            db.execute("UPDATE links SET url_key = ? WHERE link_id = ?", (new, row["link_id"]))
            changed += 1
        elif row["status"] is None or row["status"] in ("failed", "captcha"):
            db.execute("UPDATE links SET status = 'blocked', last_error = ? WHERE link_id = ?",
                       (f"{REKEY_DUPLICATE_REASON}: link_id={twin['link_id']}", row["link_id"]))
    return changed


def _009_punycode_keys(db: Database) -> None:
    from .. import urls

    tables = {r["name"] for r in db.query_all("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "links" in tables:
        _rekey_links(db)
    for table, column, kind in _REKEY_COLUMNS:
        if table not in tables or column not in _table_columns(db, table):
            continue
        olds = [r["v"] for r in db.query_all(
            f"SELECT DISTINCT {column} AS v FROM {table} WHERE {column} GLOB {_NON_ASCII_GLOB}")]
        for old in olds:
            new = urls.ascii_host(old) if kind == "domain" else urls.rekey(old)
            if new and new != old:
                db.execute(f"UPDATE OR IGNORE {table} SET {column} = ? WHERE {column} = ?", (new, old))


# --- 010: порядок очереди, шаблоны адресов без фото, временные ошибки не «мертвы» ------------------

# Частичный индекс очереди: только ждущие строки (не разобранные/мёртвые/отсечённые) — выбор
# следующей ссылки не перебирает сотни тысяч разобранных. Тот же предикат стоит в начале
# repository.QUEUE_PREDICATE_SQL (иначе SQLite не возьмёт частичный индекс).
_LINKS_TODO_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_links_todo ON links"
    "(domain, penalty, depth, status, lease_expires_at, next_retry_at, last_run_id, batch_id) "
    "WHERE status IS NULL OR status IN ('parsing', 'failed', 'captcha')"
)

# «Выход» фото по шаблону адреса домена (F2): числа → N, имена параметров.
_URL_PATTERNS = """
CREATE TABLE IF NOT EXISTS url_patterns (
    domain     TEXT    NOT NULL,
    pattern    TEXT    NOT NULL,
    pages      INTEGER NOT NULL DEFAULT 0,
    photos     INTEGER NOT NULL DEFAULT 0,
    deferred   INTEGER NOT NULL DEFAULT 0,
    updated_at REAL,
    PRIMARY KEY (domain, pattern)
)
"""

# dead из-за временной ошибки → failed: повтор разнесён по времени (шаг минута, окно 6 часов),
# чтобы все бывшие «мёртвые» не пришли разом
TRANSIENT_DEAD_SPREAD_SECONDS = 6 * 3600
TRANSIENT_DEAD_NOTE = "повтор: временная ошибка (была dead)"


def _revive_transient_dead(db: Database) -> int:
    import time

    from .. import link_rules

    rows = db.query_all("SELECT link_id, last_error, http_status FROM links WHERE status = 'dead'")
    now = time.time()
    revived = 0
    for row in rows:
        if link_rules.error_kind(row["last_error"], row["http_status"]) != link_rules.TRANSIENT:
            continue
        link_id = int(row["link_id"])
        due = now + (link_id * 60) % TRANSIENT_DEAD_SPREAD_SECONDS
        # attempts = 1: следующая неудача — пауза от 10 минут, а не сразу сутки
        db.execute(
            "UPDATE links SET status = 'failed', attempts = 1, next_retry_at = ?, lease_owner = NULL, "
            "lease_expires_at = NULL, last_error = ? || COALESCE(' — ' || last_error, '') "
            "WHERE link_id = ? AND status = 'dead'",
            (due, TRANSIENT_DEAD_NOTE, link_id),
        )
        revived += 1
    return revived


def _010_queue_order(db: Database) -> None:
    tables = {r["name"] for r in db.query_all("SELECT name FROM sqlite_master WHERE type = 'table'")}
    db.execute(_URL_PATTERNS)
    if "links" not in tables:
        return
    if "penalty" not in _table_columns(db, "links"):
        # ADD COLUMN с постоянным DEFAULT не переписывает таблицу — мгновенно и на большой базе
        db.execute("ALTER TABLE links ADD COLUMN penalty INTEGER NOT NULL DEFAULT 0")
    db.execute(_LINKS_TODO_INDEX)
    _revive_transient_dead(db)
    # разовая правка данных при update: «не страницы» в очереди → blocked с причиной (обратимо;
    # запреты владельца добавит первый сбор — LinkRepository.sync_queue_rules при старте)
    from .repository import LinkRepository

    LinkRepository(db).apply_queue_rules(None)


# --- cookies браузера сбора (parser.cookie_jar): помнить сайты месяцами, как настоящий Chrome -----------
# Только новая таблица (IF NOT EXISTS — повтор безвреден); существующие данные не трогаются. Откат —
# DROP TABLE cookies (собранных данных в ней нет). expires — epoch-секунды, -1 — сессионная;
# site — регистрируемый домен (предел 180 на сайт); last_access — для вытеснения давно не нужных.
_COOKIES = (
    """
    CREATE TABLE IF NOT EXISTS cookies (
        name        TEXT    NOT NULL,
        domain      TEXT    NOT NULL,
        path        TEXT    NOT NULL DEFAULT '/',
        value       TEXT    NOT NULL DEFAULT '',
        expires     REAL    NOT NULL DEFAULT -1,
        http_only   INTEGER NOT NULL DEFAULT 0,
        secure      INTEGER NOT NULL DEFAULT 0,
        same_site   TEXT,
        site        TEXT,
        created_at  REAL,
        last_access REAL,
        updated_at  REAL,
        PRIMARY KEY (name, domain, path)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_cookies_site ON cookies(site)",
    "CREATE INDEX IF NOT EXISTS idx_cookies_domain ON cookies(domain)",
)

# --- загрузки: 10 попыток за сутки и общий на все процессы темп хоста (4.12.2026) --------------
# download_hosts — выученный темп загрузок с хоста картинок, общий для всех процессов-вкладок:
# сколько одновременно (AIMD: старт 2, +1 после серии успехов, до 8 / 16 у общих CDN; 429/503/таймаут —
# вдвое вниз и пауза), пауза между запросами и когда можно следующий. Отдельно от sites: там темп
# СТРАНИЦ домена, а один и тот же хост бывает и сайтом, и CDN своих картинок.
_DOWNLOAD_HOSTS = (
    """
    CREATE TABLE IF NOT EXISTS download_hosts (
        host          TEXT    PRIMARY KEY,
        concurrency   INTEGER NOT NULL DEFAULT 2,
        delay_s       REAL    NOT NULL DEFAULT 0.1,
        next_at       REAL    NOT NULL DEFAULT 0,
        pause_until   REAL,
        throttled_at  REAL,
        ok            INTEGER NOT NULL DEFAULT 0,
        throttled     INTEGER NOT NULL DEFAULT 0,
        updated_at    REAL
    )
    """,
)


def _download_retries(db: Database) -> None:
    """Повторы загрузок вместо «забыть» (обратимо, только статусы и новые задания очереди):

    * ``downloads`` dead с attempts < 10 (раньше потолок был 3) → failed, повтор через минуту;
    * строки ``images`` failed (тело не прочиталось в браузере — вкладка закрылась), у которых нет
      задания в очереди загрузок, → задание ``capture-retry`` (кроме 204/4xx, трекеров и SVG).
    Повторный запуск ничего не портит: dead с attempts ≥ 10 и уже поставленные адреса не трогаются."""
    import time as _time

    from .. import urls as _urls
    from ..downloader import looks_like_svg, looks_like_tracker

    now = _time.time()
    with db.transaction():
        for stmt in _DOWNLOAD_HOSTS:
            db.execute(stmt)
        db.execute(
            "UPDATE downloads SET status = 'failed', next_retry_at = ?, lease_owner = NULL, "
            "lease_expires_at = NULL, updated_at = ? WHERE status = 'dead' AND attempts < 10",
            (now + 60.0, now),
        )
        rows = db.query_all(
            "SELECT source_url, source_url_key, page_url, run_id FROM images i "
            "WHERE download_status = 'failed' AND COALESCE(download_attempts, 1) < 10 "
            "AND COALESCE(http_status, 200) NOT IN (204, 400, 401, 403, 404, 410) "
            "AND source_url_key IS NOT NULL "
            "AND NOT EXISTS (SELECT 1 FROM downloads d WHERE d.source_url_key = i.source_url_key)"
        )
        for row in rows:
            url = row["source_url"] or ""
            if not url.startswith(("http://", "https://")) or looks_like_tracker(url) or looks_like_svg(url):
                continue
            db.execute(
                "INSERT INTO downloads (source_url, source_url_key, page_url, domain, kind, status, run_id, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, 'capture-retry', 'pending', ?, ?, ?) "
                "ON CONFLICT(source_url_key) DO NOTHING",
                (url, row["source_url_key"], row["page_url"], _urls.normalize_domain(url) or None,
                 row["run_id"], now, now),
            )


# --- 013: домен «в конец очереди» после ручных закрытий вкладок / браузера (D-121) ----------------------
# Только новая колонка (ADD COLUMN без DEFAULT — мгновенно); NULL — как раньше. Откат не нужен: старый код
# колонку не читает.
def _013_site_demotion(db: Database) -> None:
    tables = {r["name"] for r in db.query_all("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "sites" in tables and "demoted_until" not in _table_columns(db, "sites"):
        db.execute("ALTER TABLE sites ADD COLUMN demoted_until REAL")


# --- 014: обрывы страницы не по её вине (сбор убит: kill -9, нехватка памяти, D-127) ----------------------
# Только новая колонка с постоянным DEFAULT (ADD COLUMN не переписывает таблицу — мгновенно и на большой
# базе); 0 — как раньше. Откат не нужен: старый код колонку не читает.
def _014_link_interrupts(db: Database) -> None:
    tables = {r["name"] for r in db.query_all("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "links" in tables and "interrupts" not in _table_columns(db, "links"):
        db.execute("ALTER TABLE links ADD COLUMN interrupts INTEGER NOT NULL DEFAULT 0")


MIGRATIONS: tuple[Migration, ...] = (
    # имя отличается от старой 001_initial_schema: так старая база опознаётся
    Migration(1, "001_baseline_2026_10", _001_INITIAL),
    Migration(2, "002_videos", _002_VIDEOS),
    Migration(3, "003_dictionary_views", run=_003_dictionary_views),
    Migration(4, "004_indexes_time_fix", run=_004_indexes_time_fix),
    Migration(5, "005_drop_dead_columns", run=_005_drop_dead_columns),
    Migration(6, "006_batch_shared_pace", _006_BATCH_SHARED_PACE),
    Migration(7, "007_feed_pages", _007_FEED_PAGES),
    Migration(8, "008_site_categories", _008_SITE_CATEGORIES),
    Migration(9, "009_punycode_keys", run=_009_punycode_keys, atomic=True),
    Migration(10, "010_queue_order_patterns", run=_010_queue_order, atomic=True),
    Migration(11, "011_cookies", _COOKIES),
    Migration(12, "012_download_retries_hosts", run=_download_retries, atomic=True),
    Migration(13, "013_site_demotion", run=_013_site_demotion, atomic=True),
    Migration(14, "014_link_interrupts", run=_014_link_interrupts, atomic=True),
)

LATEST_VERSION = MIGRATIONS[-1].version


def _ensure_migrations_table(db: Database) -> None:
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version    INTEGER PRIMARY KEY,
            name       TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )


def current_version(db: Database) -> int:
    if getattr(db, "read_only", False):
        # только чтение: таблицу учёта не создаём; нет таблицы — схема 0
        exists = db.query_one(
            "SELECT 1 AS x FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        )
        if exists is None:
            return 0
    else:
        _ensure_migrations_table(db)
    row = db.query_one("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations")
    return int(row["v"]) if row else 0


def applied_versions(db: Database) -> set[int]:
    """Версии, записанные в ``schema_migrations`` (нет таблицы — пусто)."""
    exists = db.query_one(
        "SELECT 1 AS x FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    )
    if exists is None:
        return set()
    return {int(r["version"]) for r in db.query_all("SELECT version FROM schema_migrations")}


def pending_migrations(db: Database, migrations: Optional[tuple[Migration, ...]] = None) -> list[Migration]:
    """Миграции цепочки, которых в базе ещё нет (в порядке цепочки)."""
    done = applied_versions(db)
    return [m for m in (migrations if migrations is not None else MIGRATIONS) if m.version not in done]


def check_not_newer(db: Database, migrations: Optional[tuple[Migration, ...]] = None) -> None:
    """``SchemaTooNew``, если база прошла миграцию, которой этот код не знает (новее кода)."""
    chain = migrations if migrations is not None else MIGRATIONS
    known = {m.version for m in chain}
    unknown = sorted(v for v in applied_versions(db) if v not in known)
    if not unknown:
        return
    latest = chain[-1].version
    newest = unknown[-1]
    what = (f"схема {db.path} версии {newest}, а код знает только до {latest}" if newest > latest
            else f"база {db.path} прошла миграции {', '.join(f'v{v}' for v in unknown)}, которых нет в этом коде")
    raise SchemaTooNew(
        f"{what}: обновите парсер (python main.py --upgrade) — старый код не трогает новую базу. "
        "Вернуться на старый код с базой — только из копии: python -m scraper db backups, "
        "затем db restore <копия pre-…/v…>"
    )


def apply_migrations(
    db: Database,
    upto: Optional[int] = None,
    *,
    migrations: Optional[tuple[Migration, ...]] = None,
    backup: bool = True,
) -> list[str]:
    """Донакатывает недостающие миграции. Возвращает имена применённых.

    ``upto`` останавливает накат на указанной версии — нужно тестам, которые
    проверяют переход между версиями схемы.
    ``migrations`` — другой набор (например analysis.sqlite); по умолчанию коллектор.

    Применяется всё, чего нет в ``schema_migrations`` (по набору версий). Перед первой — проверенная
    копия непустой базы в ``backups/`` (``backup=False`` — без неё). Схема новее кода — ``SchemaTooNew``.

    Под замком ``<база>.migrate.lock`` (ждёт): два процесса, стартовавших одновременно (параллельные
    сборы D-082, сбор и дашборд), не накатывают одну миграцию дважды — второй увидит, что всё сделано.
    """
    with _migrate_lock(getattr(db, "path", None)):
        return _apply_migrations(db, upto, migrations=migrations, backup=backup)


def _migrate_lock(path):
    import contextlib
    import os

    if not path or path == ":memory:" or str(path).startswith("file::memory"):
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def held():
        try:
            import fcntl
        except ImportError:  # Windows — без замка, как раньше
            yield
            return
        folder = os.path.join(os.path.dirname(os.path.abspath(str(path))), "run")  # замки — в run/ (как config.RUN_DIRNAME)
        os.makedirs(folder, exist_ok=True)
        target = os.path.join(folder, os.path.basename(str(path)) + ".migrate.lock")
        while True:
            fh = open(target, "a+")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            st, now = os.fstat(fh.fileno()), (os.stat(target) if os.path.exists(target) else None)
            if now is not None and (st.st_dev, st.st_ino) == (now.st_dev, now.st_ino):
                break
            fh.close()  # файл убрали, пока ждали (уборка run/) — взять заново
        try:
            yield
        finally:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()

    return held()


def _apply_migrations(
    db: Database,
    upto: Optional[int] = None,
    *,
    migrations: Optional[tuple[Migration, ...]] = None,
    backup: bool = True,
) -> list[str]:
    _ensure_migrations_table(db)
    chain = migrations if migrations is not None else MIGRATIONS
    check_history(db, chain)
    # до любых записей: старый код не трогает базу, которую уже мигрировал более новый
    # (иначе _after_migrations перезаписал бы словарь колонок старым)
    check_not_newer(db, chain)
    applied: list[str] = []
    # по НАБОРУ применённых версий, а не по максимуму: миграция с меньшим номером, добавленная позже
    # (параллельные ветки), иначе молча не выполнилась бы никогда
    done = applied_versions(db)
    todo = [m for m in chain if m.version not in done and (upto is None or m.version <= upto)]
    if todo and backup and done:
        # одна проверенная копия перед всеми миграциями прогона (и перед «разовыми правками данных» —
        # это тоже миграции); копии внутри отдельных миграций её переиспользуют
        pre_migration_backup(db, f"pre-{todo[0].version:03d}")
    for migration in chain:
        if migration.version in done:
            continue
        if upto is not None and migration.version > upto:
            break
        if migration.run is not None and migration.atomic:
            with db.transaction():
                migration.run(db)
                _record(db, migration)
        elif migration.run is not None:
            migration.run(db)
            _record(db, migration)
        else:
            with db.transaction():
                for statement in migration.statements:
                    db.execute(statement)
                _record(db, migration)
        applied.append(migration.name)
    _after_migrations(db)
    return applied


def _after_migrations(db: Database) -> None:
    """Версия схемы — и в PRAGMA user_version (видна любой программе для SQLite);
    словарь данных в meta_columns — как в коде."""
    if getattr(db, "read_only", False):
        return
    version = current_version(db)
    if db.user_version != version:
        db.user_version = version
    from .. import data_dictionary

    kind = data_dictionary.kind_of(db)
    if kind is not None:
        data_dictionary.sync_meta_columns(db, kind)


def _record(db: Database, migration: Migration) -> None:
    db.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
        (
            migration.version,
            migration.name,
            stamp(),
        ),
    )


def check_history(db: Database, migrations: Optional[tuple[Migration, ...]] = None) -> None:
    """Записанные в базе миграции должны совпадать с цепочкой кода по имени.

    Иначе база создана другой (например, свёрнутой) историей: накат «поверх» дал
    бы мусор, поэтому — понятная ошибка вместо «схема новее кода».
    """
    exists = db.query_one(
        "SELECT 1 AS x FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    )
    if exists is None:
        return
    known = {m.version: m.name for m in (migrations if migrations is not None else MIGRATIONS)}
    for row in db.query_all("SELECT version, name FROM schema_migrations ORDER BY version"):
        version = int(row["version"])
        # версии новее кода не сверяем: это «схема новее» (SchemaTooNew), а не чужая история
        if version in known and known[version] != row["name"]:
            raise SchemaHistoryMismatch(
                f"{db.path}: миграция v{row['version']} «{row['name']}» не из этой версии "
                "парсера (база создана старой цепочкой миграций). Данные не трогаю: "
                "переименуйте или удалите этот файл — он создастся заново."
            )


def set_aside_empty_foreign(path: str, migrations: Optional[tuple[Migration, ...]] = None) -> Optional[str]:
    """База другой цепочки миграций, но без единой строки данных — терять нечего:
    файл (с -wal/-shm) переносится в ``<каталог>/backups/`` и создастся заново.

    Возвращает путь отложенного файла или None (база своя, её нет или в ней есть
    данные — тогда решает человек, ``SchemaHistoryMismatch`` поднимет открытие).
    """
    import os
    import time

    if not os.path.isfile(path):
        return None
    probe = Database(path, read_only=True)
    try:
        try:
            check_history(probe, migrations)
            return None
        except SchemaHistoryMismatch:
            pass
        tables = [r["name"] for r in probe.query_all(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT IN ('schema_migrations', 'sqlite_sequence') AND name NOT LIKE 'sqlite_%'"
        )]
        for table in tables:
            if probe.query_one(f'SELECT 1 AS x FROM "{table}" LIMIT 1') is not None:
                return None
    finally:
        probe.close()
    backups = os.path.join(os.path.dirname(os.path.abspath(path)), "backups")
    os.makedirs(backups, exist_ok=True)
    stamp_ = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    dest = os.path.join(backups, f"{os.path.basename(path)}.old-chain-empty.{stamp_}.bak")
    os.replace(path, dest)
    for suffix in ("-wal", "-shm"):
        if os.path.exists(path + suffix):
            os.replace(path + suffix, dest + suffix)
    return dest
