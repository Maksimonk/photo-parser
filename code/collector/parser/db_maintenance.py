"""Порядок в базах: дубли открытых флагов, архив старых ответов моделей, ежедневные копии.

Функции для обслуживания (CLI их вызывает; здесь только логика). Ничего не удаляется
без следа: флаги закрываются (``resolved_by = 'migration:dedupe'``), старые ответы
моделей переносятся в ``prediction_archive``; копии баз — ``VACUUM INTO`` с проверкой.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any, Optional

from .db.connection import Database

DEDUPE_RESOLVER = "migration:dedupe"

# ключ «одного и того же» открытого флага; reason входит в ключ: одна проверка лица
# законно даёт несколько причин сразу (face_count_mismatch + detectors_disagree)
FLAG_KEY_SQL = "COALESCE(face_id, -1), attribute_or_check, COALESCE(face_pair_json, ''), reason"

OPEN_FLAGS_UNIQUE_INDEX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_flags_open_unique ON review_flags("
    f"{FLAG_KEY_SQL}) WHERE status = 'open'"
)

_PREDICTION_COLUMNS = ("face_id, attribute, value, value_num, confidence, raw_scores_json, "
                       "null_reason, model_name, model_version, pipeline_version, computed_at")

PREDICTION_ARCHIVE_SCHEMA = """
    CREATE TABLE IF NOT EXISTS prediction_archive (
        face_id          INTEGER NOT NULL,
        attribute        TEXT    NOT NULL,
        value            TEXT,
        value_num        REAL,
        confidence       REAL,
        raw_scores_json  TEXT,
        null_reason      TEXT,
        model_name       TEXT    NOT NULL,
        model_version    TEXT    NOT NULL,
        pipeline_version TEXT,
        computed_at      REAL    NOT NULL,
        archived_at      REAL    NOT NULL,
        PRIMARY KEY (face_id, attribute, model_name, model_version)
    )
"""


def dedupe_open_flags(db: Database, *, now: Optional[float] = None) -> int:
    """Открытые флаги с одинаковым ключом: оставить новейший, остальные закрыть.

    Возвращает, сколько закрыто. Повторный вызов — 0.
    """
    now = time.time() if now is None else now
    with db.transaction():
        cur = db.execute(
            f"""
            UPDATE review_flags SET status = 'resolved', resolved_at = ?, resolved_by = ?
             WHERE status = 'open' AND id NOT IN (
                   SELECT MAX(id) FROM review_flags WHERE status = 'open' GROUP BY {FLAG_KEY_SQL})
            """,
            (now, DEDUPE_RESOLVER),
        )
    return int(cur.rowcount or 0)


def archive_superseded_predictions(db: Database, *, now: Optional[float] = None) -> int:
    """Перенести в prediction_archive ответы, у которых есть более новая версия той же модели.

    «Более новая» — та же (лицо, атрибут, модель), другая версия, позже ``computed_at``
    (так «последнюю версию» выбирают ensemble.load_votes и карточка лица). Возвращает,
    сколько строк перенесено. Повторный вызов — 0.
    """
    now = time.time() if now is None else now
    with db.transaction():
        db.execute(PREDICTION_ARCHIVE_SCHEMA)
        db.execute("DROP TABLE IF EXISTS temp._superseded")
        db.execute(
            """
            CREATE TEMP TABLE _superseded AS
            SELECT p.rowid AS rid FROM face_attribute_predictions p
             WHERE EXISTS (SELECT 1 FROM face_attribute_predictions q
                            WHERE q.face_id = p.face_id AND q.attribute = p.attribute
                              AND q.model_name = p.model_name AND q.model_version != p.model_version
                              AND q.computed_at > p.computed_at)
            """
        )
        db.execute(
            f"INSERT OR REPLACE INTO prediction_archive ({_PREDICTION_COLUMNS}, archived_at) "
            f"SELECT {_PREDICTION_COLUMNS}, ? FROM face_attribute_predictions "
            "WHERE rowid IN (SELECT rid FROM temp._superseded)",
            (now,),
        )
        cur = db.execute("DELETE FROM face_attribute_predictions WHERE rowid IN (SELECT rid FROM temp._superseded)")
        moved = int(cur.rowcount or 0)
        db.execute("DROP TABLE temp._superseded")
    return moved


# --- ежедневные копии ------------------------------------------------------------------

DAILY_LABEL = "daily"
_DAILY_RE = re.compile(r"\.daily\.(\d{8}T\d{6}Z)\.bak$")


def _backups_dir(db_path: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(db_path)), "backups")


def _ro_uri(path: str) -> str:
    return f"{pathlib.Path(os.path.abspath(path)).as_uri()}?mode=ro"


def quick_check(path: str) -> str:
    """``PRAGMA quick_check`` копии (только чтение). ``ok`` — копия цела."""
    conn = sqlite3.connect(_ro_uri(path), uri=True)
    try:
        rows = conn.execute("PRAGMA quick_check").fetchall()
    finally:
        conn.close()
    return "; ".join(str(r[0]) for r in rows)


def vacuum_into(db_path: str, dest: str) -> None:
    """Согласованная копия базы (работает и при открытых писателях в WAL)."""
    tmp = f"{dest}.tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    conn = sqlite3.connect(_ro_uri(db_path), uri=True, timeout=30)
    try:
        conn.execute("VACUUM INTO ?", (tmp,))
    finally:
        conn.close()
    os.replace(tmp, dest)


def _daily_files(db_path: str) -> list[tuple[datetime, str]]:
    folder = _backups_dir(db_path)
    prefix = os.path.basename(db_path) + "."
    out = []
    if not os.path.isdir(folder):
        return out
    for name in os.listdir(folder):
        m = _DAILY_RE.search(name)
        if not name.startswith(prefix) or not m or name[len(prefix):].count(".") != 2:
            continue
        moment = datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        out.append((moment, os.path.join(folder, name)))
    return sorted(out, reverse=True)


def prune_daily_backups(db_path: str, *, keep_daily: int = 7, keep_weekly: int = 4) -> list[str]:
    """Оставить копии за последние ``keep_daily`` дней (по одной на день) и по одной на
    неделю ещё за ``keep_weekly`` недель; остальные ежедневные копии удалить.

    Трогает только файлы ``<имя>.daily.<UTC>.bak`` — копии перед миграциями не удаляются.
    """
    keep: set[str] = set()
    days: list[str] = []
    weeks: list[tuple[int, int]] = []
    for moment, path in _daily_files(db_path):
        day = moment.strftime("%Y%m%d")
        if day in days:
            continue
        if len(days) < keep_daily:
            days.append(day)
            keep.add(path)
            continue
        week = moment.isocalendar()[:2]
        if week in weeks or len(weeks) >= keep_weekly:
            continue
        weeks.append(week)
        keep.add(path)
    removed = []
    for _moment, path in _daily_files(db_path):
        if path not in keep:
            os.remove(path)
            removed.append(path)
    return removed


def integrity_check(path: str) -> str:
    """Полный ``PRAGMA integrity_check`` (только чтение). ``ok`` — файл цел."""
    conn = sqlite3.connect(_ro_uri(path), uri=True)
    try:
        rows = conn.execute("PRAGMA integrity_check").fetchall()
    finally:
        conn.close()
    return "; ".join(str(r[0]) for r in rows)


# --- восстановление из копии (D-067) ------------------------------------------------------------

COLLECTOR_DB, ANALYSIS_DB = "collector", "analysis"
RESTORE_SAFETY_LABEL = "pre-restore"


class RestoreRefused(RuntimeError):
    """Восстановление нельзя делать сейчас или из этого файла; ничего не тронуто."""


def backup_kind(path: str) -> Optional[str]:
    """Чья копия: ``collector`` (database.sqlite…) / ``analysis`` (analysis.sqlite…) или None.

    Узнаётся по имени файла (копии миграций, ежедневные, ``--upgrade``), а если имя чужое —
    по таблицам внутри."""
    from . import config

    name = os.path.basename(path)
    for kind, db_path in ((COLLECTOR_DB, config.db_path()), (ANALYSIS_DB, config.analysis_db_path())):
        base = os.path.basename(db_path)
        if name == base or name.startswith(base + "."):
            return kind
    try:
        conn = sqlite3.connect(_ro_uri(path), uri=True)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    if "images" in tables and "links" in tables:
        return COLLECTOR_DB
    if "faces" in tables and "analysis_images" in tables:
        return ANALYSIS_DB
    return None


def list_backups() -> list[dict[str, Any]]:
    """Копии баз в ``<database>/backups/`` (и в папках ``upgrade-*``), новые сверху."""
    from . import config

    folder = config.backups_dir()
    out: list[dict[str, Any]] = []
    if not os.path.isdir(folder):
        return out
    for root, dirs, files in os.walk(folder):
        # недописанная копия обновления; экспорт ручной разметки — не копия базы (восстанавливать из него нельзя)
        dirs[:] = [d for d in dirs if not d.endswith(".partial") and d != LABELS_DIRNAME]
        for name in files:
            path = os.path.join(root, name)
            if name.endswith((".tmp", "-wal", "-shm", ".json")):
                continue
            if not (name.endswith(".bak") or name.endswith(".sqlite")):
                continue
            kind = backup_kind(path)
            if kind is None:
                continue
            out.append({"path": path, "kind": kind, "bytes": os.path.getsize(path),
                        "mtime": os.path.getmtime(path)})
    return sorted(out, key=lambda b: b["mtime"], reverse=True)


def _schema_of(path: str, kind: str) -> tuple[int, list[str]]:
    """(версия, имена миграций) копии — из её schema_migrations (только чтение)."""
    conn = sqlite3.connect(_ro_uri(path), uri=True)
    try:
        try:
            rows = conn.execute("SELECT version, name FROM schema_migrations ORDER BY version").fetchall()
        except sqlite3.Error:
            rows = []
    finally:
        conn.close()
    return (max((int(r[0]) for r in rows), default=0), [str(r[1]) for r in rows])


def _busy_locks(kind: str) -> list[str]:
    """Кто сейчас пишет в эту базу (замки сбора/анализа)."""
    from . import config
    from .analysis_background import follow_lock_path
    from .locks import is_locked

    from .locks import any_collecting

    checks = [("анализ", config.analysis_lock_path()),
              ("фоновый анализ", follow_lock_path())]
    return (["сбор"] if any_collecting() else []) + [label for label, path in checks if is_locked(path)]


# --- номера фото не выдаются повторно (решение владельца 04.12.2026) ------------------------------
# images.image_id — «максимальный + 1» (без AUTOINCREMENT). После восстановления старой копии базы сбора
# новые фото получили бы номера, на которые уже ссылаются analysis.sqlite и файлы raw_all/<номер>.*.
# Поэтому: «потолок выданных» = максимум из прежней базы, базы анализа, имён файлов и записи вне баз
# (data/database/image_id_high_water.json), и в восстановленную базу ставится строка-заглушка с этим
# номером (download_status='deleted', адрес restore-placeholder:N) — следующий номер будет больше.
# Заглушка убирается сама, как только появится настоящая строка с большим номером.

HIGH_WATER_FILENAME = "image_id_high_water.json"
PLACEHOLDER_PREFIX = "restore-placeholder:"
_NUMBERED_FILE = re.compile(r"^(\d+)(?:_\d+)?\.[A-Za-z0-9]+$")


def high_water_path() -> str:
    from . import config

    return os.path.join(config.database_dir(), HIGH_WATER_FILENAME)


def read_high_water() -> int:
    try:
        with open(high_water_path(), encoding="utf-8") as fh:
            return int((json.load(fh) or {}).get("image_id") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


def record_high_water(value: int) -> int:
    """Запомнить «наибольший выданный номер фото» вне баз (только растёт). Возвращает записанное."""
    value = max(int(value or 0), read_high_water())
    path = high_water_path()
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"image_id": value, "at": datetime.now(timezone.utc).strftime("%d.%m.%Y %H:%M:%S UTC")}, fh)
        os.replace(tmp, path)
    except OSError:
        pass
    return value


def _max_of(path: Optional[str], queries: tuple[str, ...]) -> int:
    if not path or not os.path.isfile(path):
        return 0
    best = 0
    try:
        conn = sqlite3.connect(_ro_uri(path), uri=True, timeout=30)
    except sqlite3.Error:
        return 0
    try:
        for sql in queries:
            try:
                row = conn.execute(sql).fetchone()
            except sqlite3.Error:
                continue
            best = max(best, int(row[0] or 0) if row else 0)
    finally:
        conn.close()
    return best


def _max_numbered_file(folder: str) -> int:
    best = 0
    try:
        with os.scandir(folder) as it:
            for entry in it:
                m = _NUMBERED_FILE.match(entry.name)
                if m:
                    best = max(best, int(m.group(1)))
    except OSError:
        pass
    return best


def issued_image_id_ceiling(*, collector_paths: tuple[Optional[str], ...] = (),
                            analysis_paths: tuple[Optional[str], ...] = ()) -> int:
    """Наибольший номер фото, который уже где-то выдан: базы сбора и анализа, файлы, запись вне баз."""
    from . import config

    best = read_high_water()
    for path in collector_paths:
        best = max(best, _max_of(path, ("SELECT MAX(image_id) FROM images",)))
    for path in analysis_paths:
        best = max(best, _max_of(path, ("SELECT MAX(image_id) FROM analysis_images",
                                        "SELECT MAX(image_id) FROM faces")))
    return max(best, _max_numbered_file(config.raw_all_dir()))


def protect_image_ids(collector_path: str, ceiling: int) -> Optional[int]:
    """Строка-заглушка с номером ``ceiling``, если в базе сбора номера ниже. Возвращает её номер или None."""
    from .clock import stamp

    conn = sqlite3.connect(collector_path, timeout=30)
    try:
        current = int(conn.execute("SELECT COALESCE(MAX(image_id), 0) FROM images").fetchone()[0])
        if ceiling <= current:
            return None
        now = stamp()
        url = f"{PLACEHOLDER_PREFIX}{ceiling}"
        row: dict[str, Any] = {"image_id": ceiling, "source_url": url, "source_url_key": url,
                               "download_status": "deleted", "source_type": "restore",
                               "error": f"заглушка: номера до {ceiling} уже выданы до восстановления копии — не фото"}
        # схема копии может быть старой (миграции — при следующем открытии): обязательные столбцы — по факту
        info = conn.execute("PRAGMA table_info(images)").fetchall()
        names = {r[1] for r in info}
        row = {k: v for k, v in row.items() if k in names}
        for _cid, name, col_type, notnull, default, _pk in info:
            if name in row or not notnull or default is not None:
                continue
            kind = (col_type or "").upper()
            row[name] = now if name.endswith("_at") and "TEXT" in kind else (0 if kind in ("INTEGER", "REAL") else "")
        with conn:
            conn.execute(f"INSERT OR IGNORE INTO images ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
                         list(row.values()))
        return ceiling
    finally:
        conn.close()


def drop_passed_placeholders(collector_path: str) -> int:
    """Убрать заглушки, выше которых уже есть настоящие строки (номер больше уже не нужен)."""
    if not os.path.isfile(collector_path):
        return 0
    conn = sqlite3.connect(collector_path, timeout=30)
    try:
        with conn:
            cur = conn.execute(
                "DELETE FROM images WHERE source_url_key LIKE ? AND image_id < (SELECT MAX(image_id) FROM images "
                "WHERE source_url_key NOT LIKE ?)", (PLACEHOLDER_PREFIX + "%", PLACEHOLDER_PREFIX + "%"))
        return int(cur.rowcount or 0)
    except sqlite3.Error:
        return 0
    finally:
        conn.close()


# --- связь баз сбора и анализа ---------------------------------------------------------------------


def pair_link(collector_path: str, analysis_path: str) -> dict[str, int]:
    """Связь пары баз (только чтение): ``orphans`` — строки анализа с номером, которого нет в базе сбора;
    ``sha_mismatch`` — номер есть, но sha256 другой (лицо привязано к чужому снимку), без отбракованных;
    ``url_new_bytes`` — тоже другой sha256, но прежний снимок база сбора знает (``image_files``): тот же адрес
    позже отдал новые байты, строка сбора перешла на них, а старый файл лежит рядом (``<номер>_2``) — это
    не ошибка (сервер, 05.12.2026: ложная тревога «номер выдан повторно»); ``rows`` — строк анализа с номером."""
    out = {"orphans": 0, "sha_mismatch": 0, "url_new_bytes": 0, "rows": 0}
    if not (os.path.isfile(collector_path) and os.path.isfile(analysis_path)):
        return out
    conn = sqlite3.connect(_ro_uri(collector_path), uri=True, timeout=30)
    try:
        conn.execute("ATTACH DATABASE ? AS a", (_ro_uri(analysis_path),))
        out["rows"] = int(conn.execute(
            "SELECT COUNT(*) FROM a.analysis_images WHERE image_id IS NOT NULL").fetchone()[0])
        out["orphans"] = int(conn.execute(
            "SELECT COUNT(*) FROM a.analysis_images x LEFT JOIN images i ON i.image_id = x.image_id "
            "WHERE x.image_id IS NOT NULL AND i.image_id IS NULL").fetchone()[0])
        differ = ("FROM a.analysis_images x JOIN images i ON i.image_id = x.image_id "
                  "WHERE COALESCE(x.source_kind, 'image') = 'image' AND x.status != 'rejected' "
                  "AND i.sha256 IS NOT NULL AND x.sha256 != i.sha256")
        known = "EXISTS (SELECT 1 FROM image_files f WHERE f.sha256 = x.sha256)"
        out["sha_mismatch"] = int(conn.execute(f"SELECT COUNT(*) {differ} AND NOT {known}").fetchone()[0])
        out["url_new_bytes"] = int(conn.execute(f"SELECT COUNT(*) {differ} AND {known}").fetchone()[0])
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return out


def _has_rows(path: str, table: str) -> bool:
    if not os.path.isfile(path):
        return False
    try:
        conn = sqlite3.connect(_ro_uri(path), uri=True, timeout=30)
    except sqlite3.Error:
        return False
    try:
        return conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None
    except sqlite3.Error:
        return False
    finally:
        conn.close()


_COPY_NAME = re.compile(r"^(?P<base>.+?\.sqlite)\.(?P<label>[A-Za-z][\w-]*)\.(?P<stamp>\d{8}T\d{6}Z)\.bak$")


def find_partner(source: str, kind: str) -> Optional[str]:
    """Копия другой базы «из того же момента»: соседний файл папки обновления или копия с той же меткой
    (daily, pre-restore…) не дальше 6 часов. None — не нашлась."""
    from . import config

    other = os.path.basename(config.analysis_db_path() if kind == COLLECTOR_DB else config.db_path())
    folder = os.path.dirname(os.path.abspath(source))
    sibling = os.path.join(folder, other)
    if os.path.basename(source) == os.path.basename(
            config.db_path() if kind == COLLECTOR_DB else config.analysis_db_path()) and os.path.isfile(sibling):
        return sibling
    m = _COPY_NAME.match(os.path.basename(source))
    if not m:
        return None
    moment = datetime.strptime(m.group("stamp"), "%Y%m%dT%H%M%SZ")
    best: Optional[tuple[float, str]] = None
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    for name in names:
        c = _COPY_NAME.match(name)
        if not c or c.group("base") != other or c.group("label") != m.group("label"):
            continue
        gap = abs((datetime.strptime(c.group("stamp"), "%Y%m%dT%H%M%SZ") - moment).total_seconds())
        if gap <= 6 * 3600 and (best is None or gap < best[0]):
            best = (gap, os.path.join(folder, name))
    return best[1] if best else None


def _check_copy(source: str) -> dict[str, Any]:
    """Проверки одной копии; ``RestoreRefused`` — нельзя."""
    from . import config
    from .analysis_db import ANALYSIS_MIGRATIONS
    from .db.migrations import MIGRATIONS

    source = os.path.abspath(source)
    if not os.path.isfile(source):
        raise RestoreRefused(f"нет файла {source}")
    kind = backup_kind(source)
    if kind is None:
        raise RestoreRefused(f"{source}: не копия database.sqlite или analysis.sqlite")
    check = integrity_check(source)
    if check != "ok":
        raise RestoreRefused(f"{source}: копия повреждена (integrity_check: {check[:200]})")
    chain = MIGRATIONS if kind == COLLECTOR_DB else ANALYSIS_MIGRATIONS
    version, names = _schema_of(source, kind)
    known = {m.version: m.name for m in chain}
    latest = chain[-1].version
    if version > latest:
        raise RestoreRefused(f"{source}: схема v{version} новее кода (v{latest}) — обновите программу")
    foreign = [n for n in names if n not in known.values()]
    if foreign:
        raise RestoreRefused(f"{source}: миграции другой цепочки ({', '.join(foreign[:3])}) — код её не откроет")
    target = os.path.abspath(config.db_path() if kind == COLLECTOR_DB else config.analysis_db_path())
    return {"source": source, "kind": kind, "target": target, "schema": version, "latest": latest,
            "check": check, "bytes": os.path.getsize(source)}


def restore_plan(source: str, partner: Optional[str] = None) -> dict[str, Any]:
    """Проверить копию (и копию второй базы — ``partner``) и сказать, что будет сделано.

    Проверки: файл есть и это база сбора или анализа; ``PRAGMA integrity_check`` = ok; цепочка миграций
    копии — этого кода и не новее его. Связь баз — по номеру и sha256 снимка: ``link`` — для пары копий
    или для копии с текущей второй базой. ``needs_pair`` — вторая база есть и в ней данные, а пары нет:
    восстановление одной базы без второй — только с ``force`` (решение владельца 04.12.2026)."""
    from . import config

    plan = _check_copy(source)
    other_target = os.path.abspath(config.analysis_db_path() if plan["kind"] == COLLECTOR_DB else config.db_path())
    plan["other_target"] = other_target
    plan["partner"] = None
    if partner:
        second = _check_copy(partner)
        if second["kind"] == plan["kind"]:
            raise RestoreRefused(f"{partner}: это тоже копия {plan['kind']} — нужна копия второй базы")
        plan["partner"] = second
    collector = plan["source"] if plan["kind"] == COLLECTOR_DB else (
        plan["partner"]["source"] if plan["partner"] else other_target)
    analysis = plan["source"] if plan["kind"] == ANALYSIS_DB else (
        plan["partner"]["source"] if plan["partner"] else other_target)
    plan["link"] = pair_link(collector, analysis)
    if plan["kind"] == COLLECTOR_DB and not plan["partner"]:
        # номера, на которые анализ уже ссылается, а в копии их ещё нет: без защиты выдались бы снова
        copy_max = _max_of(plan["source"], ("SELECT MAX(image_id) FROM images",))
        plan["beyond_copy"] = _count_above(other_target, copy_max)
    other_has_data = _has_rows(other_target, "analysis_images" if plan["kind"] == COLLECTOR_DB else "images")
    plan["needs_pair"] = bool(other_has_data and not plan["partner"])
    plan["suggested_partner"] = None if plan["partner"] else find_partner(plan["source"], plan["kind"])
    return plan


def _count_above(analysis_path: str, image_id: int) -> int:
    if not os.path.isfile(analysis_path):
        return 0
    conn = sqlite3.connect(_ro_uri(analysis_path), uri=True, timeout=30)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM analysis_images WHERE image_id > ?", (image_id,)).fetchone()[0])
    except sqlite3.Error:
        return 0
    finally:
        conn.close()


def _replace_from_copy(source: str, target: str, moment: datetime) -> Optional[str]:
    """Заменить ``target`` копией ``source``: сначала страховочная копия текущей (откат отката)."""
    safety = None
    if os.path.isfile(target):
        folder = _backups_dir(target)
        os.makedirs(folder, exist_ok=True)
        safety = os.path.join(folder, f"{os.path.basename(target)}.{RESTORE_SAFETY_LABEL}."
                                      f"{moment.strftime('%Y%m%dT%H%M%SZ')}.bak")
        vacuum_into(target, safety)  # с содержимым WAL: ничего из текущей базы не теряется
    tmp = f"{target}.restore.tmp"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    conn = sqlite3.connect(_ro_uri(source), uri=True)
    try:
        if os.path.exists(tmp):
            os.remove(tmp)
        conn.execute("VACUUM INTO ?", (tmp,))  # согласованная копия, без -wal копии
    finally:
        conn.close()
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    for suffix in ("-wal", "-shm"):
        if os.path.exists(target + suffix):
            os.remove(target + suffix)  # журнал старой базы к новому файлу не относится
    os.replace(tmp, target)
    return safety


def restore_backup(source: str, *, partner: Optional[str] = None, force: bool = False,
                   now: Optional[datetime] = None) -> dict[str, Any]:
    """Вернуть базу (или пару баз) из копии. Текущая база перед заменой сама копируется в
    ``backups/<имя>.pre-restore.<UTC>.bak`` (откат отката), замена — атомарный rename.

    Одна база без второй, когда во второй есть данные, — отказ без ``force``. После восстановления базы
    сбора номера фото не выдаются повторно (заглушка с «потолком выданных», см. выше).
    Пока идёт сбор или анализ — отказ (``RestoreRefused``); на время замены замки сбора и анализа
    берутся этим процессом. После замены база догоняет схему при первом открытии (обычные миграции)."""
    from . import config
    from .analysis.config import lock_path as analysis_lock_path
    from .analysis.lock import AnalysisLockedError, analysis_lock
    from .analysis_background import follow_lock_path
    from .locks import LockBusy, ProcessLock

    plan = restore_plan(source, partner)
    if plan["needs_pair"] and not force:
        hint = (f"восстановите пару: python -m scraper db restore {plan['source']} {plan['suggested_partner']} --yes"
                if plan["suggested_partner"] else "укажите копию второй базы вторым файлом")
        raise RestoreRefused(
            f"восстановление только {'базы сбора' if plan['kind'] == COLLECTOR_DB else 'базы анализа'} без второй "
            f"базы рассинхронизирует их (связь по номеру и sha256 фото): {hint}; или добавьте --force")
    busy = _busy_locks(plan["kind"])
    if busy:
        raise RestoreRefused(f"сейчас идёт: {', '.join(busy)} — остановите (python -m scraper stop) и повторите")
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    jobs = [(plan["source"], plan["target"], plan["kind"])]
    if plan["partner"]:
        jobs.append((plan["partner"]["source"], plan["partner"]["target"], plan["partner"]["kind"]))
    collector_target = os.path.abspath(config.db_path())
    analysis_target = os.path.abspath(config.analysis_db_path())
    safeties: dict[str, Optional[str]] = {}
    placeholder = None
    try:
        with ProcessLock(config.collector_lock_path(), purpose="db restore"), \
                ProcessLock(follow_lock_path(), purpose="db restore"), \
                analysis_lock(analysis_lock_path(config.analysis_db_path())):
            # потолок — до замены: прежние базы ещё на месте
            ceiling = issued_image_id_ceiling(collector_paths=(collector_target,),
                                              analysis_paths=(analysis_target,))
            for src, target, kind in jobs:
                safeties[kind] = _replace_from_copy(src, target, moment)
            checks = {kind: quick_check(target) for _src, target, kind in jobs}
            if any(kind == COLLECTOR_DB for _s, _t, kind in jobs) and checks.get(COLLECTOR_DB) == "ok":
                restored_analysis = (analysis_target,) if os.path.isfile(analysis_target) else ()
                ceiling = max(ceiling, issued_image_id_ceiling(analysis_paths=restored_analysis))
                record_high_water(ceiling)
                placeholder = protect_image_ids(collector_target, ceiling)
    except (LockBusy, AnalysisLockedError) as exc:
        raise RestoreRefused(f"база занята: {exc}") from exc
    bad = {k: v for k, v in checks.items() if v != "ok"}
    if bad:
        raise RuntimeError(f"после восстановления quick_check: {bad} (прежние базы — {safeties})")
    return {**plan, "safety_copy": safeties.get(plan["kind"]), "safety_copies": safeties,
            "restored_check": checks[plan["kind"]], "id_placeholder": placeholder}


def backup_daily(db_path: str, *, now: Optional[datetime] = None, keep_daily: int = 7,
                 keep_weekly: int = 4, force: bool = False) -> dict[str, Any]:
    """Ежедневная копия: ``backups/<имя>.daily.<UTC>.bak`` + quick_check + ротация.

    Уже есть копия за сегодня (UTC) — новая не делается (``force`` — сделать всё равно).
    Копия, не прошедшая quick_check, удаляется, а функция поднимает ``RuntimeError``.
    Возвращает ``{"path": …, "created": bool, "check": "ok", "removed": [...]}``.
    """
    if not os.path.isfile(db_path):
        raise FileNotFoundError(db_path)
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    existing = _daily_files(db_path)
    today = moment.strftime("%Y%m%d")
    if not force and existing and existing[0][0].strftime("%Y%m%d") == today:
        removed = prune_daily_backups(db_path, keep_daily=keep_daily, keep_weekly=keep_weekly)
        return {"path": existing[0][1], "created": False, "check": None, "removed": removed}
    folder = _backups_dir(db_path)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{os.path.basename(db_path)}.{DAILY_LABEL}."
                                f"{moment.strftime('%Y%m%dT%H%M%SZ')}.bak")
    vacuum_into(db_path, dest)
    check = quick_check(dest)
    if check != "ok":
        os.remove(dest)
        raise RuntimeError(f"копия {dest} не прошла quick_check: {check}")
    removed = prune_daily_backups(db_path, keep_daily=keep_daily, keep_weekly=keep_weekly)
    return {"path": dest, "created": True, "check": check, "removed": removed}


# --- экспорт ручной разметки (F10) ---------------------------------------------------------------

LABELS_DIRNAME = "labels"
LABELS_PREFIX = "analysis.labels."
_LABELS_RE = re.compile(r"^analysis\.labels\.(\d{8}T\d{6}Z)\.sqlite$")
# что разметил человек: таблица → условие отбора (None — все строки)
LABEL_TABLES: tuple[tuple[str, Optional[str]], ...] = (
    ("manual_labels", None),
    ("manual_faces", None),
    ("manual_best_face", None),
    ("manual_face_constraints", None),
    ("manual_person_assignments", None),
    ("face_dup_decisions", "source = 'manual'"),
    ("face_dup_face_decisions", "source = 'manual'"),
    ("review_flags", "resolved_by LIKE 'manual:%'"),
)
_FACE_COLUMNS = ("face_id", "face_a", "face_b", "best_face_id")


def labels_dir(database_dir: str) -> str:
    return os.path.join(database_dir, "backups", LABELS_DIRNAME)


def latest_labels_export(database_dir: str) -> Optional[str]:
    folder = labels_dir(database_dir)
    try:
        names = sorted(n for n in os.listdir(folder) if _LABELS_RE.match(n))
    except OSError:
        return None
    return os.path.join(folder, names[-1]) if names else None


def _labels_digest(conn: sqlite3.Connection, tables: list[str]) -> str:
    import hashlib

    h = hashlib.sha256()
    for table in sorted(tables):
        h.update(table.encode())
        for row in conn.execute(f'SELECT * FROM "{table}" ORDER BY 1'):
            h.update(repr(row).encode("utf-8"))
    return h.hexdigest()


def _export_digest(path: str) -> Optional[str]:
    try:
        conn = sqlite3.connect(_ro_uri(path), uri=True)
        try:
            row = conn.execute("SELECT value FROM export_meta WHERE key = 'digest'").fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def export_labels(analysis_path: str, *, now: Optional[datetime] = None) -> dict[str, Any]:
    """Небольшая отдельная база с ручной разметкой: ``backups/labels/analysis.labels.<UTC>.sqlite``.

    Таблицы ``LABEL_TABLES`` (только строки, поставленные человеком) и ``faces_ref`` — sha256 снимка и
    рамка каждого упомянутого лица, чтобы разметку можно было привязать заново и без базы анализа.
    Разметка не менялась с прошлого экспорта — новый файл не пишется. Экспорты не удаляются никогда.
    Возвращает ``{"path", "created": bool, "rows": {таблица: строк}}``.
    """
    if not os.path.isfile(analysis_path):
        raise FileNotFoundError(analysis_path)
    database_dir = os.path.dirname(os.path.abspath(analysis_path))
    folder = labels_dir(database_dir)
    os.makedirs(folder, exist_ok=True)
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    dest = os.path.join(folder, f"{LABELS_PREFIX}{moment.strftime('%Y%m%dT%H%M%SZ')}.sqlite")
    tmp = f"{dest}.tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    out = sqlite3.connect(tmp)
    rows: dict[str, int] = {}
    try:
        out.execute("ATTACH DATABASE ? AS src", (_ro_uri(analysis_path),))
        present = {r[0] for r in out.execute("SELECT name FROM src.sqlite_master WHERE type = 'table'")}
        face_refs: list[str] = []
        for table, where in LABEL_TABLES:
            if table not in present:
                continue
            columns = {r[1] for r in out.execute(f"PRAGMA src.table_info('{table}')")}
            if where and where.split()[0] not in columns:
                continue
            out.execute(f'CREATE TABLE "{table}" AS SELECT * FROM src."{table}"'
                        + (f" WHERE {where}" if where else ""))
            rows[table] = int(out.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            face_refs += [f'SELECT "{c}" FROM "{table}"' for c in _FACE_COLUMNS if c in columns]
        if "faces" in present and face_refs:
            out.execute("CREATE TABLE faces_ref AS SELECT face_id, sha256, image_id, x, y, w, h FROM src.faces "
                        f"WHERE face_id IN ({' UNION '.join(face_refs)})")
            rows["faces_ref"] = int(out.execute("SELECT COUNT(*) FROM faces_ref").fetchone()[0])
        digest = _labels_digest(out, list(rows))
        out.execute("CREATE TABLE export_meta (key TEXT PRIMARY KEY, value TEXT)")
        out.executemany("INSERT INTO export_meta VALUES (?, ?)", [
            ("digest", digest), ("source", os.path.abspath(analysis_path)),
            ("created_at", moment.strftime("%d.%m.%Y %H:%M:%S UTC")), ("rows", json.dumps(rows))])
        out.commit()
        out.execute("DETACH DATABASE src")
    except BaseException:
        out.close()
        os.remove(tmp)
        raise
    out.close()
    previous = latest_labels_export(database_dir)
    if previous and _export_digest(previous) == digest:
        os.remove(tmp)  # своя временная копия: разметка не менялась
        return {"path": previous, "created": False, "rows": rows}
    os.replace(tmp, dest)
    return {"path": dest, "created": True, "rows": rows}


# --- ежедневное обслуживание из фонового потока (F10) -------------------------------------------

DAILY_CARE_LOCK = "daily_care.lock"
# идёт сбор/анализ — копию откладываем, но не дольше: копия чтением (VACUUM INTO в WAL) писателей не держит
DAILY_FORCE_AFTER_HOURS = 24.0


def daily_due(paths: tuple[str, ...], *, now: Optional[datetime] = None) -> Optional[float]:
    """Нужна ли сегодня копия: None — за сегодня (UTC) у всех баз есть; иначе возраст самой старой из
    последних копий в часах (``inf`` — копий нет)."""
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    today = moment.strftime("%Y%m%d")
    worst: Optional[float] = None
    for path in paths:
        if not os.path.isfile(path):
            continue
        files = _daily_files(path)
        if files and files[0][0].strftime("%Y%m%d") == today:
            continue
        age = (moment - files[0][0]).total_seconds() / 3600 if files else float("inf")
        worst = age if worst is None else max(worst, age)
    return worst


def daily_care(collector_path: str, analysis_path: str, *, busy: Optional[str] = None,
               now: Optional[datetime] = None, log: Any = print) -> dict[str, Any]:
    """Раз в сутки: копии обеих баз (7 дневных + 4 недельных), экспорт ручной разметки, «наибольший
    выданный номер фото». ``busy`` — что сейчас пишет в базы: тогда копия ждёт, но не дольше
    ``DAILY_FORCE_AFTER_HOURS`` от прошлой. Несколько процессов сразу — делает один (замок в ``run/``).
    Возвращает ``{"done": bool, "why": str, "copies": [...], "labels": ...}``; ошибки — в журнал ошибок."""
    from . import config
    from .errors import report
    from .locks import LockBusy, ProcessLock

    skipped: dict[str, Any] = {"done": False, "why": "", "copies": [], "labels": None}
    age = daily_due((collector_path, analysis_path), now=now)
    if age is None:
        return {**skipped, "why": "за сегодня копии есть"}
    if busy and age < DAILY_FORCE_AFTER_HOURS:
        return {**skipped, "why": f"ждёт: {busy}"}
    lock = ProcessLock(os.path.join(config.run_dir_beside(collector_path), DAILY_CARE_LOCK), purpose="daily_care")
    try:
        lock.acquire()
    except LockBusy:
        return {**skipped, "why": "делает другой процесс"}
    result: dict[str, Any] = {"done": True, "why": "", "copies": [], "labels": None}
    try:
        for path in (collector_path, analysis_path):
            if not os.path.isfile(path):
                continue
            try:
                res = backup_daily(path, now=now)
            except Exception as exc:  # noqa: BLE001 — одна база не мешает другой
                report("daily_backup", path, f"{type(exc).__name__}: {exc}", quiet=True)
                log(f"[!] ежедневная копия {os.path.basename(path)} не удалась: {exc}")
                continue
            if res["created"]:
                result["copies"].append(res["path"])
                log(f"[*] Ежедневная копия базы: {res['path']}")
        if os.path.isfile(collector_path):
            record_high_water(_max_of(collector_path, ("SELECT MAX(image_id) FROM images",)))
            if not busy:
                drop_passed_placeholders(collector_path)
        if os.path.isfile(analysis_path):
            try:
                result["labels"] = export_labels(analysis_path, now=now)
            except Exception as exc:  # noqa: BLE001
                report("labels_export", analysis_path, f"{type(exc).__name__}: {exc}", quiet=True)
                log(f"[!] экспорт ручной разметки не удался: {exc}")
    finally:
        lock.release()
    return result
