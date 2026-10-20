"""Порядок в базах: дубли открытых флагов, архив старых ответов моделей, ежедневные копии.

Функции для обслуживания (CLI их вызывает; здесь только логика). Ничего не удаляется
без следа: флаги закрываются (``resolved_by = 'migration:dedupe'``), старые ответы
моделей переносятся в ``prediction_archive``; копии баз — ``VACUUM INTO`` с проверкой.
"""

from __future__ import annotations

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
