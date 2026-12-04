"""Обслуживание датасета: проверка целостности, уборка сирот, миграция, сводка.

Принцип «ничего не теряем»:

* ``verify`` только читает и сообщает;
* ``sweep`` без ``apply`` только сообщает; с ``apply`` недописанные ``*.tmp``
  удаляет (это обрывки записи, а не данные), файлы без строк в БД **переносит**
  в карантин ``collector/orphans/``, строки без файлов помечает ``deleted``
  (README: «файл убран с диска, метаданные сохранены»);
* ``migrate`` сначала делает копию БД; ``dry_run`` гоняет миграции на копии и
  оригинал не трогает вообще.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from . import config
from .activity import log as activity_log
from .db.repository import effective_run
from .storage import is_incoming
from .db import (
    LATEST_VERSION,
    Database,
    apply_migrations,
    current_version,
)
from .db.backup import backup_database

TMP_SUFFIX = ".tmp"
# недописанный .tmp моложе этого может принадлежать живому процессу записи
TMP_MIN_AGE_SECONDS = 600


@dataclass
class Report:
    """Итог проверки: ``problems`` — что не так (пусто = всё хорошо)."""

    title: str
    checks: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def render(self) -> str:
        lines = [f"== {self.title}: {'OK' if self.ok else 'ЕСТЬ ПРОБЛЕМЫ'}"]
        for key, value in self.checks.items():
            lines.append(f"   {key}: {value}")
        for problem in self.problems:
            lines.append(f"[!] {problem}")
        for action in self.actions:
            lines.append(f"[+] {action}")
        return "\n".join(lines)


def _walk_files(root: str) -> list[str]:
    if not os.path.isdir(root):
        return []
    out = []
    for base, _dirs, names in os.walk(root):
        for name in names:
            if name.startswith(".") and not name.endswith(TMP_SUFFIX):
                continue  # .DS_Store и прочие служебные файлы системы — не фото и не сироты
            out.append(os.path.join(base, name))
    return out


# запись реестра без файла, если у этого содержимого нет ни одной живой строки, а удалённые есть:
# файл ушёл в карантин (лиц нет, склейка дублей) — это ожидаемое состояние, а не поломка; restore-deleted
# вернёт файл на тот же путь, и реестр должен его помнить (иначе следующая встреча — вторая копия)
_QUARANTINED_SQL = (
    "NOT EXISTS (SELECT 1 FROM images i WHERE i.sha256 = image_files.sha256 "
    "AND i.download_status IN ('downloaded', 'duplicate')) "
    "AND EXISTS (SELECT 1 FROM images i WHERE i.sha256 = image_files.sha256 AND i.download_status = 'deleted')"
)


def _quarantined_shas(db: Database) -> set[str]:
    return {r["sha256"] for r in db.query_all(f"SELECT sha256 FROM image_files WHERE {_QUARANTINED_SQL}")}


def _rel(path: str) -> str:
    return config.relative_to_dataset(path)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- verify ------------------------------------------------------------------


def verify(db: Database, *, hash_files: bool = False, lock_held_by_other: bool = False) -> Report:
    """Согласованность БД и файлов. Только чтение."""
    report = Report("verify")
    data_dir = config.data_dir()
    quick = db.query_one("PRAGMA quick_check")
    report.checks["sqlite quick_check"] = quick[0] if quick else "?"
    if quick and quick[0] != "ok":
        report.problems.append(f"SQLite quick_check: {quick[0]}")

    report.checks["schema"] = f"v{current_version(db)} (код знает v{LATEST_VERSION})"

    rows = db.query_all(
        "SELECT image_id, path, sha256 FROM images WHERE download_status = 'downloaded'"
    )
    missing = [r for r in rows if not r["path"] or not os.path.isfile(os.path.join(data_dir, r["path"]))]
    report.checks["images downloaded"] = len(rows)
    if missing:
        report.problems.append(
            f"строки downloaded без файла: {len(missing)} (первые id: "
            f"{[int(r['image_id']) for r in missing[:5]]}) — sweep --apply пометит deleted"
        )

    files = db.query_all("SELECT sha256, path FROM image_files")
    report.checks["image_files"] = len(files)
    quarantined = _quarantined_shas(db)
    bad_hash = []
    missing_files = []
    in_quarantine = 0
    for row in files:
        absolute = os.path.join(data_dir, row["path"])
        if not os.path.isfile(absolute):
            if row["sha256"] in quarantined:
                in_quarantine += 1
            else:
                missing_files.append(row["sha256"])
            continue
        if hash_files and sha256_file(absolute) != row["sha256"]:
            bad_hash.append(row["path"])
    report.checks["в карантине (файл убран, строки deleted — это не ошибка)"] = in_quarantine
    if missing_files:
        report.problems.append(f"реестр image_files без файла: {len(missing_files)}")
    if bad_hash:
        report.problems.append(f"sha256 файла не совпадает с реестром: {len(bad_hash)} ({bad_hash[:3]})")
    if hash_files:
        report.checks["sha256 файлов проверено"] = len(files) - len(missing_files)

    orphan_dups = db.query_one(
        """
        SELECT COUNT(*) AS n FROM images d
         WHERE d.download_status = 'duplicate'
           AND (d.duplicate_of IS NULL
                OR NOT EXISTS (SELECT 1 FROM images o WHERE o.image_id = d.duplicate_of))
        """
    )["n"]
    if orphan_dups:
        report.problems.append(f"дубликаты без оригинала (duplicate_of пуст/битый): {orphan_dups}")

    dup_files = db.query_one(
        "SELECT COUNT(*) AS n FROM (SELECT sha256 FROM images WHERE download_status='downloaded' "
        "AND sha256 IS NOT NULL GROUP BY sha256 HAVING COUNT(DISTINCT path) > 1)"
    )["n"]
    report.checks["одно содержимое в нескольких файлах"] = dup_files

    if not lock_held_by_other:
        stuck = db.query_one("SELECT COUNT(*) AS n FROM links WHERE status = 'parsing'")["n"]
        running = db.query_one("SELECT COUNT(*) AS n FROM runs WHERE status = 'running'")["n"]
        report.checks["links parsing (без живого сборщика)"] = stuck
        report.checks["runs running (без живого сборщика)"] = running
        if stuck or running:
            report.actions.append(
                "следующий run сам вернёт брошенные страницы в очередь и закроет прогоны"
            )

    on_disk = {
        _rel(p) for p in _walk_files(config.raw_all_dir()) if not p.endswith(TMP_SUFFIX)
    }
    known = {r["path"] for r in files} | {
        r["path"] for r in db.query_all("SELECT DISTINCT path FROM images WHERE path IS NOT NULL")
    }
    orphans = sorted(on_disk - known)
    report.checks["файлов в raw_all"] = len(on_disk)
    if orphans:
        report.problems.append(
            f"файлы без строки в БД: {len(orphans)} (например {orphans[:3]}) — sweep --apply "
            "перенесёт в карантин"
        )
    tmps = [p for p in _walk_files(config.raw_all_dir()) if p.endswith(TMP_SUFFIX)]
    if tmps:
        report.problems.append(f"недописанные *.tmp: {len(tmps)}")
    return report


# --- sweep -------------------------------------------------------------------


def sweep(db: Database, *, apply: bool = False, tmp_min_age: float = TMP_MIN_AGE_SECONDS) -> Report:
    """Сироты: *.tmp, файлы без строк, строки без файлов. Без apply — только отчёт."""
    report = Report("sweep" + (" --apply" if apply else " (пробный, ничего не меняю)"))
    data_dir = config.data_dir()
    now = time.time()
    raw_all = config.raw_all_dir()

    tmps = [p for p in _walk_files(raw_all) if p.endswith(TMP_SUFFIX)]
    old_tmps = [p for p in tmps if now - os.path.getmtime(p) >= tmp_min_age]
    report.checks["*.tmp (старше порога)"] = f"{len(old_tmps)} из {len(tmps)}"
    if apply:
        for path in old_tmps:
            try:
                os.remove(path)
            except OSError:
                continue
        if old_tmps:
            report.actions.append(f"удалено недописанных *.tmp: {len(old_tmps)}")

    known = {
        r["path"]
        for r in db.query_all("SELECT path FROM image_files")
    } | {r["path"] for r in db.query_all("SELECT DISTINCT path FROM images WHERE path IS NOT NULL")}
    # .incoming — байты до номера (D-096): свежие ещё ждут записи строки другим процессом
    orphans = sorted(
        p for p in _walk_files(raw_all) if not p.endswith(TMP_SUFFIX) and _rel(p) not in known
        and not (is_incoming(p) and now - os.path.getmtime(p) < tmp_min_age)
    )
    report.checks["файлы без строк"] = len(orphans)
    if orphans and apply:
        quarantine = config.orphans_dir()
        moved = 0
        for path in orphans:
            rel = os.path.relpath(path, raw_all)
            dest = os.path.join(quarantine, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if os.path.exists(dest):
                continue
            shutil.move(path, dest)
            moved += 1
        report.actions.append(f"перенесено в карантин {quarantine}: {moved}")
    elif orphans:
        report.problems.append(f"файлы без строк: {len(orphans)} (apply → карантин)")

    lost = [
        r for r in db.query_all(
            "SELECT image_id, path FROM images WHERE download_status = 'downloaded'"
        )
        if not r["path"] or not os.path.isfile(os.path.join(data_dir, r["path"]))
    ]
    report.checks["строки downloaded без файла"] = len(lost)
    if lost and apply:
        from .db import ImageRepository

        touched = ImageRepository(db).mark_files_deleted({r["path"] for r in lost if r["path"]})
        report.actions.append(f"помечено deleted (метаданные сохранены): {touched}")
    elif lost:
        report.problems.append(f"строки без файла: {len(lost)} (apply → deleted)")

    quarantined = _quarantined_shas(db)
    missing_registry = [
        r["sha256"] for r in db.query_all("SELECT sha256, path FROM image_files")
        if not os.path.isfile(os.path.join(data_dir, r["path"]))
    ]
    # карантин sweep не трогает: после restore-deleted файл вернётся на путь из реестра
    stale_registry = [sha for sha in missing_registry if sha not in quarantined]
    report.checks["реестр image_files без файла"] = len(stale_registry)
    report.checks["реестр: файлы в карантине (не трогаю)"] = len(missing_registry) - len(stale_registry)
    if stale_registry and apply:
        with db.transaction():
            for sha in stale_registry:
                db.execute("DELETE FROM image_files WHERE sha256 = ?", (sha,))
        report.actions.append(
            f"убрано из реестра (файла нет; следующая встреча байтов запишет заново): {len(stale_registry)}"
        )
    activity_log("sweep", raw_all, json.dumps(report.checks, ensure_ascii=False), level="ok")
    return report


# --- migrate -----------------------------------------------------------------

_COUNT_TABLES = ("images", "links", "runs", "blocked_attempts")


def _counts(conn: sqlite3.Connection) -> dict[str, int]:
    out: dict[str, int] = {}
    for table in _COUNT_TABLES:
        try:
            out[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        except sqlite3.Error:
            out[table] = -1
    return out


def migrate(path: Optional[str] = None, *, dry_run: bool = False, hash_files: bool = False) -> Report:
    """Перевести БД старой схемы на текущую с проверкой.

    ``dry_run``: копия во временный каталог рядом с БД → миграции на копии →
    сверка → копия удаляется; оригинал не открывается на запись.
    Иначе: бэкап в ``backups/`` → миграции → та же сверка. Строки старых таблиц
    должны сохраниться все, реестр файлов — покрыть всё скачанное.
    """
    path = os.path.abspath(path or config.db_path())
    report = Report("migrate" + (" --dry-run" if dry_run else ""))
    if not os.path.isfile(path):
        report.problems.append(f"нет файла БД: {path}")
        return report
    # dry-run читает оригинал только через mode=ro: даже закрытие соединения не
    # должно сливать WAL в файл (раньше байты database.sqlite менялись)
    source = Database(path, read_only=dry_run)
    try:
        before_version = current_version(source)
        before = _counts(source.conn)
        report.checks["версия до"] = before_version
        report.checks["строк до"] = before
        if dry_run:
            # копия — во временный каталог системы: в каталог данных ничего не пишем
            workdir = tempfile.mkdtemp(prefix="migrate-dry-run-")
            target_path = backup_database(source, workdir, label=f"dryrun-v{before_version}")
        else:
            backup = backup_database(
                source, os.path.join(os.path.dirname(path), "backups"),
                label=f"premigrate-v{before_version}",
            )
            report.actions.append(f"резервная копия: {backup}")
            target_path = path
    finally:
        source.close()

    target = Database(target_path)
    try:
        applied = apply_migrations(target)
        report.checks["применено миграций"] = applied or "нет (уже последняя версия)"
        after = _counts(target.conn)
        report.checks["строк после"] = after
        for table, n in before.items():
            if n >= 0 and after.get(table) != n:
                report.problems.append(f"{table}: было {n}, стало {after.get(table)}")
        distinct = target.query_one(
            "SELECT COUNT(DISTINCT sha256) AS n FROM images "
            "WHERE download_status='downloaded' AND sha256 IS NOT NULL AND path IS NOT NULL"
        )["n"]
        registry = target.query_one("SELECT COUNT(*) AS n FROM image_files")["n"]
        report.checks["реестр image_files / уникальных sha256"] = f"{registry} / {distinct}"
        if registry < distinct:
            report.problems.append(f"реестр файлов неполный: {registry} < {distinct}")
        if hash_files:
            checked = verify(target, hash_files=True)
            report.problems.extend(p for p in checked.problems if "sha256" in p)
            report.checks["sha256 файлов"] = checked.checks.get("sha256 файлов проверено")
        report.checks["версия после"] = current_version(target)
    finally:
        target.close()
    if dry_run:
        shutil.rmtree(os.path.dirname(target_path), ignore_errors=True)
        report.actions.append("пробный прогон: оригинал не тронут, копия удалена")
    activity_log("migrate", path, json.dumps(report.checks, ensure_ascii=False, default=str),
                 level="ok" if report.ok else "warn")
    return report


# --- status ------------------------------------------------------------------


def status(db: Database) -> dict[str, Any]:
    """Сводка для ``python -m scraper status`` (и JSON для скриптов)."""
    from .db import ImageRepository, LinkRepository

    images = ImageRepository(db)
    links = LinkRepository(db)
    out: dict[str, Any] = {
        "db": db.path,
        "schema": current_version(db),
        "collector_running_pid": _collecting_pid(),
        "links": links.stats(),
        "images": images.stats()["by_download_status"],
        "image_files": db.query_one("SELECT COUNT(*) AS n FROM image_files")["n"],
        "downloads": {
            row["status"]: row["n"]
            for row in db.query_all("SELECT status, COUNT(*) AS n FROM downloads GROUP BY status")
        },
        "paused_domains": [
            {"domain": r["domain"], "until": r["backoff_until"],
             "captcha_hits": r["captcha_hits"], "errors": r["consecutive_errors"]}
            for r in db.query_all(
                "SELECT * FROM sites WHERE backoff_until > ? ORDER BY backoff_until", (time.time(),)
            )
        ],
        # оборванный прогон (процесса нет, в базе ещё running) — показываем interrupted
        "runs": [
            {k: row[k] for k in ("run_id", "status", "url", "started_at", "finished_at",
                                 "saved", "stop_reason", "stats_json")}
            for row in (effective_run(dict(r)) for r in db.query_all("SELECT * FROM runs ORDER BY run_id DESC LIMIT 5"))
        ],
    }
    try:
        usage = shutil.disk_usage(config.raw_all_dir() if os.path.isdir(config.raw_all_dir()) else ".")
        out["disk_free_mb"] = usage.free // (1024 * 1024)
    except OSError:
        pass
    return out


def _collecting_pid():
    from .locks import collecting_pid

    return collecting_pid()  # любой из идущих сборов (D-082)
