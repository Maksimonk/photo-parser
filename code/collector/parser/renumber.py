"""Старые сырые файлы — на номера (D-096): ``raw_all/ab/cd/<sha256>.<ext>`` → ``raw_all/<image_id>.<ext>``.

Новые фото сразу ложатся по номеру (``storage.py``); эта команда переводит то, что скачано раньше
(в том числе 20-значные имена первых версий). Видео — так же: ``videos/<video_id>.<ext>``.

* Номер файла — наименьший ``image_id`` строки, которая скачала эти байты (``downloaded``); нет
  такой — наименьший среди дублей. Нет строк вообще — запись реестра не трогается (её подберёт ``sweep``).
* Перенос — ``os.replace`` в том же каталоге (мгновенно, без копий), затем пути в базе сбора
  (``image_files``, ``images`` — и у дублей) и в базе анализа (``analysis_images``, ``analysis_videos``).
* Обрыв посреди работы безопасен: повторный запуск находит уже перенесённый файл по номеру и
  сверке sha256 и только дописывает путь в базу.
* Сбор и анализ в это время не идут (замки берутся); перед изменениями — копии обеих баз
  (``database/backups``). Без ``--apply`` — только отчёт.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Iterator, Optional

from . import config
from .storage import INCOMING_DIRNAME, _fsync_dir, numbered_path

CHUNK = 500


@dataclass
class _Move:
    sha256: str
    old: str  # путь от корня датасета
    number: int
    ext: str


@dataclass
class RenumberReport:
    apply: bool
    images_todo: int = 0
    images_done: int = 0
    images_moved: int = 0
    videos_todo: int = 0
    videos_moved: int = 0
    no_owner: int = 0
    deleted: int = 0
    missing: list[str] = field(default_factory=list)
    dirs_removed: int = 0
    backups: list[str] = field(default_factory=list)

    def render(self) -> str:
        head = "renumber-files --apply" if self.apply else "renumber-files (пробный, ничего не меняю)"
        lines = [head,
                 f"  фото уже по номерам: {self.images_done}",
                 f"  фото перенести: {self.images_todo}" + (f", перенесено: {self.images_moved}" if self.apply else ""),
                 f"  видео перенести: {self.videos_todo}" + (f", перенесено: {self.videos_moved}" if self.apply else "")]
        if self.deleted:
            lines.append(f"  файлы удалены раньше (строки deleted, метаданные целы): {self.deleted}")
        if self.no_owner:
            lines.append(f"  в реестре без строк фото (не трогаю, это для sweep): {self.no_owner}")
        if self.missing:
            lines.append(f"  файла нет на диске (не трогаю, это для sweep): {len(self.missing)}, "
                         f"например {self.missing[:3]}")
        if self.dirs_removed:
            lines.append(f"  убрано пустых папок старой раскладки: {self.dirs_removed}")
        for path in self.backups:
            lines.append(f"  копия базы: {path}")
        if not self.apply and (self.images_todo or self.videos_todo):
            lines.append("  перенести: python -m scraper renumber-files --apply")
        return "\n".join(lines)


def _is_numbered(rel: str, folder_rel: str, number: int) -> bool:
    return (os.path.dirname(rel) == folder_rel
            and re.fullmatch(rf"{number}(_\d+)?", os.path.splitext(os.path.basename(rel))[0]) is not None)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _already_moved(folder: str, number: int, ext: str, sha: str) -> Optional[str]:
    """Обрыв между переносом и записью в базу: файл уже лежит под номером — найти по sha256."""
    candidates = [os.path.join(folder, f"{number}{ext}")]
    n = 2
    while os.path.lexists(candidates[-1]):
        candidates.append(os.path.join(folder, f"{number}_{n}{ext}"))
        n += 1
    for path in candidates[:-1]:
        try:
            if _sha256(path) == sha:
                return path
        except OSError:
            continue
    return None


def _pending_or_missing(move: _Move, folder: str, missing: list[str]) -> bool:
    """Нужен ли перенос: старый файл на месте или уже перенесён (обрыв) — да; пропал — в ``missing``."""
    if os.path.isfile(os.path.join(config.data_dir(), move.old)):
        return True
    if _already_moved(folder, move.number, move.ext, move.sha256) is not None:
        return True
    missing.append(move.old)
    return False


def plan_images(db, missing: list[str]) -> tuple[list[_Move], int, int, int]:
    """(что перенести, сколько уже по номерам, записей реестра без строк фото, удалённых раньше)."""
    folder_rel = os.path.relpath(config.raw_all_dir(), config.data_dir())
    rows = db.query_all(
        "SELECT f.sha256, f.path, "
        "(SELECT MIN(i.image_id) FROM images i WHERE i.sha256 = f.sha256 AND i.download_status = 'downloaded') AS own, "
        "(SELECT MIN(i.image_id) FROM images i WHERE i.sha256 = f.sha256 AND i.download_status != 'deleted') AS any_id, "
        "(SELECT COUNT(*) FROM images i WHERE i.sha256 = f.sha256) AS rows_n "
        "FROM image_files f")
    moves: list[_Move] = []
    done = no_owner = deleted = 0
    for r in rows:
        number = r["own"] if r["own"] is not None else r["any_id"]
        if number is None:
            if r["rows_n"]:
                deleted += 1  # файл удалён раньше (строки deleted, метаданные целы) — переносить нечего
            else:
                no_owner += 1
            continue
        if _is_numbered(r["path"], folder_rel, int(number)):
            done += 1
            continue
        move = _Move(r["sha256"], r["path"], int(number), os.path.splitext(r["path"])[1].lower())
        if _pending_or_missing(move, config.raw_all_dir(), missing):
            moves.append(move)
    return moves, done, no_owner, deleted


def plan_videos(db, missing: list[str]) -> list[_Move]:
    folder_rel = os.path.join(os.path.relpath(config.collector_dir(), config.data_dir()), "videos")
    try:
        rows = db.query_all("SELECT path, MIN(sha256) AS sha256, MIN(video_id) AS number FROM videos GROUP BY path")
    except Exception:  # noqa: BLE001 — старая схема без видео
        return []
    folder = os.path.join(config.collector_dir(), "videos")
    moves = [_Move(r["sha256"], r["path"], int(r["number"]), os.path.splitext(r["path"])[1].lower())
             for r in rows if not _is_numbered(r["path"], folder_rel, int(r["number"]))]
    return [m for m in moves if _pending_or_missing(m, folder, missing)]


def _chunks(items: list[_Move]) -> Iterator[list[_Move]]:
    for start in range(0, len(items), CHUNK):
        yield items[start:start + CHUNK]


def _move_chunk(chunk: list[_Move], folder: str, report: RenumberReport) -> list[tuple[_Move, str]]:
    root = config.data_dir()
    done: list[tuple[_Move, str]] = []
    for move in chunk:
        src = os.path.join(root, move.old)
        if os.path.isfile(src):
            dst = numbered_path(folder, move.number, move.ext)
            os.replace(src, dst)
        else:
            dst = _already_moved(folder, move.number, move.ext, move.sha256)
            if dst is None:  # пропал между планом и переносом
                if move.old not in report.missing:
                    report.missing.append(move.old)
                continue
        done.append((move, os.path.relpath(dst, root)))
    _fsync_dir(folder)
    return done


def _open_analysis():
    path = config.analysis_db_path()
    if not os.path.isfile(path):
        return None
    from .db import Database

    return Database(path)


def renumber(db, *, apply: bool = False) -> RenumberReport:
    """Перевести файлы на номера. Замки и копии баз — у вызывающего (``run_renumber``)."""
    report = RenumberReport(apply=apply)
    image_moves, report.images_done, report.no_owner, report.deleted = plan_images(db, report.missing)
    video_moves = plan_videos(db, report.missing)
    report.images_todo, report.videos_todo = len(image_moves), len(video_moves)
    if not apply:
        return report
    if image_moves or video_moves:
        _apply_moves(db, image_moves, video_moves, report)
    report.dirs_removed = (remove_empty_hash_dirs(config.raw_all_dir())
                           + remove_empty_hash_dirs(os.path.join(config.collector_dir(), "videos")))
    return report


def _apply_moves(db, image_moves: list[_Move], video_moves: list[_Move], report: RenumberReport) -> None:
    adb = _open_analysis()
    try:
        raw_all = config.raw_all_dir()
        for chunk in _chunks(image_moves):
            done = _move_chunk(chunk, raw_all, report)
            with db.transaction():
                for move, new in done:
                    db.execute("UPDATE image_files SET path = ? WHERE sha256 = ?", (new, move.sha256))
                    db.execute("UPDATE images SET path = ? WHERE path = ?", (new, move.old))
            if adb is not None:
                with adb.transaction():
                    for move, new in done:
                        adb.execute("UPDATE analysis_images SET path = ? WHERE sha256 = ?", (new, move.sha256))
            report.images_moved += len(done)
        videos = os.path.join(config.collector_dir(), "videos")
        for chunk in _chunks(video_moves):
            done = _move_chunk(chunk, videos, report)
            with db.transaction():
                for move, new in done:
                    db.execute("UPDATE videos SET path = ? WHERE path = ?", (new, move.old))
            if adb is not None:
                with adb.transaction():
                    for move, new in done:
                        adb.execute("UPDATE analysis_videos SET path = ? WHERE path = ?", (new, move.old))
            report.videos_moved += len(done)
    finally:
        if adb is not None:
            adb.close()


_HEX2 = re.compile(r"^[0-9a-f]{2}$")


def remove_empty_hash_dirs(folder: str) -> int:
    """Пустые ``ab/`` и ``ab/cd/`` старой раскладки; ничего, кроме пустых двухзначных папок, не трогает."""
    removed = 0
    if not os.path.isdir(folder):
        return 0
    for base, _dirs, _files in os.walk(folder, topdown=False):
        if base == folder:
            continue
        rel = os.path.relpath(base, folder).split(os.sep)
        if INCOMING_DIRNAME in rel or not all(_HEX2.match(part) for part in rel):
            continue
        try:
            if os.listdir(base) == [".DS_Store"]:  # служебный файл Finder — не содержимое
                os.remove(os.path.join(base, ".DS_Store"))
            os.rmdir(base)  # только пустую
            removed += 1
        except OSError:
            pass
    return removed


class Busy(RuntimeError):
    """Идёт сбор или анализ — файлы переносить нельзя."""


def run_renumber(*, apply: bool, db_path: Optional[str] = None) -> RenumberReport:
    """Команда целиком: без ``apply`` — отчёт; с ``apply`` — замки сбора и анализа, копии баз, перенос."""
    from .db import initialize_database
    from .locks import LockBusy, ProcessLock, any_collecting, is_locked

    db = initialize_database(db_path or None, verbose=False)
    try:
        if not apply:
            return renumber(db, apply=False)
        if any_collecting():
            raise Busy("идёт сбор — переносите файлы, когда он закончится")
        for label, path in (("анализ", config.analysis_lock_path()),
                            ("фоновый анализ", config.analysis_follow_lock_path())):
            if is_locked(path):
                raise Busy(f"идёт {label} — переносите файлы, когда он закончится")
        try:
            with ProcessLock(config.collector_lock_path(), purpose="renumber"), \
                    ProcessLock(config.analysis_lock_path(), purpose="renumber"):
                preview = renumber(db, apply=False)
                backups: list[str] = []
                if preview.images_todo or preview.videos_todo:
                    backups = _backup_both(db)
                report = renumber(db, apply=True)
                report.backups = backups
                return report
        except LockBusy as busy:
            raise Busy(f"замок занят ({busy}) — сбор или анализ идёт") from busy
    finally:
        db.close()


def _backup_both(db) -> list[str]:
    from .db.migrations import pre_migration_backup

    out = [p for p in (pre_migration_backup(db, "renumber"),) if p]
    adb = _open_analysis()
    if adb is not None:
        try:
            path = pre_migration_backup(adb, "renumber")
            if path:
                out.append(path)
        finally:
            adb.close()
    return out
