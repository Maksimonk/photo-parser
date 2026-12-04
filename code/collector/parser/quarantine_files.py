"""Карантин удалённых фото: объём и ручная очистка (F8, решение владельца 4.12.2026).

Карантин — ``<data>/collector/deleted/<время>[-метка]/``: туда уходят файлы снимков «лиц нет»
(D-078) и худших копий при склейке дублей (D-076); рядом ``manifest.json`` (что откуда, ``deleted_at``).
Внутри папки файл лежит по своему прежнему пути относительно ``data/`` (``collector/raw_all/123.jpg``).

* ``summary`` — только читает: сколько файлов и байт, самая старая партия, сколько старше 30 дней;
* ``purge`` — **только вручную** (команда ``scraper quarantine purge`` или кнопка дашборда) и по
  умолчанию ``dry_run``: удаляет файлы партий карантина старше N дней. Это необратимо, поэтому
  вызывающий сначала показывает объём и спрашивает подтверждение. Строки в базе не удаляются:
  у строк этих файлов (статус ``deleted``) в ``metadata_json.quarantine_purged`` пишется
  «удалено из карантина <дата>»; ``manifest.json`` партии остаётся и получает ``purged_at``.

Автоматически здесь ничего не удаляется.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import time
from typing import Any, Iterator, Optional

from . import config

DELETED_DIRNAME = "deleted"  # то же, что analysis.photo_base.DELETED_DIRNAME
MANIFEST = "manifest.json"
DEFAULT_OLDER_THAN_DAYS = 30
_STAMP_LEN = len("20261204-040000")


def quarantine_root(data_dir: str) -> str:
    return os.path.join(data_dir, config.COLLECTOR_DIRNAME, DELETED_DIRNAME)


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return _dt.datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def _read_manifest(folder: str) -> Optional[dict[str, Any]]:
    try:
        with open(os.path.join(folder, MANIFEST), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def batch_time(folder: str, manifest: Optional[dict[str, Any]] = None) -> float:
    """Когда партия ушла в карантин: ``deleted_at`` из manifest, иначе время из имени папки,
    иначе время изменения папки. (Время файла не годится: перенос сохраняет время загрузки.)"""
    manifest = manifest if manifest is not None else _read_manifest(folder)
    if manifest:
        try:
            return float(manifest["deleted_at"])
        except (KeyError, TypeError, ValueError):
            pass
    name = os.path.basename(folder.rstrip(os.sep))
    try:
        return _dt.datetime.strptime(name[:_STAMP_LEN], "%Y%m%d-%H%M%S").timestamp()
    except ValueError:
        return os.path.getmtime(folder)


def _batches(data_dir: str) -> Iterator[str]:
    root = quarantine_root(data_dir)
    if not os.path.isdir(root):
        return
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path) and not name.startswith("."):
            yield path


def _batch_files(folder: str) -> list[tuple[str, int]]:
    """Файлы партии (без manifest.json): (путь относительно папки партии = прежний путь в data/, байт)."""
    out = []
    for base, _dirs, names in os.walk(folder):
        for name in names:
            path = os.path.join(base, name)
            rel = os.path.relpath(path, folder)
            if rel == MANIFEST:
                continue
            try:
                out.append((rel.replace(os.sep, "/"), os.path.getsize(path)))
            except OSError:
                continue
    return out


def summary(data_dir: str, *, now: Optional[float] = None) -> dict[str, Any]:
    """Объём карантина (только чтение). Контракт: files, bytes, oldest (iso|None),
    older_than: {"30": {files, bytes}}; плюс batches и orphans (сироты sweep — для сведения)."""
    now = time.time() if now is None else now
    out: dict[str, Any] = {"files": 0, "bytes": 0, "oldest": None, "batches": 0,
                           "older_than": {str(DEFAULT_OLDER_THAN_DAYS): {"files": 0, "bytes": 0}}}
    oldest: Optional[float] = None
    border = now - DEFAULT_OLDER_THAN_DAYS * 86400
    for folder in _batches(data_dir):
        files = _batch_files(folder)
        if not files:
            continue
        when = batch_time(folder)
        size = sum(n for _p, n in files)
        out["batches"] += 1
        out["files"] += len(files)
        out["bytes"] += size
        oldest = when if oldest is None else min(oldest, when)
        if when < border:
            bucket = out["older_than"][str(DEFAULT_OLDER_THAN_DAYS)]
            bucket["files"] += len(files)
            bucket["bytes"] += size
    out["oldest"] = _iso(oldest)
    orphans = os.path.join(data_dir, config.COLLECTOR_DIRNAME, config.ORPHANS_DIRNAME)
    o_files = _batch_files(orphans) if os.path.isdir(orphans) else []
    out["orphans"] = {"files": len(o_files), "bytes": sum(n for _p, n in o_files)}
    return out


def _db_path_for(data_dir: str) -> str:
    if os.path.abspath(data_dir) == os.path.abspath(config.data_dir()):
        return config.db_path()
    return os.path.join(data_dir, config.DATABASE_DIRNAME, config.DB_FILENAME)


def purge(data_dir: str, *, older_than_days: int, dry_run: bool = True, now: Optional[float] = None,
          db_path: Optional[str] = None) -> dict[str, Any]:
    """Удалить файлы партий карантина старше ``older_than_days`` дней. ``dry_run`` (по умолчанию) —
    только посчитать. Необратимо: вызывающий показывает объём и спрашивает подтверждение.

    Строки базы не удаляются: строкам этих файлов (``deleted``) — пометка «удалено из карантина <дата>»
    (``metadata_json.quarantine_purged``), партии — ``purged_at`` в manifest.json."""
    if older_than_days < 1:
        raise ValueError("срок — не меньше 1 дня")
    now = time.time() if now is None else now
    border = now - older_than_days * 86400
    stamp = _dt.datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    note = f"удалено из карантина {stamp}"
    res: dict[str, Any] = {"dry_run": dry_run, "older_than_days": older_than_days, "batches": 0,
                           "files": 0, "bytes": 0, "rows_marked": 0, "errors": 0, "folders": []}
    plan: list[tuple[str, list[tuple[str, int]]]] = []
    for folder in _batches(data_dir):
        files = _batch_files(folder)
        if not files or batch_time(folder) >= border:
            continue
        plan.append((folder, files))
        res["batches"] += 1
        res["files"] += len(files)
        res["bytes"] += sum(n for _p, n in files)
        res["folders"].append(os.path.relpath(folder, data_dir))
    if dry_run or not plan:
        return res

    from .activity import log as activity_log
    from .db import Database

    path = db_path or _db_path_for(data_dir)
    db = Database(path) if os.path.isfile(path) else None
    try:
        for folder, files in plan:
            removed: list[str] = []
            for rel, _size in files:
                try:
                    os.remove(os.path.join(folder, rel))
                    removed.append(rel)
                except FileNotFoundError:
                    removed.append(rel)
                except OSError:
                    res["errors"] += 1
            _prune_empty_dirs(folder)
            if db is not None and removed:
                res["rows_marked"] += _mark_rows(db, removed, now=now, note=note)
            _note_manifest(folder, removed, now=now, note=note)
            activity_log("quarantine_purged", folder, f"файлов {len(removed)}", level="warn")
    finally:
        if db is not None:
            db.close()
    return res


def _mark_rows(db: Any, paths: list[str], *, now: float, note: str) -> int:
    from .db.models import utcnow

    value = json.dumps({"at": _iso(now), "note": note}, ensure_ascii=False)
    touched = 0
    with db.transaction():
        for start in range(0, len(paths), 500):
            chunk = paths[start:start + 500]
            cursor = db.execute(
                "UPDATE images SET metadata_json = json_set(COALESCE(metadata_json, '{}'), "
                "'$.quarantine_purged', json(?)), updated_at = ? "
                f"WHERE download_status = 'deleted' AND path IN ({','.join('?' * len(chunk))})",
                (value, utcnow(), *chunk),
            )
            touched += cursor.rowcount or 0
    return touched


def _note_manifest(folder: str, removed: list[str], *, now: float, note: str) -> None:
    manifest = _read_manifest(folder) or {}
    manifest["purged_at"] = now
    manifest["purged_note"] = note
    manifest["purged_files"] = sorted(set(manifest.get("purged_files") or []) | set(removed))
    tmp = os.path.join(folder, MANIFEST + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(folder, MANIFEST))


def _prune_empty_dirs(folder: str) -> None:
    for base, _dirs, _names in sorted(os.walk(folder), key=lambda t: -len(t[0])):
        if base != folder:
            try:
                os.rmdir(base)
            except OSError:
                pass


def human_bytes(n: int) -> str:
    size = float(n)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if size < 1024 or unit == "ГБ":
            return f"{size:.0f} {unit}" if unit == "Б" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} ГБ"


def parse_days(text: str) -> int:
    """``30d`` / ``30`` → 30."""
    raw = (text or "").strip().lower().rstrip("d").rstrip("д")
    days = int(raw)
    if days < 1:
        raise ValueError(text)
    return days


# --- команда ``scraper quarantine list | purge --older-than 30d [--yes] [--dry-run] [--json]`` --------


def run_cli(ns: Any, *, out: Any = print, ask: Any = input, data_dir: Optional[str] = None) -> int:
    """0 — готово/ничего не нужно; 1 — отказ (нет подтверждения); 2 — неверные аргументы."""
    data_dir = data_dir or config.data_dir()
    as_json = bool(getattr(ns, "json", False))
    if ns.quarantine_action == "list":
        info = summary(data_dir)
        if as_json:
            out(json.dumps(info, ensure_ascii=False, indent=1))
            return 0
        old = info["older_than"][str(DEFAULT_OLDER_THAN_DAYS)]
        out(f"Карантин {quarantine_root(data_dir)}: партий {info['batches']}, файлов {info['files']}, "
            f"{human_bytes(info['bytes'])}; самая старая — {info['oldest'] or 'нет'}")
        out(f"  старше {DEFAULT_OLDER_THAN_DAYS} дней: файлов {old['files']}, {human_bytes(old['bytes'])}")
        if info["orphans"]["files"]:
            out(f"  сироты sweep (collector/orphans, не очищаются): файлов {info['orphans']['files']}, "
                f"{human_bytes(info['orphans']['bytes'])}")
        return 0
    try:
        days = parse_days(ns.older_than)
    except ValueError:
        out(f"[!] --older-than: ожидаю число дней, например 30d (получено {ns.older_than!r})")
        return 2
    plan = purge(data_dir, older_than_days=days, dry_run=True)
    if as_json and (ns.dry_run or not ns.yes):
        out(json.dumps(plan, ensure_ascii=False, indent=1))
    if not plan["files"]:
        if not as_json:
            out(f"[*] Карантин: партий старше {days} дней нет — удалять нечего")
        return 0
    if not as_json:
        out(f"[*] Карантин старше {days} дней: партий {plan['batches']}, файлов {plan['files']}, "
            f"{human_bytes(plan['bytes'])}")
        for folder in plan["folders"][:10]:
            out(f"    {folder}")
        if len(plan["folders"]) > 10:
            out(f"    … и ещё {len(plan['folders']) - 10}")
    if ns.dry_run:
        return 0
    if not ns.yes:
        try:
            answer = ask(f"Удалить эти файлы НАВСЕГДА ({human_bytes(plan['bytes'])})? Вернуть их будет "
                         "нельзя. Введите «да»: ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("да", "yes", "y", "д"):
            out("[*] Ничего не удалено (без подтверждения; для скриптов — --yes)")
            return 1
    done = purge(data_dir, older_than_days=days, dry_run=False)
    if as_json:
        out(json.dumps(done, ensure_ascii=False, indent=1))
    else:
        out(f"[+] Удалено из карантина: файлов {done['files']}, {human_bytes(done['bytes'])}; строк в базе "
            f"помечено «удалено из карантина»: {done['rows_marked']}"
            + (f"; не удалось удалить: {done['errors']}" if done["errors"] else ""))
    return 0


def add_cli(sub: Any) -> None:
    """Подкоманда ``quarantine`` для ``python -m scraper``."""
    qp = sub.add_parser("quarantine", help="карантин удалённых фото: list — объём; purge --older-than 30d — "
                                           "удалить старые файлы (необратимо, с подтверждением)")
    qp.add_argument("quarantine_action", choices=("list", "purge"))
    qp.add_argument("--older-than", default=f"{DEFAULT_OLDER_THAN_DAYS}d",
                    help=f"старше скольких дней (по умолчанию {DEFAULT_OLDER_THAN_DAYS}d)")
    qp.add_argument("--yes", action="store_true", help="не спрашивать подтверждение")
    qp.add_argument("--dry-run", action="store_true", help="только показать, что было бы удалено")
    qp.add_argument("--json", action="store_true")
    qp.set_defaults(func=lambda ns: run_cli(ns))
