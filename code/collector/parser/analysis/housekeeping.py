"""Суточная уборка базы фото (ревью 4.12, п. 7; задача владельца «фото меньше минимального размера»).

Раз в сутки в ``DAILY_HOUR`` (04:00 по местному времени; дашборд был выключен — при первой проверке после
04:00) в карантин ``collector/deleted/<время>-<метка>/`` уходят:

* снимки «лиц нет» — те же условия, что у автоудаления D-078 (``photo_base._AUTO_ONLY``: анализ закончен,
  ручного на снимке нет, из карантина не возвращали); только при настройке «Автоматически удалять
  фотографии без лиц»;
* скачанные снимки с шириной ИЛИ высотой меньше настроек ``min_image_width`` / ``min_image_height``
  (по умолчанию 300 × 300) — причина «слишком мелкая картинка». Их же убирает и старт прохода анализа
  (``quarantine_small``): анализ не тратит время на то, что владелец не хранит.

Ночной сбор не мешается: пакеты по ``BATCH`` снимков, у каждого — короткая транзакция базы сбора;
база занята (сбор пишет) — файлы пакета возвращаются на место, отступ ``BACKOFF_SECONDS`` × попытка, не
вышло за ``RETRIES`` попыток — остальное в следующий раз. Не трогаются: файлы моложе ``MIN_AGE_MINUTES``
минут (их, возможно, ещё пишет сбор или разбирает анализ), снимки, которые анализ разбирает прямо сейчас
(задание ``in_progress``), снимки с ручными метками и решениями (их число — в журнал). Ничего не
стирается: вернуть — ``python -m scraper restore-deleted <папка карантина>`` (``photo_base.restore_deleted``).

Состояние — ``<database>/housekeeping.json`` (когда была последняя уборка и её итог).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from .. import config as base_config
from ..db.connection import Database, is_transient_db_error

DAILY_HOUR = 4
MIN_AGE_MINUTES = 24 * 60.0  # сутки: с файлом точно не работает идущий сбор (решение владельца 4.12)
BATCH = 50
RETRIES = 5  # попыток на пакет, когда база сбора занята
BACKOFF_SECONDS = 20.0
BATCH_PAUSE_SECONDS = 0.2  # между пакетами — уступить сбору
BUSY_TIMEOUT_MS = 2000  # ждать замок базы сбора недолго: занята — отступить, а не стоять в очереди
STATE_FILENAME = "housekeeping.json"
SMALL_TAG = "small"
NO_FACE_TAG = "no-face"
NO_FACE_REASON = "лиц нет — суточная уборка в 04:00 (настройка «Автоматически удалять фотографии без лиц»)"
_lock = threading.Lock()


def small_reason(width: int, height: int) -> str:
    return (f"слишком мелкая картинка — меньше {width}×{height} px "
            "(настройки min_image_width / min_image_height)")


def min_size() -> tuple[int, int]:
    """(ширина, высота) из настроек; не заданы — по умолчанию (300 × 300; тесты — 0 × 0: не проверять)."""
    from ..settings import default_min_image_size

    width, height = default_min_image_size()
    try:
        from ..settings import load_settings

        st = load_settings()
        if st.min_image_width is not None:
            width = max(0, int(st.min_image_width))
        if st.min_image_height is not None:
            height = max(0, int(st.min_image_height))
    except Exception:  # noqa: BLE001 — битые настройки: правило по умолчанию
        pass
    return width, height


@dataclass
class Picked:
    """Кого убрать и сколько оставлено (и почему)."""

    shas: list[str] = field(default_factory=list)
    manual: int = 0  # ручные метки / решения — не трогаются
    young: int = 0  # файл моложе MIN_AGE_MINUTES
    busy: int = 0  # анализ разбирает прямо сейчас

    def as_dict(self) -> dict[str, int]:
        return {"photos": len(self.shas), "manual": self.manual, "young": self.young, "busy": self.busy}


def _chunks(items: list[Any], size: int = 900) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


# на снимке есть ручное: ручное лицо, ручные метки, решения человека по дублям и людям, разобранные
# человеком флаги проверки — такие снимки уборка не трогает (решение владельца)
_MANUAL_FACE = """
    f.detector = 'manual'
    OR EXISTS (SELECT 1 FROM manual_labels l WHERE l.face_id = f.face_id AND l.superseded_by IS NULL)
    OR EXISTS (SELECT 1 FROM manual_best_face b WHERE b.face_id = f.face_id AND b.superseded_by IS NULL)
    OR EXISTS (SELECT 1 FROM manual_person_assignments a WHERE a.face_id = f.face_id AND a.superseded_by IS NULL)
    OR EXISTS (SELECT 1 FROM manual_face_constraints c WHERE (c.face_a = f.face_id OR c.face_b = f.face_id)
               AND c.superseded_by IS NULL)
    OR EXISTS (SELECT 1 FROM face_dup_face_decisions d WHERE d.face_id = f.face_id AND d.source = 'manual'
               AND d.superseded_by IS NULL)
    OR EXISTS (SELECT 1 FROM face_dup_decisions d WHERE (d.face_a = f.face_id OR d.face_b = f.face_id)
               AND d.source = 'manual' AND d.superseded_by IS NULL)
    OR EXISTS (SELECT 1 FROM excluded_faces e WHERE e.face_id = f.face_id AND e.source = 'manual')
    OR EXISTS (SELECT 1 FROM review_flags r WHERE r.face_id = f.face_id AND r.resolved_by LIKE 'manual:%')
"""


def manual_shas(adb: Optional[Database], shas: list[str]) -> set[str]:
    """Снимки из ``shas`` с ручными метками или решениями (база анализа; нет её — ничего)."""
    if adb is None or not shas:
        return set()
    out: set[str] = set()
    for chunk in _chunks(sorted(set(shas))):
        marks = ", ".join("?" * len(chunk))
        out |= {r["sha256"] for r in adb.query_all(
            f"SELECT DISTINCT f.sha256 FROM faces f WHERE f.sha256 IN ({marks}) AND ({_MANUAL_FACE})", chunk)}
        out |= {r["sha256"] for r in adb.query_all(
            f"SELECT DISTINCT m.sha256 FROM manual_faces m WHERE m.sha256 IN ({marks})", chunk)}
    return out


def busy_shas(adb: Optional[Database], shas: list[str]) -> set[str]:
    """Снимки, которые анализ разбирает прямо сейчас (задание в работе)."""
    if adb is None or not shas:
        return set()
    out: set[str] = set()
    for chunk in _chunks(sorted(set(shas))):
        out |= {r["sha256"] for r in adb.query_all(
            f"SELECT DISTINCT sha256 FROM analysis_jobs WHERE status = 'in_progress' "
            f"AND sha256 IN ({', '.join('?' * len(chunk))})", chunk)}
    return out


def _young(data_dir: str, path: str, now: float, min_age: float) -> bool:
    try:
        return now - os.path.getmtime(os.path.join(data_dir, path)) < min_age * 60.0
    except OSError:
        return False  # файла нет — строке всё равно в карантин (файлов 0, статус deleted)


def small_candidates(collector_path: str, adb: Optional[Database], *, data_dir: str, now: float,
                     size: Optional[tuple[int, int]] = None, min_age: float = MIN_AGE_MINUTES,
                     skip_busy: bool = True) -> Picked:
    """Скачанные снимки меньше минимального размера (ширина ИЛИ высота), которые можно убрать сейчас."""
    from .photo_base import KEEP_KEY

    width, height = size if size is not None else min_size()
    picked = Picked()
    if (width <= 0 and height <= 0) or not collector_path or not os.path.isfile(collector_path):
        return picked
    cdb = Database(collector_path, read_only=True)
    try:
        rows = cdb.query_all(
            "SELECT sha256, path FROM images WHERE download_status IN ('downloaded', 'duplicate') "
            "AND path IS NOT NULL AND sha256 IS NOT NULL AND width IS NOT NULL AND height IS NOT NULL "
            "AND ((? > 0 AND width < ?) OR (? > 0 AND height < ?)) "
            f"AND json_extract(COALESCE(metadata_json, '{{}}'), '$.{KEEP_KEY}') IS NULL "
            "ORDER BY image_id", (width, width, height, height))
    finally:
        cdb.close()
    return _filter(rows, adb, data_dir=data_dir, now=now, min_age=min_age, skip_busy=skip_busy)


def _filter(rows: list[Any], adb: Optional[Database], *, data_dir: str, now: float, min_age: float,
            skip_busy: bool) -> Picked:
    picked = Picked()
    paths: dict[str, set[str]] = {}
    for r in rows:
        paths.setdefault(r["sha256"], set()).add(r["path"])
    shas = sorted(paths)
    manual = manual_shas(adb, shas)
    busy = busy_shas(adb, shas) if skip_busy else set()
    for sha in shas:
        if sha in manual:
            picked.manual += 1
        elif sha in busy:
            picked.busy += 1
        elif any(_young(data_dir, p, now, min_age) for p in paths[sha]):
            picked.young += 1
        else:
            picked.shas.append(sha)
    return picked


def no_face_candidates(adb: Database, collector_path: str, *, data_dir: str, now: float,
                       min_age: float = MIN_AGE_MINUTES) -> Picked:
    """Снимки «лиц нет» по условиям автоудаления D-078 (``photo_base.auto_candidates``) — старше ``min_age``."""
    from .photo_base import auto_candidates

    if not collector_path or not os.path.isfile(collector_path):
        return Picked()
    ids = auto_candidates(adb, collector_path)
    if not ids:
        return Picked()
    rows: list[Any] = []
    for chunk in _chunks(ids):
        rows += adb.query_all(
            f"SELECT sha256, path FROM col.images WHERE image_id IN ({', '.join('?' * len(chunk))}) "
            "AND path IS NOT NULL AND sha256 IS NOT NULL", chunk)
    # ручное и «в работе» _AUTO_ONLY уже исключил
    return _filter(rows, None, data_dir=data_dir, now=now, min_age=min_age, skip_busy=False)


def quarantine_in_batches(collector_path: str, shas: list[str], *, data_dir: str, now: float, tag: str,
                          reason: str, quarantine_root: Optional[str] = None, batch: Optional[int] = None,
                          retries: int = RETRIES, backoff: Optional[float] = None,
                          pause: float = BATCH_PAUSE_SECONDS, busy_timeout_ms: int = BUSY_TIMEOUT_MS,
                          sleep: Callable[[float], None] = time.sleep,
                          log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """Как ``photo_base.quarantine_photos``, но пакетами и во время сбора: файлы пакета — в карантин, строки
    сбора — ``deleted`` короткой транзакцией; база занята — файлы назад, отступ, повтор. ``manifest.json``
    папки карантина дописывается после каждого пакета (``restore_deleted`` возвращает и часть)."""
    import shutil

    from ..db import ImageRepository
    from .photo_base import DELETED_DIRNAME

    batch = max(1, int(batch or BATCH))
    backoff = BACKOFF_SECONDS if backoff is None else float(backoff)
    out: dict[str, Any] = {"photos": 0, "files": 0, "deleted": 0, "deferred": 0, "backoffs": 0, "quarantine": None}
    todo = sorted(set(shas))
    if not todo:
        return out
    stamp = _dt.datetime.fromtimestamp(now).strftime("%Y%m%d-%H%M%S")
    root = quarantine_root or os.path.join(base_config.collector_dir(), DELETED_DIRNAME)
    quarantine = os.path.join(root, stamp + (f"-{tag}" if tag else ""))
    manifest: list[dict[str, Any]] = []
    cdb = Database(collector_path, busy_timeout_ms=busy_timeout_ms)
    try:
        start, attempt = 0, 0
        while start < len(todo):
            chunk = todo[start:start + batch]
            files = cdb.query_all(
                "SELECT image_id, path, source_url, sha256, download_status FROM images WHERE sha256 IN "
                f"({', '.join('?' * len(chunk))}) AND path IS NOT NULL "
                "AND download_status IN ('downloaded', 'duplicate')", chunk)
            moved: list[tuple[str, str]] = []
            for path in sorted({r["path"] for r in files}):
                src, dest = os.path.join(data_dir, path), os.path.join(quarantine, path)
                if os.path.isfile(src) and not os.path.exists(dest):
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    shutil.move(src, dest)
                    moved.append((src, dest))
            try:
                touched = ImageRepository(cdb).mark_files_deleted({r["path"] for r in files})
            except Exception as exc:
                for src, dest in reversed(moved):  # строка сбора не изменилась — файл на место
                    if not os.path.exists(src):
                        shutil.move(dest, src)
                if not is_transient_db_error(exc):
                    raise
                attempt += 1
                out["backoffs"] += 1
                if attempt > retries:
                    out["deferred"] = len(todo) - start
                    log(f"[*] уборка: база сбора занята — {out['deferred']} снимков в следующий раз")
                    break
                wait = backoff * attempt
                log(f"[*] уборка: база сбора занята (идёт сбор) — отступаю на {wait:g} с")
                sleep(wait)
                continue
            attempt = 0
            for path in sorted({r["path"] for r in files}):
                manifest.append({"path": path, "images": [
                    {"image_id": int(r["image_id"]), "source_url": r["source_url"], "sha256": r["sha256"],
                     "status": r["download_status"]} for r in files if r["path"] == path]})
            if manifest:
                _write_manifest(quarantine, {"deleted_at": now, "reason": reason, "files": manifest})
                out["quarantine"] = quarantine
            out["photos"] += len(chunk)
            out["files"] += len(moved)
            out["deleted"] += touched
            start += batch
            if start < len(todo) and pause > 0:
                sleep(pause)
    finally:
        cdb.close()
    return out


def _write_manifest(folder: str, data: dict[str, Any]) -> None:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "manifest.json")
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _report(kind: str, picked: Picked, res: dict[str, Any], log: Callable[[str], None]) -> None:
    from ..activity import log as activity_log

    if picked.manual:
        log(f"[*] уборка: {kind}: {picked.manual} снимков с ручными метками или решениями — не тронуты")
    if res.get("photos"):
        where = res.get("quarantine") or ""
        log(f"[+] уборка: {kind}: в карантин {res['photos']} снимков (файлов {res['files']}, строк сбора "
            f"{res['deleted']}) → {where}; вернуть: python -m scraper restore-deleted \"{where}\"")
        activity_log("photos_housekeeping", where, f"{kind}: снимков {res['photos']}, файлов {res['files']}, "
                     f"строк сбора {res['deleted']}, с ручным не тронуто {picked.manual}", level="warn")


def quarantine_small(adb: Optional[Database], collector_path: str, *, data_dir: str, now: float,
                     quarantine_root: Optional[str] = None, size: Optional[tuple[int, int]] = None,
                     skip_busy: bool = True, retries: int = RETRIES, sleep: Callable[[float], None] = time.sleep,
                     log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """Снимки меньше минимального размера — в карантин (старт прохода анализа и суточная уборка)."""
    width, height = size if size is not None else min_size()
    picked = small_candidates(collector_path, adb, data_dir=data_dir, now=now, size=(width, height),
                              skip_busy=skip_busy)
    res = quarantine_in_batches(collector_path, picked.shas, data_dir=data_dir, now=now, tag=SMALL_TAG,
                                reason=small_reason(width, height), quarantine_root=quarantine_root,
                                retries=retries, sleep=sleep, log=log) if picked.shas else {}
    _report(f"фото меньше {width}×{height}", picked, res, log)
    return {**picked.as_dict(), **{k: v for k, v in res.items() if k != "photos"},
            "photos": int(res.get("photos") or 0)}


def quarantine_no_face(adb: Database, collector_path: str, *, data_dir: str, now: float,
                       quarantine_root: Optional[str] = None, sleep: Callable[[float], None] = time.sleep,
                       log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    from .photo_base import auto_candidates

    picked = no_face_candidates(adb, collector_path, data_dir=data_dir, now=now)
    stale = len(auto_candidates(adb, collector_path, stale=True)) if os.path.isfile(collector_path) else 0
    if stale:
        log(f"[*] уборка: лиц нет: {stale} снимков разобраны прежним набором детекторов — ждут перепроверки "
            "(analyze --redetect), не тронуты")
    res = quarantine_in_batches(collector_path, picked.shas, data_dir=data_dir, now=now, tag=NO_FACE_TAG,
                                reason=NO_FACE_REASON, quarantine_root=quarantine_root, sleep=sleep,
                                log=log) if picked.shas else {}
    _report("лиц нет", picked, res, log)
    return {**picked.as_dict(), **{k: v for k, v in res.items() if k != "photos"},
            "photos": int(res.get("photos") or 0)}


# --- расписание ----------------------------------------------------------------------------------


def state_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(base_config.analysis_db_path())), STATE_FILENAME)


def load_state() -> dict[str, Any]:
    try:
        with open(state_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(state: dict[str, Any]) -> None:
    path = state_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def slot(now: float, hour: int = DAILY_HOUR) -> float:
    """Время последнего наступившего «04:00» (местное) не позже ``now``."""
    local = _dt.datetime.fromtimestamp(now)
    at = local.replace(hour=hour, minute=0, second=0, microsecond=0)
    if local < at:
        at -= _dt.timedelta(days=1)
    return at.timestamp()


def due(now: float, state: Optional[dict[str, Any]] = None) -> bool:
    """Пора: наступило 04:00, а уборки после него ещё не было."""
    state = load_state() if state is None else state
    return float(state.get("last_run") or 0) < slot(now)


def run(*, now: Optional[float] = None, cfg: Any = None, collector_path: Optional[str] = None,
        analysis_path: Optional[str] = None, data_dir: Optional[str] = None,
        quarantine_root: Optional[str] = None, sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """Уборка сейчас (обе части). База анализа — только чтение."""
    from . import completeness as cm
    from .config import load_config

    now = time.time() if now is None else float(now)
    cfg = cfg if cfg is not None else load_config(warn=log)
    collector_path = collector_path or base_config.db_path()
    data_dir = data_dir or base_config.data_dir()
    out: dict[str, Any] = {"at": now}
    if not os.path.isfile(collector_path):
        out["note"] = "нет базы сбора"
        return out
    adb = cm.open_readonly(analysis_path or base_config.analysis_db_path())
    try:
        out["small"] = quarantine_small(adb, collector_path, data_dir=data_dir, now=now,
                                        quarantine_root=quarantine_root, sleep=sleep, log=log)
        if adb is not None and getattr(cfg, "auto_delete_no_face", False):
            out["no_face"] = quarantine_no_face(adb, collector_path, data_dir=data_dir, now=now,
                                                quarantine_root=quarantine_root, sleep=sleep, log=log)
    finally:
        if adb is not None:
            adb.close()
    return out


def journal(line: str) -> None:
    """Строка в analysis.log (журнал фонового анализа и проверки полноты)."""
    from ..analysis_background import analysis_log_path

    try:
        os.makedirs(os.path.dirname(analysis_log_path()), exist_ok=True)
        with open(analysis_log_path(), "a", encoding="utf-8") as fh:
            fh.write(f"[уборка] {time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
    except OSError:
        pass


def run_if_due(*, now: Optional[float] = None, log: Callable[[str], None] = journal,
               **kwargs: Any) -> Optional[dict[str, Any]]:
    """Шаг расписания (поток проверки полноты в дашборде): пора — убрать и запомнить; иначе None."""
    if os.environ.get("PHOTO_PARSER_HOUSEKEEPING", "1") == "0":
        return None
    now = time.time() if now is None else float(now)
    if not _lock.acquire(blocking=False):
        return None  # уборка уже идёт
    try:
        state = load_state()
        if not due(now, state):
            return None
        try:
            result = run(now=now, log=log, **kwargs)
        except Exception as exc:  # noqa: BLE001 — уборка не роняет дашборд; повтор — в следующий раз
            log(f"[!] уборка 04:00: {type(exc).__name__}: {exc}")
            result = {"at": now, "error": f"{type(exc).__name__}: {exc}"}
            state.update(last_error=result["error"], last_error_at=now)
            _save_state(state)
            return result
        state.update(last_run=now, last=result)
        _save_state(state)
        return result
    finally:
        _lock.release()


__all__ = ["DAILY_HOUR", "Picked", "due", "min_size", "no_face_candidates", "quarantine_in_batches",
           "quarantine_no_face", "quarantine_small", "run", "run_if_due", "slot", "small_candidates"]
