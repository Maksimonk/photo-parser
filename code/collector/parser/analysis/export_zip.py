"""Выгрузка размеченных лиц в zip: ``scraper export --zip``.

Состав архива ``faces-export-<время>.zip``:

* ``faces/<сайт>/<персона>_<face_id>.jpg`` — кроп «как на документы» (``folders.face_crop``,
  параметры — ``CropSettings.from_config``; ключ и версия кода кропа — в манифесте).
  Снимок с удалённым фоном (прозрачный PNG/WebP): фон — нейтральный серый, как в анализе;
  ``--keep-alpha`` — кроп ``.png`` с прозрачностью как есть;
* кропы выровнены к 0° (``pose/level.py``); ``head_tilt`` — измеренный наклон головы набок,
  ``crop_rotated`` — на сколько повёрнут кроп, ``crop_rotation_note`` — почему так;
* ``faces.csv`` — строка на лицо: откуда снимок, рамка, поворот головы по фильтру «анфас»
  (``pose_cone`` — угол от оси камеры, ``pose_yaw/pitch/roll``, решение), качество, персона, годно ли
  (``accepted`` — итог «Критериев годных» владельца, если включены, иначе правила анализа; тот же смысл,
  что у ``--accepted-only``), часть ``split`` (train / val / test: один человек — компонента личности,
  ``split.py`` — целиком в одной части; доли и seed — ``--split``, ``--split-seed``), убрано ли дублем, открытые флаги, доля прозрачного и «фон удалён» (``cutout``: доля ≥
  ``cutout_min_share``; ``--cutouts exclude|only`` — без них / только они) и по каждому
  атрибуту действующее значение + источник (вручную/модели) + уверенность;
* ``attributes.csv`` / ``attributes.jsonl`` — то же «длинно»: строка на (лицо, атрибут) с
  моделями и их версиями, согласием, ручной меткой (кто, когда);
* ``labels_history.csv`` — все ручные метки, включая заменённые; пустое значение = метка снята;
* ``images.csv`` — каждый адрес и каждая страница, где найден снимок (коллектор), и кластер
  одинаковых снимков (``scraper dups``);
* ``dup_decisions.csv`` — решения по дублям (группы и пары), вся история;
* ``originals/`` — исходники (``--include-originals``); ``faces.xlsx`` — ``--xlsx`` (≤ 200 тыс. строк);
* ``LICENSES.md`` — ограничения весов моделей; ``manifest.json`` — коммит, миграции,
  фильтры, кроп, модели, водяные знаки данных, число строк и sha256 каждого файла; для
  воспроизводимости — критерии годных (значения и ключ), модель и порог кластеризации, пороги
  «тот же человек», настройки анализа (без адресов и ключей сервисов) и sha файлов выбора,
  версии алгоритмов, разбиение (seed, доли, числа). Путей машины выгрузки нет — только имена.

Чувствительные атрибуты (``taxonomy.SENSITIVE_ATTRIBUTES``: тон кожи, цвет глаз,
этничность) не выгружаются без ``--include-sensitive``.

Всё читается в одной транзакции чтения (analysis.sqlite + база коллектора через
``ATTACH … mode=ro``) — согласованный снимок, пока анализ работает. Архив пишется
потоком в ``<имя>.zip.part`` (ZIP64, JPEG без сжатия, текст — deflate, sha256 на ходу)
и переименовывается в конце; под замком выгрузки. Исходники и базы не меняются.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sqlite3
import subprocess
import time
import zipfile
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

from .. import config as base_config
from .config import AnalysisConfig, export_dir, load_config, project_root
from .export import EXPORT_LOCK, QUALITY_FIELDS
from .source import readonly_uri
from .quality import NOT_REAL_FACES

XLSX_MAX_ROWS = 200_000
FALSE_FACES = tuple(sorted(NOT_REAL_FACES))
DEFAULT_SENSITIVE = frozenset({"skin_tone", "skin_ita", "eye_color", "ethnicity", "ethnic_group", "skin_group"})
_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif", ".heic", ".bmp", ".tif", ".tiff"}


def sensitive_attributes() -> frozenset[str]:
    from . import taxonomy

    return frozenset(getattr(taxonomy, "SENSITIVE_ATTRIBUTES", DEFAULT_SENSITIVE))


@dataclass
class ExportFilters:
    verified_only: bool = False  # есть ручная метка или ручное решение по дублю
    # годные: по «Критериям годных» владельца, если включены (D-088), иначе reject_reason IS NULL; не скрыто дублем
    accepted_only: bool = False
    no_open_flags: bool = False  # без открытых флагов «Нужна проверка»
    domains: list[str] = field(default_factory=list)
    persons: list[int] = field(default_factory=list)
    attributes: list[tuple[str, str]] = field(default_factory=list)  # (атрибут, значение)
    min_quality: Optional[float] = None
    include_sensitive: bool = False
    cutouts: str = "include"  # снимки с удалённым фоном: include | exclude | only
    # поворот головы: конус ≤ стольких градусов (строже настроек — меньше лиц; мягче — и
    # «почти анфас»: отклонённые только поворотом); None — как решил фильтр анализа
    max_cone: Optional[float] = None
    face_ids: list[int] = field(default_factory=list)  # ровно эти лица (вкладка «Найдено»)


CUTOUT_MODES = ("include", "exclude", "only")


def parse_attribute_filters(items: Iterable[str]) -> list[tuple[str, str]]:
    out = []
    for item in items or ():
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--attribute {item!r}: нужно атрибут=значение, например gender=female")
        out.append((key.strip(), value.strip()))
    return out


class _Hashing:
    """Запись в открытый элемент zip с подсчётом sha256 и размера."""

    def __init__(self, raw: Any):
        self.raw, self.sha, self.size = raw, hashlib.sha256(), 0

    def write(self, data: bytes) -> None:
        self.raw.write(data)
        self.sha.update(data)
        self.size += len(data)


class _Archive:
    def __init__(self, path: str):
        self.zf = zipfile.ZipFile(path, "w", allowZip64=True)
        self.files: dict[str, dict[str, Any]] = {}
        self.stamp = time.localtime()[:6]

    def entry(self, name: str, *, stored: bool = False):
        info = zipfile.ZipInfo(name, date_time=self.stamp)
        info.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        archive = self

        class _Ctx:
            def __enter__(self_inner) -> _Hashing:
                self_inner.raw = archive.zf.open(info, "w", force_zip64=True)
                self_inner.w = _Hashing(self_inner.raw)
                return self_inner.w

            def __exit__(self_inner, *exc: Any) -> None:
                self_inner.raw.close()
                if exc[0] is None:
                    archive.files[name] = {"sha256": self_inner.w.sha.hexdigest(), "bytes": self_inner.w.size}

        return _Ctx()

    def put(self, name: str, data: bytes, *, stored: bool = False) -> None:
        with self.entry(name, stored=stored) as w:
            w.write(data)

    def close(self) -> None:
        self.zf.close()


class _CsvSink:
    """csv.writer → элемент zip (UTF-8 с BOM — чтобы Excel открыл кириллицу)."""

    def __init__(self, w: _Hashing, header: Sequence[str]):
        self.w, self.buf = w, io.StringIO()
        self.writer = csv.writer(self.buf, lineterminator="\n")
        self.rows = 0
        w.write("﻿".encode("utf-8"))
        self._emit(header)

    def _emit(self, row: Sequence[Any]) -> None:
        self.writer.writerow(["" if v is None else v for v in row])
        self.w.write(self.buf.getvalue().encode("utf-8"))
        self.buf.seek(0)
        self.buf.truncate()

    def row(self, row: Sequence[Any]) -> None:
        self._emit(row)
        self.rows += 1


def _iso(epoch: Any) -> Optional[str]:
    if epoch is None:
        return None
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(epoch)))
    except (TypeError, ValueError, OverflowError):
        return None


def _r(value: Any) -> Any:
    return round(value, 4) if isinstance(value, float) else value


def _chunks(seq: Sequence[Any], n: int = 900) -> Iterator[Sequence[Any]]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _marks(n: int) -> str:
    return ",".join("?" * n)


def _open_snapshot(analysis_path: str, collector_path: str, log: Callable[[str], None]) -> tuple[sqlite3.Connection, bool]:
    conn = sqlite3.connect(readonly_uri(analysis_path), uri=True, timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    has_collector = False
    if os.path.isfile(collector_path):
        try:
            conn.execute("ATTACH DATABASE ? AS c", (readonly_uri(collector_path),))
            conn.execute("SELECT 1 FROM c.images LIMIT 1").fetchall()
            has_collector = True
        except sqlite3.Error as exc:
            log(f"[!] export --zip: без источников фото — база коллектора не открылась: {exc}")
    else:
        log(f"[!] export --zip: без источников фото — нет {collector_path}")
    conn.execute("BEGIN")  # одна транзакция чтения: согласованный снимок обеих баз
    return conn, has_collector


def _table_exists(conn: sqlite3.Connection, name: str, schema: str = "main") -> bool:
    return conn.execute(f"SELECT 1 FROM {schema}.sqlite_master WHERE type IN ('table','view') AND name = ?",
                        (name,)).fetchone() is not None


# --- выбор лиц ---------------------------------------------------------------------------


_FACES_SQL = """
    SELECT f.face_id, f.sha256, f.image_id, f.x, f.y, f.w, f.h, f.landmarks_json, f.det_score, f.detector,
           f.detector_version, pe.embedder, f.reject_reason, a.path AS a_path, a.width AS img_w,
           a.height AS img_h, a.source_kind, a.image_id AS a_image_id, a.alpha_share,
           {quality}, fp.person_id, COALESCE(fp.is_best, 0) AS is_best,
           (ex.face_id IS NOT NULL) AS excluded,
           (SELECT COUNT(*) FROM review_flags rf WHERE rf.face_id = f.face_id AND rf.status = 'open') AS open_flags,
           pd.cone AS pose_cone, pd.yaw AS pose_yaw, pd.pitch AS pose_pitch, pd.roll AS pose_roll,
           pd.decision AS pose_decision, pd.used AS pose_estimator
      FROM faces f
      JOIN analysis_images a ON a.sha256 = f.sha256
      LEFT JOIN face_quality q ON q.face_id = f.face_id
      LEFT JOIN face_pose_decision pd ON pd.face_id = f.face_id
      LEFT JOIN face_person fp ON fp.face_id = f.face_id
      -- модель личности, которой построен человек лица (копии вектора в faces нет, D-067)
      LEFT JOIN persons pe ON pe.person_id = fp.person_id
      LEFT JOIN (SELECT DISTINCT face_id FROM excluded_faces) ex ON ex.face_id = f.face_id
     WHERE {where}
     ORDER BY f.face_id
"""
_QUALITY_COLS = ", ".join(f"q.{c} AS q_{c}" for c in QUALITY_FIELDS)
# фильтр «анфас»: угол от оси камеры (конус) и повороты по осям — по выбранной оценке позы,
# а не грубые quality_yaw/pitch по пяти точкам
POSE_COLUMNS = ("pose_cone", "pose_yaw", "pose_pitch", "pose_roll", "pose_decision", "pose_estimator")


def _where(filters: ExportFilters, cfg: Optional[AnalysisConfig] = None) -> tuple[str, list[Any]]:
    # ложные лица — не лица; но список лиц, выбранный человеком в «Лицах» (любой раздел и фильтр,
    # в том числе «отклонённые: не лицо»), выгружается ровно таким, как найден
    where = [] if filters.face_ids else [f"COALESCE(f.reject_reason, '') NOT IN ({_marks(len(FALSE_FACES))})"]
    params: list[Any] = [] if filters.face_ids else list(FALSE_FACES)
    if filters.max_cone is not None:
        from .search import angle_ids_sql

        # годные в пределах поворота (мягче настроек — и «почти анфас»), не скрытые дублем
        sql, angle_params = angle_ids_sql(filters.max_cone, cfg or AnalysisConfig())
        where.append(f"f.face_id IN ({sql})")
        params += angle_params
    elif filters.accepted_only:
        from .criteria import custom_good

        if custom_good():  # «Критерии годных» владельца (D-088): годные — по их вердикту
            where += ["f.face_id IN (SELECT face_id FROM face_verdicts WHERE good = 1)", "ex.face_id IS NULL"]
        else:
            where += ["f.reject_reason IS NULL", "ex.face_id IS NULL"]
    if filters.face_ids:
        where.append("f.face_id IN (SELECT value FROM json_each(?))")
        params.append(json.dumps([int(i) for i in filters.face_ids]))
    if filters.no_open_flags:
        where.append("NOT EXISTS (SELECT 1 FROM review_flags rf WHERE rf.face_id = f.face_id AND rf.status = 'open')")
    if filters.verified_only:
        where.append(
            "(EXISTS (SELECT 1 FROM manual_labels m WHERE m.face_id = f.face_id AND m.superseded_by IS NULL "
            "AND m.value IS NOT NULL) OR EXISTS (SELECT 1 FROM face_dup_face_decisions d WHERE d.face_id = f.face_id "
            "AND d.superseded_by IS NULL AND d.source = 'manual' AND d.decision != 'undone'))")
    if filters.persons:
        where.append(f"fp.person_id IN ({_marks(len(filters.persons))})")
        params += [int(p) for p in filters.persons]
    if filters.min_quality is not None:
        where.append("q.total >= ?")
        params.append(float(filters.min_quality))
    for attr, value in filters.attributes:
        where.append("EXISTS (SELECT 1 FROM effective_attributes ea WHERE ea.face_id = f.face_id AND "
                     "ea.attribute = ? AND (ea.value = ? OR (ea.value IS NULL AND ea.value_num = CAST(? AS REAL))))")
        params += [attr, value, value]
    return " AND ".join(where), params


def _sources(conn: sqlite3.Connection, has_collector: bool, shas: Sequence[str]) -> dict[str, dict[str, Any]]:
    """sha256 → первая строка коллектора (адрес, страница, заголовок, сайт) + все сайты."""
    out: dict[str, dict[str, Any]] = {}
    if not has_collector:
        return out
    from .dups_all import _host, _norm_domain

    for part in _chunks(list(shas)):
        for r in conn.execute(
                f"SELECT image_id, sha256, source_url, page_url, page_title, domain, path "
                f"FROM c.images WHERE sha256 IN ({_marks(len(part))}) ORDER BY image_id", list(part)):
            item = out.get(r["sha256"])
            domain = _norm_domain(r["domain"]) or _host(r["page_url"])
            if item is None:
                item = out[r["sha256"]] = {**dict(r), "domain": domain, "domains": set()}
            if domain:
                item["domains"].add(domain)
    return out


def _fresh_paths(conn: sqlite3.Connection, has_collector: bool, shas: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    if not has_collector:
        return out
    registry = _table_exists(conn, "image_files", "c")
    for part in _chunks(list(shas)):
        if registry:
            for r in conn.execute(f"SELECT sha256, path FROM c.image_files WHERE sha256 IN ({_marks(len(part))})",
                                  list(part)):
                out[r["sha256"]] = r["path"]
        for r in conn.execute(
                f"SELECT sha256, path FROM c.images WHERE sha256 IN ({_marks(len(part))}) AND path IS NOT NULL "
                f"AND download_status IN ('downloaded', 'duplicate') ORDER BY image_id", list(part)):
            out.setdefault(r["sha256"], r["path"])
    return out


def _person_part(person_id: Any) -> str:
    return f"p{int(person_id)}" if person_id is not None else "noperson"


# --- основная функция ----------------------------------------------------------------------


def export_zip(cfg: Optional[AnalysisConfig] = None, *, filters: Optional[ExportFilters] = None,
               out_dir: Optional[str] = None, analysis_db: Optional[str] = None,
               collector_db: Optional[str] = None, data_dir: Optional[str] = None,
               include_originals: bool = False, xlsx: bool = False, keep_alpha: bool = False,
               split: Optional[Any] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Собрать архив. Вернуть сводку (путь, число лиц, sha256 архива).

    ``keep_alpha`` — кропы снимков с прозрачностью в PNG с альфой (без заливки).
    ``split`` — доли и seed разбиения train/val/test (``split.SplitSettings``; по умолчанию 80/10/10, seed 0).
    """
    from .split import SplitSettings

    from ..analysis_db import initialize_analysis_database
    from .lock import analysis_lock

    cfg = cfg or load_config(warn=log)
    filters = filters or ExportFilters()
    if filters.cutouts not in CUTOUT_MODES:
        return {"error": f"--cutouts {filters.cutouts!r}: есть {', '.join(CUTOUT_MODES)}"}
    root = os.path.abspath(out_dir or export_dir())
    analysis_path = analysis_db or base_config.analysis_db_path()
    collector_path = collector_db or base_config.db_path()
    dataset_root = data_dir or base_config.data_dir()
    if not os.path.isfile(analysis_path):
        return {"error": f"нет {analysis_path}"}
    split = split or SplitSettings()
    db = initialize_analysis_database(analysis_path)  # схема догнана до чтения
    try:
        _fresh_verdicts(db, cfg, collector_path, log)
    finally:
        db.close()
    os.makedirs(root, exist_ok=True)
    name = f"faces-export-{time.strftime('%Y%m%d-%H%M%S')}"
    final = os.path.join(root, f"{name}.zip")
    part = f"{final}.part"
    started = time.monotonic()
    with analysis_lock(os.path.join(root, EXPORT_LOCK)):
        conn, has_collector = _open_snapshot(analysis_path, collector_path, log)
        archive = _Archive(part)
        try:
            summary = _write_all(conn, has_collector, archive, cfg, filters, dataset_root,
                                 include_originals, xlsx, analysis_path, collector_path, log,
                                 keep_alpha=keep_alpha, split=split)
            archive.close()
            os.replace(part, final)
        except BaseException:
            archive.close()
            try:
                os.remove(part)
            except OSError:
                pass
            raise
        finally:
            try:
                conn.execute("COMMIT")
            except sqlite3.Error:
                pass
            conn.close()
    digest = hashlib.sha256()
    with open(final, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    summary.update({"path": final, "sha256": digest.hexdigest(), "bytes": os.path.getsize(final),
                    "seconds": round(time.monotonic() - started, 2)})
    log(f"[+] export --zip: лиц {summary['faces']}, кропов {summary['crops']}"
        + (f", без кропа {summary['crop_errors']}" if summary["crop_errors"] else "")
        + f" → {final} ({summary['bytes'] / 1e6:.1f} МБ, {summary['seconds']} с)")
    return summary


def _fresh_verdicts(db: Any, cfg: AnalysisConfig, collector_path: str, log: Callable[[str], None]) -> None:
    """«Критерии годных» включены, а вердикты устарели (решения о дублях, лучший кадр, новые замеры) —
    пересчитать до выгрузки: и отбор ``--accepted-only``, и столбец ``accepted`` — по свежим вердиктам."""
    from . import criteria

    if not criteria.custom_good():
        return
    try:
        out = criteria.refresh_if_stale(db, cfg, collector_path=collector_path)
    except Exception as exc:  # noqa: BLE001 — база занята: выгрузка по прежним вердиктам, с предупреждением
        log(f"[!] export --zip: вердикты критериев не пересчитаны ({type(exc).__name__}: {exc}) — могли устареть")
        return
    if out is not None:
        log(f"[*] export --zip: вердикты критериев устарели — пересчитаны (годных {out.get('good')})")


def _accepted(conn: sqlite3.Connection, selected: Sequence[dict[str, Any]]) -> dict[int, int]:
    """Лицо → годно ли: по «Критериям годных» владельца, если включены, иначе по правилам анализа;
    скрытое дублем — не годно. Тот же смысл, что у ``--accepted-only``."""
    from .criteria import custom_good

    if not custom_good():
        return {int(f["face_id"]): int(f["reject_reason"] is None and not f["excluded"]) for f in selected}
    good: set[int] = set()
    ids = [int(f["face_id"]) for f in selected]
    for part in _chunks(ids):
        good |= {int(r[0]) for r in conn.execute(
            f"SELECT face_id FROM face_verdicts WHERE good = 1 AND face_id IN ({_marks(len(part))})", list(part))}
    return {int(f["face_id"]): int(int(f["face_id"]) in good and not f["excluded"]) for f in selected}


def _write_all(conn: sqlite3.Connection, has_collector: bool, archive: _Archive, cfg: AnalysisConfig,
               filters: ExportFilters, dataset_root: str, include_originals: bool, xlsx: bool,
               analysis_path: str, collector_path: str, log: Callable[[str], None], *,
               keep_alpha: bool = False, split: Any = None) -> dict[str, Any]:
    import numpy as np

    from .decode import DecodeError, MissingFileError, decode, decode_rgba, measure_alpha, read_bytes, to_bgr
    from .folders import CROP_CODE_VERSION, CropSettings, face_crop, jpeg_bytes, png_bytes, slug

    sensitive = sensitive_attributes()
    hidden = set() if filters.include_sensitive else set(sensitive)
    where, params = _where(filters, cfg)
    sql = _FACES_SQL.format(quality=_QUALITY_COLS, where=where)
    # 1) отбор: id лиц, снимки, сайты (фильтр по сайту — в Python: у снимка их может быть несколько)
    selected: list[dict[str, Any]] = []
    for r in conn.execute(sql, params):
        selected.append(dict(r))
    sources = _sources(conn, has_collector, sorted({f["sha256"] for f in selected}))
    if filters.domains:
        want = {d.lower().removeprefix("www.") for d in filters.domains}
        selected = [f for f in selected if (sources.get(f["sha256"]) or {}).get("domains", set()) & want]
    fresh = _fresh_paths(conn, has_collector, sorted({f["sha256"] for f in selected}))
    # фон удалён: доля прозрачного из базы; не мерили (разобрано до миграции 014) — по файлу
    alpha_of: dict[str, Optional[float]] = {}
    for f in selected:
        sha = f["sha256"]
        if sha in alpha_of:
            continue
        share = f["alpha_share"]
        if share is None:
            rel = fresh.get(sha) or f["a_path"] or ""
            try:
                share = measure_alpha(os.path.join(dataset_root, rel))[0] if rel else None
            except (MissingFileError, DecodeError, OSError):
                share = None
        alpha_of[sha] = share
    is_cutout = {sha: share is not None and share >= cfg.cutout_min_share for sha, share in alpha_of.items()}
    if filters.cutouts != "include":
        selected = [f for f in selected if is_cutout[f["sha256"]] == (filters.cutouts == "only")]
    ids = [int(f["face_id"]) for f in selected]
    log(f"[*] export --zip: отобрано лиц {len(ids)}")
    from . import split as splitting

    split = split or splitting.SplitSettings()
    split_of, split_summary = splitting.assign(conn, ids, split)  # компонента личности — целиком в одной части
    accepted_of = _accepted(conn, selected)
    counts: dict[str, int] = {}

    # 2) кропы (по снимку — одно чтение файла; тот же декодер, что в анализе), выровненные к 0°
    from .pose import level as lv

    from . import frame as fr

    lv.attach(lambda sql, p: conn.execute(sql, p).fetchall(), selected)
    fr.attach_boxes(lambda sql, p: conn.execute(sql, p).fetchall(), selected)  # общая рамка детекторов
    # остальные лица снимков (и не попавшие в выгрузку): в кропе они размываются
    fr.attach_others(lambda sql, p: conn.execute(sql, p).fetchall(), selected, skip=NOT_REAL_FACES)
    crop = CropSettings.from_config(cfg)
    by_sha: dict[str, list[dict[str, Any]]] = {}
    for f in selected:
        by_sha.setdefault(f["sha256"], []).append(f)
    crop_info: dict[int, dict[str, Any]] = {}
    crops = errors = bg_crops = mask_crops = 0
    # фон «как на паспорт» (D-091, D-093): рядом с каждым кропом — faces_bg/<то же имя>.png (белый фон, без
    # потерь) и faces_mask/<то же имя>.png (маска выреза: белое — человек)
    from .background import BgSettings, Tools, acceptable, frame_outside, neighbour_boxes, passport_version

    bg = BgSettings.from_config(cfg)
    bg_tools = Tools.get(log=log, service=bool(bg.service)) if bg.enabled else None
    for sha, faces in by_sha.items():
        rel = fresh.get(sha) or faces[0]["a_path"] or ""
        bgr, alpha_png = None, False
        try:
            if rel:
                body = read_bytes(os.path.join(dataset_root, rel))
                decoded = decode(body)
                if keep_alpha and decoded.has_alpha:
                    rgba = np.asarray(decode_rgba(body), dtype=np.uint8)
                    bgr, alpha_png = np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]]), True
                else:
                    bgr = to_bgr(decoded.rgb)
        except (MissingFileError, DecodeError, OSError):
            bgr = None
        domain = slug((sources.get(sha) or {}).get("domain")) or ("video" if faces[0]["source_kind"] == "video_frame" else "_")
        for f in faces:
            if bgr is None:
                crop_info[int(f["face_id"])] = {"error": "исходник не читается"}
                errors += 1
                continue
            image, _ = face_crop(bgr, f, crop)
            entry = f"faces/{domain}/{_person_part(f['person_id'])}_{f['face_id']}.{'png' if alpha_png else 'jpg'}"
            data = png_bytes(image) if alpha_png else jpeg_bytes(image, cfg.export_jpeg_quality)
            archive.put(entry, data, stored=True)
            rotated, note = f["level_done"]
            crop_info[int(f["face_id"])] = {"file": entry, "black_fill": int(bool(f.get("black_fill"))),
                                            "blurred_others": int(f.get("blurred_others") or 0),
                                            "rotated": round(rotated, 2), "level_note": note}
            crops += 1
            if bg_tools is not None:
                try:
                    from .folders import crop_frame

                    frame = crop_frame(f, crop)[0]
                    cut = passport_version(image, bg, bg_tools, neighbour_boxes(frame, f, f.get("others") or []),
                                           outside=frame_outside(frame, bgr.shape))
                    bg_info = cut.info
                    check = bg_info.get("check") or {}
                    crop_info[int(f["face_id"])].update(bg_face_line=bg_info.get("face_line"),
                                                        bg_light=bg_info.get("bg_light_after"),
                                                        bg_std=bg_info.get("bg_std_after"),
                                                        bg_engine=bg_info.get("engine"),
                                                        bg_check="" if not check else ("ok" if check.get("ok") else
                                                                                       "; ".join(check["reasons"])))
                    stem = entry[len("faces/"):].rsplit(".", 1)[0] + ".png"
                    if bg.mask:
                        archive.put("faces_mask/" + stem, png_bytes(cut.mask_image()), stored=True)
                        crop_info[int(f["face_id"])]["mask_file"] = "faces_mask/" + stem
                        mask_crops += 1
                    if acceptable(bg_info, bg):
                        archive.put("faces_bg/" + stem, png_bytes(cut.image), stored=True)
                        crop_info[int(f["face_id"])]["bg_file"] = "faces_bg/" + stem
                        bg_crops += 1
                except Exception as exc:  # noqa: BLE001 — одно лицо не роняет выгрузку
                    crop_info[int(f["face_id"])]["bg_error"] = f"{type(exc).__name__}: {exc}"
        if len(crop_info) % 2000 < len(faces):
            log(f"[*] export --zip: кропов {crops}/{len(ids)}")
    counts["faces/"] = crops
    if bg_tools is not None:
        counts["faces_bg/"] = bg_crops
        if bg.mask:
            counts["faces_mask/"] = mask_crops

    # 3) атрибуты: список столбцов (без чувствительных, если не просили)
    attrs = sorted({r[0] for r in conn.execute(
        "SELECT DISTINCT attribute FROM face_attribute_ensemble UNION SELECT DISTINCT attribute FROM manual_labels")}
        - hidden)
    face_cols = ["face_id", "image_id", "sha256", "domain", "source_url", "page_url", "page_title",
                 "x", "y", "w", "h", "image_width", "image_height", "det_score", "detector", "detector_version",
                 "embedder", "reject_reason", *POSE_COLUMNS, *[f"quality_{c}" for c in QUALITY_FIELDS],
                 "person_id", "is_best",
                 "accepted", "split", "excluded", "open_flags", "crop_file", "crop_black_fill", "crop_blurred_faces", "crop_error",
                 "head_tilt", "crop_rotated", "crop_rotation_note",
                 "alpha_share", "cutout", "crop_bg_file", "bg_face_line", "bg_light", "bg_std", "bg_check",
                 "crop_mask_file", "bg_engine"]
    for a in attrs:
        face_cols += [a, f"{a}__source", f"{a}__confidence"]
    xlsx_rows: Optional[list[list[Any]]] = [] if xlsx and len(ids) <= XLSX_MAX_ROWS else None
    if xlsx and xlsx_rows is None:
        log(f"[!] export --zip: faces.xlsx пропущен — строк больше {XLSX_MAX_ROWS}")
    with archive.entry("faces.csv") as w:
        sink = _CsvSink(w, face_cols)
        info_by_id = {int(f["face_id"]): f for f in selected}
        for part in _chunks(ids):
            eff: dict[int, dict[str, Any]] = {}
            for r in conn.execute(f"SELECT * FROM effective_attributes WHERE face_id IN ({_marks(len(part))})",
                                  list(part)):
                if r["attribute"] in hidden:
                    continue
                eff.setdefault(int(r["face_id"]), {})[r["attribute"]] = dict(r)
            for fid in part:
                f = info_by_id[fid]
                src = sources.get(f["sha256"]) or {}
                ci = crop_info.get(fid, {})
                accepted = accepted_of[fid]
                row = [fid, src.get("image_id") or f["image_id"] or f["a_image_id"], f["sha256"], src.get("domain"),
                       src.get("source_url"), src.get("page_url"), src.get("page_title"),
                       _r(f["x"]), _r(f["y"]), _r(f["w"]), _r(f["h"]), f["img_w"], f["img_h"], _r(f["det_score"]),
                       f["detector"], f["detector_version"], f["embedder"], f["reject_reason"],
                       *[_r(f[c]) if isinstance(f[c], float) else f[c] for c in POSE_COLUMNS],
                       *[_r(f[f"q_{c}"]) for c in QUALITY_FIELDS], f["person_id"], int(f["is_best"] or 0),
                       accepted, split_of.get(fid), int(bool(f["excluded"])), int(f["open_flags"] or 0), ci.get("file"),
                       ci.get("black_fill"), ci.get("blurred_others"), ci.get("error"),
                       f["level"].measured if f.get("level") else None, ci.get("rotated"), ci.get("level_note"), _r(alpha_of.get(f["sha256"])),
                       int(is_cutout.get(f["sha256"], False)), ci.get("bg_file"), ci.get("bg_face_line"),
                       ci.get("bg_light"), ci.get("bg_std"), ci.get("bg_check"), ci.get("mask_file"),
                       ci.get("bg_engine")]
                for a in attrs:
                    e = eff.get(fid, {}).get(a)
                    if e is None:
                        row += [None, None, None]
                    else:
                        value = e["value"] if e["value"] is not None else _r(e["value_num"])
                        row += [value, e["source"], _r(e["confidence"])]
                sink.row(row)
                if xlsx_rows is not None:
                    xlsx_rows.append(row)
        counts["faces.csv"] = sink.rows

    # 4) атрибуты «длинно»: модели и версии из ансамбля, ручная метка
    attr_cols = ["face_id", "attribute", "value", "value_num", "source", "confidence", "agreement", "n_models",
                 "contributing_models", "model_value", "model_confidence", "rule_version", "manual_reviewer",
                 "manual_labeled_at"]
    with archive.entry("attributes.csv") as wc:
        sink = _CsvSink(wc, attr_cols)
        jsonl = _Spill()
        for part in _chunks(ids):
            contrib = {(int(r["face_id"]), r["attribute"]): r["contributing_models_json"] for r in conn.execute(
                f"SELECT face_id, attribute, contributing_models_json FROM face_attribute_ensemble "
                f"WHERE face_id IN ({_marks(len(part))})", list(part))}
            for r in conn.execute(f"SELECT * FROM effective_attributes WHERE face_id IN ({_marks(len(part))}) "
                                  f"ORDER BY face_id, attribute", list(part)):
                if r["attribute"] in hidden:
                    continue
                models = json.loads(contrib.get((int(r["face_id"]), r["attribute"])) or "[]")
                models_short = [{k: m.get(k) for k in ("model", "version", "value", "value_num", "confidence")
                                 if m.get(k) is not None} for m in models]
                rec = {"face_id": r["face_id"], "attribute": r["attribute"], "value": r["value"],
                       "value_num": _r(r["value_num"]), "source": r["source"], "confidence": _r(r["confidence"]),
                       "agreement": _r(r["agreement_score"]), "n_models": r["n_models"],
                       "contributing_models": models_short, "model_value": r["model_value"],
                       "model_confidence": _r(r["model_confidence"]), "rule_version": r["rule_version"],
                       "manual_reviewer": r["reviewer"], "manual_labeled_at": _iso(r["labeled_at"])}
                sink.row([json.dumps(v, ensure_ascii=False) if k == "contributing_models" else v
                          for k, v in rec.items()])
                jsonl.add((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
        counts["attributes.csv"] = sink.rows
    with archive.entry("attributes.jsonl") as wj:
        jsonl.drain(wj)
    counts["attributes.jsonl"] = counts["attributes.csv"]

    # 5) история ручных меток (все версии; пустое значение — метка снята)
    with archive.entry("labels_history.csv") as w:
        sink = _CsvSink(w, ["id", "face_id", "attribute", "value", "removed", "reviewer", "created_at",
                            "created_at_epoch", "note", "superseded_by", "current"])
        for part in _chunks(ids):
            for r in conn.execute(f"SELECT * FROM manual_labels WHERE face_id IN ({_marks(len(part))}) ORDER BY id",
                                  list(part)):
                if r["attribute"] in hidden:
                    continue
                sink.row([r["id"], r["face_id"], r["attribute"], r["value"], int(r["value"] is None), r["reviewer"],
                          _iso(r["created_at"]), r["created_at"], r["note"], r["superseded_by"],
                          int(r["superseded_by"] is None)])
        counts["labels_history.csv"] = sink.rows

    # 6) снимки: каждый адрес и страница + кластер одинаковых снимков
    shas = sorted(by_sha)
    has_clusters = _table_exists(conn, "image_dup_clusters")
    has_occ = has_collector and _table_exists(conn, "image_occurrences", "c")
    with archive.entry("images.csv") as w:
        sink = _CsvSink(w, ["sha256", "kind", "image_id", "source_url", "page_url", "page_title", "domain",
                            "first_seen", "dup_cluster_id", "dup_canonical_sha", "dup_cluster_size",
                            "dup_cross_domain", "dup_cluster_domains"])
        for part in _chunks(shas):
            cl = {}
            if has_clusters:
                cl = {r["sha256"]: dict(r) for r in conn.execute(
                    f"SELECT * FROM image_dup_clusters WHERE sha256 IN ({_marks(len(part))})", list(part))}
            rows_by_sha: dict[str, list[list[Any]]] = {sha: [] for sha in part}
            if has_collector:
                for r in conn.execute(
                        f"SELECT image_id, sha256, source_url, page_url, page_title, domain AS d, "
                        # прежнее имя колонки выгрузки: images.discovered_at всегда равнялся created_at (D-067)
                        f"created_at AS discovered_at FROM c.images WHERE sha256 IN ({_marks(len(part))}) "
                        f"ORDER BY image_id",
                        list(part)):
                    rows_by_sha[r["sha256"]].append(["image", r["image_id"], r["source_url"], r["page_url"],
                                                     r["page_title"], r["d"], r["discovered_at"]])
                if has_occ:
                    for r in conn.execute(
                            f"SELECT i.sha256, o.image_id, o.page_url, o.first_seen_at FROM c.image_occurrences o "
                            f"JOIN c.images i ON i.image_id = o.image_id WHERE i.sha256 IN ({_marks(len(part))}) "
                            f"ORDER BY o.image_id, o.first_seen_at", list(part)):
                        rows_by_sha[r["sha256"]].append(["occurrence", r["image_id"], None, r["page_url"], None,
                                                         None, _iso(r["first_seen_at"])])
            for sha in part:
                c = cl.get(sha) or {}
                tail = [c.get("cluster_id"), c.get("canonical_sha"), c.get("size"), c.get("cross_domain"),
                        c.get("domains_json")]
                for row in rows_by_sha[sha] or [["analysis", None, None, None, None, None, None]]:
                    sink.row([sha, *row, *tail])
        counts["images.csv"] = sink.rows

    # 7) решения по дублям (вся история)
    with archive.entry("dup_decisions.csv") as w:
        sink = _CsvSink(w, ["kind", "id", "face_id", "face_a", "face_b", "group_key", "pair_id", "decision",
                            "source", "reviewer", "created_at", "superseded_by", "current"])
        wanted = set(ids)
        for r in conn.execute("SELECT * FROM face_dup_face_decisions ORDER BY id"):
            if int(r["face_id"]) in wanted:
                sink.row(["face", r["id"], r["face_id"], None, None, r["group_key"], None, r["decision"],
                          r["source"], r["reviewer"], _iso(r["created_at"]), r["superseded_by"],
                          int(r["superseded_by"] is None)])
        for r in conn.execute("SELECT * FROM face_dup_decisions ORDER BY id"):
            if int(r["face_a"]) in wanted or int(r["face_b"]) in wanted:
                sink.row(["pair", r["id"], None, r["face_a"], r["face_b"], None, r["pair_id"], r["decision"],
                          r["source"], r["reviewer"], _iso(r["created_at"]), r["superseded_by"],
                          int(r["superseded_by"] is None)])
        counts["dup_decisions.csv"] = sink.rows

    # 8) исходники и xlsx
    originals = 0
    if include_originals:
        for sha in shas:
            rel = fresh.get(sha) or by_sha[sha][0]["a_path"] or ""
            path = os.path.join(dataset_root, rel)
            if not rel or not os.path.isfile(path):
                continue
            ext = os.path.splitext(rel)[1].lower() or ".bin"
            with archive.entry(f"originals/{sha}{ext}", stored=ext in _IMAGE_EXT) as w, open(path, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    w.write(block)
            originals += 1
        counts["originals/"] = originals
    if xlsx_rows is not None:
        from ..dashboard.xlsx import build_xlsx

        archive.put("faces.xlsx", build_xlsx(face_cols, xlsx_rows, sheet_name="Лица"))
        counts["faces.xlsx"] = len(xlsx_rows)

    archive.put("LICENSES.md", _licenses(sensitive, filters.include_sensitive).encode("utf-8"))
    manifest = _manifest(conn, has_collector, cfg, filters, crop, CROP_CODE_VERSION, counts, archive.files,
                         hidden, sensitive, analysis_path, collector_path, include_originals, keep_alpha,
                         split_summary=split_summary)
    archive.put("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    return {"faces": len(ids), "crops": crops, "crop_errors": errors, "originals": originals,
            "counts": counts, "manifest": manifest}


class _Spill:
    """Строки jsonl, пока пишется attributes.csv (в zip открыт один элемент за раз):
    в памяти не больше порции, остальное — во временном файле."""

    LIMIT = 50_000

    def __init__(self) -> None:
        import tempfile

        self.lines: list[bytes] = []
        self.file = tempfile.TemporaryFile(prefix="photo-parser-export-")

    def add(self, line: bytes) -> None:
        self.lines.append(line)
        if len(self.lines) >= self.LIMIT:
            self.file.writelines(self.lines)
            self.lines.clear()

    def drain(self, w: _Hashing) -> None:
        try:
            self.file.writelines(self.lines)
            self.file.seek(0)
            for block in iter(lambda: self.file.read(1 << 20), b""):
                w.write(block)
        finally:
            self.file.close()


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root(), capture_output=True, text=True,
                             timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def _bg_manifest(cfg: AnalysisConfig) -> dict[str, Any]:
    """Версия кропов с фоном «как на паспорт» (D-091, D-093): обработанная, не исходный снимок."""
    from .background import BG_CODE_VERSION, MODE_LABELS, BgSettings

    bg = BgSettings.from_config(cfg)
    public = {k: v for k, v in bg.public().items() if k != "service"}  # адрес сервиса — не в выгрузку
    return {**public, "key": bg.key(), "code_version": BG_CODE_VERSION, "mode_label": MODE_LABELS.get(bg.mode),
            "folder": "faces_bg/", "mask_folder": "faces_mask/" if bg.mask else None,
            "mask_note": "маска выреза: PNG того же размера, 255 — человек, 0 — фон",
            "note": "фон заменён цветом; человек (и линия лица по точкам) — пиксель в пиксель как на кропе, граница "
                    "чёткая; движок — столбец bg_engine в faces.csv (BiRefNet-portrait или MediaPipe)"}


def _manifest(conn: sqlite3.Connection, has_collector: bool, cfg: AnalysisConfig, filters: ExportFilters,
              crop: Any, crop_code: int, counts: dict[str, int], files: dict[str, dict[str, Any]],
              hidden: set[str], sensitive: frozenset[str], analysis_path: str, collector_path: str,
              include_originals: bool, keep_alpha: bool = False,
              split_summary: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    from . import criteria
    from .decode import ALPHA_FILL_TAG

    def one(sql: str) -> Any:
        row = conn.execute(sql).fetchone()
        return row[0] if row else None

    models: dict[str, set[str]] = {}
    for sql in ("SELECT DISTINCT model_name, model_version FROM face_attribute_predictions",
                "SELECT DISTINCT model_name, model_version FROM face_embeddings",
                "SELECT DISTINCT model_name, model_version FROM image_embeddings",
                "SELECT DISTINCT detector, detector_version FROM faces WHERE detector IS NOT NULL"):
        for name, version in conn.execute(sql):
            models.setdefault(str(name), set()).add(str(version or ""))
    migrations = {"analysis": [r[0] for r in conn.execute("SELECT name FROM schema_migrations ORDER BY version")]}
    watermarks = {"max_face_id": one("SELECT MAX(face_id) FROM faces"),
                  "max_manual_label_id": one("SELECT MAX(id) FROM manual_labels"),
                  "max_dup_face_decision_id": one("SELECT MAX(id) FROM face_dup_face_decisions"),
                  "max_dup_pair_decision_id": one("SELECT MAX(id) FROM face_dup_decisions")}
    if has_collector:
        migrations["collector"] = [r[0] for r in conn.execute("SELECT name FROM c.schema_migrations ORDER BY version")]
        watermarks["max_collector_image_id"] = one("SELECT MAX(image_id) FROM c.images")
    manifest = {
        "format": "photo-parser-faces-zip/2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _git_commit(),
        # имена файлов баз, а не пути машины выгрузки (архив переносимый)
        "databases": {"analysis": os.path.basename(analysis_path),
                      "collector": os.path.basename(collector_path) if has_collector else None},
        "migrations": migrations,
        "filters": {**asdict(filters), "false_detections_excluded": list(FALSE_FACES),
                    "include_originals": include_originals},
        "sensitive_attributes": {"known": sorted(sensitive), "included": bool(filters.include_sensitive),
                                 "excluded": sorted(hidden)},
        "accepted_definition": criteria.accepted_definition(),
        "selection_criteria": _criteria_manifest(conn),
        "split": split_summary,
        "clustering": _clustering_manifest(conn, cfg),
        "algorithm_versions": _algorithm_versions(conn, crop_code),
        "settings": _settings_manifest(cfg),
        "verified_definition": "текущая ручная метка со значением или ручное решение keep/drop по дублю",
        "crop": {**asdict(crop), "key": crop.key(), "code_version": crop_code,
                 "jpeg_quality": cfg.export_jpeg_quality, "alpha_fill": ALPHA_FILL_TAG, "keep_alpha": keep_alpha},
        "passport_background": _bg_manifest(cfg),
        "cutout_definition": f"доля пикселей с альфой < 128 не меньше {cfg.cutout_min_share:g} (фон удалён)",
        "profile": cfg.profile,
        "models": {name: sorted(v) for name, v in sorted(models.items())},
        "rule_versions": [r[0] for r in conn.execute(
            "SELECT DISTINCT rule_version FROM face_attribute_ensemble WHERE rule_version IS NOT NULL ORDER BY 1")],
        "watermarks": watermarks,
        "row_counts": counts,
        "files": dict(sorted(files.items())),
    }
    return _portable(manifest)


_SECRET_PARTS = ("service", "secret", "token", "password", "_key")


def _settings_manifest(cfg: AnalysisConfig) -> dict[str, Any]:
    """Настройки анализа, от которых зависят ответы (как в проверке полноты), без адресов и ключей сервисов;
    файлы выбора (пороги, правила) — их sha по относительным именам."""
    from . import completeness

    out: dict[str, Any] = {"analysis": {}, "configs": {}}
    try:
        settings = json.loads(json.dumps(completeness.settings_digest(cfg), default=str))
        out["analysis"] = {k: v for k, v in settings.items() if not any(p in k for p in _SECRET_PARTS)}
    except Exception as exc:  # noqa: BLE001 — манифест не роняет выгрузку
        out["analysis"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        out["configs"] = {(k if k.startswith("$") else k.replace(os.sep, "/")): v
                          for k, v in completeness.configs_digest().items()}
    except Exception as exc:  # noqa: BLE001
        out["configs"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def _criteria_manifest(conn: sqlite3.Connection) -> dict[str, Any]:
    """«Критерии годных» и «Удаление из базы» (D-088): включены ли, значения, ключ; отметка вердиктов в базе."""
    from . import criteria

    data = criteria.load()
    try:
        row = conn.execute("SELECT MAX(criteria_key) AS k, COUNT(*) AS n, SUM(good) AS g FROM face_verdicts").fetchone()
        verdicts = {"stamp": row["k"], "faces": row["n"], "good": row["g"]}
    except sqlite3.Error:
        verdicts = None
    return {"file": criteria.FILENAME, "key": criteria.key(data), "good": data["good"], "drop": data["drop"],
            "verdicts": verdicts}


def _clustering_manifest(conn: sqlite3.Connection, cfg: AnalysisConfig) -> dict[str, Any]:
    """Модель и порог кластеризации людей, пороги «тот же человек» (LFW), правило «одно лицо человека»."""
    from . import identity

    try:
        built_with = [r[0] for r in conn.execute(
            "SELECT DISTINCT embedder FROM persons WHERE embedder IS NOT NULL ORDER BY 1")]
    except sqlite3.Error:
        built_with = []
    try:
        same_person = identity.thresholds()
    except Exception:  # noqa: BLE001
        same_person = {}
    return {"embedder": cfg.cluster_embedder, "threshold": cfg.threshold_for(cfg.cluster_embedder),
            "cluster_thresholds": dict(cfg.cluster_thresholds), "sface_threshold": cfg.cluster_threshold,
            "persons_built_with": built_with, "same_person_thresholds": same_person,
            "person_one_face": bool(cfg.person_one_face), "face_dup_auto_remove": bool(cfg.face_dup_auto_remove)}


def _algorithm_versions(conn: sqlite3.Connection, crop_code: int) -> dict[str, Any]:
    from . import completeness
    from .background import BG_CODE_VERSION
    from .split import ALGO_VERSION

    def distinct(sql: str) -> list[Any]:
        try:
            return [r[0] for r in conn.execute(sql)]
        except sqlite3.Error:
            return []

    try:
        code = completeness.code_digest()
    except Exception:  # noqa: BLE001
        code = None
    return {"analysis_code": code, "crop": crop_code, "passport_background": BG_CODE_VERSION, "split": ALGO_VERSION,
            "pose_filter": distinct("SELECT DISTINCT filter_version FROM face_pose_decision "
                                    "WHERE filter_version IS NOT NULL ORDER BY 1"),
            "ensemble_rules": distinct("SELECT DISTINCT rule_version FROM face_attribute_ensemble "
                                       "WHERE rule_version IS NOT NULL ORDER BY 1")}


def _portable(value: Any) -> Any:
    """Без путей машины выгрузки: абсолютный путь → имя файла (папка данных, домашняя — не в архив)."""
    if isinstance(value, dict):
        return {k: _portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable(v) for v in value]
    if isinstance(value, str) and len(value) > 1 and (os.path.isabs(value) or value.startswith("~")):
        return os.path.basename(value.rstrip("/\\")) or value
    return value


def _licenses(sensitive: frozenset[str], included: bool) -> str:
    lines = [
        "# Лицензии и ограничения",
        "",
        "Метки в этом архиве получены моделями, у части которых веса — только для",
        "некоммерческого/исследовательского использования. Метки, выведенные из них, наследуют",
        "это ограничение:",
        "",
        "- InsightFace buffalo_l (детектор, эмбеддинги, возраст/пол, ориентиры) — non-commercial research;",
        "- CR-FIQA (качество лица) — research-only;",
        "- FairFace (возраст, пол) — CC BY 4.0 на данные, веса — исследовательские;",
        "- CelebAMask-HQ parsing (разбор лица) — non-commercial (датасет CelebA);",
        "- VGGFace2 FaceNet (эмбеддинги) — VGGFace2 — только исследовательские цели.",
        "",
        "Коммерческое использование меток требует замены этих моделей или отдельной лицензии.",
        "Кропы и исходные фото — материалы сайтов-источников (адреса в images.csv); права на них",
        "у владельцев.",
        "",
        "## Чувствительные признаки",
        "",
        f"Атрибуты {', '.join(sorted(sensitive))} — оценка моделью воспринимаемой внешности на",
        "снимке (освещение, фильтры, грим), а не факт о человеке; этничность и подобные признаки",
        "нельзя использовать для решений о людях.",
        f"В этом архиве они {'ВКЛЮЧЕНЫ (--include-sensitive)' if included else 'не выгружены'}.",
        "",
    ]
    return "\n".join(lines)
