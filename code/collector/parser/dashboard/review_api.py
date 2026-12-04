"""Раздел «Разметка» дашборда: JSON-API поверх ``analysis/review.py``.

Остальной дашборд только смотрит; здесь запись есть, но только в таблицы
ручной разметки ``analysis.sqlite`` (метки, решения по дублям, флаги, люди).
Защита записи: POST, JSON и заголовок ``X-Photo-Parser: 1``. Чужой сайт в том
же браузере такой заголовок без разрешения сервера (CORS) не отправит, а
разрешения сервер не даёт. Сервер слушает только 127.0.0.1.
"""

from __future__ import annotations

import hashlib
import json
import io
import os
import threading
import re
import time
from typing import Any, Optional
from urllib.parse import unquote

from ..db.connection import Database

WRITE_HEADER = "X-Photo-Parser"
THUMB_SIZE = 256


def _db(path: str, *, write: bool = False) -> Optional[Database]:
    """Соединение с analysis.sqlite: GET — только чтение (``mode=ro``: ни миграций, ни
    PRAGMA optimize, ни записи); POST — на запись. Схему догоняет старт дашборда, один раз
    (``start_dashboard``), а не каждый запрос (D-067)."""
    if not os.path.isfile(path):
        return None
    return Database(path, read_only=not write)


def _one(query: dict[str, list[str]], key: str, default: Any = None) -> Any:
    values = query.get(key)
    return values[0] if values and values[0] != "" else default


def _after(query: dict[str, list[str]]) -> Optional[list]:
    raw = _one(query, "after")
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, list) else None


def reviewer_of(headers: Any, body: Optional[dict] = None) -> str:
    name = (body or {}).get("reviewer") or ""
    if not name:
        for part in (headers.get("Cookie") or "").split(";"):
            key, _, value = part.strip().partition("=")
            if key == "reviewer":
                name = unquote(value)
    return (name or "reviewer").strip()[:60]


def _crop_settings() -> Any:
    """Параметры кропа лица (как у папки лиц) или None — без OpenCV / битые настройки."""
    try:
        from ..analysis.folders import CropSettings

        return CropSettings.from_config(_analysis_config())
    except Exception:  # noqa: BLE001
        return None


def _crop_summary() -> dict[str, Any]:
    """Для рамок без точного кадра (очередь): кадр по одной рамке лица — как в папке лиц."""
    crop = _crop_settings()
    if crop is None:
        return {"mode": "id", "expand": 0.4, "max_margin": 0.3, "aspect": 0.75, "top_share": 0.7, "margin": 0.15}
    return {"mode": crop.mode, "expand": crop.expand, "max_margin": crop.max_margin, "aspect": crop.aspect,
            "top_share": crop.top_share, "margin": crop.margin}


def attach_frames(db: Any, faces: list[dict[str, Any]]) -> None:
    """Каждому найденному лицу — ``frame``: кадр его кропа (общая рамка детекторов, 3:4, наклон).

    Рамки на фото в разметке — те же кадры, что в папке лиц. Ручные рамки — как нарисованы.
    """
    crop = _crop_settings()
    real = [f for f in faces if f.get("face_id") is not None and not f.get("manual") and f.get("detector") != "manual"]
    if crop is None or not real:
        return
    from ..analysis import frame as fr
    from ..analysis.folders import crop_frame
    from ..analysis.pose import level as lv

    ids = [int(f["face_id"]) for f in real]
    marks = {int(r["face_id"]): r["landmarks_json"] for r in db.query_all(
        f"SELECT face_id, landmarks_json FROM faces WHERE face_id IN ({', '.join('?' * len(ids))})", ids)}
    work = [{"face_id": f["face_id"], "x": f["x"], "y": f["y"], "w": f["w"], "h": f["h"],
             "landmarks_json": marks.get(int(f["face_id"]))} for f in real]
    lv.attach(db.query_all, work)
    fr.attach_boxes(db.query_all, work)
    for f, w in zip(real, work, strict=True):
        f["frame"] = crop_frame(w, crop)[0].as_dict()


def handle_get(path: str, query: dict[str, list[str]], ctx: Any) -> Optional[tuple[int, Any]]:
    """(код, объект для JSON) или None — маршрут не наш."""
    if not path.startswith("/api/review/"):
        return None
    from ..analysis import face_dups, review
    from ..analysis.taxonomy import ATTRIBUTE_LABELS, ATTRIBUTES, hotkeys, value_labels

    db = _db(ctx.analysis_path)
    if db is None:
        return 200, {"empty": True, "message": "анализ ещё не запускался: python -m scraper analyze"}
    try:
        route = path[len("/api/review/"):]
        if route == "summary":
            attrs = [
                {"name": n, "label": ATTRIBUTE_LABELS.get(n, n), "value_labels": value_labels(n),
                 "kind": s.kind, "values": list(s.allowed()), "hotkeys": hotkeys(n)
                 if s.kind == "categorical" else {},
                 # чувствительные (оценка моделей): не в очереди, ручная метка — только в карточке
                 "sensitive": bool(getattr(s, "sensitive", False)), "critical": s.critical, "description": s.description,
                 "value_range": list(s.value_range) if s.value_range else None,
                 "progress": review.progress(db, n)}
                for n, s in ATTRIBUTES.items() if s.kind != "per_model"
            ]
            from ..analysis import face_groups

            since = _one(query, "since")
            return 200, {"open_flags": review.open_flag_count(db), "pairs": face_dups.counts(db),
                         "queue": review.queue_counts(db), "min_severity": review.REVIEW_MIN_SEVERITY,
                         "today": review.reviewed_since(db, float(since)) if since else None,
                         "groups": {**face_groups.counts(db),
                                    "merge": len(face_groups.merge_candidates(db, limit=1000)["items"])},
                         "attributes": attrs, "calibration": review.calibration_status(db),
                         "found": _found_count(db),
                         "crop": _crop_summary()}
        if route == "faces":
            filters = {k: _one(query, k) for k in (
                "value", "value_min", "value_max", "source", "verified", "conf_min", "conf_max", "agree_min", "agree_max",
                "quality_min", "quality_max", "flags", "person", "best_only", "rejected", "excluded",
                "domain", "source_kind", "date_from", "date_to")}
            data = review.list_faces(
                db, attribute=_one(query, "attribute", "glasses"), filters=filters,
                sort=_one(query, "sort", "confidence"), after=_after(query),
                limit=min(200, int(_one(query, "limit", 60))), collector_path=ctx.db_path)
            data["facets"] = review.facets(db, data["attribute"])
            return 200, data
        if route == "flags":
            sev = _one(query, "min_severity")
            return 200, review.list_flags(
                db, check=_one(query, "check"), reason=_one(query, "reason"),
                min_severity=float(sev) if sev is not None else None, model=_one(query, "model"),
                status=_one(query, "status", "open"), after=_after(query),
                limit=min(200, int(_one(query, "limit", 40))))
        if route == "queue":
            return 200, review.list_face_queue(
                db, min_severity=0.0 if _one(query, "minor") == "1" else None,
                include_rejected=_one(query, "rejected") == "1", check=_one(query, "check"),
                after=_after(query), limit=min(50, int(_one(query, "limit", 10))), collector_path=ctx.db_path)
        if route.startswith("queue/face/"):
            item = review.queue_face(db, int(route[len("queue/face/"):]),
                                     min_severity=0.0 if _one(query, "minor") == "1" else None,
                                     collector_path=ctx.db_path)
            return (200, item) if item else (404, {"error": "нет лица"})
        if route.startswith("face/"):
            detail = review.face_detail(db, int(route[5:]), collector_path=ctx.db_path)
            if detail:
                attach_frames(db, [detail])
            return (200, detail) if detail else (404, {"error": "нет лица"})
        if route.startswith("person/"):
            return 200, review.person_detail(db, int(route[7:]))
        if route == "pairs":
            sim = _one(query, "min_similarity")
            person = _one(query, "person")
            after = _after(query)
            items = face_dups.list_pairs(
                db, section=_one(query, "section", "manual"), kind=_one(query, "kind"),
                min_similarity=float(sim) if sim is not None else None,
                person_id=int(person) if person else None,
                after=(float(after[0]), int(after[1])) if after else None,
                limit=min(100, int(_one(query, "limit", 30))))
            nxt = [items[-1]["similarity"], items[-1]["pair_id"]] if len(items) == int(
                _one(query, "limit", 30)) else None
            return 200, {"items": items, "next": nxt, "counts": face_dups.counts(db)}
        if route == "merge-candidates":
            from ..analysis import face_groups

            after = _after(query)
            data = face_groups.merge_candidates(db, after=after, limit=min(50, int(_one(query, "limit", 20))))
            data["counts"] = face_groups.counts(db)
            return 200, data
        if route == "groups":
            from ..analysis import face_groups

            after = _after(query)
            return 200, face_groups.list_groups(
                db, section=_one(query, "section", "manual"), min_size=int(_one(query, "min_size", 2)),
                after=after, limit=min(50, int(_one(query, "limit", 12))))
        if route == "photos":
            from ..analysis import photo_base

            after = _one(query, "after")
            image = _one(query, "image")  # одна строка — окно фото по номеру (ссылка с главной)
            return 200, photo_base.rows(db, ctx.db_path, kind=_one(query, "kind", "all"),
                                        after=int(after) if after else None,
                                        limit=min(500, int(_one(query, "limit", 100))),
                                        image_id=int(image) if image else None)
        if route.startswith("height/"):
            return _height_explain(db, int(route[len("height/"):]), ctx)
        if route.startswith("pose/"):
            from ..analysis.pose import explain

            data = explain.explain(
                db, int(route[len("pose/"):]), _analysis_config(), data_dir=ctx.data_dir,
                cache_dir=os.path.join(os.path.dirname(ctx.analysis_path), "pose_explain"),
                live_run=_one(query, "live") == "1", extra=_one(query, "extra") == "1")
            return (200, data) if data else (404, {"error": "нет лица"})
        if route.startswith("zones/"):  # видимость лица по зонам, посчитанная сейчас (D-075)
            from ..analysis.zoo import zones

            data = zones.explain(db, int(route[len("zones/"):]), _analysis_config(), data_dir=ctx.data_dir,
                                 cache_dir=os.path.join(os.path.dirname(ctx.analysis_path), "zones_explain"))
            return (200, data) if data else (404, {"error": "нет лица"})
        if route == "search":
            from ..analysis import search

            params = {k: v[0] for k, v in query.items() if v}
            return 200, search.search(
                db, search.Query.from_params(params), _analysis_config(), sort=_one(query, "sort", "quality"),
                after=_after(query), limit=min(200, int(_one(query, "limit", 60))), collector_path=ctx.db_path)
        if route == "models":
            return 200, review.model_stats(db)
        if route == "images":
            after = _one(query, "after")
            return 200, review.list_images(db, kind=_one(query, "kind", "all"),
                                           after=int(after) if after else None,
                                           limit=min(200, int(_one(query, "limit", 60))))
        if route.startswith("photo-copies/"):  # окно фото: повторы файла и склеенные копии (D-076)
            from ..analysis import photo_dups

            return 200, photo_dups.photo_copies(db, ctx.db_path, route[len("photo-copies/"):])
        if route == "face-dups":  # «Дубли лиц»: люди, склеенные автоматически (D-076)
            from ..analysis import face_groups

            since = _one(query, "since")
            return 200, face_groups.people_groups(
                db, since=float(since) if since else None, sort=_one(query, "sort", "doubt"),
                after=_after(query), limit=min(50, int(_one(query, "limit", 12))))
        if route.startswith("image/"):
            found = review.image_detail(db, route[len("image/"):], collector_path=ctx.db_path)
            if found:
                attach_frames(db, found["faces"])
            return (200, found) if found else (404, {"error": "нет такой картинки"})
        return 404, {"error": "нет такого раздела"}
    except (ValueError, KeyError) as exc:
        return 400, {"error": str(exc)}
    finally:
        db.close()


def _found_count(db: Database) -> int:
    """Годные лица — как вкладка «Найдено» по умолчанию (значок «Лица» на дашборде)."""
    from ..analysis.criteria import custom_good

    if custom_good():  # «Критерии годных» владельца (D-088)
        row = db.query_one(
            "SELECT COUNT(*) AS n FROM face_verdicts v JOIN faces f ON f.face_id = v.face_id "
            "JOIN analysis_images a ON a.sha256 = f.sha256 AND a.status != 'rejected' "
            "WHERE v.good = 1 AND f.face_id NOT IN (SELECT face_id FROM excluded_faces)")
        return int(row["n"]) if row else 0
    row = db.query_one(
        "SELECT COUNT(*) AS n FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 AND a.status != 'rejected' "
        "WHERE f.reject_reason IS NULL AND f.face_id NOT IN (SELECT face_id FROM excluded_faces)")
    return int(row["n"]) if row else 0


def _analysis_config() -> Any:
    from ..analysis.config import load_config

    return load_config(warn=lambda _m: None)


# что можно скачать из каталога выгрузок: zip выгрузки и PDF «Отчёт по фону» (F15)
EXPORT_NAME = re.compile(r"^(faces-export-[0-9]{8}-[0-9]{6}\.zip|background-report-[0-9]{8}-[0-9]{6}\.pdf)$")
EXPORT_TYPES = {".zip": "application/zip", ".pdf": "application/pdf"}
BEST_ZIP = "best.zip"  # папка export/best целиком — zip на лету


def export_search(db: Database, params: dict[str, Any], ctx: Any,
                  options: Optional[dict[str, Any]] = None) -> tuple[int, Any]:
    """«Выгрузить найденное»: zip ровно с найденными лицами любого раздела «Лиц» и с любыми фильтрами
    (как ``export --zip``). ``options``: ``originals`` — и исходные фото целиком, ``xlsx`` — таблица
    Excel, ``sensitive`` — с тоном кожи и этнической группой."""
    from ..analysis import search
    from ..analysis.export_zip import ExportFilters, export_zip
    from ..analysis.lock import AnalysisLockedError

    cfg = _analysis_config()
    ids = search.search_ids(db, search.Query.from_params({k: v for k, v in params.items() if v not in (None, "")}),
                            cfg, collector_path=ctx.db_path)
    if not ids:
        return 400, {"error": "ничего не найдено — выгружать нечего"}
    try:
        opts = options or {}
        result = export_zip(cfg, filters=ExportFilters(face_ids=ids, include_sensitive=bool(opts.get("sensitive"))),
                            analysis_db=ctx.analysis_path, collector_db=ctx.db_path, data_dir=ctx.data_dir,
                            include_originals=bool(opts.get("originals")), xlsx=bool(opts.get("xlsx")),
                            log=lambda _m: None)
    except AnalysisLockedError:
        return 409, {"error": "другая выгрузка ещё идёт — повторите позже"}
    if result.get("error"):
        return 500, {"error": result["error"]}
    name = os.path.basename(result["path"])
    return 200, {"faces": result["faces"], "crops": result.get("crops"), "originals": result.get("originals"),
                 "path": result["path"],
                 "bytes": result["bytes"], "download": f"/export/{name}" if EXPORT_NAME.match(name) else None}


def search_csv(query: dict[str, list[str]], ctx: Any) -> Optional[Any]:
    """Таблица найденного в CSV (поток); база закрывается, когда поток дочитан."""
    from ..analysis import search

    db = _db(ctx.analysis_path)
    if db is None:
        return None
    params = {k: v[0] for k, v in query.items() if v}

    def chunks() -> Any:
        try:
            yield from search.table_csv(db, search.Query.from_params(params), _analysis_config(),
                                        sort=params.get("sort", "quality"), collector_path=ctx.db_path)
        finally:
            db.close()

    return chunks()


def photos_csv(query: dict[str, list[str]], ctx: Any) -> Optional[Any]:
    """Вся база фото в CSV (поток); база закрывается, когда поток дочитан."""
    from ..analysis import photo_base

    db = _db(ctx.analysis_path)
    if db is None:
        return None
    kind = _one(query, "kind", "all")

    def chunks() -> Any:
        try:
            yield from photo_base.table_csv(db, ctx.db_path, kind=kind)
        finally:
            db.close()

    return chunks()


def export_file(name: str) -> Optional[str]:
    """Путь архива выгрузки для скачивания (только наши имена, только из каталога выгрузок)."""
    from ..analysis.config import export_dir

    if not EXPORT_NAME.match(name):
        return None
    path = os.path.join(export_dir(), name)
    return path if os.path.isfile(path) else None


def export_type(path: str) -> str:
    return EXPORT_TYPES.get(os.path.splitext(path)[1].lower(), "application/octet-stream")


def best_dir() -> Optional[str]:
    from ..analysis.config import export_dir

    folder = os.path.join(export_dir(), "best")
    return folder if os.path.isdir(folder) else None


class _ZipSink(io.RawIOBase):
    """Поток для zipfile без seek: куски забирает генератор ответа (архив не собирается в памяти)."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        self.parts.append(bytes(data))
        return len(data)

    def take(self) -> bytes:
        out = b"".join(self.parts)
        self.parts.clear()
        return out


def best_zip_chunks(folder: str) -> Any:
    """``export/best`` (лучшие кадры людей + manifest) — zip кусками; снимки уже сжаты — без сжатия.

    Символьные ссылки пропускаются (только файлы самой папки)."""
    import zipfile

    sink = _ZipSink()
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        for root, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(root, d)))
            for name in sorted(files):
                full = os.path.join(root, name)
                if os.path.islink(full) or not os.path.isfile(full):
                    continue
                arc = os.path.join("best", os.path.relpath(full, folder)).replace(os.sep, "/")
                with open(full, "rb") as src, zf.open(arc, "w", force_zip64=True) as dst:
                    for chunk in iter(lambda: src.read(1 << 20), b""):
                        dst.write(chunk)
                        if sum(len(p) for p in sink.parts) >= 1 << 20:
                            yield sink.take()
                yield sink.take()
    yield sink.take()


def handle_post(path: str, body: dict, headers: Any, ctx: Any) -> Optional[tuple[int, Any]]:
    if not path.startswith("/api/review/"):
        return None
    if headers.get(WRITE_HEADER) != "1":
        return 403, {"error": f"нужен заголовок {WRITE_HEADER}: 1"}
    from ..analysis import face_dups, review

    db = _db(ctx.analysis_path, write=True)
    if db is None:
        return 409, {"error": "нет analysis.sqlite"}
    who = reviewer_of(headers, body)
    now = time.time()
    try:
        route = path[len("/api/review/"):]
        if route == "search/export":
            return export_search(db, body.get("params") or {}, ctx, body.get("options") or {})
        if route == "label":
            return 200, review.set_label(db, int(body["face_id"]), body["attribute"], body.get("value"),
                                         reviewer=who, now=now, note=body.get("note"))
        if route == "photos/delete":  # «База фото» → «лиц нет»: выбранные — в карантин (photo_base)
            from ..analysis import photo_base

            try:
                return 200, photo_base.delete_no_face(db, ctx.db_path, [int(x) for x in body["image_ids"]],
                                                      data_dir=ctx.data_dir, now=now)
            except RuntimeError as exc:
                return 409, {"error": str(exc)}
        if route == "selection":  # строгий отбор: «всё же годное» / «подтвердить отказ» (strict_api)
            from . import strict_api

            return strict_api.post_selection(db, body, reviewer=who, now=now)
        if route == "confirm":
            # пачкой: ключ отмены — вся пачка одним Z
            return 200, review.confirm_batch(db, [int(x) for x in body["face_ids"]], body["attribute"],
                                             reviewer=who, now=now)
        if route == "answer":
            answers = body.get("answers") or []
            if not isinstance(answers, list):
                raise ValueError("answers — список ответов")
            return 200, review.answer_face(db, int(body["face_id"]), answers, reviewer=who, now=now,
                                           dismiss_rest=bool(body.get("dismiss_rest")))
        if route == "answer/undo":
            token = body.get("undo")
            if not isinstance(token, dict):
                raise ValueError("нужен ключ отмены undo")
            return 200, review.undo_answers(db, token, reviewer=who, now=now)
        if route == "undo":
            return 200, review.undo_label(db, int(body["face_id"]), body["attribute"], reviewer=who, now=now)
        if route == "flag/dismiss":
            review.dismiss_flag(db, int(body["flag_id"]), reviewer=who, now=now)
            return 200, {"ok": True}
        if route == "flag/identity":
            review.resolve_identity_flag(db, int(body["flag_id"]), bool(body["same"]), reviewer=who, now=now)
            return 200, {"ok": True}
        if route == "pair":
            return 200, face_dups.decide(db, int(body["pair_id"]), body["decision"], reviewer=who, now=now)
        if route == "pair/undo":
            return 200, face_dups.undo_last(db, int(body["pair_id"]), reviewer=who, now=now)
        if route == "pairs/accept":
            # принять предложения пачкой (страница «уверенные дубли»)
            done = 0
            for pair_id in body["pair_ids"]:
                pair = db.query_one("SELECT suggestion FROM face_pairs WHERE pair_id = ?", (int(pair_id),))
                if pair and pair["suggestion"]:
                    face_dups.decide(db, int(pair_id), pair["suggestion"], reviewer=who, now=now)
                    done += 1
            return 200, {"decided": done}
        if route in ("face-dups/best", "face-dups/other"):  # «Дубли лиц» (D-076): поправить автоматический выбор
            from ..analysis import face_groups

            cfg = _analysis_config()
            flags = {"auto_remove": cfg.face_dup_auto_remove, "one_per_person": cfg.person_one_face}
            if route == "face-dups/best":
                return 200, face_groups.make_best(db, int(body["group_key"]), int(body["face_id"]), reviewer=who,
                                                  now=now, **flags)
            return 200, face_groups.not_same_person(db, int(body["group_key"]), [int(x) for x in body["face_ids"]],
                                                    reviewer=who, now=now, **flags)
        if route.startswith("group"):
            from ..analysis import face_groups

            if route == "group":
                return 200, face_groups.decide(db, int(body["group_key"]), keep=[int(x) for x in body["keep"]],
                                               drop=[int(x) for x in body["drop"]], reviewer=who, now=now)
            if route == "group/undo":
                return 200, face_groups.undo(db, int(body["group_key"]), reviewer=who, now=now)
            if route == "group/split":
                n = face_groups.split_people(db, int(body["group_key"]), [int(x) for x in body["faces"]],
                                             reviewer=who, now=now)
                return 200, {"constraints": n}
            if route == "group/merge-persons":
                # «это один человек»: объединить персоны пары, пару пометить решённой
                pair = db.query_one("SELECT * FROM v_face_pairs WHERE pair_id = ?", (int(body["pair_id"]),))
                if pair is None:
                    raise KeyError("нет пары")
                if pair["person_a"] is None or pair["person_b"] is None:
                    raise ValueError("лицо пары не входит ни в одну персону")
                keep, other = sorted((int(pair["person_a"]), int(pair["person_b"])))
                review.merge_persons(db, keep, other, reviewer=who, now=now)
                face_dups.decide(db, int(body["pair_id"]), "keep_both", reviewer=who, now=now)
                face_groups.rebuild(db, now=now)
                return 200, {"person_id": keep}
            if route == "groups/undo":
                # отмена пачки «принять предложения на странице» — одним Z
                keys = [int(k) for k in body["group_keys"]]
                for key in keys:
                    face_groups.undo(db, key, reviewer=who, now=now)
                return 200, {"undone": len(keys)}
            if route == "groups/accept":
                done = 0
                decided: list[int] = []
                for key in body["group_keys"]:
                    g = face_groups.group(db, int(key))
                    if g is None:
                        continue
                    ids = [f["face_id"] for f in g["faces"]]
                    face_groups.decide(db, int(key), keep=[g["suggested_keep"]],
                                       drop=[i for i in ids if i != g["suggested_keep"]], reviewer=who, now=now)
                    done += 1
                    decided.append(int(key))
                return 200, {"decided": done, "group_keys": decided}
        if route == "person/best":
            review.set_best_face(db, int(body["person_id"]), int(body["face_id"]), reviewer=who, now=now)
            return 200, {"ok": True}
        if route == "person/move":
            target = body.get("person_id")
            pid = review.move_faces(db, [int(x) for x in body["face_ids"]],
                                    int(target) if target is not None else None, reviewer=who, now=now)
            return 200, {"person_id": pid}
        if route == "face/add":
            return 200, review.add_manual_face(db, str(body["sha256"]), body["box"], reviewer=who, now=now,
                                               labels=body.get("labels") or {})
        if route == "face/remove":
            review.remove_manual_face(db, int(body["face_id"]), reviewer=who, now=now)
            return 200, {"ok": True}
        if route == "person/merge":
            return 200, {"person_id": review.merge_persons(db, int(body["keep"]), int(body["other"]),
                                                           reviewer=who, now=now)}
        return 404, {"error": "нет такого действия"}
    except (ValueError, KeyError, TypeError) as exc:
        return 400, {"error": str(exc)}
    finally:
        db.close()
        # решения о дублях, лучшем кадре и личности меняют вердикты «Критериев годных» — пересчёт в фоне
        if route.startswith(("face-dups/", "group", "person/", "pair", "selection")):
            from ..analysis.criteria import refresh_soon

            refresh_soon(ctx.analysis_path, ctx.db_path)


# версия миниатюр в пути кэша: v5 — кадр как в папке лиц (общая рамка детекторов с пределом запаса,
# 3:4, наклон), соседние лица закрыты целиком (D-063: face_crop_others — режим в имени файла)
THUMBS_DIR = os.path.join("thumbs", "v5")


def face_thumbnail(face_id: int, ctx: Any) -> Optional[bytes]:
    """Кроп лица (JPEG ≤ 256 px) — тот же кадр, что в папке лиц; кэш на диске рядом с базой."""
    crop = _crop_settings()
    db = _db(ctx.analysis_path)
    if db is None or crop is None:
        if db is not None:
            db.close()
        return None
    from ..analysis import frame as fr
    from ..analysis.folders import crop_frame

    try:
        row = db.query_one("SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, f.landmarks_json, a.path FROM faces f "
                           "JOIN analysis_images a ON a.sha256 = f.sha256 WHERE f.face_id = ?", (face_id,))
        face = dict(row) if row is not None else None
        if face is not None:
            from ..analysis.pose import level as lv
            from ..analysis.quality import NOT_REAL_FACES

            lv.attach(db.query_all, [face])  # наклон: линия глаз + оценщики позы (медиана)
            fr.attach_boxes(db.query_all, [face])  # общая рамка детекторов
            if crop.blur_others:  # соседние лица в кадре закрываются (face_crop_others)
                fr.attach_others(db.query_all, [face], skip=NOT_REAL_FACES)
    finally:
        db.close()
    if face is None or not face["path"]:
        return None
    frame = crop_frame(face, crop)[0]
    cache_dir = os.path.join(os.path.dirname(ctx.analysis_path), THUMBS_DIR)
    # кадр (рамки, наклон, параметры) и размытые соседи в имени: сменились — новое превью
    hidden = fr.others_key(frame, face.get("others") or [], face)
    tag = "-h" + hashlib.sha1(f"{crop.others}:{hidden}".encode()).hexdigest()[:8] if hidden else ""
    cached = os.path.join(cache_dir, f"{face_id}-{frame.x0}_{frame.y0}_{frame.x1}_{frame.y1}_{frame.angle:+.1f}{tag}.jpg")
    if os.path.isfile(cached):
        with open(cached, "rb") as fh:
            return fh.read()
    import cv2

    from ..analysis.decode import decode, read_bytes, to_bgr

    try:
        bgr = to_bgr(decode(read_bytes(os.path.join(ctx.data_dir, face["path"]))).rgb)
    except Exception:  # noqa: BLE001 — файла нет / битый
        return None
    from ..analysis.folders import face_crop

    image = face_crop(bgr, face, crop)[0]
    scale = min(1.0, THUMB_SIZE / max(image.shape[:2]))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        return None
    data = buf.tobytes()
    try:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{cached}.tmp-{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, cached)
    except OSError:
        pass
    return data


BG_PREVIEW_SIZE = 512  # превью «до / после» в карточке лица
_BG_LOCKS: dict[str, Any] = {}
_BG_LOCKS_GUARD = threading.Lock()


def face_bg_preview(face_id: int, ctx: Any, *, mask: bool = False) -> Optional[bytes]:
    """Кроп на белом фоне (D-091, D-093) или его маска выреза — PNG ≤ 512 px, кэш рядом с превью.

    Превью уменьшено для карточки; полноразмерные версии — photos/faces_bg и photos/faces_mask."""
    from ..analysis import frame as fr
    from ..analysis.background import BgSettings
    from ..analysis.folders import bg_settings_key, crop_frame

    crop = _crop_settings()
    db = _db(ctx.analysis_path)
    if db is None or crop is None:
        if db is not None:
            db.close()
        return None
    try:
        row = db.query_one("SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, f.landmarks_json, a.path FROM faces f "
                           "JOIN analysis_images a ON a.sha256 = f.sha256 WHERE f.face_id = ?", (face_id,))
        face = dict(row) if row is not None else None
        if face is not None:
            from ..analysis.pose import level as lv
            from ..analysis.quality import NOT_REAL_FACES

            lv.attach(db.query_all, [face])
            fr.attach_boxes(db.query_all, [face])
            fr.attach_others(db.query_all, [face], skip=NOT_REAL_FACES)
    finally:
        db.close()
    if face is None or not face["path"]:
        return None
    bg = BgSettings.from_config(_analysis_config())
    frame = crop_frame(face, crop)[0]
    cache_dir = os.path.join(os.path.dirname(ctx.analysis_path), THUMBS_DIR, "bg")
    hidden = fr.others_key(frame, face.get("others") or [], face)
    tag = hashlib.sha1(f"{crop.key()}:{bg_settings_key(bg)}:{hidden}:{frame.x0},{frame.y0},{frame.x1},{frame.y1},"
                       f"{frame.angle:.1f}".encode()).hexdigest()[:12]
    cached = os.path.join(cache_dir, f"{face_id}-{tag}{'-mask' if mask else ''}.png")
    if os.path.isfile(cached):
        with open(cached, "rb") as fh:
            return fh.read()
    with _BG_LOCKS_GUARD:  # карточка просит фон и маску сразу — считать один раз
        lock = _BG_LOCKS.setdefault(f"{face_id}-{tag}", threading.Lock())
    with lock:
        if os.path.isfile(cached):
            with open(cached, "rb") as fh:
                return fh.read()
        return _face_bg_compute(face, crop, bg, frame, ctx, cache_dir, face_id, tag, mask)


def _face_bg_compute(face: dict[str, Any], crop: Any, bg: Any, frame: Any, ctx: Any, cache_dir: str, face_id: int,
                     tag: str, mask: bool) -> Optional[bytes]:
    from ..analysis.background import Tools, frame_outside, neighbour_boxes, passport_version
    from ..analysis.folders import face_crop, png_bytes

    tools = Tools.get(service=bool(bg.service))
    if tools is None:
        return None
    import cv2

    from ..analysis.decode import decode, read_bytes, to_bgr

    try:
        bgr = to_bgr(decode(read_bytes(os.path.join(ctx.data_dir, face["path"]))).rgb)
    except Exception:  # noqa: BLE001 — файла нет / битый
        return None
    image = face_crop(bgr, face, crop)[0]
    scale = min(1.0, BG_PREVIEW_SIZE / max(image.shape[:2]))
    boxes = neighbour_boxes(frame, face, face.get("others") or [])
    outside = frame_outside(frame, bgr.shape)
    if scale < 1.0:  # превью: вырез — на уменьшенном кропе (быстрее, показывается и так меньше)
        size = (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        outside = cv2.resize(outside, size, interpolation=cv2.INTER_NEAREST)
        boxes = [tuple(v * scale for v in b) for b in boxes]
    try:
        cut = passport_version(image, bg, tools, boxes, outside=outside)
    except Exception as exc:  # noqa: BLE001 — сервис недоступен / нет моделей
        # не молча: иначе в карточке просто нет «после», и не понять почему
        print(f"[!] карточка лица {face_id}: фон не отделён ({type(exc).__name__}: {str(exc)[:200]})", flush=True)
        return None
    os.makedirs(cache_dir, exist_ok=True)
    out = None
    for is_mask, data in ((False, png_bytes(cut.image)), (True, png_bytes(cut.mask_image()))):
        target = os.path.join(cache_dir, f"{face_id}-{tag}{'-mask' if is_mask else ''}.png")
        try:
            tmp = f"{target}.tmp-{os.getpid()}"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, target)
        except OSError:
            pass
        if is_mask == mask:
            out = data
    return out


def person_face_id(person_id: int, ctx: Any) -> Optional[int]:
    """Лицо, которым показывать человека: выбранное вручную, иначе лучшее, иначе любое."""
    db = _db(ctx.analysis_path)
    if db is None:
        return None
    try:
        row = db.query_one(
            "SELECT COALESCE((SELECT face_id FROM manual_best_face WHERE person_id = ? AND superseded_by IS NULL), "
            "(SELECT face_id FROM face_person WHERE person_id = ? ORDER BY is_best DESC, face_id LIMIT 1)) AS f",
            (person_id, person_id))
    finally:
        db.close()
    return int(row["f"]) if row and row["f"] is not None else None


def image_thumbnail(sha256: str, ctx: Any) -> Optional[bytes]:
    """Миниатюра картинки целиком (JPEG ≤ 320 px) для вкладки «Фото», кэш на диске."""
    if not sha256.isalnum():
        return None
    cache_dir = os.path.join(os.path.dirname(ctx.analysis_path), THUMBS_DIR, "images")
    cached = os.path.join(cache_dir, f"{sha256}.jpg")
    if os.path.isfile(cached):
        with open(cached, "rb") as fh:
            return fh.read()
    found = original_image(sha256, ctx)
    if found is None:
        return None
    from io import BytesIO

    from ..analysis.decode import decode_rgb

    try:  # как в анализе: AVIF, EXIF-поворот, прозрачность на сером
        image = decode_rgb(found[1])
    except Exception:  # noqa: BLE001 — битый файл
        return None
    image.thumbnail((320, 320))
    out = BytesIO()
    image.save(out, format="JPEG", quality=85)
    data = out.getvalue()
    try:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{cached}.tmp-{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, cached)
    except OSError:
        pass
    return data


def original_image(sha256: str, ctx: Any) -> Optional[tuple[str, bytes]]:
    """Исходник картинки анализа по sha256 (фото из коллектора или кадр видео)."""
    import mimetypes
    import re

    if not re.fullmatch(r"[0-9a-f]{64}", sha256 or ""):
        return None
    root = os.path.realpath(ctx.data_dir)
    for rel in _original_paths(sha256, ctx):
        path = os.path.realpath(os.path.join(root, rel))
        if not path.startswith(root + os.sep) or not os.path.isfile(path):
            continue  # путь вне датасета — не отдаём; файла нет — следующий кандидат
        with open(path, "rb") as fh:
            return mimetypes.guess_type(path)[0] or "application/octet-stream", fh.read()
    return None


def _original_paths(sha256: str, ctx: Any) -> list[str]:
    """Где лежит снимок: путь анализа, затем — база сбора. Свежескачанное анализ ещё не видел (идёт
    массовый сбор, анализ позади): без базы сбора миниатюры «Последних фото» были пустыми."""
    paths: list[str] = []
    db = _db(ctx.analysis_path)
    if db is not None:
        try:
            row = db.query_one("SELECT path FROM analysis_images WHERE sha256 = ?", (sha256,))
        finally:
            db.close()
        if row is not None and row["path"]:
            paths.append(str(row["path"]))
    collector = getattr(ctx, "db_path", None)
    if collector and os.path.isfile(collector):
        cdb = Database(collector, read_only=True)
        try:
            rows = []
            if cdb.query_one("SELECT 1 AS x FROM sqlite_master WHERE type = 'table' AND name = 'image_files'"):
                rows += cdb.query_all("SELECT path FROM image_files WHERE sha256 = ?", (sha256,))
            rows += cdb.query_all("SELECT path FROM images WHERE sha256 = ? AND path IS NOT NULL "
                                  "ORDER BY image_id LIMIT 3", (sha256,))
        finally:
            cdb.close()
        paths += [str(r["path"]) for r in rows if r["path"] and str(r["path"]) not in paths]
    return paths


def _height_explain(db: Any, face_id: int, ctx: Any) -> tuple[int, dict[str, Any]]:
    """«Разбор высоты» (D-083): точки, по которым код мерит высоту лица, и итог."""
    row = db.query_one("SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, f.face_height_px, f.face_height_src "
                       "FROM faces f WHERE f.face_id = ?", (face_id,))
    if row is None:
        return 404, {"error": "нет такого лица"}
    found = original_image(str(row["sha256"]), ctx)
    if found is None:
        return 404, {"error": "нет файла снимка"}
    from ..analysis.decode import decode, to_bgr
    from ..analysis.face_height import explain

    bgr = to_bgr(decode(found[1]).rgb)
    out = explain(bgr, (float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])))
    out["stored"] = {"height": row["face_height_px"], "source": row["face_height_src"]}
    from ..analysis.config import load_config

    out["min_height"] = load_config(warn=lambda _m: None).min_face_height_px
    return 200, out
