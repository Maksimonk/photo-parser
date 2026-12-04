"""Ручная разметка: выборки для страниц «Разметка» и запись решений человека.

Всё, что меняет человек, — только дописывается (``manual_labels``,
``manual_*``, ``face_dup_decisions``); отмена — новая строка, история цела.
Автоматика (``reanalyze``, ``calibrate``, пересчёт ансамбля) эти таблицы не
трогает. Ручная метка закрывает открытые флаги по этому атрибуту лица.

Выборки — keyset-пагинация (``after``), а не OFFSET: на сотнях тысяч лиц
страница N не должна пересчитывать всё до неё.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from ..db.connection import Database
from .taxonomy import ATTRIBUTES, REVIEW_MIN_SEVERITY, UNABLE  # порог очереди: ниже — «мелкие вопросы»

# действующее число: ручная метка (текст "34"), иначе ансамбль; нет — в конец
_MANUAL_NUM = "(CASE WHEN m.value = 'unable_to_identify' THEN NULL ELSE CAST(m.value AS REAL) END)"
_NUM = f"COALESCE({_MANUAL_NUM}, e.value_num, 1e9)"

# фильтры выборки лиц: имя параметра → (SQL, сколько параметров)
SORTS = {
    "confidence": ("COALESCE(e.confidence, 1.0) ASC, f.face_id ASC", "COALESCE(e.confidence, 1.0)", "asc"),
    "quality": ("COALESCE(q.total, -1) DESC, f.face_id ASC", "COALESCE(q.total, -1)", "desc"),
    "severity": ("COALESCE(fl.max_sev, 0) DESC, f.face_id ASC", "COALESCE(fl.max_sev, 0)", "desc"),
    "date": ("f.face_id DESC", None, "id_desc"),
    # для чисел (возраст, качество): по действующему значению, ручное — главнее
    "value": (f"{_NUM} ASC, f.face_id ASC", _NUM, "asc"),
}


def _attach(db: Database, collector_path: Optional[str]) -> bool:
    if not collector_path or not os.path.isfile(collector_path):
        return False
    try:
        db.execute("ATTACH DATABASE ? AS col", (collector_path,))
    except Exception:  # noqa: BLE001 — уже подключена
        pass
    return True


def list_faces(db: Database, *, attribute: str, filters: Optional[dict[str, Any]] = None,
               sort: str = "confidence", after: Optional[list] = None, limit: int = 60,
               collector_path: Optional[str] = None) -> dict[str, Any]:
    """Лица с действующим значением ``attribute`` (ручное, иначе ансамбль)."""
    if attribute not in ATTRIBUTES:
        raise ValueError(f"неизвестный атрибут {attribute!r}")
    f = dict(filters or {})
    joined = _attach(db, collector_path)
    where = ["1 = 1"]
    params: list[Any] = [attribute, attribute]
    numeric = ATTRIBUTES[attribute].kind == "numeric"
    value = f.get("value")
    if value and not numeric:
        where.append("COALESCE(m.value, e.value) = ?")
        params.append(value)
    for key, op in (("value_min", ">="), ("value_max", "<")):
        if numeric and f.get(key) not in (None, ""):
            where.append(f"COALESCE({_MANUAL_NUM}, e.value_num) {op} ?")
            params.append(float(f[key]))
    if f.get("source") == "manual":
        where.append("m.value IS NOT NULL")
    elif f.get("source") == "model":
        where.append("m.value IS NULL")
    if f.get("verified") in ("1", 1, True, "yes"):
        where.append("m.id IS NOT NULL")
    elif f.get("verified") in ("0", 0, False, "no"):
        where.append("m.id IS NULL")
    for key, column in (("conf_min", "e.confidence >= ?"), ("conf_max", "e.confidence <= ?"),
                        ("agree_min", "e.agreement_score >= ?"), ("agree_max", "e.agreement_score <= ?"),
                        ("quality_min", "q.total >= ?"), ("quality_max", "q.total <= ?")):
        if f.get(key) not in (None, ""):
            where.append(column)
            params.append(float(f[key]))
    if f.get("flags") in ("1", 1, True, "open"):
        where.append("fl.n_open > 0")
    if f.get("person"):
        where.append("fp.person_id = ?")
        params.append(int(f["person"]))
    if f.get("best_only") in ("1", 1, True):
        where.append("fp.is_best = 1")
    if f.get("rejected") in ("1", 1, True):
        where.append("f.reject_reason IS NOT NULL")
    elif f.get("rejected") in ("0", 0, False):
        where.append("f.reject_reason IS NULL")
    if f.get("excluded") in ("0", 0, False):
        where.append("f.face_id NOT IN (SELECT face_id FROM excluded_faces)")
    if joined and f.get("domain"):
        where.append("ci.domain = ?")
        params.append(f["domain"])
    if joined and f.get("source_kind"):
        where.append("ci.source_type = ?")
        params.append(f["source_kind"])
    if f.get("date_from"):
        where.append("f.created_at >= ?")
        params.append(float(f["date_from"]))
    if f.get("date_to"):
        where.append("f.created_at <= ?")
        params.append(float(f["date_to"]))
    order, key_expr, direction = SORTS.get(sort, SORTS["confidence"])
    if after:
        if key_expr is None:
            where.append("f.face_id < ?")
            params.append(int(after[-1]))
        else:
            op = ">" if direction == "asc" else "<"
            where.append(f"({key_expr} {op} ? OR ({key_expr} = ? AND f.face_id > ?))")
            params += [after[0], after[0], int(after[1])]
    collector_join = ("LEFT JOIN col.images ci ON ci.image_id = f.image_id" if joined else "")
    domain_col = "ci.domain AS domain, ci.source_type AS source_kind," if joined else \
        "NULL AS domain, NULL AS source_kind,"
    rows = db.query_all(
        f"""
        SELECT f.face_id, f.sha256, f.image_id, f.x, f.y, f.w, f.h, f.reject_reason,
               {domain_col}
               e.value AS model_value, e.value_num, e.confidence, e.agreement_score, e.n_models,
               m.value AS manual_value, m.reviewer, m.id AS manual_id,
               COALESCE(m.value, e.value) AS value, {_NUM} AS sort_num,
               fp.person_id, fp.is_best, q.total AS quality,
               COALESCE(fl.n_open, 0) AS open_flags, COALESCE(fl.max_sev, 0) AS max_severity,
               (f.face_id IN (SELECT face_id FROM excluded_faces)) AS excluded
          FROM faces f
          LEFT JOIN face_attribute_ensemble e ON e.face_id = f.face_id AND e.attribute = ?
          LEFT JOIN manual_labels m ON m.face_id = f.face_id AND m.attribute = ?
               AND m.superseded_by IS NULL
          LEFT JOIN face_person fp ON fp.face_id = f.face_id
          LEFT JOIN face_quality q ON q.face_id = f.face_id
          LEFT JOIN (SELECT face_id, COUNT(*) AS n_open, MAX(severity) AS max_sev
                       FROM review_flags WHERE status = 'open' AND face_id IS NOT NULL
                      GROUP BY face_id) fl ON fl.face_id = f.face_id
          {collector_join}
         WHERE {' AND '.join(where)}
         ORDER BY {order}
         LIMIT ?
        """,
        (*params, int(limit)),
    )
    items = [dict(r) for r in rows]
    cursor = None
    if len(items) == limit:
        last = items[-1]
        if key_expr is None:
            cursor = [last["face_id"]]
        else:
            k = {"confidence": last["confidence"] if last["confidence"] is not None else 1.0,
                 "quality": last["quality"] if last["quality"] is not None else -1,
                 "severity": last["max_severity"] or 0,
                 "value": last["sort_num"]}[sort]
            cursor = [k, last["face_id"]]
    if numeric:
        for it in items:
            if it["manual_value"] is None and it["value_num"] is not None:
                it["value"] = f"{it['value_num']:.0f}"
    return {"attribute": attribute, "items": items, "next": cursor,
            "values": list(ATTRIBUTES[attribute].allowed()), "progress": progress(db, attribute)}


NUMERIC_BUCKET = 10  # ширина корзины в сводке чисел: возраст по десятилетиям, качество по 10


def facets(db: Database, attribute: str) -> dict[str, int]:
    """Сколько лиц с каждым действующим значением атрибута (числа — по корзинам)."""
    if ATTRIBUTES[attribute].kind == "numeric":
        rows = db.query_all(
            "SELECT CAST(value_num / ? AS INTEGER) AS b, COUNT(*) AS n FROM effective_attributes "
            "WHERE attribute = ? AND value_num IS NOT NULL GROUP BY b ORDER BY b",
            (NUMERIC_BUCKET, attribute))
        return {f"{int(r['b']) * NUMERIC_BUCKET}–{int(r['b']) * NUMERIC_BUCKET + NUMERIC_BUCKET - 1}": int(r["n"])
                for r in rows}
    rows = db.query_all(
        "SELECT value, COUNT(*) AS n FROM effective_attributes WHERE attribute = ? GROUP BY value",
        (attribute,))
    return {str(r["value"]): int(r["n"]) for r in rows}


def progress(db: Database, attribute: str) -> dict[str, int]:
    total = db.query_one("SELECT COUNT(*) AS n FROM face_attribute_ensemble WHERE attribute = ?",
                         (attribute,))
    done = db.query_one(
        "SELECT COUNT(DISTINCT face_id) AS n FROM manual_labels WHERE attribute = ? "
        "AND superseded_by IS NULL AND value IS NOT NULL", (attribute,))
    return {"verified": int(done["n"]) if done else 0, "total": int(total["n"]) if total else 0}


def calibration_status(db: Database) -> dict[str, Any]:
    """Последняя калибровка ансамбля и сколько меток добавилось с тех пор."""
    row = db.query_one("SELECT rule_version, source, created_at, labels_at FROM ensemble_rules "
                       "ORDER BY created_at DESC LIMIT 1")
    labels = db.query_one("SELECT COUNT(*) AS n FROM manual_labels WHERE superseded_by IS NULL "
                          "AND value IS NOT NULL")
    n = int(labels["n"]) if labels else 0
    if row is None:
        return {"rule_version": None, "labels": n, "new_labels": n}
    return {"rule_version": row["rule_version"], "source": row["source"], "at": row["created_at"],
            "labels": n, "new_labels": n - int(row["labels_at"] or 0)}


# --- ручные метки ----------------------------------------------------------------------


def _current(db: Database, face_id: int, attribute: str) -> Optional[Any]:
    return db.query_one(
        "SELECT * FROM manual_labels WHERE face_id = ? AND attribute = ? AND superseded_by IS NULL",
        (face_id, attribute))


def set_label(db: Database, face_id: int, attribute: str, value: Optional[str], *, reviewer: str,
              now: float, note: Optional[str] = None) -> dict[str, Any]:
    """Новая ручная метка (``value`` None — снять метку, вернуть значение модели)."""
    spec = ATTRIBUTES.get(attribute)
    if spec is None:
        raise ValueError(f"неизвестный атрибут {attribute!r}")
    if value is not None and value not in spec.allowed() and spec.kind == "categorical":
        raise ValueError(f"{attribute}: значение {value!r} не из {', '.join(spec.allowed())}")
    if value is not None and value != UNABLE and spec.kind == "numeric":
        value = _numeric_label(spec, value)
    if spec.kind == "per_model":
        raise ValueError(f"{attribute}: у каждой модели своя шкала — ручная метка не предусмотрена")
    from .history import append_current

    with db.transaction():
        new_id, _ = append_current(db, "manual_labels", {"face_id": face_id, "attribute": attribute},
                                   {"value": value, "reviewer": reviewer, "created_at": now, "note": note})
        if value is not None:
            db.execute(
                "UPDATE review_flags SET status = 'resolved', resolved_at = ?, resolved_by = ? "
                "WHERE face_id = ? AND attribute_or_check = ? AND status = 'open'",
                (now, f"manual:{reviewer}", face_id, attribute))
        _after_label(db, face_id, attribute)
    return {"face_id": face_id, "attribute": attribute, "value": value, "label_id": new_id}


def _after_label(db: Database, face_id: int, attribute: str) -> None:
    """Метка «поворот головы» решает судьбу лица сразу (годно / отказ), не дожидаясь анализа."""
    from .pose import store as pose_store

    if attribute == pose_store.POSE_CHECK:
        pose_store.apply_manual(db, face_id)


def _numeric_label(spec, value: Any) -> str:
    """Ручное число → текст метки ("34", "34.5"); вне ``value_range`` — ошибка."""
    try:
        number = float(str(value).replace(",", "."))
    except ValueError as exc:
        raise ValueError(f"{spec.name}: нужно число, получено {value!r}") from exc
    lo, hi = spec.value_range or (float("-inf"), float("inf"))
    if not (lo <= number <= hi) or number != number:
        raise ValueError(f"{spec.name}: {number:g} вне диапазона {lo:g}–{hi:g}")
    return f"{number:g}"


def confirm(db: Database, face_ids: list[int], attribute: str, *, reviewer: str, now: float) -> int:
    """«Подтвердить» — ручная метка с тем же значением, что сейчас действует.

    У чисел подтверждается округлённое значение ансамбля (возраст — до года).
    """
    return confirm_batch(db, face_ids, attribute, reviewer=reviewer, now=now)["confirmed"]


def confirm_batch(db: Database, face_ids: list[int], attribute: str, *, reviewer: str,
                  now: float) -> dict[str, Any]:
    """Как ``confirm``, но одной транзакцией и с ключом отмены всей пачки (``undo_answers``)."""
    numeric = ATTRIBUTES[attribute].kind == "numeric" if attribute in ATTRIBUTES else False
    ids = [int(x) for x in face_ids]
    before = _open_flag_ids(db, ids)
    labels: list[int] = []
    with db.transaction():
        for face_id in ids:
            row = db.query_one(
                "SELECT value, value_num FROM effective_attributes WHERE face_id = ? AND attribute = ?",
                (face_id, attribute))
            if row is None:
                continue
            value = row["value"]
            if numeric and value is None and row["value_num"] is not None:
                value = f"{round(row['value_num']):d}"
            if value is None:
                continue
            labels.append(set_label(db, face_id, attribute, value, reviewer=reviewer, now=now,
                                    note="confirm")["label_id"])
    return {"confirmed": len(labels),
            "undo": {"at": now, "labels": labels, "flags": _closed_now(db, before, now)}}


def undo_label(db: Database, face_id: int, attribute: str, *, reviewer: str, now: float) -> dict[str, Any]:
    """Отменить последнюю ручную метку: восстановить предыдущую (или снять)."""
    current = _current(db, face_id, attribute)
    if current is None:
        return {"face_id": face_id, "attribute": attribute, "value": None, "undone": False}
    earlier = db.query_one("SELECT * FROM manual_labels WHERE superseded_by = ? ORDER BY id DESC LIMIT 1",
                           (current["id"],))
    restore = earlier["value"] if earlier is not None else None
    result = set_label(db, face_id, attribute, restore, reviewer=reviewer, now=now, note="undo")
    result["undone"] = True
    return result


# --- флаги «нужна проверка» ---------------------------------------------------------


def list_flags(db: Database, *, check: Optional[str] = None, reason: Optional[str] = None,
               min_severity: Optional[float] = None, model: Optional[str] = None,
               status: str = "open", after: Optional[list] = None, limit: int = 40,
               include_rejected: bool = False) -> dict[str, Any]:
    where = ["status = ?"]
    params: list[Any] = [status]
    if not include_rejected:
        where.append(_NOT_REJECTED)
    if check:
        where.append("attribute_or_check = ?")
        params.append(check)
    if reason:
        where.append("reason = ?")
        params.append(reason)
    if min_severity is not None:
        where.append("severity >= ?")
        params.append(float(min_severity))
    if model:
        where.append("details_json LIKE ?")
        params.append(f'%"{model}"%')
    if after:
        where.append("(severity < ? OR (severity = ? AND id > ?))")
        params += [after[0], after[0], int(after[1])]
    rows = [dict(r) for r in db.query_all(
        f"SELECT * FROM review_flags WHERE {' AND '.join(where)} ORDER BY severity DESC, id LIMIT ?",
        (*params, int(limit)))]
    for r in rows:
        r["details"] = json.loads(r.pop("details_json") or "{}")
        r["pair"] = json.loads(r["face_pair_json"]) if r.get("face_pair_json") else None
        if r["face_id"] is not None:
            r["ensemble"] = _ensemble_row(db, r["face_id"], r["attribute_or_check"])
    nxt = [rows[-1]["severity"], rows[-1]["id"]] if len(rows) == limit else None
    groups = [dict(g) for g in db.query_all(
        "SELECT attribute_or_check, reason, COUNT(*) AS n, MAX(severity) AS max_severity "
        f"FROM review_flags WHERE status = 'open' AND {_NOT_REJECTED} GROUP BY 1, 2 ORDER BY max_severity DESC")]
    return {"items": rows, "next": nxt, "groups": groups, "open": open_flag_count(db)}


def _ensemble_row(db: Database, face_id: int, attribute: str) -> Optional[dict]:
    row = db.query_one("SELECT * FROM face_attribute_ensemble WHERE face_id = ? AND attribute = ?",
                       (face_id, attribute))
    return dict(row) if row else None


# флаги отбракованных лиц (ложное срабатывание, мелкое, не фото) — по умолчанию не
# показываются: такое лицо уже исключено, решать по нему нечего
_NOT_REJECTED = ("(face_id IS NULL OR face_id NOT IN "
                 "(SELECT face_id FROM faces WHERE reject_reason IS NOT NULL))")


def open_flag_count(db: Database) -> int:
    row = db.query_one(f"SELECT COUNT(*) AS n FROM review_flags WHERE status = 'open' AND {_NOT_REJECTED}")
    return int(row["n"]) if row else 0


def dismiss_flag(db: Database, flag_id: int, *, reviewer: str, now: float) -> None:
    with db.transaction():
        db.execute("UPDATE review_flags SET status = 'dismissed', resolved_at = ?, resolved_by = ? "
                   "WHERE id = ? AND status = 'open'", (now, f"manual:{reviewer}", flag_id))


def resolve_identity_flag(db: Database, flag_id: int, same: bool, *, reviewer: str, now: float) -> None:
    """Флаг «тот же ли человек»: ответ человека — ограничение same/different_person."""
    flag = db.query_one("SELECT * FROM review_flags WHERE id = ?", (flag_id,))
    if flag is None or not flag["face_pair_json"]:
        raise KeyError(f"нет флага-пары {flag_id}")
    a, b = json.loads(flag["face_pair_json"])
    with db.transaction():
        db.execute("INSERT INTO manual_face_constraints (face_a, face_b, kind, reviewer, created_at) "
                   "VALUES (?, ?, ?, ?, ?)",
                   (a, b, "same_person" if same else "different_person", reviewer, now))
        db.execute("UPDATE review_flags SET status = 'resolved', resolved_at = ?, resolved_by = ? "
                   "WHERE id = ?", (now, f"manual:{reviewer}", flag_id))


# --- очередь «Разметить»: по лицам, все вопросы лица сразу ------------------------------
#
# Флаг — это вопрос к человеку. Одно лицо раньше всплывало столько раз, сколько у него
# флагов; теперь карточка — лицо, строки — его вопросы (несколько причин по одному
# признаку — один вопрос). Ответы пишутся одной транзакцией и отменяются целиком:
# ключ отмены — время записи и id созданных/закрытых строк (схема не меняется).

IDENTITY_CHECK = "identity"
# подписи проверок, которых нет в таксономии (вопросы о самом лице)
CHECK_LABELS = {"face_detection": "лицо найдено верно?", "face_crop": "кадр для папки лиц",
                "identity": "тот же человек?"}
# проверки самого лица (а не признака): «это лицо и рамка верная?» — да / нет
FACE_CHECKS = ("face_detection", "face_crop")
_EPS = 1e-6  # сравнение времени записи (REAL) при отмене

# к какому лицу относится флаг: у пары «тот же ли человек» — к лицу, которое не лучший
# кадр человека (сравниваем новое лицо с лучшим)
_QFACE = ("CASE WHEN rf.face_id IS NOT NULL THEN rf.face_id "
          "WHEN rf.face_pair_json IS NULL THEN NULL "
          "WHEN json_extract(rf.face_pair_json, '$[0]') = "
          "(SELECT p.best_face_id FROM persons p WHERE p.person_id = rf.person_id) "
          "THEN json_extract(rf.face_pair_json, '$[1]') "
          "ELSE json_extract(rf.face_pair_json, '$[0]') END")
# один вопрос на признак лица; у пар — на каждую пару
_QKEY = ("CASE WHEN rf.attribute_or_check = 'identity' THEN 'identity:' || rf.id "
         "ELSE rf.attribute_or_check END")
_ACCEPTED = "f.reject_reason IS NULL AND f.face_id NOT IN (SELECT face_id FROM excluded_faces)"


def sensitive_attributes() -> tuple[str, ...]:
    """Чувствительные признаки (оценка моделей): в очередь «Разметить» не попадают.

    Флаг ``sensitive`` таксономии читается осторожно: в старой таксономии его нет.
    """
    return tuple(n for n, s in ATTRIBUTES.items() if getattr(s, "sensitive", False))


def _not_sensitive(column: str) -> tuple[str, list[str]]:
    names = sensitive_attributes()
    if not names:
        return "1 = 1", []
    return f"{column} NOT IN ({','.join('?' * len(names))})", list(names)


def _queue_where(min_severity: float, include_rejected: bool, check: Optional[str]) -> tuple[str, str, list]:
    """(CTE с вопросами по лицам, условие на лицо, параметры)."""
    hide, hidden = _not_sensitive("rf.attribute_or_check")
    cte = f"""
        WITH q AS (
            SELECT {_QFACE} AS face_id, rf.severity, {_QKEY} AS qkey, rf.attribute_or_check AS chk
              FROM review_flags rf WHERE rf.status = 'open' AND rf.severity >= ? AND {hide}
               -- «тот же ли человек?» решается сам (D-076: один человек — одно лицо, «Дубли лиц»)
               AND rf.attribute_or_check != '{IDENTITY_CHECK}'
        ), agg AS (
            SELECT face_id, MAX(severity) AS max_sev, COUNT(DISTINCT qkey) AS n_q
              FROM q WHERE face_id IS NOT NULL GROUP BY face_id
        )"""
    params: list[Any] = [float(min_severity), *hidden]
    where = ["1 = 1"]
    if not include_rejected:
        where.append(_ACCEPTED)
    if check:
        where.append("EXISTS (SELECT 1 FROM q WHERE q.face_id = f.face_id AND q.chk = ?)")
        params.append(check)
    return cte, " AND ".join(where), params


def queue_counts(db: Database, *, min_severity: Optional[float] = None, include_rejected: bool = False,
                 check: Optional[str] = None) -> dict[str, int]:
    """Сколько лиц ждут разметки и сколько у них вопросов."""
    sev = REVIEW_MIN_SEVERITY if min_severity is None else min_severity
    cte, where, params = _queue_where(sev, include_rejected, check)
    row = db.query_one(f"{cte} SELECT COUNT(*) AS faces, COALESCE(SUM(agg.n_q), 0) AS questions "
                       f"FROM agg JOIN faces f ON f.face_id = agg.face_id WHERE {where}", params)
    return {"faces": int(row["faces"]) if row else 0, "questions": int(row["questions"]) if row else 0}


def list_face_queue(db: Database, *, min_severity: Optional[float] = None, include_rejected: bool = False,
                    check: Optional[str] = None, after: Optional[list] = None, limit: int = 10,
                    collector_path: Optional[str] = None) -> dict[str, Any]:
    """Лица с открытыми вопросами: сначала самые важные, потом где вопросов больше.

    Keyset по (важность ↓, вопросов ↓, face_id ↑). ``min_severity`` по умолчанию —
    ``REVIEW_MIN_SEVERITY``: мелкие вопросы видны только с фильтром (``0``).
    """
    sev = REVIEW_MIN_SEVERITY if min_severity is None else float(min_severity)
    cte, where, params = _queue_where(sev, include_rejected, check)
    if after:
        where += (" AND (agg.max_sev < ? OR (agg.max_sev = ? AND (agg.n_q < ? OR "
                  "(agg.n_q = ? AND f.face_id > ?))))")
        params += [float(after[0]), float(after[0]), int(after[1]), int(after[1]), int(after[2])]
    joined = _attach(db, collector_path)
    src_cols = ("ci.domain AS domain, ci.page_url AS page_url, ci.page_title AS page_title, "
                f"ci.source_url AS source_url, {_link_sql(db, 'ci.')} AS link_url," if joined else
                "NULL AS domain, NULL AS page_url, NULL AS page_title, NULL AS source_url, NULL AS link_url,")
    src_join = "LEFT JOIN col.images ci ON ci.image_id = f.image_id" if joined else ""
    rows = db.query_all(
        f"""{cte}
        SELECT f.face_id, f.sha256, f.image_id, f.x, f.y, f.w, f.h, f.reject_reason, f.detector,
               {src_cols}
               a.width AS image_width, a.height AS image_height, a.source_kind, a.frame_ms,
               fp.person_id, q.total AS quality, agg.max_sev AS max_severity, agg.n_q AS n_questions,
               (f.face_id IN (SELECT face_id FROM excluded_faces)) AS excluded
          FROM agg JOIN faces f ON f.face_id = agg.face_id
          LEFT JOIN analysis_images a ON a.sha256 = f.sha256
          LEFT JOIN face_person fp ON fp.face_id = f.face_id
          LEFT JOIN face_quality q ON q.face_id = f.face_id
          {src_join}
         WHERE {where}
         ORDER BY agg.max_sev DESC, agg.n_q DESC, f.face_id ASC
         LIMIT ?""", (*params, int(limit)))
    items = []
    for r in rows:
        item = dict(r)
        item["questions"] = face_questions(db, item["face_id"], min_severity=sev)
        items.append(item)
    nxt = None
    if len(items) == limit:
        last = items[-1]
        nxt = [last["max_severity"], last["n_questions"], last["face_id"]]
    return {"items": items, "next": nxt, "min_severity": sev,
            "counts": queue_counts(db, min_severity=sev, include_rejected=include_rejected, check=check)}


def queue_face(db: Database, face_id: int, *, min_severity: Optional[float] = None,
               collector_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Одна карточка очереди (после отмены — показать лицо снова)."""
    sev = REVIEW_MIN_SEVERITY if min_severity is None else float(min_severity)
    face = db.query_one(
        "SELECT f.face_id, f.sha256, f.image_id, f.x, f.y, f.w, f.h, f.reject_reason, f.detector, "
        "a.width AS image_width, a.height AS image_height, a.source_kind, a.frame_ms, fp.person_id, "
        "q.total AS quality, (f.face_id IN (SELECT face_id FROM excluded_faces)) AS excluded FROM faces f "
        "LEFT JOIN analysis_images a ON a.sha256 = f.sha256 LEFT JOIN face_person fp ON fp.face_id = f.face_id "
        "LEFT JOIN face_quality q ON q.face_id = f.face_id WHERE f.face_id = ?", (face_id,))
    if face is None:
        return None
    item = dict(face)
    item.update(source_info(db, item["image_id"], collector_path))
    item["questions"] = face_questions(db, face_id, min_severity=sev)
    item["max_severity"] = max((q["severity"] for q in item["questions"]), default=0.0)
    item["n_questions"] = len(item["questions"])
    return item


def _link_sql(db: Database, prefix: str = "") -> str:
    """Куда ведёт ссылка на картинке (``metadata_json.page.link``); в старой базе сбора колонки нет — NULL."""
    try:
        cols = {r["name"] for r in db.query_all("PRAGMA col.table_info(images)")}
    except Exception:  # noqa: BLE001
        cols = set()
    return f"json_extract({prefix}metadata_json, '$.page.link')" if "metadata_json" in cols else "NULL"


def source_info(db: Database, image_id: Optional[int], collector_path: Optional[str]) -> dict[str, Any]:
    """Откуда снимок: сайт, страница, адрес картинки и куда ведёт ссылка на картинке (баннер новости —
    на статью: ``metadata_json.page.link``), из базы сбора."""
    empty = {"domain": None, "page_url": None, "page_title": None, "source_url": None, "link_url": None}
    if image_id is None or not _attach(db, collector_path):
        return empty
    try:
        row = db.query_one(f"SELECT domain, page_url, page_title, source_url, {_link_sql(db)} AS link_url "
                           "FROM col.images WHERE image_id = ?", (int(image_id),))
    except Exception:  # noqa: BLE001 — старая база сбора без колонок
        return empty
    return dict(row) if row else empty


def _open_face_flags(db: Database, face_id: int, min_severity: float = 0.0, *,
                     include_sensitive: bool = True) -> list[dict[str, Any]]:
    """Открытые флаги лица, в т.ч. пары «тот же ли человек», где это лицо — новое."""
    hidden = () if include_sensitive else sensitive_attributes()
    rows = db.query_all(
        "SELECT * FROM review_flags WHERE status = 'open' AND face_id = ? AND severity >= ? "
        "UNION ALL "
        f"SELECT rf.* FROM review_flags rf WHERE rf.status = 'open' AND rf.face_id IS NULL "
        f"AND rf.face_pair_json IS NOT NULL AND rf.severity >= ? AND ({_QFACE}) = ?",
        (face_id, min_severity, min_severity, face_id))
    return [dict(r) for r in rows if r["attribute_or_check"] not in hidden]


def _word(value: Optional[float], high: float, mid: float, words: tuple[str, str, str]) -> Optional[str]:
    if value is None:
        return None
    return words[0] if value >= high else words[1] if value >= mid else words[2]


def importance_word(severity: Optional[float]) -> Optional[str]:
    return _word(severity, 0.75, 0.5, ("высокая", "средняя", "низкая"))


def certainty_word(confidence: Optional[float]) -> Optional[str]:
    return _word(confidence, 0.8, 0.6, ("высоко", "средне", "низко"))


def face_questions(db: Database, face_id: int, *, min_severity: float = 0.0) -> list[dict[str, Any]]:
    """Вопросы по лицу: признак, предложение моделей, сколько моделей согласны."""
    from .taxonomy import ATTRIBUTE_LABELS, hotkeys, value_labels

    groups: dict[str, list[dict[str, Any]]] = {}
    for flag in _open_face_flags(db, face_id, min_severity, include_sensitive=False):
        key = f"{IDENTITY_CHECK}:{flag['id']}" if flag["attribute_or_check"] == IDENTITY_CHECK \
            else flag["attribute_or_check"]
        groups.setdefault(key, []).append(flag)
    if not groups:
        return []
    ensemble = {r["attribute"]: dict(r) for r in db.query_all(
        "SELECT * FROM face_attribute_ensemble WHERE face_id = ?", (face_id,))}
    latest: dict[tuple[str, str], Any] = {}
    for r in db.query_all("SELECT attribute, model_name, value, value_num, confidence, computed_at "
                          "FROM face_attribute_predictions WHERE face_id = ? ORDER BY computed_at", (face_id,)):
        latest[(r["attribute"], r["model_name"])] = r
    models: dict[str, list[dict[str, Any]]] = {}
    for (attr, model), r in sorted(latest.items()):
        models.setdefault(attr, []).append({"model": model, "value": r["value"], "value_num": r["value_num"],
                                            "confidence": r["confidence"]})
    out = []
    for key, flags in groups.items():
        check = flags[0]["attribute_or_check"]
        spec = ATTRIBUTES.get(check)
        severity = max(float(f["severity"]) for f in flags)
        texts = []
        for f in flags:
            try:
                texts.append((json.loads(f["details_json"] or "{}") or {}).get("text") or "")
            except ValueError:
                texts.append("")
        q: dict[str, Any] = {
            "key": key, "check": check, "label": ATTRIBUTE_LABELS.get(check) or CHECK_LABELS.get(check, check),
            "flag_ids": [int(f["id"]) for f in flags], "severity": severity,
            "importance": importance_word(severity),
            "reasons": list(dict.fromkeys(f["reason"] for f in flags)), "texts": [t for t in texts if t],
            "suggested": None, "certainty": None, "agree": None, "models": models.get(check, []),
        }
        if check == IDENTITY_CHECK:
            pair = json.loads(flags[0]["face_pair_json"] or "[]")
            q["kind"] = "identity"
            q["other_face"] = next((int(x) for x in pair if int(x) != face_id), None)
            q["person_id"] = flags[0]["person_id"]
        elif spec is None or check in FACE_CHECKS or spec.kind == "per_model":
            q["kind"] = "face"
        else:
            ens = ensemble.get(check) or {}
            q["certainty"] = certainty_word(ens.get("confidence"))
            answered = [m for m in q["models"] if m["value"] is not None or m["value_num"] is not None]
            if spec.kind == "categorical":
                q["kind"] = "value"
                q["values"] = list(spec.values)
                q["value_labels"] = value_labels(check)
                q["hotkeys"] = hotkeys(check)
                q["has_unable"] = spec.has_unable
                if ens.get("value") not in (None, UNABLE):
                    q["suggested"] = ens["value"]
                    q["agree"] = {"n": sum(m["value"] == ens["value"] for m in answered), "of": len(answered)}
            else:
                q["kind"] = "number" if spec.value_range else "confirm"
                q["value_range"] = list(spec.value_range) if spec.value_range else None
                if ens.get("value_num") is not None:
                    q["suggested"] = f"{round(float(ens['value_num'])):d}"
                    tol = spec.tolerance or 0.0
                    q["agree"] = {"n": sum(m["value_num"] is not None and
                                           abs(float(m["value_num"]) - float(ens["value_num"])) <= tol
                                           for m in answered), "of": len(answered)}
            if q["agree"] is not None and q["agree"]["n"] == 0:
                # ни одна модель не дала такого ответа (среднее двух далёких чисел) — не предлагать
                q["suggested"], q["agree"] = None, None
        out.append(q)
    # сначала «это вообще лицо / тот же человек?» — ответ «нет» снимает остальные вопросы
    order = {"face": 0, "identity": 1}
    out.sort(key=lambda q: (order.get(q["kind"], 2), -q["severity"], q["key"]))
    return out


def _open_flag_ids(db: Database, face_ids: list[int]) -> list[int]:
    ids: list[int] = []
    for face_id in face_ids:
        ids += [int(f["id"]) for f in _open_face_flags(db, face_id)]
    return ids


def _closed_now(db: Database, flag_ids: list[int], now: float) -> list[int]:
    """Какие из флагов закрыты этой записью (время закрытия = ``now``)."""
    if not flag_ids:
        return []
    rows = db.query_all(
        f"SELECT id FROM review_flags WHERE id IN ({','.join('?' * len(flag_ids))}) AND status != 'open' "
        f"AND ABS(resolved_at - ?) < ?", (*flag_ids, now, _EPS))
    return sorted(int(r["id"]) for r in rows)


def _close_flags(db: Database, flag_ids: list[int], status: str, *, reviewer: str, now: float) -> None:
    for flag_id in flag_ids:
        db.execute("UPDATE review_flags SET status = ?, resolved_at = ?, resolved_by = ? "
                   "WHERE id = ? AND status = 'open'", (status, now, f"manual:{reviewer}", flag_id))


def exclude_face(db: Database, face_id: int, *, reviewer: str, now: float) -> int:
    """«Не выгружать (файл остаётся)»: решение по лицу вне группы дублей. Вернуть id решения."""
    from .history import append_current

    new_id, _ = append_current(db, "face_dup_face_decisions", {"face_id": face_id},
                               {"group_key": None, "decision": "drop", "source": "manual", "reviewer": reviewer,
                                "created_at": now})
    return new_id


def answer_face(db: Database, face_id: int, answers: list[dict[str, Any]], *, reviewer: str, now: float,
                dismiss_rest: bool = False) -> dict[str, Any]:
    """Ответы по одному лицу — одной транзакцией; вернуть ключ отмены (``undo_answers``).

    Ответ: ``{"check": признак, "action": ...}``; ``action``:
    ``label`` (+ ``value``) — ручная метка; ``skip`` — «пропустить (не знаю)», вопрос
    закрывается без метки; ``yes`` / ``no`` — для «это лицо?» (нет — лицо не выгружать,
    остальные вопросы снимаются) и «тот же человек?» (+ ``flag_id``).
    ``dismiss_rest`` — остальные открытые вопросы лица закрыть без метки
    («фото не подходит»).
    """
    if db.query_one("SELECT 1 AS x FROM faces WHERE face_id = ?", (face_id,)) is None:
        raise KeyError(f"нет лица {face_id}")
    before = _open_face_flags(db, face_id, include_sensitive=False)
    before_ids = [int(f["id"]) for f in before]
    by_check: dict[str, list[int]] = {}
    for f in before:
        by_check.setdefault(f["attribute_or_check"], []).append(int(f["id"]))
    labels: list[int] = []
    constraints: list[int] = []
    decisions: list[int] = []
    with db.transaction():
        for answer in answers:
            check = str(answer.get("check") or "")
            action = answer.get("action") or ("label" if "value" in answer else "")
            if action == "label":
                labels.append(set_label(db, face_id, check, None if answer.get("value") is None
                                        else str(answer["value"]), reviewer=reviewer, now=now,
                                        note="queue")["label_id"])
            elif action == "skip":
                ids = [int(answer["flag_id"])] if answer.get("flag_id") else by_check.get(check, [])
                _close_flags(db, [i for i in ids if i in before_ids], "dismissed", reviewer=reviewer, now=now)
            elif action in ("yes", "no") and check == IDENTITY_CHECK:
                flag_id = int(answer["flag_id"])
                flag = next((f for f in before if int(f["id"]) == flag_id), None)
                if flag is None or not flag["face_pair_json"]:
                    raise KeyError(f"у лица {face_id} нет открытого вопроса-пары {flag_id}")
                a, b = json.loads(flag["face_pair_json"])
                cursor = db.execute(
                    "INSERT INTO manual_face_constraints (face_a, face_b, kind, reviewer, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (a, b, "same_person" if action == "yes" else "different_person", reviewer, now))
                constraints.append(int(cursor.lastrowid))
                _close_flags(db, [flag_id], "resolved", reviewer=reviewer, now=now)
            elif action in ("yes", "no"):
                _close_flags(db, by_check.get(check, []), "resolved", reviewer=reviewer, now=now)
                if action == "no":  # не лицо / рамка мимо — не выгружать, остальное не нужно
                    decisions.append(exclude_face(db, face_id, reviewer=reviewer, now=now))
                    dismiss_rest = True
            else:
                raise ValueError(f"непонятный ответ {answer!r}")
        if dismiss_rest:
            _close_flags(db, before_ids, "dismissed", reviewer=reviewer, now=now)
    closed = _closed_now(db, before_ids, now)
    return {"face_id": face_id, "labels": len(labels), "closed": len(closed), "excluded": bool(decisions),
            "left": len(_open_face_flags(db, face_id, include_sensitive=False)),
            "undo": {"at": now, "labels": labels, "flags": closed, "constraints": constraints,
                     "decisions": decisions}}


def undo_answers(db: Database, token: dict[str, Any], *, reviewer: str, now: float) -> dict[str, int]:
    """Отменить пачку ответов по ключу из ``answer_face`` / ``confirm_batch``.

    Отменяется только то, что записано в момент ``at`` и с тех пор не менялось:
    метка — новой строкой с прежним значением (история цела), флаг — снова открыт,
    ограничение «тот же / разные» — помечено отменённым (``superseded_by`` = свой id),
    «не выгружать» — прежним решением или ``undone``.
    """
    from .history import append_current

    at = float(token["at"])
    done = {"labels": 0, "flags": 0, "constraints": 0, "decisions": 0}
    with db.transaction():
        for label_id in token.get("labels") or []:
            row = db.query_one("SELECT * FROM manual_labels WHERE id = ?", (int(label_id),))
            if row is None or row["superseded_by"] is not None or abs(float(row["created_at"]) - at) > _EPS:
                continue
            earlier = db.query_one("SELECT value FROM manual_labels WHERE superseded_by = ? ORDER BY id DESC "
                                   "LIMIT 1", (row["id"],))
            append_current(db, "manual_labels", {"face_id": row["face_id"], "attribute": row["attribute"]},
                           {"value": earlier["value"] if earlier else None, "reviewer": reviewer,
                            "created_at": now, "note": "undo"})
            _after_label(db, int(row["face_id"]), row["attribute"])
            done["labels"] += 1
        for flag_id in token.get("flags") or []:
            flag = db.query_one("SELECT * FROM review_flags WHERE id = ?", (int(flag_id),))
            if flag is None or flag["status"] == "open" or flag["resolved_at"] is None \
                    or abs(float(flag["resolved_at"]) - at) > _EPS:
                continue
            if flag["face_id"] is not None and db.query_one(
                    "SELECT 1 AS x FROM manual_labels WHERE face_id = ? AND attribute = ? "
                    "AND superseded_by IS NULL AND value IS NOT NULL",
                    (flag["face_id"], flag["attribute_or_check"])) is not None:
                continue  # прежняя ручная метка восстановлена — вопрос снова закрыт ею
            if db.query_one(
                    "SELECT 1 AS x FROM review_flags WHERE status = 'open' AND id != ? AND face_id IS ? "
                    "AND attribute_or_check = ? AND reason = ? AND COALESCE(face_pair_json, '') = ?",
                    (flag["id"], flag["face_id"], flag["attribute_or_check"], flag["reason"],
                     flag["face_pair_json"] or "")) is not None:
                continue  # такой вопрос уже снова открыт (пересчёт) — второй открытый не нужен
            db.execute("UPDATE review_flags SET status = 'open', resolved_at = NULL, resolved_by = NULL "
                       "WHERE id = ?", (flag["id"],))
            done["flags"] += 1
        for cid in token.get("constraints") or []:
            n = db.execute("UPDATE manual_face_constraints SET superseded_by = id WHERE id = ? "
                           "AND superseded_by IS NULL AND ABS(created_at - ?) < ?", (int(cid), at, _EPS)).rowcount
            done["constraints"] += int(n or 0)
        for did in token.get("decisions") or []:
            row = db.query_one("SELECT * FROM face_dup_face_decisions WHERE id = ?", (int(did),))
            if row is None or row["superseded_by"] is not None or abs(float(row["created_at"]) - at) > _EPS:
                continue
            earlier = db.query_one("SELECT decision, group_key FROM face_dup_face_decisions WHERE superseded_by = ? "
                                   "ORDER BY id DESC LIMIT 1", (row["id"],))
            append_current(db, "face_dup_face_decisions", {"face_id": row["face_id"]},
                           {"group_key": earlier["group_key"] if earlier else None,
                            "decision": earlier["decision"] if earlier else "undone", "source": "manual",
                            "reviewer": reviewer, "created_at": now})
            done["decisions"] += 1
    return done


def reviewed_since(db: Database, since: float) -> int:
    """Сколько лиц человек разметил с момента ``since`` (для «размечено сегодня»)."""
    row = db.query_one(
        "SELECT COUNT(*) AS n FROM ("
        " SELECT face_id FROM manual_labels WHERE created_at >= ? AND superseded_by IS NULL"
        "  AND value IS NOT NULL AND COALESCE(note, '') != 'undo'"
        " UNION SELECT face_id FROM review_flags WHERE resolved_at >= ? AND resolved_by LIKE 'manual:%'"
        "  AND status != 'open' AND face_id IS NOT NULL)", (since, since))
    return int(row["n"]) if row else 0


# --- лицо, человек -------------------------------------------------------------------


def face_detail(db: Database, face_id: int, collector_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    face = db.query_one("SELECT f.*, fp.person_id, fp.is_best, q.total AS quality, "
                        "a.source_kind, a.video_sha256, a.frame_ms FROM faces f "
                        "LEFT JOIN face_person fp ON fp.face_id = f.face_id "
                        "LEFT JOIN face_quality q ON q.face_id = f.face_id "
                        "LEFT JOIN analysis_images a ON a.sha256 = f.sha256 WHERE f.face_id = ?",
                        (face_id,))
    if face is None:
        return None
    out = dict(face)
    attrs: dict[str, dict[str, Any]] = {}
    # последняя версия каждой модели (старые версии — в БД, для истории и сравнения)
    latest: dict[tuple[str, str], Any] = {}
    for r in db.query_all("SELECT * FROM face_attribute_predictions WHERE face_id = ? "
                          "ORDER BY computed_at", (face_id,)):
        latest[(r["attribute"], r["model_name"])] = r
    for r in sorted(latest.values(), key=lambda r: r["model_name"]):
        a = attrs.setdefault(r["attribute"], {"models": []})
        a["models"].append({"model": r["model_name"], "version": r["model_version"], "value": r["value"],
                            "value_num": r["value_num"], "confidence": r["confidence"],
                            "null_reason": r["null_reason"],
                            "scores": json.loads(r["raw_scores_json"]) if r["raw_scores_json"] else None})
    for r in db.query_all("SELECT * FROM face_attribute_ensemble WHERE face_id = ?", (face_id,)):
        attrs.setdefault(r["attribute"], {"models": []})["ensemble"] = {
            "value": r["value"], "value_num": r["value_num"], "confidence": r["confidence"],
            "agreement": r["agreement_score"], "n_models": r["n_models"], "rule_version": r["rule_version"]}
    for r in db.query_all("SELECT * FROM manual_labels WHERE face_id = ? ORDER BY id", (face_id,)):
        a = attrs.setdefault(r["attribute"], {"models": []})
        a.setdefault("history", []).append(dict(r))
        if r["superseded_by"] is None:
            a["manual"] = r["value"]
    for name, spec in ATTRIBUTES.items():
        if name in attrs:
            attrs[name]["values"] = list(spec.allowed())
            attrs[name]["kind"] = spec.kind
    out["attributes"] = attrs
    out["detections"] = [dict(r) for r in db.query_all(
        "SELECT model_name, x, y, w, h, score FROM face_detections WHERE face_id = ?", (face_id,))]
    out["flags"] = [dict(r) for r in db.query_all(
        "SELECT * FROM review_flags WHERE face_id = ? ORDER BY status, severity DESC", (face_id,))]
    out["excluded"] = db.query_one("SELECT 1 AS x FROM excluded_faces WHERE face_id = ?", (face_id,)) is not None
    out["pending_analysis"] = _pending(db, face_id)
    out.update(source_info(db, out.get("image_id"), collector_path))
    from .config import load_config
    from .search import face_status

    out["found"] = face_status(db, face_id, load_config(warn=lambda _m: None))  # поворот и «почему» словами
    lvl = db.query_one("SELECT measured, rotated, note FROM face_level WHERE face_id = ?", (face_id,))
    out["level"] = dict(lvl) if lvl else None  # наклон набок и выравнивание кропа
    return out


def _pending(db: Database, face_id: int) -> bool:
    """Лицо добавлено вручную, а ответов моделей ещё нет — «ожидает анализа»."""
    row = db.query_one(
        "SELECT 1 AS x FROM manual_faces m WHERE m.face_id = ? AND m.removed_at IS NULL AND NOT EXISTS "
        "(SELECT 1 FROM face_attribute_predictions p WHERE p.face_id = m.face_id)", (face_id,))
    return row is not None


def person_detail(db: Database, person_id: int) -> dict[str, Any]:
    from .cluster import Member, best_score, visibility_attrs
    from .face_height import size_sql
    from .face_score import explain, visibility_value

    faces = [dict(r) for r in db.query_all(
        f"SELECT f.face_id, f.sha256, f.image_id, f.x, f.y, f.w, f.h, {size_sql('f')} AS size_px, "
        "f.face_height_src AS size_src, f.reject_reason, fp.is_best, "
        "fp.similarity, q.total AS quality, q.inter_eye_px, q.sharpness, q.occlusion_score, "
        "fq.value_num AS face_quality, d.cone, d.roll, "
        "(f.face_id IN (SELECT face_id FROM excluded_faces)) AS excluded "
        "FROM face_person fp JOIN faces f ON f.face_id = fp.face_id "
        "LEFT JOIN face_quality q ON q.face_id = f.face_id "
        "LEFT JOIN face_attribute_ensemble fq ON fq.face_id = f.face_id AND fq.attribute = 'face_quality' "
        "LEFT JOIN face_pose_decision d ON d.face_id = f.face_id WHERE fp.person_id = ? "
        "ORDER BY f.face_id", (person_id,))]
    # балл выбора лучшего кадра (D-076) — чтобы было видно, почему выбран этот
    vis = visibility_attrs(db, [f["face_id"] for f in faces])
    for f in faces:
        visibility, _src = visibility_value(vis.get(int(f["face_id"]), {}), f["occlusion_score"])
        member = Member(int(f["face_id"]), f["quality"], f["reject_reason"], f["inter_eye_px"],
                        f["face_quality"], f["cone"], f["roll"], face_h=f["size_px"], sharpness=f["sharpness"],
                        visibility=visibility)
        score, parts = best_score(member)
        f["best_score"], f["best_parts"] = round(score, 3), {k: round(v, 2) for k, v in parts.items()}
        f["best_explain"] = explain(member.shot())
    faces.sort(key=lambda f: (f["reject_reason"] is not None, -f["best_score"], f["face_id"]))
    person = db.query_one("SELECT * FROM persons WHERE person_id = ?", (person_id,))
    manual_best = db.query_one("SELECT face_id FROM manual_best_face WHERE person_id = ? "
                               "AND superseded_by IS NULL", (person_id,))
    return {"person": dict(person) if person else None, "faces": faces,
            "manual_best": manual_best["face_id"] if manual_best else None}


def _append_manual(db: Database, table: str, key: str, key_value: int, columns: dict[str, Any],
                   now: float) -> int:
    from .history import append_current

    new_id, _ = append_current(db, table, {key: key_value}, {**columns, "created_at": now})
    return new_id


def set_best_face(db: Database, person_id: int, face_id: int, *, reviewer: str, now: float) -> None:
    from .cluster import update_best_shots

    with db.transaction():
        _append_manual(db, "manual_best_face", "person_id", person_id,
                       {"face_id": face_id, "reviewer": reviewer}, now)
    update_best_shots(db, now)


def _pin_person(db: Database, person_id: int, moved: set[int], *, reviewer: str, now: float) -> list[int]:
    """Закрепить за персоной её лица (кроме переносимых); уже закреплённые человеком не трогаются.

    Перенос — решение «эти лица — этот человек» (и «не тот, откуда их взяли»): без закрепления при
    перекластеризации перенесённые лица собрались бы в отдельную персону под тем же номером, а
    прежние лица человека — под другим, и объединение / разделение потерялось бы. Поэтому при
    переносе закрепляются все лица обеих персон (их состав человек подтвердил своим решением)."""
    rows = [int(r["face_id"]) for r in db.query_all("SELECT face_id FROM face_person WHERE person_id = ? "
                                                    "ORDER BY face_id", (person_id,))]
    rest = [f for f in rows if f not in moved]
    if not rest:
        return []
    pinned = {int(r["face_id"]) for r in db.query_all(
        f"SELECT face_id FROM manual_person_assignments WHERE superseded_by IS NULL "
        f"AND face_id IN ({','.join('?' * len(rest))})", rest)}
    out = []
    for face_id in rest:
        if face_id not in pinned:
            _append_manual(db, "manual_person_assignments", "face_id", face_id,
                           {"person_id": person_id, "reviewer": reviewer}, now)
            out.append(face_id)
    return out


def move_faces(db: Database, face_ids: list[int], person_id: Optional[int], *, reviewer: str,
               now: float) -> int:
    """Перенести лица к человеку (``None`` — новый человек: «разделить»).

    Решение ручное и жёсткое (D-NEW): перенесённые лица закрепляются за персоной
    (``manual_person_assignments``) вместе с остальными лицами персоны-получателя и персоны, откуда
    их взяли, — перекластеризация оставит их, как решил человек. Персона, оставшаяся без лиц
    (после «объединить»), убирается, у задетых персон пересчитываются число лиц и лучший кадр."""
    from .cluster import prune_empty_persons, refresh_persons, update_best_shots

    moved = {int(f) for f in face_ids}
    with db.transaction():
        sources = {int(r["person_id"]) for r in db.query_all(
            f"SELECT DISTINCT person_id FROM face_person WHERE face_id IN ({','.join('?' * len(moved))})",
            sorted(moved))} if moved else set()
        if person_id is None:
            cursor = db.execute("INSERT INTO persons (n_faces, created_at, updated_at) VALUES (0, ?, ?)",
                                (now, now))
            person_id = int(cursor.lastrowid)
        else:
            _pin_person(db, person_id, moved, reviewer=reviewer, now=now)
        for source in sorted(sources - {person_id}):
            _pin_person(db, source, moved, reviewer=reviewer, now=now)
        for face_id in face_ids:
            _append_manual(db, "manual_person_assignments", "face_id", face_id,
                           {"person_id": person_id, "reviewer": reviewer}, now)
            db.execute("UPDATE face_person SET person_id = ?, is_best = 0 WHERE face_id = ?",
                       (person_id, face_id))
        refresh_persons(db, sources | {person_id}, now)
        prune_empty_persons(db, sources - {person_id})
    update_best_shots(db, now)
    return person_id


def merge_persons(db: Database, keep: int, other: int, *, reviewer: str, now: float) -> int:
    """«Объединить»: все лица ``other`` — к ``keep``; ``other`` без лиц убирается."""
    faces = [int(r["face_id"]) for r in db.query_all("SELECT face_id FROM face_person WHERE person_id = ?",
                                                     (other,))]
    if keep == other or not faces:
        return keep
    move_faces(db, faces, keep, reviewer=reviewer, now=now)
    return keep


def model_stats(db: Database) -> dict[str, Any]:
    """Для страницы «Модели»: согласие по атрибутам, флаги по причинам, точность vs ручные."""
    agreement = [dict(r) for r in db.query_all(
        "SELECT attribute, COUNT(*) AS faces, AVG(agreement_score) AS mean_agreement, "
        "SUM(value = ?) AS unable FROM face_attribute_ensemble GROUP BY attribute ORDER BY attribute",
        (UNABLE,))]
    flags = [dict(r) for r in db.query_all(
        "SELECT reason, status, COUNT(*) AS n FROM review_flags GROUP BY 1, 2 ORDER BY 3 DESC")]
    accuracy = [dict(r) for r in db.query_all(
        """
        SELECT p.model_name AS model, p.attribute AS attribute, COUNT(*) AS labeled,
               AVG(p.value = m.value) AS accuracy
          FROM manual_labels m
          JOIN face_attribute_predictions p ON p.face_id = m.face_id AND p.attribute = m.attribute
         WHERE m.superseded_by IS NULL AND m.value IS NOT NULL AND m.value != ? AND p.value IS NOT NULL
         GROUP BY 1, 2 ORDER BY 2, 1
        """, (UNABLE,))]
    ens_acc = [dict(r) for r in db.query_all(
        """
        SELECT e.attribute AS attribute, COUNT(*) AS labeled, AVG(e.value = m.value) AS accuracy
          FROM manual_labels m JOIN face_attribute_ensemble e
            ON e.face_id = m.face_id AND e.attribute = m.attribute
         WHERE m.superseded_by IS NULL AND m.value IS NOT NULL AND m.value != ?
         GROUP BY 1 ORDER BY 1
        """, (UNABLE,))]
    rules = db.query_one("SELECT rule_version, created_at FROM ensemble_rules ORDER BY created_at DESC LIMIT 1")
    return {"agreement": agreement, "flags": flags, "model_accuracy": accuracy,
            "ensemble_accuracy": ens_acc, "rule_version": dict(rules) if rules else None}


# --- фото целиком и лица, добавленные вручную -------------------------------------------

MANUAL_DETECTOR = "manual"
_IMAGE_FILTERS = {
    "all": "1 = 1",
    "no_face": "a.reject_reason = 'no_face'",
    "with_faces": "EXISTS (SELECT 1 FROM faces f WHERE f.sha256 = a.sha256 AND "
                  "COALESCE(f.reject_reason, '') != 'manual_removed')",
    "manual": "EXISTS (SELECT 1 FROM manual_faces m WHERE m.sha256 = a.sha256 AND m.removed_at IS NULL)",
}
# служебные отказы картинки (дубль, мелкая, нет файла) — в выборку «Фото» не идут
_IMAGE_USABLE = "(a.status != 'rejected' OR a.reject_reason = 'no_face')"


def list_images(db: Database, *, kind: str = "all", after: Optional[int] = None, limit: int = 60,
                collector_path: Optional[str] = None) -> dict[str, Any]:
    """Картинки для вкладки «Фото» (в т.ч. где модели лиц не нашли). Новые сверху, keyset по image_id.

    Новые сверху (D-083): при анализе в фоне свежие снимки появляются в начале списка, а не
    в конце за кнопкой «Ещё» (жалоба владельца: «фото не сразу добавляются, а годных лиц больше»).
    """
    where = [_IMAGE_USABLE, _IMAGE_FILTERS.get(kind, "1 = 1"), "a.image_id IS NOT NULL"]
    params: list[Any] = []
    if after is not None:
        where.append("a.image_id < ?")
        params.append(int(after))
    rows = [dict(r) for r in db.query_all(
        f"""SELECT a.sha256, a.image_id, a.width, a.height, a.status, a.reject_reason,
                   (SELECT COUNT(*) FROM faces f WHERE f.sha256 = a.sha256
                     AND COALESCE(f.reject_reason, '') != 'manual_removed') AS faces,
                   (SELECT COUNT(*) FROM manual_faces m WHERE m.sha256 = a.sha256
                     AND m.removed_at IS NULL) AS manual
              FROM analysis_images a WHERE {' AND '.join(where)}
             ORDER BY a.image_id DESC LIMIT ?""", (*params, int(limit)))]
    # все счётчики — один проход (D-083): вкладка «Фото» обновляется сама раз в 20 с
    cols = ", ".join(f"COALESCE(SUM(CASE WHEN {cond} THEN 1 ELSE 0 END), 0) AS \"{k}\"" for k, cond in _IMAGE_FILTERS.items())
    row = db.query_one(f"SELECT {cols} FROM analysis_images a WHERE {_IMAGE_USABLE} AND a.image_id IS NOT NULL")
    counts = {k: int(row[k] or 0) for k in _IMAGE_FILTERS}
    return {"items": rows, "next": rows[-1]["image_id"] if len(rows) == limit else None, "counts": counts}


def image_detail(db: Database, sha256: str, collector_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    row = db.query_one("SELECT sha256, image_id, path, width, height, status, reject_reason "
                       "FROM analysis_images WHERE sha256 = ?", (sha256,))
    if row is None:
        return None
    out = dict(row)
    out["faces"] = [dict(r) for r in db.query_all(
        "SELECT f.face_id, f.x, f.y, f.w, f.h, f.det_score, f.reject_reason, f.detector, "
        "(m.face_id IS NOT NULL AND m.removed_at IS NULL) AS manual, "
        "(m.face_id IS NOT NULL AND m.removed_at IS NULL AND NOT EXISTS (SELECT 1 FROM face_attribute_predictions p "
        "WHERE p.face_id = f.face_id)) AS pending FROM faces f "
        "LEFT JOIN manual_faces m ON m.face_id = f.face_id "
        "WHERE f.sha256 = ? AND COALESCE(f.reject_reason, '') != 'manual_removed' ORDER BY f.x",
        (sha256,))]
    out.update(source_info(db, out.get("image_id"), collector_path))
    return out


MANUAL_OVERLAP_IOU = 0.5  # рамка человека совпадает с найденным лицом не меньше — это то же лицо


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def add_manual_face(db: Database, sha256: str, box: dict[str, float], *, reviewer: str, now: float,
                    labels: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Лицо, которое модели не нашли: рамку рисует человек, теги — его ручные метки.

    Картинка «без лиц» становится обычной; атрибуты, качество и личность досчитает
    анализ (точки лица ищутся внутри нарисованной рамки).
    """
    from .jobs import STAGE_ATTRIBUTES, STAGE_EMBED, STAGE_QUALITY, JobQueue

    image = db.query_one("SELECT sha256, image_id, width, height, status, reject_reason FROM analysis_images "
                         "WHERE sha256 = ?", (sha256,))
    if image is None:
        raise KeyError(f"нет картинки {sha256}")
    x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
    if w < 8 or h < 8:
        raise ValueError("рамка слишком маленькая: нужно хотя бы 8×8 пикселей")
    if image["width"] and image["height"]:
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(image["width"]), x + w), min(float(image["height"]), y + h)
        x, y, w, h = x0, y0, x1 - x0, y1 - y0
        if w < 8 or h < 8:
            raise ValueError("рамка вне картинки")
    for attr in labels or {}:
        spec = ATTRIBUTES.get(attr)
        if spec is None or spec.kind == "per_model":
            raise ValueError(f"неизвестный атрибут {attr!r}")
    # поверх уже найденного лица — не второе лицо, а ошибка: его можно разметить как есть
    # (ложные срабатывания и убранные вручную не мешают — там лица «нет»)
    from .quality import NOT_REAL_FACES

    for other in db.query_all("SELECT face_id, x, y, w, h, reject_reason FROM faces WHERE sha256 = ?", (sha256,)):
        if other["reject_reason"] in NOT_REAL_FACES:
            continue
        overlap = _box_iou((x, y, w, h), (other["x"], other["y"], other["w"], other["h"]))
        if overlap >= MANUAL_OVERLAP_IOU:
            raise ValueError(f"здесь уже есть лицо №{other['face_id']} (совпадает на {overlap:.0%}) — "
                             "откройте его карточку, а не рисуйте заново")
    queue = JobQueue(db)
    with db.transaction():
        cur = db.execute(
            "INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, detector, detector_version, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 1.0, ?, 'manual-v1', ?)",
            (sha256, image["image_id"], x, y, w, h, MANUAL_DETECTOR, now))
        face_id = int(cur.lastrowid)
        db.execute("INSERT INTO manual_faces (face_id, sha256, reviewer, created_at) VALUES (?, ?, ?, ?)",
                   (face_id, sha256, reviewer, now))
        db.execute("INSERT INTO face_detections (sha256, face_id, model_name, model_version, x, y, w, h, score, "
                   "computed_at) VALUES (?, ?, 'manual', 'manual-v1', ?, ?, ?, ?, 1.0, ?)",
                   (sha256, face_id, x, y, w, h, now))
        if image["status"] == "rejected" and image["reject_reason"] == "no_face":
            db.execute("UPDATE analysis_images SET status = 'done', reject_reason = NULL, "
                       "face_count = COALESCE(face_count, 0) + 1 WHERE sha256 = ?", (sha256,))
        else:
            db.execute("UPDATE analysis_images SET face_count = COALESCE(face_count, 0) + 1 WHERE sha256 = ?",
                       (sha256,))
        for stage in (STAGE_ATTRIBUTES, STAGE_QUALITY, STAGE_EMBED):
            queue.requeue_one(sha256, stage)
    for attr, value in (labels or {}).items():
        if value not in (None, ""):
            set_label(db, face_id, attr, str(value), reviewer=reviewer, now=now, note="manual_face")
    return {"face_id": face_id, "sha256": sha256, "box": {"x": x, "y": y, "w": w, "h": h}}


def remove_manual_face(db: Database, face_id: int, *, reviewer: str, now: float) -> None:
    """Убрать лицо, добавленное вручную (ошибся рамкой). Строки остаются для истории."""
    row = db.query_one("SELECT face_id FROM manual_faces WHERE face_id = ? AND removed_at IS NULL", (face_id,))
    if row is None:
        raise ValueError("убрать можно только лицо, добавленное вручную")
    with db.transaction():
        db.execute("UPDATE manual_faces SET removed_at = ?, removed_by = ? WHERE face_id = ?",
                   (now, reviewer, face_id))
        db.execute("UPDATE faces SET reject_reason = 'manual_removed' WHERE face_id = ?", (face_id,))
        db.execute("UPDATE persons SET n_faces = MAX(0, n_faces - 1) WHERE person_id = "
                   "(SELECT person_id FROM face_person WHERE face_id = ?)", (face_id,))
        db.execute("DELETE FROM face_person WHERE face_id = ?", (face_id,))
        db.execute("UPDATE review_flags SET status = 'dismissed', resolved_at = ?, resolved_by = ? "
                   "WHERE face_id = ? AND status = 'open'", (now, f"manual:{reviewer}", face_id))

