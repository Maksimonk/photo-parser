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
from .taxonomy import ATTRIBUTES, UNABLE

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
    previous = _current(db, face_id, attribute)
    with db.transaction():
        cursor = db.execute(
            "INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at, note) "
            "VALUES (?, ?, ?, ?, ?, ?)", (face_id, attribute, value, reviewer, now, note))
        new_id = int(cursor.lastrowid)
        if previous is not None:
            db.execute("UPDATE manual_labels SET superseded_by = ? WHERE id = ?", (new_id, previous["id"]))
        if value is not None:
            db.execute(
                "UPDATE review_flags SET status = 'resolved', resolved_at = ?, resolved_by = ? "
                "WHERE face_id = ? AND attribute_or_check = ? AND status = 'open'",
                (now, f"manual:{reviewer}", face_id, attribute))
    return {"face_id": face_id, "attribute": attribute, "value": value, "label_id": new_id}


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
    n = 0
    numeric = ATTRIBUTES[attribute].kind == "numeric" if attribute in ATTRIBUTES else False
    for face_id in face_ids:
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
        set_label(db, face_id, attribute, value, reviewer=reviewer, now=now, note="confirm")
        n += 1
    return n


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


# --- лицо, человек -------------------------------------------------------------------


def face_detail(db: Database, face_id: int) -> Optional[dict[str, Any]]:
    face = db.query_one("SELECT f.*, fp.person_id, fp.is_best, q.total AS quality, "
                        "a.source_kind, a.video_sha256, a.frame_ms FROM faces f "
                        "LEFT JOIN face_person fp ON fp.face_id = f.face_id "
                        "LEFT JOIN face_quality q ON q.face_id = f.face_id "
                        "LEFT JOIN analysis_images a ON a.sha256 = f.sha256 WHERE f.face_id = ?",
                        (face_id,))
    if face is None:
        return None
    out = dict(face)
    out.pop("embedding", None)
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
    return out


def person_detail(db: Database, person_id: int) -> dict[str, Any]:
    faces = [dict(r) for r in db.query_all(
        "SELECT f.face_id, f.sha256, f.image_id, f.x, f.y, f.w, f.h, f.reject_reason, fp.is_best, "
        "fp.similarity, q.total AS quality, "
        "(f.face_id IN (SELECT face_id FROM excluded_faces)) AS excluded "
        "FROM face_person fp JOIN faces f ON f.face_id = fp.face_id "
        "LEFT JOIN face_quality q ON q.face_id = f.face_id WHERE fp.person_id = ? "
        "ORDER BY COALESCE(q.total, -1) DESC, f.face_id", (person_id,))]
    person = db.query_one("SELECT * FROM persons WHERE person_id = ?", (person_id,))
    manual_best = db.query_one("SELECT face_id FROM manual_best_face WHERE person_id = ? "
                               "AND superseded_by IS NULL", (person_id,))
    return {"person": dict(person) if person else None, "faces": faces,
            "manual_best": manual_best["face_id"] if manual_best else None}


def _append_manual(db: Database, table: str, key: str, key_value: int, columns: dict[str, Any],
                   now: float) -> int:
    prev = db.query_one(f"SELECT id FROM {table} WHERE {key} = ? AND superseded_by IS NULL", (key_value,))
    cols = {key: key_value, **columns, "created_at": now}
    cursor = db.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                        list(cols.values()))
    new_id = int(cursor.lastrowid)
    if prev is not None:
        db.execute(f"UPDATE {table} SET superseded_by = ? WHERE id = ?", (new_id, prev["id"]))
    return new_id


def set_best_face(db: Database, person_id: int, face_id: int, *, reviewer: str, now: float) -> None:
    from .cluster import update_best_shots

    with db.transaction():
        _append_manual(db, "manual_best_face", "person_id", person_id,
                       {"face_id": face_id, "reviewer": reviewer}, now)
    update_best_shots(db, now)


def move_faces(db: Database, face_ids: list[int], person_id: Optional[int], *, reviewer: str,
               now: float) -> int:
    """Перенести лица к человеку (``None`` — новый человек: «разделить»)."""
    from .cluster import update_best_shots

    with db.transaction():
        if person_id is None:
            cursor = db.execute("INSERT INTO persons (n_faces, created_at, updated_at) VALUES (0, ?, ?)",
                                (now, now))
            person_id = int(cursor.lastrowid)
        for face_id in face_ids:
            _append_manual(db, "manual_person_assignments", "face_id", face_id,
                           {"person_id": person_id, "reviewer": reviewer}, now)
            db.execute("UPDATE face_person SET person_id = ?, is_best = 0 WHERE face_id = ?",
                       (person_id, face_id))
    update_best_shots(db, now)
    return person_id


def merge_persons(db: Database, keep: int, other: int, *, reviewer: str, now: float) -> int:
    faces = [int(r["face_id"]) for r in db.query_all("SELECT face_id FROM face_person WHERE person_id = ?",
                                                     (other,))]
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
    """Картинки для вкладки «Фото» (в т.ч. где модели лиц не нашли). Keyset по image_id."""
    where = [_IMAGE_USABLE, _IMAGE_FILTERS.get(kind, "1 = 1"), "a.image_id IS NOT NULL"]
    params: list[Any] = []
    if after is not None:
        where.append("a.image_id > ?")
        params.append(int(after))
    rows = [dict(r) for r in db.query_all(
        f"""SELECT a.sha256, a.image_id, a.width, a.height, a.status, a.reject_reason,
                   (SELECT COUNT(*) FROM faces f WHERE f.sha256 = a.sha256
                     AND COALESCE(f.reject_reason, '') != 'manual_removed') AS faces,
                   (SELECT COUNT(*) FROM manual_faces m WHERE m.sha256 = a.sha256
                     AND m.removed_at IS NULL) AS manual
              FROM analysis_images a WHERE {' AND '.join(where)}
             ORDER BY a.image_id LIMIT ?""", (*params, int(limit)))]
    counts = {k: int(db.query_one(f"SELECT COUNT(*) AS n FROM analysis_images a WHERE {_IMAGE_USABLE} "
                                  f"AND a.image_id IS NOT NULL AND {cond}")["n"])
              for k, cond in _IMAGE_FILTERS.items()}
    return {"items": rows, "next": rows[-1]["image_id"] if len(rows) == limit else None, "counts": counts}


def image_detail(db: Database, sha256: str) -> Optional[dict[str, Any]]:
    row = db.query_one("SELECT sha256, image_id, path, width, height, status, reject_reason "
                       "FROM analysis_images WHERE sha256 = ?", (sha256,))
    if row is None:
        return None
    out = dict(row)
    out["faces"] = [dict(r) for r in db.query_all(
        "SELECT f.face_id, f.x, f.y, f.w, f.h, f.det_score, f.reject_reason, f.detector, "
        "(m.face_id IS NOT NULL AND m.removed_at IS NULL) AS manual FROM faces f "
        "LEFT JOIN manual_faces m ON m.face_id = f.face_id "
        "WHERE f.sha256 = ? AND COALESCE(f.reject_reason, '') != 'manual_removed' ORDER BY f.x",
        (sha256,))]
    return out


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

