"""Баланс датасета: распределение лиц по полу, возрасту, этнической группе и тону кожи (D-058).

Задача владельца: равномерное распределение по всем параметрам — и понимание, каких лиц мало и на
каких сайтах их искать. Этническая группа и тон кожи — **оценки моделей по внешности**, а не факты о
людях; пол и возраст — тоже оценки (MiVOLO), но ручная метка в карточке лица главнее модели.

Считается по действующим значениям (ручная метка, иначе ансамбль): ``gender``, ``age_group``,
``ethnic_group`` (крупные группы из 7 классов FairFace), ``skin_group`` (светлая / средняя / тёмная по
ITA°). Ручная метка 7 классов (``ethnicity``) или тона по Монку (``skin_tone``) переводится в группу.

Лица без ответов моделей признаков (слишком мелкие или отсеянные до моделей — в «Все» их большинство)
в распределения не входят: они считаются отдельной строкой «без признаков» (``without_features``), а
«не определено» — только у лиц, которые модели смотрели, но признак не определили.

Цель — равномерность: «не хватает» = сколько лиц добавить в группу, чтобы она сравнялась с самой
большой (ничего не удалять). Группы, исключённые владельцем из цели (например, дети), и «не
определено» в цель не входят. Недопредставлена группа меньше половины средней — красная, меньше
80 % — жёлтая.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from typing import Any, Iterator, Optional, Sequence

from ..db.connection import Database
from .config import AnalysisConfig
from .taxonomy import ATTRIBUTE_LABELS, UNABLE, value_labels

DIMS = ("gender", "age_group", "ethnic_group", "skin_group")
CROSS = (("gender", "ethnic_group"), ("gender", "age_group"), ("age_group", "skin_group"),
         ("ethnic_group", "skin_group"), ("ethnic_group", "age_group"))
UNKNOWN = "unknown"
SCOPES = ("good", "all")
UNITS = ("faces", "persons")
LOW, WARN = 0.5, 0.8  # доля от средней по группам: меньше — «мало» / «маловато»
NOTE = ("Этническая группа и тон кожи — оценки моделей по внешности на фото, а не сведения о людях; "
        "пол и возраст — тоже оценки (ручная метка в карточке лица главнее). Ошибки моделей: см. README, "
        "«Баланс датасета».")


def _values(dim: str) -> tuple[str, ...]:
    from .taxonomy import ATTRIBUTES

    return ATTRIBUTES[dim].values


def _manual_group(attribute: str, value: Optional[str]) -> Optional[str]:
    """Ручная метка 7 классов / тона по Монку → крупная группа (None — нечего переводить)."""
    if not value or value == UNABLE:
        return None
    from . import demographics

    if attribute == "ethnicity":
        return demographics.COARSE.get(value)
    if attribute == "skin_tone" and value.isdigit():
        return demographics.monk_group(int(value))
    return None


def face_rows(db: Database, cfg: AnalysisConfig, *, scope: str = "good",
              collector_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Лица выборки: face_id, person_id, domain и значения DIMS (``unknown`` — не определено)."""
    from .search import Query, _attach, _filtered

    if scope not in SCOPES:
        raise ValueError(f"scope {scope!r}: есть {', '.join(SCOPES)}")
    joined = _attach(db, collector_path)
    base, params = _filtered(Query(status=scope, any_angle=False), cfg, joined)
    faces = {int(r["face_id"]): {"face_id": int(r["face_id"]), "person_id": r["person_id"],
                                 "domain": (r["domain"] or "") if joined else ""}
             for r in db.query_all(f"SELECT face_id, person_id, domain FROM ({base}) s", params)}
    for face in faces.values():
        face["features"] = False
        for dim in DIMS:
            face[dim] = UNKNOWN
    if not faces:
        return []
    attrs = (*DIMS, "ethnicity", "skin_tone")
    marks = ", ".join("?" * len(attrs))
    manual: dict[tuple[int, str], str] = {}
    for r in db.query_all(f"SELECT face_id, attribute, value, source FROM effective_attributes "
                          f"WHERE attribute IN ({marks})", attrs):
        fid = int(r["face_id"])
        if fid not in faces:
            continue
        faces[fid]["features"] = True  # модели (или вы) ответили хоть по одному признаку баланса
        value = r["value"]
        if r["attribute"] in DIMS:
            if value and value != UNABLE:
                faces[fid][r["attribute"]] = value
            if r["source"] == "manual":
                manual[(fid, r["attribute"])] = value or UNABLE
        elif r["source"] == "manual":
            group = _manual_group(r["attribute"], value)
            dim = "ethnic_group" if r["attribute"] == "ethnicity" else "skin_group"
            if group and (fid, dim) not in manual:
                faces[fid][dim] = group
    return list(faces.values())


def units(rows: Sequence[dict[str, Any]], unit: str = "faces") -> list[dict[str, Any]]:
    """Единицы счёта: лица — как есть; люди — одна строка на персону (у признака — самое частое
    определённое значение её лиц; сайт — откуда больше всего её лиц). Лицо без персоны — само по себе."""
    if unit not in UNITS:
        raise ValueError(f"unit {unit!r}: есть {', '.join(UNITS)}")
    if unit == "faces":
        return list(rows)
    groups: dict[Any, list[dict[str, Any]]] = {}
    for r in rows:
        key = ("p", r["person_id"]) if r.get("person_id") is not None else ("f", r["face_id"])
        groups.setdefault(key, []).append(r)
    out = []
    for members in groups.values():
        row = {"face_id": members[0]["face_id"], "person_id": members[0].get("person_id"),
               "domain": Counter(m["domain"] for m in members).most_common(1)[0][0]}
        for dim in DIMS:
            known = Counter(m[dim] for m in members if m[dim] != UNKNOWN)
            row[dim] = known.most_common(1)[0][0] if known else UNKNOWN
        out.append(row)
    return out


def _level(count: int, mean: float) -> str:
    if mean <= 0:
        return ""
    return "low" if count < LOW * mean else "warn" if count < WARN * mean else ""


def distribution(rows: Sequence[dict[str, Any]], dim: str, exclude: Sequence[str] = ()) -> dict[str, Any]:
    """Счёт по значениям признака, доля, цель и сколько не хватает до равномерного."""
    labels = value_labels(dim)
    counts = Counter(r[dim] for r in rows)
    target_values = [v for v in _values(dim) if v not in exclude]
    in_target = [counts.get(v, 0) for v in target_values]
    top = max(in_target) if in_target else 0
    mean = sum(in_target) / len(in_target) if in_target else 0.0
    known = sum(counts.get(v, 0) for v in _values(dim))
    values = []
    for v in _values(dim):
        n = counts.get(v, 0)
        used = v not in exclude
        values.append({"value": v, "label": labels.get(v, v), "count": n,
                       "share": round(n / known, 4) if known else 0.0, "in_target": used,
                       "missing": (top - n) if used else 0, "level": _level(n, mean) if used else ""})
    return {"name": dim, "label": ATTRIBUTE_LABELS.get(dim, dim), "values": values, "known": known,
            "unknown": counts.get(UNKNOWN, 0), "target_share": round(1 / len(target_values), 4) if target_values else 0,
            "missing_total": sum(x["missing"] for x in values)}


def cross(rows: Sequence[dict[str, Any]], a: str, b: str, exclude: dict[str, Sequence[str]]) -> dict[str, Any]:
    """Перекрёстная таблица (только определённые оба признака); цель — все клетки цели вровень с самой большой."""
    la, lb = value_labels(a), value_labels(b)
    va = [v for v in _values(a) if v not in exclude.get(a, ())]
    vb = [v for v in _values(b) if v not in exclude.get(b, ())]
    counts = Counter((r[a], r[b]) for r in rows if r[a] in va and r[b] in vb)
    cells = [counts.get((x, y), 0) for x in va for y in vb]
    top = max(cells) if cells else 0
    mean = sum(cells) / len(cells) if cells else 0.0
    table = [{"value": x, "label": la.get(x, x),
              "cells": [{"value": y, "count": counts.get((x, y), 0), "missing": top - counts.get((x, y), 0),
                         "level": _level(counts.get((x, y), 0), mean)} for y in vb]} for x in va]
    return {"rows": a, "cols": b, "row_label": ATTRIBUTE_LABELS.get(a, a), "col_label": ATTRIBUTE_LABELS.get(b, b),
            "col_values": [{"value": y, "label": lb.get(y, y)} for y in vb], "table": table,
            "total": sum(cells), "missing_total": sum(top - c for c in cells)}


def by_site(rows: Sequence[dict[str, Any]], exclude: dict[str, Sequence[str]], limit: int = 200) -> list[dict[str, Any]]:
    """По сайтам: сколько лиц и какие группы даёт каждый домен; «полезность» — сколько лиц этого
    сайта попадает в недопредставленные группы (по всей выборке)."""
    under: dict[str, set[str]] = {}
    for dim in DIMS:
        d = distribution(rows, dim, exclude.get(dim, ()))
        under[dim] = {v["value"] for v in d["values"] if v["level"]}
    sites: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        sites.setdefault(r["domain"] or "", []).append(r)
    out = []
    for domain, members in sites.items():
        entry: dict[str, Any] = {"domain": domain or "(неизвестно)", "total": len(members), "dims": {}}
        for dim in DIMS:
            entry["dims"][dim] = dict(Counter(m[dim] for m in members))
        entry["helps"] = {dim: sum(1 for m in members if m[dim] in under[dim]) for dim in DIMS}
        out.append(entry)
    out.sort(key=lambda e: (-e["total"], e["domain"]))
    return out[:limit]


def report(db: Database, cfg: AnalysisConfig, *, scope: str = "good", unit: str = "faces",
           exclude: Optional[dict[str, Sequence[str]]] = None, collector_path: Optional[str] = None) -> dict[str, Any]:
    exclude = {k: tuple(v) for k, v in (exclude or {}).items() if k in DIMS}
    faces = face_rows(db, cfg, scope=scope, collector_path=collector_path)
    rows = units([r for r in faces if r.get("features", True)], unit)
    counted = {r["person_id"] for r in rows if r.get("person_id") is not None}
    # без признаков: лица (или люди, у которых ни одно лицо не смотрели модели) — отдельной строкой
    bare = [r for r in units([r for r in faces if not r.get("features", True)], unit)
            if unit == "faces" or r.get("person_id") is None or r["person_id"] not in counted]
    return {"scope": scope, "unit": unit, "total": len(rows), "without_features": len(bare),
            "total_all": len(rows) + len(bare), "note": NOTE,
            "exclude": {k: list(v) for k, v in exclude.items()},
            "dims": [distribution(rows, d, exclude.get(d, ())) for d in DIMS],
            "cross": [cross(rows, a, b, exclude) for a, b in CROSS],
            "sites": by_site(rows, exclude)}


def parse_exclude(raw: Optional[str]) -> dict[str, list[str]]:
    """``gender:male,age_group:0-12`` → {признак: [значения]} (неизвестное — пропускается)."""
    out: dict[str, list[str]] = {}
    for part in (raw or "").split(","):
        dim, _, value = part.strip().partition(":")
        if dim in DIMS and value in _values(dim):
            out.setdefault(dim, []).append(value)
    return out


def table_csv(doc: dict[str, Any]) -> Iterator[bytes]:
    """Отчёт таблицей CSV (UTF-8 с BOM, «;» — открывается в Excel): распределения, перекрёстные, сайты."""
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    yield "﻿".encode("utf-8")
    unit = "людей" if doc["unit"] == "persons" else "лиц"
    w.writerow([f"Баланс датасета: {'годные' if doc['scope'] == 'good' else 'все'} лица, единица — {unit}, "
                f"всего {doc['total']}"])
    if doc.get("without_features"):
        w.writerow([f"Ещё {doc['without_features']} {unit} без признаков (модели признаков их не смотрели: "
                    f"мелкие или отсеяны раньше) — в распределения не входят"])
    w.writerow([doc["note"]])
    w.writerow([])
    w.writerow(["признак", "значение", unit, "доля", "в цели", "не хватает до равномерного"])
    for d in doc["dims"]:
        for v in d["values"]:
            w.writerow([d["label"], v["label"], v["count"], f"{v['share']:.3f}".replace(".", ","),
                        "да" if v["in_target"] else "нет", v["missing"]])
        w.writerow([d["label"], "не определено", d["unknown"], "", "нет", ""])
    yield buf.getvalue().encode("utf-8")
    buf.seek(0)
    buf.truncate()
    for c in doc["cross"]:
        w.writerow([])
        w.writerow([f"{c['row_label']} × {c['col_label']}", *[v["label"] for v in c["col_values"]],
                    "не хватает до равномерного"])
        for row in c["table"]:
            w.writerow([row["label"], *[cell["count"] for cell in row["cells"]], sum(cell["missing"] for cell in row["cells"])])
    w.writerow([])
    head = ["сайт", unit]
    cols = []
    for d in doc["dims"]:
        for v in d["values"]:
            cols.append((d["name"], v["value"]))
            head.append(f"{d['label']}: {v['label']}")
    w.writerow(head)
    for s in doc["sites"]:
        w.writerow([s["domain"], s["total"], *[s["dims"][dim].get(val, 0) for dim, val in cols]])
    yield buf.getvalue().encode("utf-8")
