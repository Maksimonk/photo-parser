"""Проверка персон после кластеризации (D-076): уверенно разный пол — разные люди.

ArcFace с порогом 0.30 (D-064) на веб-снимках (мелкие, повёрнутые, размытые лица) иногда сводит в
одну персону разных людей; при «один человек — одно лицо» второй человек тогда пропадает из набора.
На копии рабочей базы среди 291 персоны с ≥ 2 лицами в 4 оба пола найдены уверенно (модели ≥ 0.99);
из них разные люди при единогласии всех моделей пола (согласие 1.0) — женщина и мужчина с бородой;
три остальные — ребёнок и две пары с несогласием моделей (0.7–0.84), там правило не срабатывает.

Правило: лица персоны, у которых пол определён единогласно (``agreement_score`` ≥ 0.999, моделей ≥ 3,
уверенность ≥ 0.95), делятся по полу; меньшая сторона (при равенстве — без лучшего кадра) уходит в
новую персону. Лица без уверенного пола остаются. Персону, где человек сам переносил лица
(``manual_person_assignments``), правило не трогает. Ничего не удаляется: меняются только производные
``face_person``/``persons``; перекластеризация соберёт снова — правило снова разделит.

Проверялось и другое правило — для пограничного сходства (0.30–0.40) требовать согласия второй
модели (SFace/FaceNet): на копии оно отделяло и явно одних и тех же людей (у слабых моделей на плохих
лицах сходство тоже низкое), поэтому не взято. Согласие вторых моделей теперь нужно в другую сторону
(D-NEW, ``cluster``): чтобы слить ниже основного порога (ArcFace 0.2444–0.30), а не чтобы разделить.

Ручные решения сильнее правила: персону с лицом, закреплённым человеком, или с лицами, о которых
сказано «один человек», правило не трогает.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

from ..db.connection import Database

GENDERS = ("male", "female")
MIN_AGREEMENT = 0.999
MIN_MODELS = 3
MIN_CONFIDENCE = 0.95


def confident_gender(db: Database) -> dict[int, str]:
    """Лица с единогласно определённым полом."""
    return {int(r["face_id"]): str(r["value"]) for r in db.query_all(
        "SELECT face_id, value FROM face_attribute_ensemble WHERE attribute = 'gender' AND value IN (?, ?) "
        "AND COALESCE(agreement_score, 0) >= ? AND COALESCE(n_models, 0) >= ? AND COALESCE(confidence, 0) >= ?",
        (*GENDERS, MIN_AGREEMENT, MIN_MODELS, MIN_CONFIDENCE))}


def plan_split(db: Database) -> list[tuple[int, list[int]]]:
    """(персона, лица, которые уйдут в новую персону) — без записи."""
    gender = confident_gender(db)
    if not gender:
        return []
    members: dict[int, list[int]] = defaultdict(list)
    for r in db.query_all("SELECT person_id, face_id FROM face_person"):
        members[int(r["person_id"])].append(int(r["face_id"]))
    from .cluster import load_identity_constraints

    cons = load_identity_constraints(db)
    manual = set(cons.pins) | {f for group in cons.groups() for f in group}
    best = {int(r["person_id"]): r["best_face_id"] for r in db.query_all("SELECT person_id, best_face_id FROM persons")}
    out = []
    for person, faces in sorted(members.items()):
        sides: dict[str, list[int]] = {g: sorted(f for f in faces if gender.get(f) == g) for g in GENDERS}
        if not all(sides.values()) or manual & set(faces):
            continue
        a, b = sides["male"], sides["female"]
        if len(a) != len(b):
            minority = a if len(a) < len(b) else b
        else:
            keeper = best.get(person)
            minority = b if keeper in a else a if keeper in b else (a if min(a) > min(b) else b)
        out.append((person, minority))
    return out


def split_by_gender(db: Database, now: float, *, model: Optional[str] = None) -> dict[str, int]:
    """Разделить персоны с уверенно разным полом (одной транзакцией)."""
    from .cluster import primary_model, refresh_persons

    plan = plan_split(db)
    if not plan:
        return {"persons": 0, "faces": 0}
    model = primary_model(db, model)
    moved = 0
    with db.transaction():
        for person, faces in plan:
            new = int(db.execute(
                "INSERT INTO persons (n_faces, embedder, created_at, updated_at) VALUES (0, ?, ?, ?)",
                (model, now, now)).lastrowid)
            db.execute(f"UPDATE face_person SET person_id = ?, is_best = 0, assigned_at = ? "
                       f"WHERE face_id IN ({','.join('?' * len(faces))})", (new, now, *faces))
            refresh_persons(db, [person, new], now, model=model)
            moved += len(faces)
    return {"persons": len(plan), "faces": moved}
