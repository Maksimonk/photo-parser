"""Группы дублей лиц: все снимки одного человека сразу (их бывает 3, 10, 100…).

Группа = персона (кластер ``face_person``) с двумя и больше лицами. Не связная
компонента пар: слабые связи «похожи, но разные персоны» склеивали цепочкой
разных людей (на Википедии — одна «группа» из 33 лиц 17 человек). Такие пары
(``maybe_same``) — отдельный вопрос «один ли это человек» (``merge_candidates``).
Пары «тот же снимок» внутри персоны помечают уверенные дубли. Группы хранятся в
``face_dup_groups`` (``rebuild`` после поиска пар) — страница не пересчитывает.

Решение по группе пишется по каждому лицу (``face_dup_face_decisions``:
keep | drop), одним действием; отмена — строки ``undone`` (лица снова в очереди).
«Убрать» — не выгружать и не выбирать лучшим; файлы не удаляются.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional

from ..db.connection import Database
from .cluster import PERSON_RULE

SECTIONS = ("manual", "confident", "auto", "decided")
MERGE_SECTION = "merge"  # «возможно один человек» — пары персон, не группы


class _DSU:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def rebuild(db: Database, *, now: float, auto_remove: bool = False, one_per_person: bool = False) -> dict[str, int]:
    """Пересобрать группы из персон. Ручные решения по лицам не трогаются.

    ``one_per_person`` (D-064): у каждого человека в наборе остаётся одно лицо — лучший кадр
    (``persons.best_face_id``), остальные его снимки (другие сайты, ракурсы) скрываются сами
    (решение ``drop``, source auto, reviewer ``auto:person``; откат — как у любого автоматического).
    Группу, где человек уже решал сам, правило не трогает, кроме новых лиц без решения: они
    скрываются, если оставленное человеком лицо уже есть.
    """
    members: dict[int, list[tuple[int, Optional[float]]]] = {}
    for r in db.query_all(
        "SELECT fp.person_id, fp.face_id, q.total FROM face_person fp "
        "LEFT JOIN face_quality q ON q.face_id = fp.face_id"
    ):
        members.setdefault(int(r["person_id"]), []).append((int(r["face_id"]), r["total"]))
    pairs: dict[int, list[Any]] = {}
    domains = _face_domains(db)
    # персоны пары — текущие (v_face_pairs: из face_person), не снимок на момент поиска пар (D-067)
    for r in db.query_all("SELECT * FROM v_face_pairs WHERE kind != 'maybe_same' AND person_a = person_b"):
        pairs.setdefault(int(r["person_a"]), []).append(r)
    auto = groups = person_hidden = 0
    best = {int(r["person_id"]): int(r["best_face_id"]) for r in db.query_all(
        "SELECT person_id, best_face_id FROM persons WHERE best_face_id IS NOT NULL")}
    with db.transaction():
        db.execute("DELETE FROM face_dup_groups")
        for person, items in members.items():
            if len(items) < 2:
                continue
            faces = [f for f, _ in sorted(items, key=lambda x: (-(x[1] if x[1] is not None else -1.0), x[0]))]
            edges = pairs.get(person, [])
            sims = [float(e["similarity"] or 0) for e in edges] or [0.0]
            # уверенно — когда все лица связаны «тот же снимок» и модели согласны
            linked = {int(e["face_a"]) for e in edges if int(e["confident"])} | \
                     {int(e["face_b"]) for e in edges if int(e["confident"])}
            confident = bool(edges) and all(int(e["confident"]) for e in edges) and linked >= set(faces)
            key = min(faces)
            sites = sorted({d for f in faces for d in domains.get(f, ())})
            db.execute(
                "INSERT INTO face_dup_groups (group_key, face_ids_json, size, persons_json, "
                "max_similarity, min_similarity, confident, suggested_keep, computed_at, "
                "domains_json, cross_domain) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (key, json.dumps(faces), len(faces), json.dumps([person]), max(sims), min(sims),
                 int(confident), faces[0], now, json.dumps(sites) if sites else None, int(len(sites) > 1)),
            )
            groups += 1
            if auto_remove and confident and not _has_decisions(db, faces):
                _write(db, key, keep=[faces[0]], drop=faces[1:], source="auto", reviewer="pipeline", now=now)
                auto += 1
            elif one_per_person:
                person_hidden += _one_per_person(db, key, faces, best.get(person), now)
        # лица, ушедшие из групп (перекластеризация, удалённые): их решение «один человек» снять
        current = {f for items in members.values() if len(items) >= 2 for f, _ in items}
        for r in db.query_all(
                "SELECT id, face_id FROM face_dup_face_decisions WHERE superseded_by IS NULL AND decision = 'drop' "
                "AND reviewer = ?", (PERSON_RULE,)):
            if int(r["face_id"]) not in current:
                _write(db, None, keep=[], drop=[], undone=[int(r["face_id"])], source="auto", reviewer=PERSON_RULE,
                       now=now)
    return {"groups": groups, "auto_removed_groups": auto, "person_hidden": person_hidden}


def _one_per_person(db: Database, key: int, faces: list[int], best: Optional[int], now: float) -> int:
    """Оставить лучшее лицо человека, остальные скрыть (только то, что ещё не так). → сколько скрыто заново."""
    current = {int(r["face_id"]): r for r in db.query_all(
        f"SELECT face_id, decision, source, reviewer FROM face_dup_face_decisions WHERE superseded_by IS NULL "
        f"AND face_id IN ({','.join('?' * len(faces))})", faces)}
    manual = {f: r["decision"] for f, r in current.items() if r["source"] == "manual" and r["decision"] != "undone"}
    if manual:
        # человек решал сам: его решения неприкосновенны; новые лица без решения — скрыть, если
        # оставленное человеком лицо есть (иначе тот же человек появился бы снова)
        if "keep" not in manual.values():
            return 0
        fresh = [f for f in faces if f not in current]
        if fresh:
            _write(db, key, keep=[], drop=fresh, source="auto", reviewer=PERSON_RULE, now=now)
        return len(fresh)
    if best is None or best not in faces:
        return 0
    drop = [f for f in faces if f != best and (current.get(f) is None or current[f]["decision"] != "drop")]
    keep = [] if current.get(best) is not None and current[best]["decision"] == "keep" else [best]
    if current.get(best) is None:
        keep = []  # лучшее лицо без решения — и так видно
    if drop or keep:
        _write(db, key, keep=keep, drop=drop, source="auto", reviewer=PERSON_RULE, now=now)
    return len(drop)


def _face_domains(db: Database) -> dict[int, list[str]]:
    """Сайты снимка каждого лица (из ``scraper dups``: image_dup_clusters). Нет — пусто."""
    out: dict[int, list[str]] = {}
    for r in db.query_all(
        "SELECT fp.face_id, c.own_domains_json FROM face_person fp JOIN faces f ON f.face_id = fp.face_id "
        "JOIN image_dup_clusters c ON c.sha256 = f.sha256 WHERE c.own_domains_json IS NOT NULL"
    ):
        out[int(r["face_id"])] = json.loads(r["own_domains_json"] or "[]")
    return out


def merge_candidates(db: Database, *, after: Optional[list] = None, limit: int = 20) -> dict[str, Any]:
    """«Возможно один человек»: пары персон, чьи лица похожи (кластер мог разбить человека).

    По паре персон — одна строка (самая похожая пара лиц), пока человек не решил.
    """
    where = ["p.kind = 'maybe_same'", "(d.decision IS NULL OR d.decision = 'undone')",
             "p.person_a IS NOT NULL", "p.person_b IS NOT NULL", "p.person_a != p.person_b"]
    params: list[Any] = []
    if after:
        where.append("(best.sim < ? OR (best.sim = ? AND best.pair_id > ?))")
        params += [after[0], after[0], int(after[1])]
    rows = db.query_all(
        f"""
        WITH ranked AS (
            SELECT p.pair_id, p.similarity AS sim,
                   MIN(p.person_a, p.person_b) AS pa, MAX(p.person_a, p.person_b) AS pb,
                   ROW_NUMBER() OVER (PARTITION BY MIN(p.person_a, p.person_b), MAX(p.person_a, p.person_b)
                                      ORDER BY p.similarity DESC) AS rn
              FROM v_face_pairs p
              LEFT JOIN face_dup_decisions d ON d.pair_id = p.pair_id AND d.superseded_by IS NULL
             WHERE {' AND '.join(where[:5])}
        ), best AS (SELECT * FROM ranked WHERE rn = 1)
        SELECT p.* FROM best JOIN v_face_pairs p ON p.pair_id = best.pair_id
         {('WHERE ' + where[5]) if len(where) > 5 else ''}
         ORDER BY best.sim DESC, best.pair_id LIMIT ?
        """,
        (*params, int(limit)),
    )
    items = [dict(r) for r in rows]
    nxt = [items[-1]["similarity"], items[-1]["pair_id"]] if len(items) == limit else None
    return {"items": items, "next": nxt}


def _has_decisions(db: Database, faces: Iterable[int]) -> bool:
    faces = list(faces)
    row = db.query_one(
        f"SELECT COUNT(*) AS n FROM face_dup_face_decisions WHERE superseded_by IS NULL "
        f"AND decision != 'undone' AND face_id IN ({','.join('?' * len(faces))})", faces)
    return bool(row and int(row["n"]))


def _write(db: Database, group_key: int, *, keep: Iterable[int], drop: Iterable[int], source: str,
           reviewer: Optional[str], now: float, undone: Iterable[int] = ()) -> int:
    n = 0
    for decision, faces in (("keep", keep), ("drop", drop), ("undone", undone)):
        for face_id in faces:
            prev = db.query_one("SELECT id FROM face_dup_face_decisions WHERE face_id = ? "
                                "AND superseded_by IS NULL", (int(face_id),))
            cursor = db.execute(
                "INSERT INTO face_dup_face_decisions (face_id, group_key, decision, source, reviewer, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (int(face_id), group_key, decision, source, reviewer, now))
            if prev is not None:
                db.execute("UPDATE face_dup_face_decisions SET superseded_by = ? WHERE id = ?",
                           (int(cursor.lastrowid), prev["id"]))
            n += 1
    return n


def group(db: Database, group_key: int) -> Optional[dict[str, Any]]:
    row = db.query_one("SELECT * FROM face_dup_groups WHERE group_key = ?", (group_key,))
    return _expand(db, row) if row else None


def decide(db: Database, group_key: int, *, keep: list[int], drop: list[int], reviewer: str,
           now: float) -> dict[str, Any]:
    """Решение по группе: какие лица оставить, какие убрать (можно оставить несколько)."""
    g = db.query_one("SELECT face_ids_json FROM face_dup_groups WHERE group_key = ?", (group_key,))
    if g is None:
        raise KeyError(f"нет группы {group_key}")
    members = set(json.loads(g["face_ids_json"]))
    unknown = (set(keep) | set(drop)) - members
    if unknown:
        raise ValueError(f"лица {sorted(unknown)} не из этой группы")
    if set(keep) & set(drop):
        raise ValueError("лицо не может быть и оставлено, и убрано")
    with db.transaction():
        n = _write(db, group_key, keep=keep, drop=drop, source="manual", reviewer=reviewer, now=now)
    return {"group_key": group_key, "decided": n}


def undo(db: Database, group_key: int, *, reviewer: str, now: float) -> dict[str, Any]:
    """Вернуть всю группу в очередь (в т.ч. откатить автоматическое скрытие)."""
    g = db.query_one("SELECT face_ids_json FROM face_dup_groups WHERE group_key = ?", (group_key,))
    if g is None:
        raise KeyError(f"нет группы {group_key}")
    with db.transaction():
        n = _write(db, group_key, keep=(), drop=(), undone=json.loads(g["face_ids_json"]),
                   source="manual", reviewer=reviewer, now=now)
    return {"group_key": group_key, "undone": n}


def split_people(db: Database, group_key: int, faces: list[int], *, reviewer: str, now: float) -> int:
    """«Здесь разные люди»: выбранные лица — не тот же человек, что остальные в группе."""
    g = db.query_one("SELECT face_ids_json FROM face_dup_groups WHERE group_key = ?", (group_key,))
    if g is None:
        raise KeyError(f"нет группы {group_key}")
    from .face_dups import _insert_decision
    from .review import move_faces

    chosen = set(faces)
    rest = set(json.loads(g["face_ids_json"])) - chosen
    if not chosen or not rest:
        raise ValueError("отметьте часть лиц группы (не все и не ни одного)")
    n = 0
    with db.transaction():
        for r in db.query_all("SELECT * FROM face_pairs"):
            a, b = int(r["face_a"]), int(r["face_b"])
            if (a in chosen and b in rest) or (b in chosen and a in rest):
                _insert_decision(db, int(r["pair_id"]), a, b, "not_same_person", "manual", reviewer, now)
        # ограничение — по паре «отмеченное ↔ лучшее из оставшихся» (не N×M строк)
        anchor = min(rest)
        for a in sorted(chosen):
            db.execute("INSERT INTO manual_face_constraints (face_a, face_b, kind, reviewer, created_at) "
                       "VALUES (?, ?, 'different_person', ?, ?)", (a, anchor, reviewer, now))
            n += 1
    move_faces(db, sorted(chosen), None, reviewer=reviewer, now=now)  # отмеченные — новый человек
    rebuild(db, now=now)
    return n


def _state(db: Database, faces: list[int]) -> dict[int, dict[str, Any]]:
    rows = db.query_all(
        f"SELECT face_id, decision, source, reviewer FROM face_dup_face_decisions WHERE superseded_by IS NULL "
        f"AND face_id IN ({','.join('?' * len(faces))})", faces)
    return {int(r["face_id"]): dict(r) for r in rows if r["decision"] != "undone"}


def _expand(db: Database, row: Any) -> dict[str, Any]:
    faces = json.loads(row["face_ids_json"])
    state = _state(db, faces)
    info = {int(r["face_id"]): dict(r) for r in db.query_all(
        f"SELECT f.face_id, f.image_id, f.sha256, q.total AS quality, q.inter_eye_px, fp.person_id "
        f"FROM faces f LEFT JOIN face_quality q ON q.face_id = f.face_id "
        f"LEFT JOIN face_person fp ON fp.face_id = f.face_id WHERE f.face_id IN ({','.join('?' * len(faces))})",
        faces)}
    edges = [dict(r) for r in db.query_all(
        f"SELECT face_a, face_b, kind, similarity, sims_json, phash_dist, clip_image_sim, models_agree "
        f"FROM face_pairs WHERE face_a IN ({','.join('?' * len(faces))}) "
        f"AND face_b IN ({','.join('?' * len(faces))}) ORDER BY similarity DESC", (*faces, *faces))]
    out = dict(row)
    out["faces"] = [{**info.get(f, {"face_id": f}), "decision": state.get(f, {}).get("decision"),
                     "source": state.get(f, {}).get("source")} for f in faces]
    out["persons"] = json.loads(row["persons_json"] or "[]")
    out["domains"] = json.loads(out.get("domains_json") or "[]")  # сайты снимков группы (scraper dups)
    out["edges"] = edges
    out["decided"] = all(f in state for f in faces)
    out["auto"] = any(s.get("source") == "auto" for s in state.values())
    return out


_DECIDED = ("(SELECT COUNT(*) FROM face_dup_face_decisions d WHERE d.group_key = g.group_key "
            "AND d.superseded_by IS NULL AND d.decision != 'undone')")
_AUTO = ("EXISTS (SELECT 1 FROM face_dup_face_decisions d WHERE d.group_key = g.group_key "
         "AND d.superseded_by IS NULL AND d.source = 'auto' AND d.decision != 'undone')")
_SECTION_SQL = {
    "manual": f"g.confident = 0 AND {_DECIDED} < g.size",
    "confident": f"g.confident = 1 AND {_DECIDED} < g.size",
    "auto": _AUTO,
    "decided": f"{_DECIDED} >= g.size AND NOT {_AUTO}",
}


def list_groups(db: Database, *, section: str = "manual", min_size: int = 2,
                after: Optional[list] = None, limit: int = 20,
                cross_domain: Optional[bool] = None) -> dict[str, Any]:
    """Группы раздела: keyset по (max_similarity ↓, group_key).

    ``cross_domain=True`` — только группы, чьи снимки найдены на нескольких сайтах.
    """
    if section not in SECTIONS:
        raise ValueError(f"раздел: {', '.join(SECTIONS)}")
    where = [_SECTION_SQL[section], "g.size >= ?"]
    params: list[Any] = [int(min_size)]
    if cross_domain is not None:
        where.append("g.cross_domain = ?")
        params.append(int(bool(cross_domain)))
    if after:
        where.append("(g.max_similarity < ? OR (g.max_similarity = ? AND g.group_key > ?))")
        params += [after[0], after[0], int(after[1])]
    rows = db.query_all(
        f"SELECT g.* FROM face_dup_groups g WHERE {' AND '.join(where)} "
        f"ORDER BY g.max_similarity DESC, g.group_key LIMIT ?", (*params, int(limit)))
    items = [_expand(db, r) for r in rows]
    nxt = [items[-1]["max_similarity"], items[-1]["group_key"]] if len(items) == limit else None
    return {"items": items, "next": nxt, "counts": counts(db)}


def counts(db: Database) -> dict[str, int]:
    out = {}
    for section, cond in _SECTION_SQL.items():
        row = db.query_one(f"SELECT COUNT(*) AS n FROM face_dup_groups g WHERE {cond}")
        out[section] = int(row["n"]) if row else 0
    row = db.query_one("SELECT COUNT(DISTINCT face_id) AS n FROM excluded_faces")
    out["excluded_faces"] = int(row["n"]) if row else 0
    return out
