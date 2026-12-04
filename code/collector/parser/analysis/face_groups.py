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


_GROUP_COLUMNS = ("group_key", "face_ids_json", "size", "persons_json", "max_similarity", "min_similarity",
                  "confident", "suggested_keep", "domains_json", "cross_domain")


def plan(db: Database, *, auto_remove: bool = False, one_per_person: bool = False
         ) -> tuple[list[dict[str, Any]], list[tuple[Optional[int], dict[str, Any]]], dict[str, int]]:
    """Группы и решения, которые записал бы ``rebuild``, — без записи.

    Общий расчёт для ``rebuild`` и проверки полноты (``groups_stale``): строки
    ``face_dup_groups`` (без ``computed_at``) и вызовы ``_write`` (ключ группы, аргументы).
    Решения разных групп касаются разных лиц, поэтому расчёт до записи даёт то же, что запись по ходу.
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
    auto = person_hidden = 0
    best = {int(r["person_id"]): int(r["best_face_id"]) for r in db.query_all(
        "SELECT person_id, best_face_id FROM persons WHERE best_face_id IS NOT NULL")}
    rows: list[dict[str, Any]] = []
    writes: list[tuple[Optional[int], dict[str, Any]]] = []
    to_best = _similarity_to_best(db, members, best)
    for person, items in members.items():
        if len(items) < 2:
            continue
        faces = [f for f, _ in sorted(items, key=lambda x: (-(x[1] if x[1] is not None else -1.0), x[0]))]
        edges = pairs.get(person, [])
        # сходство лиц с лучшим кадром человека (D-076: «сомнительные» — ближе к порогу); без векторов —
        # по парам, как раньше
        sims = list(to_best.get(person, {}).values()) or [float(e["similarity"] or 0) for e in edges] or [0.0]
        sims = [round(float(x), 4) for x in sims]
        # уверенно — когда все лица связаны «тот же снимок» и модели согласны
        linked = {int(e["face_a"]) for e in edges if int(e["confident"])} | \
                 {int(e["face_b"]) for e in edges if int(e["confident"])}
        confident = bool(edges) and all(int(e["confident"]) for e in edges) and linked >= set(faces)
        key = min(faces)
        sites = sorted({d for f in faces for d in domains.get(f, ())})
        rows.append({"group_key": key, "face_ids_json": json.dumps(faces), "size": len(faces),
                     "persons_json": json.dumps([person]), "max_similarity": max(sims), "min_similarity": min(sims),
                     "confident": int(confident), "suggested_keep": faces[0],
                     "domains_json": json.dumps(sites) if sites else None, "cross_domain": int(len(sites) > 1)})
        if auto_remove and confident and not _has_decisions(db, faces):
            writes.append((key, {"keep": [faces[0]], "drop": faces[1:], "source": "auto", "reviewer": "pipeline"}))
            auto += 1
        elif one_per_person:
            spec = _one_per_person(db, faces, best.get(person))
            if spec is not None:
                writes.append((key, spec))
                person_hidden += len(spec["drop"])
    # лица, ушедшие из групп (перекластеризация, удалённые): их решение «один человек» снять
    current = {f for items in members.values() if len(items) >= 2 for f, _ in items}
    for r in db.query_all(
            "SELECT id, face_id FROM face_dup_face_decisions WHERE superseded_by IS NULL AND decision = 'drop' "
            "AND reviewer = ?", (PERSON_RULE,)):
        if int(r["face_id"]) not in current:
            writes.append((None, {"keep": [], "drop": [], "undone": [int(r["face_id"])], "source": "auto",
                                  "reviewer": PERSON_RULE}))
    return rows, writes, {"groups": len(rows), "auto_removed_groups": auto, "person_hidden": person_hidden}


def _similarity_to_best(db: Database, members: dict[int, list[tuple[int, Optional[float]]]],
                        best: dict[int, int]) -> dict[int, dict[int, float]]:
    """Персона → {лицо: косинус с лучшим кадром} по вектору модели личности (кроме самого лучшего)."""
    import numpy as np

    from .cluster import primary_model
    from .embedders import from_blob

    groups = {p: [f for f, _ in items] for p, items in members.items() if len(items) >= 2}
    if not groups:
        return {}
    model = primary_model(db)
    wanted = sorted({f for faces in groups.values() for f in faces})
    vec: dict[int, Any] = {}
    for start in range(0, len(wanted), 900):
        chunk = wanted[start:start + 900]
        for r in db.query_all(
                f"SELECT face_id, vector, dim FROM face_embeddings WHERE model_name = ? "
                f"AND face_id IN ({','.join('?' * len(chunk))}) ORDER BY computed_at", (model, *chunk)):
            v = from_blob(r["vector"], r["dim"])
            if v is not None and float(np.linalg.norm(v)) > 0:
                vec[int(r["face_id"])] = v / float(np.linalg.norm(v))
    out: dict[int, dict[int, float]] = {}
    for person, faces in groups.items():
        anchor = best.get(person)
        if anchor not in vec:
            anchor = next((f for f in faces if f in vec), None)
        if anchor is None:
            continue
        out[person] = {f: float(vec[f] @ vec[anchor]) for f in faces if f != anchor and f in vec}
    return out


def rebuild(db: Database, *, now: float, auto_remove: bool = False, one_per_person: bool = False) -> dict[str, int]:
    """Пересобрать группы из персон. Ручные решения по лицам не трогаются.

    ``one_per_person`` (D-064): у каждого человека в наборе остаётся одно лицо — лучший кадр
    (``persons.best_face_id``), остальные его снимки (другие сайты, ракурсы) скрываются сами
    (решение ``drop``, source auto, reviewer ``auto:person``; откат — как у любого автоматического).
    Группу, где человек уже решал сам, правило не трогает, кроме новых лиц без решения: они
    скрываются, если оставленное человеком лицо уже есть.
    """
    with db.transaction():
        rows, writes, stats = plan(db, auto_remove=auto_remove, one_per_person=one_per_person)
        db.execute("DELETE FROM face_dup_groups")
        for row in rows:
            db.execute(
                f"INSERT INTO face_dup_groups ({', '.join(_GROUP_COLUMNS)}, computed_at) "
                f"VALUES ({', '.join('?' * len(_GROUP_COLUMNS))}, ?)",
                (*(row[c] for c in _GROUP_COLUMNS), now))
        for key, spec in writes:
            _write(db, key, now=now, **spec)
    return stats


def groups_stale(db: Database, *, auto_remove: bool = False, one_per_person: bool = False) -> int:
    """Сколько групп (и решений «один человек — одно лицо») поменял бы ``rebuild`` (проверка полноты)."""
    rows, writes, _ = plan(db, auto_remove=auto_remove, one_per_person=one_per_person)
    stored = {int(r["group_key"]): tuple(r[c] for c in _GROUP_COLUMNS)
              for r in db.query_all(f"SELECT {', '.join(_GROUP_COLUMNS)} FROM face_dup_groups")}
    wanted = {int(r["group_key"]): tuple(r[c] for c in _GROUP_COLUMNS) for r in rows}
    changed = {k for k in wanted.keys() | stored.keys() if wanted.get(k) != stored.get(k)}
    return len(changed) + len(writes)


def problems(db: Database, data_dir: Optional[str] = None) -> list[dict[str, Any]]:
    """Группы «Дубли лиц», где не видно лучшего кадра (инвариант D-078): у каждой группы — один человек,
    не меньше двух его кадров, лучший кадр — из группы, не скрыт, его снимок в анализе (не склеенная
    копия, не удалён) и файл на месте (``data_dir``). Пусто — всё в порядке."""
    import os

    out: list[dict[str, Any]] = []
    hidden = {int(r["face_id"]) for r in db.query_all("SELECT DISTINCT face_id FROM excluded_faces")}
    for g in db.query_all("SELECT group_key, face_ids_json, persons_json FROM face_dup_groups"):
        key, faces = int(g["group_key"]), [int(f) for f in json.loads(g["face_ids_json"])]
        persons = json.loads(g["persons_json"] or "[]")

        def bad(what: str, face: Optional[int] = None, key: int = key) -> None:
            out.append({"group_key": key, "problem": what, "face_id": face})

        if len(persons) != 1:
            bad("в группе не один человек")
            continue
        members = {int(r["face_id"]) for r in db.query_all("SELECT face_id FROM face_person WHERE person_id = ?",
                                                           (persons[0],))}
        if len(faces) < 2:
            bad("в группе меньше двух кадров")
        gone = [f for f in faces if f not in members]
        if gone:
            bad("кадры ушли из человека", gone[0])
        row = db.query_one("SELECT best_face_id FROM persons WHERE person_id = ?", (persons[0],))
        best = int(row["best_face_id"]) if row is not None and row["best_face_id"] is not None else None
        if best is None:
            bad("у человека нет лучшего кадра")
            continue
        if best not in faces:
            bad("лучший кадр не из группы", best)
        if best in hidden:
            bad("лучший кадр скрыт", best)
        img = db.query_one("SELECT a.status, a.reject_reason, a.path FROM faces f JOIN analysis_images a "
                           "ON a.sha256 = f.sha256 WHERE f.face_id = ?", (best,))
        if img is None:
            bad("лучшего кадра нет в базе", best)
        elif img["status"] == "rejected":
            bad(f"снимок лучшего кадра отбракован ({img['reject_reason']})", best)
        elif data_dir and not os.path.isfile(os.path.join(data_dir, img["path"] or "")):
            bad("файла снимка лучшего кадра нет", best)
    return out


def _one_per_person(db: Database, faces: list[int], best: Optional[int]) -> Optional[dict[str, Any]]:
    """Оставить лучшее лицо человека, остальные скрыть (только то, что ещё не так) → аргументы ``_write`` или None."""
    current = {int(r["face_id"]): r for r in db.query_all(
        f"SELECT face_id, decision, source, reviewer FROM face_dup_face_decisions WHERE superseded_by IS NULL "
        f"AND face_id IN ({','.join('?' * len(faces))})", faces)}
    manual = {f: r["decision"] for f, r in current.items() if r["source"] == "manual" and r["decision"] != "undone"}
    if manual:
        # человек решал сам: его решения неприкосновенны; новые лица без решения — скрыть, если
        # оставленное человеком лицо есть (иначе тот же человек появился бы снова)
        if "keep" not in manual.values():
            return None
        fresh = [f for f in faces if f not in current]
        return {"keep": [], "drop": fresh, "source": "auto", "reviewer": PERSON_RULE} if fresh else None
    if best is None or best not in faces:
        return None
    drop = [f for f in faces if f != best and (current.get(f) is None or current[f]["decision"] != "drop")]
    keep = [] if current.get(best) is not None and current[best]["decision"] == "keep" else [best]
    if current.get(best) is None:
        keep = []  # лучшее лицо без решения — и так видно
    if drop or keep:
        return {"keep": keep, "drop": drop, "source": "auto", "reviewer": PERSON_RULE}
    return None


def _face_domains(db: Database) -> dict[int, list[str]]:
    """Сайты снимка каждого лица (из ``scraper dups``: image_dup_clusters). Нет — пусто."""
    out: dict[int, list[str]] = {}
    for r in db.query_all(
        "SELECT fp.face_id, c.own_domains_json FROM face_person fp JOIN faces f ON f.face_id = fp.face_id "
        "JOIN image_dup_clusters c ON c.sha256 = f.sha256 WHERE c.own_domains_json IS NOT NULL"
    ):
        out[int(r["face_id"])] = json.loads(r["own_domains_json"] or "[]")
    return out


# пара персон, о лицах которых человек сказал «разные люди» (manual_face_constraints)
_NOT_APART = """NOT EXISTS (
    SELECT 1 FROM manual_face_constraints c
      JOIN face_person x ON x.face_id = c.face_a JOIN face_person y ON y.face_id = c.face_b
     WHERE c.superseded_by IS NULL AND c.kind = 'different_person'
       AND ((x.person_id = p.person_a AND y.person_id = p.person_b)
         OR (x.person_id = p.person_b AND y.person_id = p.person_a)))"""


def manual_decisions_fingerprint(db: Database) -> str:
    """Отпечаток ручных решений о лицах и людях и их итога в персонах (для пересчёта «Критериев годных»).

    Меняется, когда меняется что-то из: решения по лицам и парам дублей («Сделать лучшим», скрыть /
    оставить, отмена), ручной лучший кадр, перенос / объединение, «один человек» / «разные люди», и сам
    итог — состав персон, лучшие кадры, скрытые лица (число скрытых при «Сделать лучшим» не меняется,
    меняется — какое лицо скрыто). Таблицы нет (старая база) — её часть пропускается."""
    import hashlib

    parts = []
    for sql in (
        "SELECT COUNT(*) AS a, MAX(id) AS b, MAX(created_at) AS c FROM face_dup_face_decisions",
        "SELECT COUNT(*) AS a, MAX(id) AS b, MAX(created_at) AS c FROM face_dup_decisions",
        "SELECT COUNT(*) AS a, MAX(id) AS b, SUM(face_id) AS c FROM manual_best_face WHERE superseded_by IS NULL",
        "SELECT COUNT(*) AS a, MAX(id) AS b, SUM(face_id * 7 + person_id) AS c FROM manual_person_assignments "
        "WHERE superseded_by IS NULL",
        "SELECT COUNT(*) AS a, MAX(id) AS b, SUM(face_a * 3 + face_b) AS c FROM manual_face_constraints "
        "WHERE superseded_by IS NULL",
        "SELECT COUNT(*) AS a, SUM(face_id * person_id) AS b, SUM(is_best * face_id) AS c FROM face_person",
        "SELECT COUNT(*) AS a, SUM(person_id * COALESCE(best_face_id, 0)) AS b FROM persons",
        "SELECT COUNT(*) AS a, SUM(face_id) AS b, SUM(face_id * face_id % 1000003) AS c FROM excluded_faces",
    ):
        try:
            row = db.query_one(sql)
            parts.append("|".join(str(row[k]) for k in row.keys()) if row is not None else "-")
        except Exception:  # noqa: BLE001 — таблицы нет в старой базе
            parts.append("-")
    return hashlib.sha256("#".join(parts).encode()).hexdigest()[:12]


def merge_candidates(db: Database, *, after: Optional[list] = None, limit: int = 20) -> dict[str, Any]:
    """«Возможно один человек»: пары персон, чьи лица похожи (кластер мог разбить человека).

    По паре персон — одна строка (самая похожая пара лиц), пока человек не решил.

    Вид пары (``kind``) — снимок на момент поиска: пара «одна персона» (same_person / near_identical),
    чьи лица потом разошлись по разным персонам (разделение, перекластеризация), — тоже вопрос «один ли
    это человек». Персоны, о лицах которых человек уже сказал «разные люди», не предлагаются.
    """
    where = ["p.kind IN ('maybe_same', 'same_person', 'near_identical')",
             "(d.decision IS NULL OR d.decision = 'undone')",
             "p.person_a IS NOT NULL", "p.person_b IS NOT NULL", "p.person_a != p.person_b",
             _NOT_APART]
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
             WHERE {' AND '.join(where[:6])}
        ), best AS (SELECT * FROM ranked WHERE rn = 1)
        SELECT p.* FROM best JOIN v_face_pairs p ON p.pair_id = best.pair_id
         {('WHERE ' + where[6]) if len(where) > 6 else ''}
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
    from .history import append_current

    n = 0
    for decision, faces in (("keep", keep), ("drop", drop), ("undone", undone)):
        for face_id in faces:
            append_current(db, "face_dup_face_decisions", {"face_id": int(face_id)},
                           {"group_key": group_key, "decision": decision, "source": source, "reviewer": reviewer,
                            "created_at": now})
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


# --- «Дубли лиц» (D-076): люди, склеенные автоматически, — только посмотреть и при желании поправить ---

PEOPLE_SORTS = {
    # сначала сомнительные: наименьшее сходство лица группы с лучшим кадром — ближе всего к порогу
    "doubt": "g.min_similarity ASC, g.group_key",
    "size": "g.size DESC, g.group_key",  # больше фото — сначала (по умолчанию в «Дублях лиц», D-083)
    "size_asc": "g.size ASC, g.group_key",
    "new": "newest DESC, g.group_key",
}
_NEWEST = ("MAX((SELECT COALESCE(MAX(f.created_at), 0) FROM faces f WHERE f.face_id IN "
           "(SELECT value FROM json_each(g.face_ids_json))), (SELECT COALESCE(MAX(d.created_at), 0) FROM "
           "face_dup_face_decisions d WHERE d.group_key = g.group_key))")


def people_groups(db: Database, *, since: Optional[float] = None, sort: str = "doubt", after: Optional[list] = None,
                  limit: int = 12) -> dict[str, Any]:
    """Группы «один человек»: лучший кадр (выбран сам) и скрытые кадры, балл и его разбивка, причина.

    ``since`` — только группы, где с этого времени появилось лицо или решение. Страницы — смещением
    (``after`` = [смещение])."""
    if sort not in PEOPLE_SORTS:
        raise ValueError(f"сортировка: {', '.join(PEOPLE_SORTS)}")
    where, params = ["1 = 1"], []
    if since is not None:
        where.append(f"{_NEWEST} >= ?")
        params.append(float(since))
    offset = int(after[0]) if after else 0
    rows = db.query_all(
        f"SELECT g.*, {_NEWEST} AS newest FROM face_dup_groups g WHERE {' AND '.join(where)} "
        f"ORDER BY {PEOPLE_SORTS[sort]} LIMIT ? OFFSET ?", (*params, int(limit), offset))
    items = [_people_item(db, r) for r in rows]
    total = db.query_one(f"SELECT COUNT(*) AS n FROM face_dup_groups g WHERE {' AND '.join(where)}", params)
    nxt = [offset + len(items)] if len(items) == limit else None
    return {"items": items, "next": nxt, "total": int(total["n"]) if total else 0,
            "counts": people_counts(db, since)}


def people_counts(db: Database, since: Optional[float] = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    row = db.query_one("SELECT COUNT(*) AS n, COALESCE(SUM(size), 0) AS faces FROM face_dup_groups")
    out["groups"], out["faces"] = (int(row["n"]), int(row["faces"])) if row else (0, 0)
    row = db.query_one("SELECT COUNT(DISTINCT face_id) AS n FROM excluded_faces")
    out["hidden"] = int(row["n"]) if row else 0
    if since is not None:
        row = db.query_one("SELECT COUNT(DISTINCT face_id) AS n FROM face_dup_face_decisions WHERE superseded_by IS NULL "
                           "AND decision = 'drop' AND created_at >= ?", (float(since),))
        out["hidden_today"] = int(row["n"]) if row else 0
    try:
        from .photo_dups import summary as photo_summary

        out["photos"] = photo_summary(db, since=since)
    except Exception:  # noqa: BLE001 — база до миграции 025
        out["photos"] = None
    return out


def _people_item(db: Database, row: Any) -> dict[str, Any]:
    from .cluster import Member, best_score, visibility_attrs
    from .face_height import size_sql
    from .face_score import explain, visibility_value

    faces = json.loads(row["face_ids_json"])
    person = json.loads(row["persons_json"] or "[]")
    pid = person[0] if person else None
    if pid is not None:
        # группа записана прошлым rebuild: лица, ушедшие с тех пор из человека (мелкие, удалённые,
        # склеенные копии), не показываются — пересоберёт следующий проход (D-078)
        current = {int(r["face_id"]) for r in db.query_all("SELECT face_id FROM face_person WHERE person_id = ?",
                                                           (pid,))}
        faces = [f for f in faces if f in current] or faces
    marks = ",".join("?" * len(faces))
    best = db.query_one("SELECT best_face_id FROM persons WHERE person_id = ?", (pid,)) if pid is not None else None
    best_id = int(best["best_face_id"]) if best and best["best_face_id"] is not None else None
    manual_best = db.query_one("SELECT face_id FROM manual_best_face WHERE person_id = ? AND superseded_by IS NULL",
                               (pid,)) if pid is not None else None
    info = {int(r["face_id"]): dict(r) for r in db.query_all(
        f"SELECT f.face_id, f.sha256, f.image_id, {size_sql('f')} AS h, f.face_height_src, f.reject_reason, "
        f"f.created_at, q.total, q.inter_eye_px, "
        f"q.sharpness, q.occlusion_score, fq.value_num AS face_quality, d.cone, d.roll "
        f"FROM faces f LEFT JOIN face_quality q ON q.face_id = f.face_id "
        f"LEFT JOIN face_attribute_ensemble fq ON fq.face_id = f.face_id AND fq.attribute = 'face_quality' "
        f"LEFT JOIN face_pose_decision d ON d.face_id = f.face_id WHERE f.face_id IN ({marks})", faces)}
    vis = visibility_attrs(db, faces)
    state = {int(r["face_id"]): dict(r) for r in db.query_all(
        f"SELECT face_id, decision, source, reviewer, created_at FROM face_dup_face_decisions "
        f"WHERE superseded_by IS NULL AND face_id IN ({marks})", faces)}
    hidden = {int(r["face_id"]) for r in db.query_all(
        f"SELECT DISTINCT face_id FROM excluded_faces WHERE face_id IN ({marks})", faces)}
    key = pid if pid is not None else -1
    sims = _similarity_to_best(db, {key: [(f, None) for f in faces]}, {key: best_id} if best_id is not None else {})
    sims = sims.get(key, {})
    out_faces = []
    for f in faces:
        r = info.get(f, {"face_id": f})
        visibility, source = visibility_value(vis.get(f, {}), r.get("occlusion_score"))
        m = Member(f, r.get("total"), r.get("reject_reason"), r.get("inter_eye_px"), r.get("face_quality"),
                   r.get("cone"), r.get("roll"), face_h=r.get("h"), sharpness=r.get("sharpness"),
                   visibility=visibility)
        score, _parts = best_score(m)
        st = state.get(f) or {}
        sim = sims.get(f)
        if f == best_id:
            why = "лучший кадр (выбран вручную)" if manual_best and int(manual_best["face_id"]) == f else "лучший кадр"
        elif sim is not None:
            why = f"тот же человек, сходство {sim:.2f} с лучшим кадром"
        else:
            why = "тот же человек"
        out_faces.append({
            "face_id": f, "image_id": r.get("image_id"), "sha256": r.get("sha256"), "is_best": f == best_id,
            "hidden": f in hidden, "decision": st.get("decision"), "source": st.get("source"),
            "auto": st.get("source") == "auto",
            "score": round(score, 3), "explain": explain(m.shot()), "visibility_source": source,
            "similarity": None if sim is None else round(sim, 3), "reason": why,
            "reject_reason": r.get("reject_reason"), "created_at": r.get("created_at")})
    out_faces.sort(key=lambda x: (not x["is_best"], -x["score"], x["face_id"]))
    shown = next((f for f in out_faces if f["is_best"] and not f["hidden"]), None)
    return {"group_key": int(row["group_key"]), "person_id": pid, "size": len(out_faces), "best_face_id": best_id,
            "manual_best": manual_best is not None, "min_similarity": row["min_similarity"],
            "domains": json.loads(row["domains_json"] or "[]"), "faces": out_faces,
            # лучший кадр виден (не скрыт и есть в группе); нет — пересчитает следующий проход
            "best_visible": shown is not None,
            # годных кадров у человека нет: лучший — наименее плохой из отбракованных (cluster.select_best)
            "no_good": all(f["reject_reason"] for f in out_faces)}


def make_best(db: Database, group_key: int, face_id: int, *, reviewer: str, now: float, auto_remove: bool,
              one_per_person: bool) -> dict[str, Any]:
    """«Сделать лучшим»: ручной лучший кадр человека; остальные его кадры скрываются, как у правила."""
    from .review import set_best_face

    g = db.query_one("SELECT face_ids_json, persons_json FROM face_dup_groups WHERE group_key = ?", (group_key,))
    if g is None or int(face_id) not in json.loads(g["face_ids_json"]):
        raise KeyError("лицо не из этой группы")
    person = json.loads(g["persons_json"] or "[]")
    if not person:
        raise ValueError("у группы нет человека")
    set_best_face(db, int(person[0]), int(face_id), reviewer=reviewer, now=now)
    # выбранное лицо — «выгружать» (решение человека); прежний лучший скроет правило «одно лицо»
    with db.transaction():
        _write(db, group_key, keep=[int(face_id)], drop=[], source="manual", reviewer=reviewer, now=now)
    rebuild(db, now=now, auto_remove=auto_remove, one_per_person=one_per_person)
    return {"group_key": group_key, "best_face_id": int(face_id)}


def not_same_person(db: Database, group_key: int, face_ids: list[int], *, reviewer: str, now: float,
                    auto_remove: bool, one_per_person: bool) -> dict[str, Any]:
    """«Это другой человек»: лица — в нового человека; они снова видны, у группы — свой лучший кадр."""
    from .cluster import update_best_shots

    n = split_people(db, group_key, face_ids, reviewer=reviewer, now=now)
    update_best_shots(db, now)
    rebuild(db, now=now, auto_remove=auto_remove, one_per_person=one_per_person)
    return {"group_key": group_key, "constraints": n}
