"""Дубли лиц: один человек на нескольких фото — найти пары, оценить, решить.

Масштаб: пары не «все со всеми» (N² на сотнях тысяч лиц невозможно). Для каждого
нового лица берутся ``k`` ближайших соседей по основному эмбеддингу (FAISS:
точный поиск до 50 тыс. лиц, HNSW — дальше; без FAISS — numpy блоками), и
только с похожестью не ниже ``face_dup_min_similarity``. Обработанные лица
помечаются в ``face_pair_progress`` — следующий запуск сравнивает только новые
(со всеми). Два лица одного снимка — разные люди, пару не заводим.

Метрики пары: косинус каждого эмбеддера (SFace/ArcFace/FaceNet) и их согласие,
dHash-расстояние картинок и косинус CLIP-эмбеддингов картинок (тот же снимок,
пересжатие, кроп), качество обоих лиц. Вид пары:

* ``near_identical`` — тот же снимок (dHash ≤ порога или CLIP картинок ≥ порога);
* ``same_person`` — одна персона, разные снимки;
* ``maybe_same`` — разные персоны, но лица похожи (кластер мог разбить человека).

Уверенный дубль (``confident``): тот же снимок и все эмбеддеры «тот же человек».
По умолчанию (``face_dup_auto_remove``) худший из уверенных скрывается сам — решение с
``source = auto``, откатывается одной кнопкой; остальные пары («возможно один человек»)
— по желанию на странице «Дубли лиц». Файлы не удаляются никогда.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..db.connection import Database
from . import identity, knn
from .embedders import from_blob

DECISIONS = ("keep_a", "keep_b", "keep_both", "drop_both", "not_same_person", "undone")


@dataclass
class PairSettings:
    k: int = 8
    min_similarity: float = 0.30  # основной эмбеддер (SFace): чуть ниже порога «тот же»
    near_identical_phash: int = 8  # dHash 64 бита
    near_identical_clip: float = 0.96
    auto_remove: bool = False


def _hamming(a: Optional[str], b: Optional[str]) -> Optional[int]:
    if not a or not b:
        return None
    try:
        return bin(int(a, 16) ^ int(b, 16)).count("1")
    except ValueError:
        return None


def _model_vectors(db: Database, model: str, face_ids: Sequence[int]) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for start in range(0, len(face_ids), 900):
        chunk = list(face_ids[start:start + 900])
        rows = db.query_all(
            f"SELECT face_id, vector, dim FROM face_embeddings WHERE model_name = ? AND face_id IN "
            f"({','.join('?' * len(chunk))})", (model, *chunk))
        for r in rows:
            vec = from_blob(r["vector"], r["dim"])
            if vec is not None:
                out[int(r["face_id"])] = vec
    return out


def update_pairs(db: Database, settings: Optional[PairSettings] = None, *, now: float,
                 primary: str = "sface", log: Callable[[str], None] = print) -> dict[str, int]:
    """Найти пары для лиц, которые ещё не сравнивались. Вернуть счётчики."""
    s = settings or PairSettings()
    from .cluster import PRIMARY_VECTOR_COLS, PRIMARY_VECTOR_JOIN, primary_model

    primary = primary_model(db, primary)  # векторы модели личности — в face_embeddings (D-067)
    rows = db.query_all(
        f"""
        SELECT f.face_id, f.sha256, {PRIMARY_VECTOR_COLS}, ? AS embedder,
               fp.person_id, q.total AS quality, q.inter_eye_px, ai.phash
          FROM faces f
          {PRIMARY_VECTOR_JOIN}
          JOIN face_person fp ON fp.face_id = f.face_id
          LEFT JOIN face_quality q ON q.face_id = f.face_id
          LEFT JOIN analysis_images ai ON ai.sha256 = f.sha256
         ORDER BY f.face_id
        """,
        (primary, primary),
    )
    faces = [r for r in rows if from_blob(r["embedding"], r["embedding_dim"]) is not None]
    if len(faces) < 2:
        return {"faces": len(faces), "new_faces": 0, "pairs": 0, "auto_removed": 0}
    dims = {int(r["embedding_dim"]) for r in faces}
    if len(dims) > 1:  # смена основной модели посреди датасета — сравниваем только своё
        common = max(dims, key=lambda d: sum(1 for r in faces if int(r["embedding_dim"]) == d))
        faces = [r for r in faces if int(r["embedding_dim"]) == common]
    # сравнённым лицо считается только векторами нынешней модели личности: после смены модели
    # (SFace → ArcFace, D-064) лица, искавшиеся прежней, ищутся заново (ревью 2026-12-04: 251 лицо)
    done = {int(r["face_id"]) for r in db.query_all(
        "SELECT face_id FROM face_pair_progress WHERE model_name = ?", (primary,))}
    new_pos = [i for i, r in enumerate(faces) if int(r["face_id"]) not in done]
    if not new_pos:
        return {"faces": len(faces), "new_faces": 0, "pairs": 0, "auto_removed": 0}
    vectors = np.vstack([from_blob(r["embedding"], r["embedding_dim"]) for r in faces])
    sims, idxs = knn.search(vectors, vectors[new_pos], s.k + 1)
    candidates: set[tuple[int, int]] = set()
    for row_i, pos in enumerate(new_pos):
        for sim, j in zip(sims[row_i], idxs[row_i], strict=True):
            if j < 0 or j == pos or sim < s.min_similarity:
                continue
            if faces[pos]["sha256"] == faces[j]["sha256"]:
                continue  # два лица одного снимка — разные люди
            a, b = sorted((pos, int(j)), key=lambda p: int(faces[p]["face_id"]))
            candidates.add((a, b))
    face_ids = [int(faces[p]["face_id"]) for pair in candidates for p in pair]
    other_models = [m["model_name"] for m in db.query_all(
        "SELECT DISTINCT model_name FROM face_embeddings")]
    per_model = {m: _model_vectors(db, m, sorted(set(face_ids))) for m in other_models}
    clip = _clip_vectors(db, {faces[p]["sha256"] for pair in candidates for p in pair})
    created = auto = 0
    with db.transaction():
        for a, b in sorted(candidates):
            fa, fb = faces[a], faces[b]
            pair = _measure(fa, fb, vectors[a], vectors[b], primary, per_model, clip, s)
            cursor = db.execute(
                """
                INSERT INTO face_pairs (face_a, face_b, kind, similarity,
                    sims_json, models_agree, phash_dist, clip_image_sim, quality_a, quality_b,
                    suggestion, confidence, confident, computed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(face_a, face_b) DO UPDATE SET
                    kind = excluded.kind, similarity = excluded.similarity,
                    sims_json = excluded.sims_json, models_agree = excluded.models_agree,
                    phash_dist = excluded.phash_dist, clip_image_sim = excluded.clip_image_sim,
                    quality_a = excluded.quality_a, quality_b = excluded.quality_b,
                    suggestion = excluded.suggestion, confidence = excluded.confidence,
                    confident = excluded.confident, computed_at = excluded.computed_at
                """,
                (int(fa["face_id"]), int(fb["face_id"]),
                 pair["kind"], pair["similarity"], json.dumps(pair["sims"]), int(pair["agree"]),
                 pair["phash"], pair["clip"], fa["quality"], fb["quality"], pair["suggestion"],
                 pair["confidence"], int(pair["confident"]), now),
            )
            created += 1
            if s.auto_remove and pair["confident"] and pair["suggestion"] in ("keep_a", "keep_b"):
                pair_id = cursor.lastrowid or db.query_one(
                    "SELECT pair_id FROM face_pairs WHERE face_a = ? AND face_b = ?",
                    (int(fa["face_id"]), int(fb["face_id"])))["pair_id"]
                if current_decision(db, int(pair_id)) is None:
                    _insert_decision(db, int(pair_id), int(fa["face_id"]), int(fb["face_id"]),
                                     pair["suggestion"], "auto", "pipeline", now)
                    auto += 1
        for pos in new_pos:
            db.execute(
                "INSERT INTO face_pair_progress (face_id, model_name, computed_at) VALUES (?, ?, ?) "
                "ON CONFLICT(face_id) DO UPDATE SET model_name = excluded.model_name, "
                "computed_at = excluded.computed_at",
                (int(faces[pos]["face_id"]), primary, now),
            )
    log(f"[*] дубли лиц: новых лиц {len(new_pos)}, пар {created}, скрыто автоматически {auto}")
    return {"faces": len(faces), "new_faces": len(new_pos), "pairs": created, "auto_removed": auto}


def pair_search_backlog(db: Database, primary: str = "sface") -> int:
    """Сколько лиц ``update_pairs`` взял бы как новые (проверка полноты, без загрузки векторов).

    Те же правила: лица персон с вектором модели личности, сравниваются векторы одной (самой
    частой) размерности, меньше двух таких лиц — сравнивать не с кем.
    """
    from .cluster import PRIMARY_VECTOR_JOIN, primary_model

    primary = primary_model(db, primary)
    rows = db.query_all(
        f"""
        SELECT pe.dim AS dim, (f.face_id IN (SELECT face_id FROM face_pair_progress WHERE model_name = pe.model_name))
               AS done, COUNT(*) AS n
          FROM faces f
          {PRIMARY_VECTOR_JOIN}
          JOIN face_person fp ON fp.face_id = f.face_id
         WHERE pe.vector IS NOT NULL AND length(pe.vector) > 0
         GROUP BY pe.dim, done
        """,
        (primary,),
    )
    by_dim: dict[int, dict[int, int]] = {}
    for r in rows:
        by_dim.setdefault(int(r["dim"]), {})[int(r["done"])] = int(r["n"])
    if not by_dim or sum(sum(v.values()) for v in by_dim.values()) < 2:
        return 0
    common = max(by_dim, key=lambda d: sum(by_dim[d].values()))
    return by_dim[common].get(0, 0)


def _clip_vectors(db: Database, shas: set[str]) -> dict[tuple[str, str], np.ndarray]:
    out: dict[tuple[str, str], np.ndarray] = {}
    shas_list = sorted(shas)
    for start in range(0, len(shas_list), 900):
        chunk = shas_list[start:start + 900]
        rows = db.query_all(
            f"SELECT sha256, model_name, vector, dim FROM image_embeddings WHERE sha256 IN "
            f"({','.join('?' * len(chunk))})", chunk)
        for r in rows:
            vec = from_blob(r["vector"], r["dim"])
            if vec is not None:
                out[(r["sha256"], r["model_name"])] = vec
    return out


def _measure(fa: Any, fb: Any, va: np.ndarray, vb: np.ndarray, primary: str,
             per_model: dict[str, dict[int, np.ndarray]], clip: dict[tuple[str, str], np.ndarray],
             s: PairSettings, *, same_shot_hint: bool = False) -> dict[str, Any]:
    """Метрики пары. ``same_shot_hint`` — снимки уже признаны одним (кластер картинок
    ``scraper dups``: dHash/CLIP/точная копия), даже если у самих картинок нет хэша."""
    ida, idb = int(fa["face_id"]), int(fb["face_id"])
    sims = {fa["embedder"] or primary: float(va @ vb)}
    for model, vecs in per_model.items():
        if ida in vecs and idb in vecs and vecs[ida].size == vecs[idb].size:
            sims[model] = float(vecs[ida] @ vecs[idb])
    limits = identity.thresholds()  # по LFW (configs/identity_thresholds.yaml), иначе прежние
    verdicts = [sim >= limits.get(m, identity.FALLBACK) for m, sim in sims.items()]
    agree = all(verdicts)
    phash = _hamming(fa["phash"], fb["phash"])
    clip_sims = [float(clip[(fa["sha256"], m)] @ clip[(fb["sha256"], m)])
                 for (sha, m) in list(clip) if sha == fa["sha256"] and (fb["sha256"], m) in clip]
    clip_sim = max(clip_sims) if clip_sims else None
    same_shot = same_shot_hint or (phash is not None and phash <= s.near_identical_phash) or (
        clip_sim is not None and clip_sim >= s.near_identical_clip)
    same_person = fa["person_id"] == fb["person_id"]
    kind = "near_identical" if same_shot and (same_person or agree) else (
        "same_person" if same_person else "maybe_same")
    qa, qb = fa["quality"], fb["quality"]
    if qa is None or qb is None:
        suggestion = "keep_both"
    elif abs(qa - qb) < 0.02:
        ea, eb = fa["inter_eye_px"] or 0, fb["inter_eye_px"] or 0
        suggestion = "keep_a" if ea >= eb else "keep_b"
    else:
        suggestion = "keep_a" if qa > qb else "keep_b"
    if kind == "maybe_same":
        suggestion = "keep_both"  # сначала решить, один ли это человек
    similarity = float(np.mean(list(sims.values())))
    confident = kind == "near_identical" and agree and suggestion != "keep_both"
    confidence = min(1.0, 0.5 + 0.5 * sum(verdicts) / max(1, len(verdicts))) * (1.0 if same_shot else 0.8)
    return {"kind": kind, "sims": {m: round(v, 4) for m, v in sims.items()}, "agree": agree,
            "phash": phash, "clip": None if clip_sim is None else round(clip_sim, 4),
            "similarity": round(similarity, 4), "suggestion": suggestion,
            "confidence": round(confidence, 3), "confident": confident}


# --- решения -------------------------------------------------------------------------


def current_decision(db: Database, pair_id: int) -> Optional[Any]:
    return db.query_one(
        "SELECT * FROM face_dup_decisions WHERE pair_id = ? AND superseded_by IS NULL", (pair_id,))


def _insert_decision(db: Database, pair_id: int, face_a: int, face_b: int, decision: str,
                     source: str, reviewer: Optional[str], now: float) -> int:
    from .history import append_current

    new_id, _ = append_current(db, "face_dup_decisions", {"pair_id": pair_id},
                               {"face_a": face_a, "face_b": face_b, "decision": decision, "source": source,
                                "reviewer": reviewer, "created_at": now})
    return new_id


def decide(db: Database, pair_id: int, decision: str, *, reviewer: str, now: float) -> dict[str, Any]:
    """Решение человека по паре. ``undone`` — вернуть пару в очередь (история сохраняется).

    ``not_same_person`` — ещё и жёсткое ограничение для кластеризации.
    """
    if decision not in DECISIONS:
        raise ValueError(f"решение {decision!r}: допустимо {', '.join(DECISIONS)}")
    pair = db.query_one("SELECT * FROM face_pairs WHERE pair_id = ?", (pair_id,))
    if pair is None:
        raise KeyError(f"нет пары {pair_id}")
    with db.transaction():
        previous = current_decision(db, pair_id)
        decision_id = _insert_decision(db, pair_id, int(pair["face_a"]), int(pair["face_b"]),
                                       decision, "manual", reviewer, now)
        if previous is not None and previous["decision"] == "not_same_person" and decision != "not_same_person":
            # решение «разные люди» отменено / заменено — снять и ограничение для кластеризации
            db.execute("UPDATE manual_face_constraints SET superseded_by = id WHERE superseded_by IS NULL "
                       "AND kind = 'different_person' AND ((face_a = ? AND face_b = ?) OR (face_a = ? AND face_b = ?))",
                       (int(pair["face_a"]), int(pair["face_b"]), int(pair["face_b"]), int(pair["face_a"])))
        if decision == "not_same_person":
            db.execute(
                "INSERT INTO manual_face_constraints (face_a, face_b, kind, reviewer, created_at) "
                "VALUES (?, ?, 'different_person', ?, ?)",
                (int(pair["face_a"]), int(pair["face_b"]), reviewer, now))
    return {"pair_id": pair_id, "decision": decision, "decision_id": decision_id}


def undo_last(db: Database, pair_id: int, *, reviewer: str, now: float) -> dict[str, Any]:
    """Отменить текущее решение: восстановить предыдущее (или вернуть в очередь)."""
    current = current_decision(db, pair_id)
    if current is None:
        return {"pair_id": pair_id, "decision": None}
    earlier = db.query_one(
        "SELECT * FROM face_dup_decisions WHERE superseded_by = ? ORDER BY id DESC LIMIT 1",
        (current["id"],))
    restore = earlier["decision"] if earlier is not None else "undone"
    return decide(db, pair_id, restore, reviewer=reviewer, now=now)


SECTIONS = {
    # очередь человека: без текущего решения (или «undone»)
    "manual": "d.id IS NULL AND p.confident = 0",
    "confident": "d.id IS NULL AND p.confident = 1",
    "auto": "d.source = 'auto'",
    "decided": "d.id IS NOT NULL AND d.decision != 'undone' AND d.source = 'manual'",
}


def list_pairs(db: Database, *, section: str = "manual", kind: Optional[str] = None,
               min_similarity: Optional[float] = None, person_id: Optional[int] = None,
               after: Optional[tuple[float, int]] = None, limit: int = 40) -> list[dict[str, Any]]:
    """Пары для страницы (keyset: сначала самые похожие)."""
    where = [SECTIONS[section]]
    params: list[Any] = []
    if section in ("manual", "confident"):
        where[0] = where[0].replace("d.id IS NULL", "(d.id IS NULL OR d.decision = 'undone')")
    if kind:
        where.append("p.kind = ?")
        params.append(kind)
    if min_similarity is not None:
        where.append("p.similarity >= ?")
        params.append(float(min_similarity))
    if person_id is not None:
        where.append("(p.person_a = ? OR p.person_b = ?)")
        params += [person_id, person_id]
    if after is not None:
        where.append("(p.similarity < ? OR (p.similarity = ? AND p.pair_id > ?))")
        params += [after[0], after[0], after[1]]
    rows = db.query_all(
        f"""
        SELECT p.*, d.decision AS decision, d.source AS decision_source, d.reviewer AS reviewer
          FROM v_face_pairs p
          LEFT JOIN face_dup_decisions d ON d.pair_id = p.pair_id AND d.superseded_by IS NULL
         WHERE {' AND '.join(where)}
         ORDER BY p.similarity DESC, p.pair_id
         LIMIT ?
        """,
        (*params, int(limit)),
    )
    return [dict(r) for r in rows]


def counts(db: Database) -> dict[str, int]:
    out = {}
    for section, cond in SECTIONS.items():
        if section in ("manual", "confident"):
            cond = cond.replace("d.id IS NULL", "(d.id IS NULL OR d.decision = 'undone')")
        row = db.query_one(
            f"SELECT COUNT(*) AS n FROM face_pairs p LEFT JOIN face_dup_decisions d "
            f"ON d.pair_id = p.pair_id AND d.superseded_by IS NULL WHERE {cond}")
        out[section] = int(row["n"]) if row else 0
    row = db.query_one("SELECT COUNT(DISTINCT face_id) AS n FROM excluded_faces")
    out["excluded_faces"] = int(row["n"]) if row else 0
    return out


def excluded_face_ids(db: Database) -> set[int]:
    return {int(r["face_id"]) for r in db.query_all("SELECT face_id FROM excluded_faces")}
