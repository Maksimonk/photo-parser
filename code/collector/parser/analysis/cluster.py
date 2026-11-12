"""Кластеризация лиц по личности и выбор лучшего кадра на персону.

Эмбеддинги нормированы (L2 = 1), сходство — косинус = скалярное произведение.

Инкрементально (этап ``cluster``, задание на картинку): каждое новое лицо
присоединяется к персоне с наибольшим сходством с центроидом, если оно ≥
``cluster_threshold``, иначе открывает новую персону. Центроид — нормированное
среднее эмбеддингов участников (в памяти держим сумму, обновление O(dim)).
Ограничение: два лица одной картинки не могут быть одним человеком — внутри
картинки пары (лицо, персона) разбираются жадно по убыванию сходства, и
персона, уже взявшая лицо этой картинки, для остальных лиц закрыта.

Полная перекластеризация (``analyze --recluster``): агломеративная со средней
связью (average linkage) и порогом по сходству, numpy-only, алгоритм цепочки
ближайших соседей — O(n²) по времени и памяти. Ограничение «одна картинка —
разные люди» встроено как запрет слияния (−∞); средняя связь с таким запретом
остаётся редуцируемой, поэтому цепочка корректна. Больше
``recluster_max_faces`` лиц — жадный однопроходный вариант (O(n·k)).

Вектор лица — ответ основного эмбеддера личности в ``face_embeddings`` (``cluster_embedder``,
D-064; ``primary_model``). Копии вектора в ``faces`` больше нет (D-067): модель, которой
построены персоны, записана в ``persons.embedder``.

Какие лица участвуют: с вектором основной модели, картинка — не почти-дубликат, и
``reject_reason`` не из ``CLUSTER_EXCLUDED`` (duplicate / not_photo /
low_confidence / too_small). blurry и extreme_pose участвуют: человек на них
узнаваем, а лучшим кадром они становятся только если других нет.

Ничего не удаляется: ``faces`` и ``analysis_images`` не трогаются; ``persons`` и
``face_person`` — производные таблицы, перекластеризация их пересобирает
(номера персон по возможности сохраняются по наибольшему пересечению).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

from ..db.connection import Database
from . import face_score
from .face_height import size_sql
from .embedders import from_blob, l2_normalize, to_blob
from .quality import CLUSTER_EXCLUDED

_EXCLUDED_SQL = ", ".join(f"'{reason}'" for reason in sorted(CLUSTER_EXCLUDED))

# модель личности по умолчанию (= AnalysisConfig.cluster_embedder, D-064)
DEFAULT_PRIMARY = "arcface"

# вектор основной модели лица ``f``: строка face_embeddings этой модели, новейшая версия;
# параметр — имя модели. Колонки: embedding, embedding_dim (как прежние faces.*).
PRIMARY_VECTOR_JOIN = """
    JOIN face_embeddings AS pe ON pe.face_id = f.face_id AND pe.model_name = ?
     AND pe.rowid = (SELECT e2.rowid FROM face_embeddings AS e2
                      WHERE e2.face_id = f.face_id AND e2.model_name = pe.model_name
                      ORDER BY e2.computed_at DESC LIMIT 1)
"""
PRIMARY_VECTOR_COLS = "pe.vector AS embedding, pe.dim AS embedding_dim"

# лица, которые вообще могут входить в персоны (параметр — модель личности)
ELIGIBLE_FACES_SQL = f"""
    SELECT f.face_id AS face_id, f.sha256 AS sha256, {PRIMARY_VECTOR_COLS}
      FROM faces AS f
      {PRIMARY_VECTOR_JOIN}
      JOIN analysis_images AS a ON a.sha256 = f.sha256
     WHERE (f.reject_reason IS NULL OR f.reject_reason NOT IN ({_EXCLUDED_SQL}))
       AND a.near_dup_of IS NULL
"""


def primary_model(db: Database, preferred: Optional[str] = None) -> str:
    """Модель личности, векторами которой строятся персоны и пары.

    ``preferred`` (``cluster_embedder``), если её векторы в ``face_embeddings`` есть; иначе —
    модель с наибольшим числом векторов (единственный эмбеддер профиля, подставленный в тестах);
    векторов нет совсем — ``preferred``."""
    preferred = preferred or DEFAULT_PRIMARY
    if db.query_one("SELECT 1 AS x FROM face_embeddings WHERE model_name = ? LIMIT 1", (preferred,)):
        return preferred
    row = db.query_one("SELECT model_name, COUNT(*) AS n FROM face_embeddings GROUP BY model_name "
                       "ORDER BY n DESC, model_name LIMIT 1")
    return str(row["model_name"]) if row else preferred


def with_primary_vector(db: Database, face_ids: Sequence[int], model: str) -> set[int]:
    """Какие из лиц уже имеют вектор модели ``model``."""
    ids = [int(f) for f in face_ids]
    out: set[int] = set()
    for start in range(0, len(ids), 900):
        chunk = ids[start:start + 900]
        out |= {int(r["face_id"]) for r in db.query_all(
            f"SELECT DISTINCT face_id FROM face_embeddings WHERE model_name = ? "
            f"AND face_id IN ({','.join('?' * len(chunk))})", (model, *chunk))}
    return out


# решения «один человек — одно лицо» (face_groups, D-064) пишутся с этим reviewer
PERSON_RULE = "auto:person"


def is_cluster_eligible(reject_reason: Optional[str]) -> bool:
    return reject_reason is None or reject_reason not in CLUSTER_EXCLUDED


# --- центроиды в памяти ------------------------------------------------------------


class PersonIndex:
    """Центроиды персон для инкрементального присвоения.

    Массивы растут удвоением ёмкости: добавление персоны — амортизированно
    O(dim), а не копия всей матрицы (при десятках тысяч персон это важно).
    """

    def __init__(self, dim: Optional[int] = None):
        self.dim = dim
        self._ids: list[int] = []
        self._row: dict[int, int] = {}
        self._counts: list[int] = []
        self._sums = np.zeros((0, dim or 0), dtype=np.float64)
        self._centroids = np.zeros((0, dim or 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._ids)

    def _ensure_capacity(self, need: int) -> None:
        capacity = self._sums.shape[0]
        if need <= capacity:
            return
        size = len(self._ids)
        new_capacity = max(need, capacity * 2, 16)
        sums = np.zeros((new_capacity, self.dim or 0), dtype=np.float64)
        centroids = np.zeros((new_capacity, self.dim or 0), dtype=np.float32)
        sums[:size] = self._sums[:size]
        centroids[:size] = self._centroids[:size]
        self._sums, self._centroids = sums, centroids

    @property
    def person_ids(self) -> list[int]:
        return list(self._ids)

    @classmethod
    def load(cls, db: Database, dim: Optional[int] = None, *, model: Optional[str] = None) -> "PersonIndex":
        """Собрать суммы по текущим участникам (одно чтение на прогон), векторы модели ``model``."""
        index = cls(dim)
        rows = db.query_all(
            f"""
            SELECT fp.person_id AS person_id, {PRIMARY_VECTOR_COLS}
              FROM face_person AS fp
              JOIN faces AS f ON f.face_id = fp.face_id
              {PRIMARY_VECTOR_JOIN}
             ORDER BY fp.person_id, fp.face_id
            """,
            (primary_model(db, model),),
        )
        for row in rows:
            vector = from_blob(row["embedding"], row["embedding_dim"])
            if vector is None:
                continue
            if index.dim is None:
                index._reset_dim(vector.size)
            if vector.size != index.dim:
                continue
            person_id = int(row["person_id"])
            if person_id in index._row:
                index.add_member(person_id, vector)
            else:
                index.add_person(person_id, vector)
        return index

    def _reset_dim(self, dim: int) -> None:
        self.dim = int(dim)
        self._sums = np.zeros((0, self.dim), dtype=np.float64)
        self._centroids = np.zeros((0, self.dim), dtype=np.float32)

    def add_person(self, person_id: int, vector: np.ndarray) -> None:
        if self.dim is None:
            self._reset_dim(np.asarray(vector).size)
        vector64 = np.asarray(vector, dtype=np.float64).reshape(-1)
        row = len(self._ids)
        self._ensure_capacity(row + 1)
        self._row[int(person_id)] = row
        self._ids.append(int(person_id))
        self._counts.append(1)
        self._sums[row] = vector64
        centroid = l2_normalize(vector64)
        # нулевой вектор ни на кого не похож: центроид остаётся нулевым
        self._centroids[row] = centroid if centroid is not None else 0.0

    def add_member(self, person_id: int, vector: np.ndarray) -> None:
        row = self._row[int(person_id)]
        self._sums[row] += np.asarray(vector, dtype=np.float64).reshape(-1)
        self._counts[row] += 1
        normalized = l2_normalize(self._sums[row])
        if normalized is not None:
            self._centroids[row] = normalized

    def centroid(self, person_id: int) -> np.ndarray:
        return self._centroids[self._row[int(person_id)]].copy()

    def preview_member(self, person_id: int, vector: np.ndarray) -> tuple[np.ndarray, int]:
        """Центроид и размер персоны, если добавить ``vector``, — без изменения индекса.

        Нужен, чтобы записать новый центроид в транзакции, а индекс обновить
        только после успешного COMMIT.
        """
        row = self._row[int(person_id)]
        total = self._sums[row] + np.asarray(vector, dtype=np.float64).reshape(-1)
        centroid = l2_normalize(total)
        if centroid is None:
            centroid = self._centroids[row].copy()
        return centroid, self._counts[row] + 1

    def count(self, person_id: int) -> int:
        return self._counts[self._row[int(person_id)]]

    def similarities(self, vectors: np.ndarray) -> np.ndarray:
        """(m × k) средний косинус лица к участникам каждой персоны.

        Это та же мера, что у ``average_linkage`` (средняя связь одиночки с
        кластером): x · (Σv / n) при нормированных эмбеддингах. Косинус к
        *нормированному* центроиду завышен в √(n / (1 + (n−1)·s̄)) раз и делал
        инкрементальный режим мягче, чем ``--recluster`` при том же пороге.
        """
        matrix = np.asarray(vectors, dtype=np.float64).reshape(len(vectors), -1)
        k = len(self._ids)
        if not k:
            return np.zeros((matrix.shape[0], 0), dtype=np.float32)
        counts = np.asarray(self._counts, dtype=np.float64)[:, None]
        means = self._sums[:k] / np.maximum(counts, 1.0)
        return (matrix @ means.T).astype(np.float32)


@dataclass(frozen=True)
class Assignment:
    face_id: int
    person_id: Optional[int]  # None — открыть новую персону
    similarity: float


def assign_image_faces(
    face_ids: Sequence[int],
    vectors: np.ndarray,
    index: PersonIndex,
    threshold: float,
) -> list[Assignment]:
    """Присвоить лица ОДНОЙ картинки персонам: жадно, не больше одного лица на персону."""
    if not len(face_ids):
        return []
    sims = index.similarities(vectors)
    pairs: list[tuple[float, int, int]] = []
    if sims.size:
        rows, cols = np.nonzero(sims >= threshold)
        pairs = [(float(sims[i, j]), int(i), int(j)) for i, j in zip(rows, cols, strict=True)]
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    chosen: dict[int, tuple[int, float]] = {}
    taken: set[int] = set()
    person_ids = index.person_ids
    for similarity, face_row, person_col in pairs:
        if face_row in chosen or person_col in taken:
            continue
        chosen[face_row] = (person_ids[person_col], similarity)
        taken.add(person_col)
    result = []
    for row, face_id in enumerate(face_ids):
        if row in chosen:
            person_id, similarity = chosen[row]
            result.append(Assignment(int(face_id), person_id, similarity))
        else:
            result.append(Assignment(int(face_id), None, 1.0))
    return result


# --- полная перекластеризация --------------------------------------------------------


def average_linkage(
    vectors: np.ndarray, groups: Sequence[str], threshold: float
) -> list[list[int]]:
    """Агломеративная кластеризация (средняя связь), цепочка ближайших соседей.

    Слияние разрешено, пока среднее попарное сходство кластеров ≥ ``threshold``
    и в них нет лиц одной картинки (``groups`` — ключ картинки на лицо).
    Возвращает списки индексов, порядок — по первому индексу.
    """
    n = len(groups)
    if n == 0:
        return []
    # float32: матрица n×n — главный расход памяти (5000 лиц ≈ 100 МБ)
    data = np.asarray(vectors, dtype=np.float32).reshape(n, -1)
    raw = data @ data.T
    group_ids = {key: i for i, key in enumerate(dict.fromkeys(groups))}
    labels = np.array([group_ids[g] for g in groups])
    conflict = labels[:, None] == labels[None, :]
    np.fill_diagonal(conflict, True)
    sizes = np.ones(n, dtype=np.int64)
    active = np.ones(n, dtype=bool)
    finished = np.zeros(n, dtype=bool)
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    chain: list[int] = []

    def best_neighbour(a: int) -> tuple[int, float]:
        row = np.where(conflict[a] | ~active | finished, -np.inf, raw[a])
        b = int(np.argmax(row))
        return b, float(row[b])

    while True:
        if not chain:
            open_ids = np.nonzero(active & ~finished)[0]
            if len(open_ids) == 0:
                break
            chain.append(int(open_ids[0]))
        a = chain[-1]
        b, similarity = best_neighbour(a)
        if not np.isfinite(similarity) or similarity < threshold:
            # у a нет соседа выше порога; при средней связи сходство к
            # объединениям не растёт, значит, a уже не сольётся никогда
            finished[a] = True
            chain.pop()
            continue
        if len(chain) >= 2:
            previous = chain[-2]
            # ничья — в пользу предыдущего звена; сосед, уже стоящий в цепочке,
            # возможен только при равных сходствах — тогда тоже сливаем с предыдущим
            tie = raw[a, previous] >= similarity and not conflict[a, previous]
            if b == previous or tie or b in chain:
                chain.pop()
                chain.pop()
                _merge(a, previous, raw, conflict, sizes, active, members)
                continue
        chain.append(b)
    clusters = [sorted(members[i]) for i in range(n) if active[i]]
    clusters.sort(key=lambda items: items[0])
    return clusters


def _merge(
    a: int,
    b: int,
    raw: np.ndarray,
    conflict: np.ndarray,
    sizes: np.ndarray,
    active: np.ndarray,
    members: dict[int, list[int]],
) -> None:
    """Слить b в a: формула Ланса–Уильямса для средней связи."""
    keep, drop = (a, b) if a < b else (b, a)
    total = sizes[keep] + sizes[drop]
    merged = (sizes[keep] * raw[keep] + sizes[drop] * raw[drop]) / total
    raw[keep, :] = merged
    raw[:, keep] = merged
    conflict[keep, :] |= conflict[drop, :]
    conflict[:, keep] = conflict[keep, :]
    conflict[keep, keep] = True
    sizes[keep] = total
    active[drop] = False
    members[keep].extend(members.pop(drop))


def greedy_cluster(
    vectors: np.ndarray,
    groups: Sequence[str],
    threshold: float,
    order: Optional[Sequence[int]] = None,
) -> list[list[int]]:
    """Однопроходная «лидерная» кластеризация: O(n·k), для очень больших наборов.

    Порядок ``order`` важен: лучшие по качеству лица первыми задают центроиды.
    """
    n = len(groups)
    data = np.asarray(vectors, dtype=np.float32).reshape(n, -1) if n else np.zeros((0, 0))
    index = PersonIndex(data.shape[1] if n else None)
    clusters: dict[int, list[int]] = {}
    images: dict[int, set[str]] = defaultdict(set)
    next_id = 0
    for i in order if order is not None else range(n):
        vector = data[i : i + 1]
        sims = index.similarities(vector).reshape(-1)
        best_id: Optional[int] = None
        person_ids = index.person_ids
        for col in np.argsort(-sims):
            if sims[col] < threshold:
                break
            person_id = person_ids[int(col)]
            if groups[i] in images[person_id]:
                continue  # в этой персоне уже есть лицо с той же картинки
            best_id = person_id
            break
        if best_id is None:
            best_id = next_id
            next_id += 1
            index.add_person(best_id, vector.reshape(-1))
            clusters[best_id] = []
        else:
            index.add_member(best_id, vector.reshape(-1))
        clusters[best_id].append(int(i))
        images[best_id].add(groups[i])
    result = [sorted(items) for items in clusters.values()]
    result.sort(key=lambda items: items[0])
    return result


def match_old_ids(
    clusters: Sequence[Sequence[int]], old_person: Sequence[Optional[int]]
) -> list[Optional[int]]:
    """Сохранить номера персон: кластеру — старый id с наибольшим пересечением.

    Пары (пересечение, кластер, старый id) разбираются жадно по убыванию;
    каждый старый id достаётся не более чем одному кластеру.
    """
    candidates: list[tuple[int, int, int]] = []
    for position, items in enumerate(clusters):
        counts = Counter(old_person[i] for i in items if old_person[i] is not None)
        for person_id, overlap in counts.items():
            candidates.append((overlap, position, int(person_id)))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    result: list[Optional[int]] = [None] * len(clusters)
    used: set[int] = set()
    for _overlap, position, person_id in candidates:
        if result[position] is not None or person_id in used:
            continue
        result[position] = person_id
        used.add(person_id)
    return result


def centroid_of(vectors: Iterable[np.ndarray]) -> Optional[np.ndarray]:
    items = [np.asarray(v, dtype=np.float64).reshape(-1) for v in vectors]
    if not items:
        return None
    return l2_normalize(np.sum(items, axis=0))


# --- запись в БД -------------------------------------------------------------------


def eligible_faces(db: Database, model: Optional[str] = None) -> list[tuple[int, str, np.ndarray]]:
    """Лица для перекластеризации — с вектором модели личности. Векторы разной длины (битые
    строки) не смешиваются: берётся самая частая длина."""
    rows = db.query_all(ELIGIBLE_FACES_SQL + " ORDER BY f.face_id", (primary_model(db, model),))
    result = []
    for row in rows:
        vector = from_blob(row["embedding"], row["embedding_dim"])
        if vector is not None:
            result.append((int(row["face_id"]), str(row["sha256"]), vector))
    sizes = Counter(item[2].size for item in result)
    if len(sizes) > 1:
        dim = sizes.most_common(1)[0][0]
        result = [item for item in result if item[2].size == dim]
    return result


def persons_on_other_model(db: Database, model: Optional[str] = None) -> int:
    """Сколько персон с лицами построено другой моделью личности (``persons.embedder``).

    Смена эмбеддера личности (D-064: SFace → ArcFace) без пересчёта сетей: векторы всех
    эмбеддеров профиля уже в ``face_embeddings``; больше нуля — персоны пересобрать
    (``recluster_all``): их состав подбирался в шкале прежней модели. Векторов модели нет
    вовсе — 0 (пересобирать не из чего)."""
    model = primary_model(db, model)
    if not db.query_one("SELECT 1 AS x FROM face_embeddings WHERE model_name = ? LIMIT 1", (model,)):
        return 0
    row = db.query_one("SELECT COUNT(*) AS n FROM persons WHERE n_faces > 0 AND embedder IS NOT NULL "
                       "AND embedder != ?", (model,))
    return int(row["n"]) if row else 0


def refresh_persons(db: Database, person_ids: Iterable[int], now: float, *, model: Optional[str] = None) -> None:
    """Пересчитать центроид и n_faces персон по текущим участникам (внутри транзакции)."""
    model = primary_model(db, model)
    for person_id in sorted({int(p) for p in person_ids}):
        members = db.query_one("SELECT COUNT(*) AS n FROM face_person WHERE person_id = ?", (person_id,))
        rows = db.query_all(
            f"SELECT {PRIMARY_VECTOR_COLS} "
            f"FROM face_person AS fp JOIN faces AS f ON f.face_id = fp.face_id {PRIMARY_VECTOR_JOIN} "
            "WHERE fp.person_id = ?",
            (model, person_id),
        )
        vectors = [
            v for v in (from_blob(r["embedding"], r["embedding_dim"]) for r in rows) if v is not None
        ]
        centroid = centroid_of(vectors)
        # лучший кадр, ушедший из персоны, сбрасываем; новый выберет этап best
        db.execute(
            "UPDATE persons SET centroid = ?, n_faces = ?, updated_at = ?, "
            "embedder = CASE WHEN ? THEN ? ELSE embedder END, "
            "best_face_id = CASE WHEN best_face_id IN "
            "(SELECT face_id FROM face_person WHERE person_id = ?) "
            "THEN best_face_id ELSE NULL END, "
            "best_fallback = CASE WHEN best_face_id IN "
            "(SELECT face_id FROM face_person WHERE person_id = ?) "
            "THEN best_fallback ELSE 0 END "
            "WHERE person_id = ?",
            (
                to_blob(centroid) if centroid is not None else None,
                int(members["n"]) if members else len(rows),
                now,
                int(centroid is not None),
                model,
                person_id,
                person_id,
                person_id,
            ),
        )


def detach_faces(db: Database, face_ids: Sequence[int], now: float, *, model: Optional[str] = None) -> list[int]:
    """Убрать лица из персон (картинка стала дубликатом). Возвращает задетые персоны."""
    ids = [int(f) for f in face_ids]
    if not ids:
        return []
    marks = ", ".join("?" for _ in ids)
    rows = db.query_all(
        f"SELECT DISTINCT person_id FROM face_person WHERE face_id IN ({marks})", ids
    )
    persons = [int(r["person_id"]) for r in rows]
    db.execute(f"DELETE FROM face_person WHERE face_id IN ({marks})", ids)
    refresh_persons(db, persons, now, model=model)
    return persons


def recluster_all(
    db: Database,
    threshold: float,
    *,
    max_faces: int,
    now: float,
    model: Optional[str] = None,
) -> dict[str, object]:
    """Пересобрать persons/face_person по всем подходящим лицам одной транзакцией."""
    model = primary_model(db, model)
    faces = eligible_faces(db, model)
    face_ids = [f[0] for f in faces]
    groups = [f[1] for f in faces]
    vectors = (
        np.vstack([f[2].reshape(1, -1) for f in faces]) if faces else np.zeros((0, 0))
    )
    if not faces:
        clusters: list[list[int]] = []
        method = "none"
    elif len(faces) <= max_faces:
        clusters = average_linkage(vectors, groups, threshold)
        method = "average_linkage"
    else:
        totals = _totals(db, face_ids)
        order = sorted(range(len(faces)), key=lambda i: (-totals.get(face_ids[i], 0.0), i))
        clusters = greedy_cluster(vectors, groups, threshold, order)
        method = "greedy"
    old = {
        int(r["face_id"]): int(r["person_id"])
        for r in db.query_all("SELECT face_id, person_id FROM face_person")
    }
    old_person = [old.get(face_id) for face_id in face_ids]
    reuse = match_old_ids(clusters, old_person)
    with db.transaction():
        db.execute("DELETE FROM face_person")
        kept: set[int] = set()
        for items, person_id in zip(clusters, reuse, strict=True):  # номер — на каждый кластер
            members = [vectors[i] for i in items]
            centroid = centroid_of(members)
            blob = to_blob(centroid) if centroid is not None else None
            if person_id is None:
                cursor = db.execute(
                    "INSERT INTO persons (centroid, n_faces, embedder, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (blob, len(items), model, now, now),
                )
                person_id = int(cursor.lastrowid)
            else:
                db.execute(
                    "UPDATE persons SET centroid = ?, n_faces = ?, embedder = ?, updated_at = ?, "
                    "best_face_id = NULL, best_fallback = 0 WHERE person_id = ?",
                    (blob, len(items), model, now, person_id),
                )
            kept.add(person_id)
            for i in items:
                similarity = float(np.dot(vectors[i], centroid)) if centroid is not None else 1.0
                db.execute(
                    "INSERT INTO face_person (face_id, person_id, similarity, assigned_at) "
                    "VALUES (?, ?, ?, ?)",
                    (face_ids[i], person_id, similarity, now),
                )
        # персоны, которым не досталось ни одного лица, — производные строки, убираем
        stale = [
            int(r["person_id"])
            for r in db.query_all("SELECT person_id FROM persons")
            if int(r["person_id"]) not in kept
        ]
        for person_id in stale:
            db.execute("DELETE FROM persons WHERE person_id = ?", (person_id,))
    return {"faces": len(faces), "persons": len(clusters), "method": method, "removed": len(stale)}


def _totals(db: Database, face_ids: Sequence[int]) -> dict[int, float]:
    rows = db.query_all("SELECT face_id, total FROM face_quality")
    wanted = set(face_ids)
    return {
        int(r["face_id"]): float(r["total"] or 0.0) for r in rows if int(r["face_id"]) in wanted
    }


# --- лучший кадр ---------------------------------------------------------------------


@dataclass(frozen=True)
class Member:
    face_id: int
    total: Optional[float]
    reject_reason: Optional[str]
    inter_eye_px: Optional[float]
    face_quality: Optional[float] = None  # обученная оценка качества лица 0–100 (CR-FIQA/MagFace, ансамбль)
    cone: Optional[float] = None  # поворот головы по фильтру «анфас», градусы
    roll: Optional[float] = None  # наклон набок, градусы
    face_h: Optional[float] = None  # высота лица (линия волос — подбородок), px (D-076, D-078)
    sharpness: Optional[float] = None  # резкость кропа лица → размытость 0–100 (D-076)
    visibility: Optional[float] = None  # доля видимого лица 0–1 (face_score.visibility_value, D-076)

    def shot(self) -> "face_score.Shot":
        return face_score.Shot(cone=self.cone, roll=self.roll, face_h=self.face_h, inter_eye_px=self.inter_eye_px,
                               sharpness=self.sharpness, visibility=self.visibility,
                               face_quality=self.face_quality, total=self.total)


# Лучший кадр человека (D-076, было D-064): поворот, пиксели лица, размытость, перекрытие и обученное
# качество — веса и обоснование в analysis/face_score.py. Прежние имена — для совместимости.
BEST_WEIGHTS = face_score.WEIGHTS
BEST_CONE_SPAN = face_score.POSE_SPAN


def best_score(m: Member) -> tuple[float, dict[str, float]]:
    """Балл лица для выбора лучшего кадра (0–1) и его части — для объяснения «почему этот»."""
    return face_score.score(m.shot())


def select_best(members: Sequence[Member]) -> tuple[Optional[int], bool]:
    """(лучшее лицо, это запасной выбор?). Сначала только лица без reject_reason.

    Порядок: балл ``best_score`` ↓ (поворот, пиксели, размытость, видимость, качество, наклон), затем меньший
    face_id (стабильность при равенстве).
    """
    if not members:
        return None, False
    clean = [m for m in members if m.reject_reason is None]
    pool = clean or list(members)
    best = max(pool, key=lambda m: (round(best_score(m)[0], 6), -m.face_id))
    return best.face_id, not clean


def _manual_choices(db: Database) -> tuple[set[int], dict[int, int], set[int]]:
    """Лица, убранные решениями по дублям, ручной выбор лучшего кадра персон и лица, оставленные
    человеком в группе дублей (решение keep)."""
    try:
        # «один человек — одно лицо» (D-064) скрывает лица по итогу этого выбора — в выборе их не учитывать
        excluded = {int(r["face_id"]) for r in db.query_all(
            "SELECT x.face_id FROM excluded_faces x LEFT JOIN face_dup_face_decisions d ON d.id = x.decision_id "
            f"AND x.decision = 'drop' WHERE COALESCE(d.reviewer, '') != '{PERSON_RULE}'")}
        manual = {int(r["person_id"]): int(r["face_id"]) for r in db.query_all(
            "SELECT person_id, face_id FROM manual_best_face WHERE superseded_by IS NULL")}
        kept = {int(r["face_id"]) for r in db.query_all(
            "SELECT face_id FROM face_dup_face_decisions WHERE superseded_by IS NULL AND decision = 'keep' "
            "AND source = 'manual'")}
    except Exception:  # noqa: BLE001 — база до миграции 003
        return set(), {}, set()
    return excluded, manual, kept


def visibility_attrs(db: Database, face_ids: Optional[Iterable[int]] = None) -> dict[int, dict[str, float]]:
    """Числовые признаки видимости/перекрытия ансамбля по лицам (для ``face_score.visibility_value``)."""
    sql = (f"SELECT face_id, attribute, value_num FROM face_attribute_ensemble "
           f"WHERE value_num IS NOT NULL AND ({face_score.VISIBILITY_ATTRS_SQL})")
    out: dict[int, dict[str, float]] = defaultdict(dict)
    if face_ids is None:
        rows = db.query_all(sql)
    else:
        ids = sorted({int(f) for f in face_ids})
        rows = []
        for start in range(0, len(ids), 900):
            chunk = ids[start:start + 900]
            rows += db.query_all(f"{sql} AND face_id IN ({','.join('?' * len(chunk))})", chunk)
    for r in rows:
        out[int(r["face_id"])][str(r["attribute"])] = float(r["value_num"])
    return out


def plan_best_shots(db: Database) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, Optional[int], int, int]],
                                            dict[str, int]]:
    """Что поменял бы пересчёт лучших кадров, без записи (общий для ``update_best_shots`` и проверки полноты).

    Вернуть (лица: person_id, face_id, is_best, duplicate_of_person), (персоны: person_id, best_face_id,
    best_fallback, n_faces) — только строки, которые отличаются от записанных, и счётчики.
    """
    excluded, manual, kept_by_human = _manual_choices(db)
    rows = db.query_all(
        f"""
        SELECT fp.person_id AS person_id, fp.face_id AS face_id,
               fp.is_best AS is_best, fp.duplicate_of_person AS dup,
               f.reject_reason AS reject_reason,
               q.total AS total, q.inter_eye_px AS inter_eye_px, q.sharpness AS sharpness,
               q.occlusion_score AS occlusion_score, {size_sql('f')} AS face_h,
               fq.value_num AS face_quality, d.cone AS cone, d.roll AS roll
          FROM face_person AS fp
          JOIN faces AS f ON f.face_id = fp.face_id
          LEFT JOIN face_quality AS q ON q.face_id = fp.face_id
          LEFT JOIN face_attribute_ensemble AS fq ON fq.face_id = fp.face_id AND fq.attribute = 'face_quality'
          LEFT JOIN face_pose_decision AS d ON d.face_id = fp.face_id
         ORDER BY fp.person_id, fp.face_id
        """
    )
    vis_attrs = visibility_attrs(db)
    grouped: dict[int, list[tuple[Member, int, int]]] = defaultdict(list)
    for row in rows:
        visibility, _source = face_score.visibility_value(vis_attrs.get(int(row["face_id"]), {}),
                                                          row["occlusion_score"])
        member = Member(
            face_id=int(row["face_id"]),
            total=row["total"],
            reject_reason=row["reject_reason"],
            inter_eye_px=row["inter_eye_px"],
            face_quality=row["face_quality"],
            cone=row["cone"],
            roll=row["roll"],
            face_h=row["face_h"],
            sharpness=row["sharpness"],
            visibility=visibility,
        )
        grouped[int(row["person_id"])].append((member, int(row["is_best"]), int(row["dup"])))
    persons = {
        int(r["person_id"]): r
        for r in db.query_all("SELECT person_id, best_face_id, best_fallback, n_faces FROM persons")
    }
    face_rows: list[tuple[int, int, int, int]] = []
    person_rows: list[tuple[int, Optional[int], int, int]] = []
    fallback = 0
    for person_id, items in grouped.items():
        members = [m for m, _, _ in items]
        kept = [m for m in members if m.face_id not in excluded]
        # человек сам оставил лицо в группе дублей: «одно лицо» (D-064) скрывает остальные, новые тоже
        # (face_groups._one_per_person) — лучший кадр из оставленных им, иначе ★ стояла бы на скрытом (D-078)
        by_human = [m for m in kept if m.face_id in kept_by_human]
        chosen = manual.get(person_id)
        if chosen is not None and any(m.face_id == chosen for m in members):
            best_id, is_fallback = chosen, False
        elif by_human:
            best_id, is_fallback = select_best(by_human)
        elif kept:
            best_id, is_fallback = select_best(kept)
        else:
            best_id, is_fallback = None, False
        fallback += int(is_fallback)
        for member, is_best, dup in items:
            want_best = int(member.face_id == best_id)
            want_dup = 1 - want_best
            if is_best != want_best or dup != want_dup:
                face_rows.append((person_id, member.face_id, want_best, want_dup))
        current = persons.get(person_id)
        if current is None or (
            current["best_face_id"] != best_id
            or int(current["best_fallback"]) != int(is_fallback)
            or int(current["n_faces"]) != len(items)
        ):
            person_rows.append((person_id, best_id, int(is_fallback), len(items)))
    return face_rows, person_rows, {"persons": len(grouped), "fallback": fallback}


def update_best_shots(db: Database, now: float) -> dict[str, int]:
    """Пересчитать лучший кадр всех персон (идемпотентно, одной транзакцией).

    Ручной выбор (``manual_best_face``) побеждает; лица, убранные решениями по
    дублям (``excluded_faces``), лучшими не становятся; убраны все — лучшего нет.
    """
    face_rows, person_rows, stats = plan_best_shots(db)
    with db.transaction():
        for _person, face_id, want_best, want_dup in face_rows:
            db.execute(
                "UPDATE face_person SET is_best = ?, duplicate_of_person = ? WHERE face_id = ?",
                (want_best, want_dup, face_id),
            )
        for person_id, best_id, is_fallback, n_faces in person_rows:
            db.execute(
                "UPDATE persons SET best_face_id = ?, best_fallback = ?, n_faces = ?, "
                "updated_at = ? WHERE person_id = ?",
                (best_id, is_fallback, n_faces, now, person_id),
            )
    return {"persons": stats["persons"], "changed": len(person_rows), "fallback": stats["fallback"]}


def best_shots_stale(db: Database) -> int:
    """Сколько персон, у которых записанный лучший кадр не тот, что выбрал бы этап best."""
    face_rows, person_rows, _ = plan_best_shots(db)
    return len({p for p, *_ in person_rows} | {p for p, *_ in face_rows})
