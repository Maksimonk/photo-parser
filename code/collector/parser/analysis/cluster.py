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

Ручные решения о личности (D-NEW) — жёсткие ограничения при любой кластеризации (инкрементальной,
полной, после смены модели): «разные люди» (``manual_face_constraints`` different_person) не сливаются
никогда, «один человек» (same_person) сливаются заранее, лицо, перенесённое человеком
(``manual_person_assignments``), остаётся в своей персоне (номер сохраняется). Разметка
необязательна: без неё кластеризация полностью автоматическая.

Согласие моделей (D-NEW): основной порог (ArcFace 0.30, ``cluster_thresholds``) сливает как раньше;
между порогом «тот же человек» по LFW (ArcFace 0.2444, ``identity_thresholds.yaml``) и основным
порогом слияние — только если SFace и FaceNet тоже считают лица одним человеком (у каждой свой
LFW-порог, средняя связь по их векторам). Нет векторов второй модели — по нижнему порогу не сливаем.
Смена модели, порогов или алгоритма — полная перекластеризация (``recluster_reason``: отпечаток
настроек в ``analysis_state``).
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence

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


# --- ручные решения о личности (жёсткие ограничения) -----------------------------------------


@dataclass
class IdentityConstraints:
    """Ручные решения о личности, сведённые в группы «один человек» и запреты «разные люди».

    Группа — связная компонента: лица, перенесённые человеком в одну персону (``pins``), и пары
    same_person. Решения разбираются от новых к старым; решение, противоречащее уже принятому
    («один человек» для лиц, о которых сказано «разные», или для лиц из разных ручных персон), не
    применяется. Пустая разметка — пустые ограничения (кластеризация полностью автоматическая).
    """

    pins: dict[int, int] = field(default_factory=dict)  # лицо → персона, куда его перенёс человек
    _parent: dict[int, int] = field(default_factory=dict)
    _label: dict[int, int] = field(default_factory=dict)  # корень группы → ручная персона
    _forbid: dict[int, set[int]] = field(default_factory=dict)  # корень → корни «разные люди»
    _members: dict[int, set[int]] = field(default_factory=dict)  # корень → лица группы

    def __bool__(self) -> bool:
        return bool(self.pins or self._forbid or self._members)

    def root(self, face: int) -> int:
        face = int(face)
        parent = self._parent
        if face not in parent:
            return face
        while parent[face] != face:
            parent[face] = parent[parent[face]]
            face = parent[face]
        return face

    def members(self, face: int) -> set[int]:
        """Лица той же группы «один человек» (вместе с самим лицом)."""
        return set(self._members.get(self.root(face), {int(face)}))

    def label(self, face: int) -> Optional[int]:
        """Ручная персона группы лица (перенос человеком), иначе None."""
        return self._label.get(self.root(face))

    def forbidden(self, face: int) -> set[int]:
        """Лица, о которых сказано «другой человек» (по группам целиком)."""
        out: set[int] = set()
        for other in self._forbid.get(self.root(face), ()):
            out |= self._members.get(other, {other})
        return out

    def cannot(self, face_a: int, face_b: int) -> bool:
        ra, rb = self.root(face_a), self.root(face_b)
        if ra == rb:
            return False
        la, lb = self._label.get(ra), self._label.get(rb)
        if la is not None and lb is not None and la != lb:
            return True
        return rb in self._forbid.get(ra, ())

    def groups(self) -> list[set[int]]:
        """Группы «один человек» из двух и больше лиц."""
        return [set(m) for m in self._members.values() if len(m) > 1]

    # --- сборка ---

    def _add(self, face: int) -> int:
        face = int(face)
        if face not in self._parent:
            self._parent[face] = face
            self._members[face] = {face}
        return self.root(face)

    def _conflict(self, ra: int, rb: int) -> bool:
        la, lb = self._label.get(ra), self._label.get(rb)
        return (la is not None and lb is not None and la != lb) or rb in self._forbid.get(ra, ())

    def _union(self, ra: int, rb: int) -> None:
        keep, drop = (ra, rb) if ra < rb else (rb, ra)
        self._parent[drop] = keep
        self._members[keep] |= self._members.pop(drop)
        if drop in self._label:
            self._label[keep] = self._label.pop(drop)
        gone = self._forbid.pop(drop, set())
        if gone:
            self._forbid.setdefault(keep, set()).update(gone)
        for other in gone:
            peers = self._forbid.get(other)
            if peers is not None:
                peers.discard(drop)
                peers.add(keep)

    @classmethod
    def build(cls, pins: dict[int, int], decisions: Sequence[tuple[int, int, str]]) -> "IdentityConstraints":
        """``decisions`` — (лицо, лицо, same_person | different_person), от новых к старым."""
        self = cls(pins={int(f): int(p) for f, p in pins.items()})
        by_label: dict[int, int] = {}
        for face, person in sorted(self.pins.items()):
            r = self._add(face)
            if person in by_label and self.root(by_label[person]) != r:
                self._union(self.root(by_label[person]), r)
                r = self.root(face)
            by_label.setdefault(person, face)
            self._label[r] = person
        for a, b, kind in decisions:
            a, b = int(a), int(b)
            if a == b:
                continue
            ra, rb = self._add(a), self._add(b)
            if kind == "same_person":
                if ra != rb and not self._conflict(ra, rb):
                    self._union(ra, rb)
            elif kind == "different_person" and ra != rb:
                self._forbid.setdefault(ra, set()).add(rb)
                self._forbid.setdefault(rb, set()).add(ra)
        return self


def load_identity_constraints(db: Database) -> IdentityConstraints:
    """Действующие ручные решения о личности из базы (до миграции 002 — пусто)."""
    try:
        pins = {int(r["face_id"]): int(r["person_id"]) for r in db.query_all(
            "SELECT face_id, person_id FROM manual_person_assignments WHERE superseded_by IS NULL "
            "ORDER BY id")}
        decisions = [(int(r["face_a"]), int(r["face_b"]), str(r["kind"])) for r in db.query_all(
            "SELECT face_a, face_b, kind FROM manual_face_constraints WHERE superseded_by IS NULL "
            "ORDER BY created_at DESC, id DESC")]
    except Exception:  # noqa: BLE001 — база до миграции 002
        return IdentityConstraints()
    return IdentityConstraints.build(pins, decisions)


# --- согласие моделей в «серой зоне» порога ---------------------------------------------------

# модели личности, чьё согласие нужно для слияния ниже основного порога (кроме самой основной)
CONSENSUS_MODELS = ("arcface", "sface", "facenet")


def consensus_models(primary: str) -> dict[str, float]:
    """Вторые модели и их порог «тот же человек» (LFW, ``identity_thresholds.yaml``)."""
    from . import identity

    limits = identity.thresholds()
    return {m: float(limits[m]) for m in CONSENSUS_MODELS if m != primary and m in limits}


def low_threshold(primary: str, threshold: float) -> Optional[float]:
    """Нижний порог основной модели (LFW), ниже основного; None — серой зоны нет."""
    from . import identity

    low = identity.thresholds().get(primary)
    if low is None or float(low) >= float(threshold) or not consensus_models(primary):
        return None
    return float(low)


class Consensus:
    """Согласны ли вторые модели, что две группы лиц — один человек (средняя связь ≥ их порога).

    Векторы читаются из ``face_embeddings`` по требованию и кэшируются. У группы нет векторов
    какой-то модели — согласия нет (по нижнему порогу не сливаем).
    """

    def __init__(self, db: Optional[Database], models: dict[str, float],
                 vectors: Optional[dict[str, dict[int, np.ndarray]]] = None):
        self.db = db
        self.models = dict(models)
        self._vectors: dict[str, dict[int, Optional[np.ndarray]]] = {
            m: dict((vectors or {}).get(m, {})) for m in self.models}

    def _load(self, model: str, faces: Iterable[int]) -> None:
        cache = self._vectors[model]
        todo = sorted({int(f) for f in faces if int(f) not in cache})
        if not todo or self.db is None:
            for f in todo:
                cache[f] = None
            return
        for start in range(0, len(todo), 900):
            chunk = todo[start:start + 900]
            got: dict[int, np.ndarray] = {}
            for r in self.db.query_all(
                    f"SELECT face_id, vector, dim FROM face_embeddings WHERE model_name = ? "
                    f"AND face_id IN ({','.join('?' * len(chunk))}) ORDER BY computed_at", (model, *chunk)):
                vec = from_blob(r["vector"], r["dim"])
                if vec is not None:
                    got[int(r["face_id"])] = vec  # новейшая версия — последней
            for f in chunk:
                cache[f] = got.get(f)

    def agree(self, faces_a: Iterable[int], faces_b: Iterable[int]) -> bool:
        faces_a, faces_b = list(faces_a), list(faces_b)
        if not self.models or not faces_a or not faces_b:
            return False
        for model, limit in self.models.items():
            self._load(model, faces_a + faces_b)
            cache = self._vectors[model]
            va = [cache[f] for f in faces_a if cache.get(f) is not None]
            vb = [cache[f] for f in faces_b if cache.get(f) is not None]
            if not va or not vb:
                return False
            dim = Counter(v.size for v in va + vb).most_common(1)[0][0]
            va = [v for v in va if v.size == dim]
            vb = [v for v in vb if v.size == dim]
            if not va or not vb:
                return False
            if float(np.mean(np.vstack(va) @ np.vstack(vb).T)) < limit:
                return False
        return True


def load_vectors(db: Database, model: str, face_ids: Sequence[int]) -> dict[int, np.ndarray]:
    """Новейший вектор модели ``model`` по лицам."""
    out: dict[int, np.ndarray] = {}
    ids = sorted({int(f) for f in face_ids})
    for start in range(0, len(ids), 900):
        chunk = ids[start:start + 900]
        for r in db.query_all(
                f"SELECT face_id, vector, dim FROM face_embeddings WHERE model_name = ? "
                f"AND face_id IN ({','.join('?' * len(chunk))}) ORDER BY computed_at", (model, *chunk)):
            vec = from_blob(r["vector"], r["dim"])
            if vec is not None:
                out[int(r["face_id"])] = vec
    return out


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
    *,
    forced: Optional[dict[int, int]] = None,
    blocked: Optional[dict[int, set[int]]] = None,
    low: Optional[float] = None,
    agree: Optional[Callable[[int, int], bool]] = None,
) -> list[Assignment]:
    """Присвоить лица ОДНОЙ картинки персонам: жадно, не больше одного лица на персону.

    ``forced`` — строка лица → персона (ручное решение: туда без сравнения); ``blocked`` — строка
    лица → персоны, куда нельзя (там «другой человек»); ``low``/``agree`` — серая зона порога:
    сходство в [low, threshold) присоединяет лицо, только если ``agree(лицо, персона)``."""
    if not len(face_ids):
        return []
    person_ids = index.person_ids
    col_of = {p: c for c, p in enumerate(person_ids)}
    chosen: dict[int, tuple[int, float]] = {}
    taken: set[int] = set()
    for row, person_id in sorted((forced or {}).items()):
        if person_id in col_of and col_of[person_id] not in taken:
            sim = float(index.similarities(np.asarray(vectors)[row:row + 1])[0, col_of[person_id]])
            chosen[row] = (person_id, sim)
            taken.add(col_of[person_id])
    sims = index.similarities(vectors)
    floor = threshold if low is None or agree is None else min(threshold, low)
    pairs: list[tuple[float, int, int]] = []
    if sims.size:
        rows, cols = np.nonzero(sims >= floor)
        pairs = [(float(sims[i, j]), int(i), int(j)) for i, j in zip(rows, cols, strict=True)]
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    for similarity, face_row, person_col in pairs:
        if face_row in chosen or person_col in taken:
            continue
        person_id = person_ids[person_col]
        if blocked and person_id in blocked.get(face_row, ()):
            continue
        if similarity < threshold and not (agree is not None and agree(int(face_ids[face_row]), person_id)):
            continue
        chosen[face_row] = (person_id, similarity)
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
    vectors: np.ndarray,
    groups: Sequence[str],
    threshold: float,
    *,
    must_link: Sequence[Sequence[int]] = (),
    cannot_link: Iterable[tuple[int, int]] = (),
    exclusive: Sequence[int] = (),
    low: Optional[float] = None,
    agree: Optional[Callable[[list[int], list[int]], bool]] = None,
) -> list[list[int]]:
    """Агломеративная кластеризация (средняя связь), цепочка ближайших соседей.

    Слияние разрешено, пока среднее попарное сходство кластеров ≥ ``threshold``
    и в них нет лиц одной картинки (``groups`` — ключ картинки на лицо).
    Возвращает списки индексов, порядок — по первому индексу.

    Ручные ограничения: ``must_link`` — группы индексов, сливаются до начала (решение человека
    сильнее правила «одна картинка»); ``cannot_link`` — пары, которые не окажутся в одном кластере;
    ``exclusive`` — индексы, попарно запрещённые (лица разных ручных персон). Серая зона:
    сходство в [``low``, ``threshold``) сливает, только если ``agree(члены a, члены b)``.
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
    for i, j in cannot_link:
        conflict[int(i), int(j)] = conflict[int(j), int(i)] = True
    if len(exclusive) > 1:
        ex = np.asarray(sorted({int(i) for i in exclusive}), dtype=np.int64)
        conflict[np.ix_(ex, ex)] = True
    np.fill_diagonal(conflict, True)
    sizes = np.ones(n, dtype=np.int64)
    active = np.ones(n, dtype=bool)
    finished = np.zeros(n, dtype=bool)
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    head = list(range(n))  # индекс → текущий кластер (после принудительных слияний)

    def cluster_of(i: int) -> int:
        while head[i] != i:
            head[i] = head[head[i]]
            i = head[i]
        return i

    for items in must_link:
        items = [int(i) for i in items]
        for other in items[1:]:
            a, b = cluster_of(items[0]), cluster_of(other)
            if a != b:
                keep = _merge(a, b, raw, conflict, sizes, active, members)
                head[a] = head[b] = keep
    gray_zone = low is not None and agree is not None and low < threshold
    floor = float(low) if gray_zone else float(threshold)
    # серая зона: пары, где вторые модели не согласились (до следующего слияния любого из двух)
    refused = np.zeros((n, n), dtype=bool) if gray_zone else None
    accepted: set[tuple[int, int]] = set()
    chain: list[int] = []

    def best_neighbour(a: int) -> tuple[int, float]:
        mask = conflict[a] | ~active | finished
        if refused is not None:
            mask = mask | refused[a]
        row = np.where(mask, -np.inf, raw[a])
        b = int(np.argmax(row))
        return b, float(row[b])

    def next_neighbour(a: int) -> tuple[int, float]:
        """Лучший сосед; ниже основного порога — только с согласия вторых моделей."""
        while True:
            b, similarity = best_neighbour(a)
            if not np.isfinite(similarity) or similarity >= threshold or similarity < floor:
                return b, similarity
            key = (min(a, b), max(a, b))
            if key in accepted:
                return b, similarity
            assert agree is not None and refused is not None
            if agree(sorted(members[a]), sorted(members[b])):
                accepted.add(key)
                return b, similarity
            refused[a, b] = refused[b, a] = True

    def merge(a: int, b: int) -> None:
        keep = _merge(a, b, raw, conflict, sizes, active, members)
        if refused is not None:
            # состав изменился — согласие пересмотреть заново
            refused[keep, :] = False
            refused[:, keep] = False
            accepted.difference_update({k for k in accepted if a in k or b in k})

    while True:
        if not chain:
            open_ids = np.nonzero(active & ~finished)[0]
            if len(open_ids) == 0:
                break
            chain.append(int(open_ids[0]))
        a = chain[-1]
        b, similarity = next_neighbour(a)
        if not np.isfinite(similarity) or similarity < floor:
            # у a нет соседа выше порога; при средней связи сходство к
            # объединениям не растёт, значит, a уже не сольётся никогда
            finished[a] = True
            chain.pop()
            continue
        if len(chain) >= 2:
            previous = chain[-2]
            # ничья — в пользу предыдущего звена; сосед, уже стоящий в цепочке,
            # возможен только при равных сходствах — тогда тоже сливаем с предыдущим
            tie = (raw[a, previous] >= similarity and not conflict[a, previous]
                   and not (refused is not None and refused[a, previous]))
            if b == previous or tie or b in chain:
                chain.pop()
                chain.pop()
                merge(a, previous)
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
) -> int:
    """Слить b в a: формула Ланса–Уильямса для средней связи. Вернуть номер оставшегося кластера."""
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
    return keep


def greedy_cluster(
    vectors: np.ndarray,
    groups: Sequence[str],
    threshold: float,
    order: Optional[Sequence[int]] = None,
    *,
    must_link: Sequence[Sequence[int]] = (),
    cannot_link: Iterable[tuple[int, int]] = (),
    exclusive: Sequence[int] = (),
    low: Optional[float] = None,
    agree: Optional[Callable[[list[int], list[int]], bool]] = None,
) -> list[list[int]]:
    """Однопроходная «лидерная» кластеризация: O(n·k), для очень больших наборов.

    Порядок ``order`` важен: лучшие по качеству лица первыми задают центроиды. Ограничения и серая
    зона — как у ``average_linkage``: группа ``must_link`` присоединяется целиком (по среднему
    вектору группы), в персону, где есть запрещённое ей лицо, не идёт.
    """
    n = len(groups)
    data = np.asarray(vectors, dtype=np.float32).reshape(n, -1) if n else np.zeros((0, 0))
    index = PersonIndex(data.shape[1] if n else None)
    clusters: dict[int, list[int]] = {}
    images: dict[int, set[str]] = defaultdict(set)
    owner: dict[int, int] = {}  # индекс → персона (уже разложенные)
    unit_of: dict[int, list[int]] = {}
    for items in must_link:
        unit = sorted({int(i) for i in items})
        for i in unit:
            unit_of[i] = unit
    forbid: dict[int, set[int]] = defaultdict(set)
    for i, j in cannot_link:
        forbid[int(i)].add(int(j))
        forbid[int(j)].add(int(i))
    ex = {int(i) for i in exclusive}
    gray_zone = low is not None and agree is not None and low < threshold
    floor = float(low) if gray_zone else float(threshold)
    next_id = 0
    for i in order if order is not None else range(n):
        if i in owner:
            continue
        unit = unit_of.get(int(i), [int(i)])
        vector = data[unit].mean(axis=0, keepdims=True) if len(unit) > 1 else data[i : i + 1]
        sims = index.similarities(vector).reshape(-1)
        banned = {owner[j] for u in unit for j in forbid.get(u, ()) if j in owner}
        if ex & set(unit):
            banned |= {owner[j] for j in ex if j in owner and j not in unit}
        unit_images = {groups[u] for u in unit}
        best_id: Optional[int] = None
        person_ids = index.person_ids
        for col in np.argsort(-sims):
            if sims[col] < floor:
                break
            person_id = person_ids[int(col)]
            if person_id in banned or unit_images & images[person_id]:
                continue  # там «другой человек» или уже есть лицо с той же картинки
            if sims[col] < threshold and not agree(sorted(clusters[person_id]), unit):  # type: ignore[misc]
                continue
            best_id = person_id
            break
        for u in unit:
            if best_id is None:
                best_id = next_id
                next_id += 1
                index.add_person(best_id, data[u])
                clusters[best_id] = []
            else:
                index.add_member(best_id, data[u])
            clusters[best_id].append(u)
            images[best_id].add(groups[u])
            owner[u] = best_id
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


def _constraint_plan(cons: IdentityConstraints, face_ids: Sequence[int]
                     ) -> tuple[list[list[int]], list[tuple[int, int]], list[int], dict[int, int]]:
    """Ограничения в индексах списка лиц: (группы must-link, пары cannot-link, попарно запрещённые
    представители ручных персон, индекс → ручная персона)."""
    if not cons:
        return [], [], [], {}
    pos = {int(f): i for i, f in enumerate(face_ids)}
    by_root: dict[int, list[int]] = defaultdict(list)
    for i, f in enumerate(face_ids):
        by_root[cons.root(f)].append(i)
    must = [items for items in by_root.values() if len(items) > 1]
    cannot: set[tuple[int, int]] = set()
    for root, items in by_root.items():
        for other in cons.forbidden(face_ids[items[0]]):
            j = pos.get(int(other))
            if j is not None and cons.root(face_ids[j]) != root:
                cannot.add((min(items[0], j), max(items[0], j)))
    labels: dict[int, int] = {}
    reps: dict[int, int] = {}
    for items in by_root.values():
        label = cons.label(face_ids[items[0]])
        if label is None:
            continue
        for i in items:
            labels[i] = label
        reps.setdefault(label, items[0])
    return must, sorted(cannot), sorted(reps.values()), labels


def recluster_all(
    db: Database,
    threshold: float,
    *,
    max_faces: int,
    now: float,
    model: Optional[str] = None,
    consensus: bool = True,
) -> dict[str, object]:
    """Пересобрать persons/face_person по всем подходящим лицам одной транзакцией.

    Ручные решения о личности — жёсткие ограничения (``load_identity_constraints``): кластер с
    лицами, перенесёнными человеком в персону, получает её номер. ``consensus`` — серая зона порога
    с согласием вторых моделей (``low_threshold``)."""
    model = primary_model(db, model)
    faces = eligible_faces(db, model)
    face_ids = [f[0] for f in faces]
    groups = [f[1] for f in faces]
    vectors = (
        np.vstack([f[2].reshape(1, -1) for f in faces]) if faces else np.zeros((0, 0))
    )
    cons = load_identity_constraints(db)
    must, cannot, exclusive, labels = _constraint_plan(cons, face_ids)
    low = low_threshold(model, threshold) if consensus else None
    agree = None
    if low is not None:
        checker = Consensus(db, consensus_models(model))

        def agree(a: list[int], b: list[int]) -> bool:
            return checker.agree([face_ids[i] for i in a], [face_ids[i] for i in b])

    if not faces:
        clusters: list[list[int]] = []
        method = "none"
    elif len(faces) <= max_faces:
        clusters = average_linkage(vectors, groups, threshold, must_link=must, cannot_link=cannot,
                                   exclusive=exclusive, low=low, agree=agree)
        method = "average_linkage"
    else:
        totals = _totals(db, face_ids)
        order = sorted(range(len(faces)), key=lambda i: (-totals.get(face_ids[i], 0.0), i))
        clusters = greedy_cluster(vectors, groups, threshold, order, must_link=must, cannot_link=cannot,
                                  exclusive=exclusive, low=low, agree=agree)
        method = "greedy"
    old = {
        int(r["face_id"]): int(r["person_id"])
        for r in db.query_all("SELECT face_id, person_id FROM face_person")
    }
    # ручная персона — номер кластера с её лицами; остальным — по наибольшему пересечению
    pinned: list[Optional[int]] = [next((labels[i] for i in items if i in labels), None) for items in clusters]
    taken = {p for p in pinned if p is not None}
    old_person = [None if old.get(face_id) in taken else old.get(face_id) for face_id in face_ids]
    reuse = match_old_ids(clusters, old_person)
    reuse = [p if p is not None else r for p, r in zip(pinned, reuse, strict=True)]
    existing = {int(r["person_id"]) for r in db.query_all("SELECT person_id FROM persons")}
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
            elif person_id not in existing:
                # ручная персона, которой уже нет (лица уходили из анализа) — тот же номер снова
                db.execute(
                    "INSERT INTO persons (person_id, centroid, n_faces, embedder, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (person_id, blob, len(items), model, now, now),
                )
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
        _save_settings(db, settings_fingerprint(model, threshold, consensus=consensus), now)
        # годные лица без вектора основной модели — на этап embed (вектор → этап cluster)
        queued = requeue_missing_vectors(db, model)
    return {"faces": len(faces), "persons": len(clusters), "method": method, "removed": len(stale),
            "manual_groups": len(must), "manual_apart": len(cannot), "consensus_low": low,
            "queued_embed": queued}


# --- отпечаток настроек личности: сменились — полная перекластеризация -----------------------

# 2: ручные решения о личности — ограничения; серая зона порога с согласием вторых моделей (D-NEW)
ALGO_VERSION = 2
SETTINGS_KEY = "cluster_settings"


def settings_fingerprint(model: str, threshold: float, *, consensus: bool = True) -> dict[str, object]:
    """Настройки, от которых зависит состав персон (модель, пороги, вторые модели, алгоритм)."""
    low = low_threshold(model, threshold) if consensus else None
    return {"algo": ALGO_VERSION, "model": model, "threshold": round(float(threshold), 4),
            "low": None if low is None else round(low, 4),
            "consensus": {m: round(t, 4) for m, t in sorted(consensus_models(model).items())} if low else {}}


def _load_settings(db: Database) -> Optional[dict[str, object]]:
    try:
        row = db.query_one("SELECT value_json FROM analysis_state WHERE key = ?", (SETTINGS_KEY,))
    except Exception:  # noqa: BLE001 — база до миграции 022
        return None
    if row is None:
        return None
    try:
        value = json.loads(row["value_json"])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _save_settings(db: Database, value: dict[str, object], now: float) -> None:
    try:
        db.execute("INSERT INTO analysis_state (key, value_json, updated_at) VALUES (?, ?, ?) "
                   "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
                   (SETTINGS_KEY, json.dumps(value, sort_keys=True), now))
    except Exception:  # noqa: BLE001 — база до миграции 022: без отпечатка (пересоберёт по смене модели)
        pass


def recluster_reason(db: Database, cfg: Any, *, now: float) -> Optional[str]:
    """Нужна ли полная перекластеризация перед этапом cluster (None — нет) и почему — словами.

    Персоны построены другой моделью личности, сменились порог / нижний порог (LFW) / пороги вторых
    моделей / алгоритм — пересобрать (ручные решения — ограничения, их ``recluster_all`` соблюдает).
    Персон ещё нет — пересобирать нечего: отпечаток просто записывается. ``cfg`` — AnalysisConfig
    (``cluster_embedder``, ``threshold_for``)."""
    preferred = getattr(cfg, "cluster_embedder", None)
    model = primary_model(db, preferred)
    switched = persons_on_other_model(db, model)
    if switched:
        return f"эмбеддер {model}, а {switched} персон построены другим"
    threshold_for = getattr(cfg, "threshold_for", None)
    threshold = float(threshold_for(model)) if callable(threshold_for) else float(cfg.cluster_threshold)  # type: ignore[attr-defined]
    want = settings_fingerprint(model, threshold)
    have = _load_settings(db)
    if have == want:
        broken = {k: v for k, v in manual_violations(db).items() if v}
        if broken:
            names = {"manual_moved_elsewhere": "перенесённых лиц не на месте",
                     "manual_apart_together": "пар «разные люди» в одной персоне",
                     "manual_same_split": "групп «один человек» в разных персонах"}
            return "ручные решения ещё не применены: " + ", ".join(f"{names[k]} {v}" for k, v in broken.items())
        return None
    if db.query_one("SELECT 1 AS x FROM face_person LIMIT 1") is None:
        # персон нет — пересобирать нечего; отпечаток запишет этап cluster (plan_image) той моделью,
        # чьи векторы у лиц окажутся (до этапа embed их может не быть вовсе)
        if have is not None:
            with db.transaction():
                db.execute("DELETE FROM analysis_state WHERE key = ?", (SETTINGS_KEY,))
        return None
    if have is None:
        # разовая пересборка после обновления (D-NEW): копия базы перед ней, как перед миграцией
        try:
            from ..db.migrations import pre_migration_backup

            pre_migration_backup(db, "pre-identity-recluster")
        except Exception:  # noqa: BLE001 — нет места / права: пересборка производных таблиц и без копии
            pass
        return "первый проход с ручными решениями и согласием моделей"
    changed = [k for k in ("model", "threshold", "low", "consensus", "algo") if have.get(k) != want.get(k)]
    names = {"model": "модель", "threshold": "порог", "low": "нижний порог",
             "consensus": "пороги вторых моделей", "algo": "алгоритм"}
    return "сменились настройки личности: " + ", ".join(
        f"{names[k]} {have.get(k)!r} → {want.get(k)!r}" for k in changed)


# --- инкрементально: лица одной картинки с ручными ограничениями и согласием моделей ------------


def _persons_of(db: Database, face_ids: Iterable[int]) -> dict[int, int]:
    ids = sorted({int(f) for f in face_ids})
    out: dict[int, int] = {}
    for start in range(0, len(ids), 900):
        chunk = ids[start:start + 900]
        for r in db.query_all(f"SELECT face_id, person_id FROM face_person WHERE face_id IN "
                              f"({','.join('?' * len(chunk))})", chunk):
            out[int(r["face_id"])] = int(r["person_id"])
    return out


def plan_image(db: Database, face_ids: Sequence[int], vectors: np.ndarray, index: PersonIndex,
               threshold: float, *, model: Optional[str] = None, consensus: bool = True,
               constraints: Optional[IdentityConstraints] = None) -> list[Assignment]:
    """``assign_image_faces`` с ручными решениями и серой зоной порога — точка входа этапа cluster.

    Лицо, перенесённое человеком (или в группе «один человек» с лицом в персоне), идёт в ту
    персону; в персону, где есть лицо «другой человек», не идёт; ниже основного порога (до LFW-порога)
    присоединяется только при согласии вторых моделей."""
    if not len(face_ids):
        return []
    model = primary_model(db, model)
    if _load_settings(db) is None:
        # персоны начинают строиться при этих настройках (полной перекластеризации не было)
        _save_settings(db, settings_fingerprint(model, threshold, consensus=consensus), time.time())
    cons = constraints if constraints is not None else load_identity_constraints(db)
    forced: dict[int, int] = {}
    blocked: dict[int, set[int]] = {}
    if cons:
        known = set(index.person_ids)
        for row, face in enumerate(face_ids):
            label = cons.label(face)
            if label is not None and label in known:
                forced[row] = label
            else:
                mates = cons.members(face) - {int(face)}
                where = _persons_of(db, mates) if mates else {}
                if where:
                    target = Counter(where.values()).most_common(1)[0][0]
                    if target in known:
                        forced[row] = target
            apart = cons.forbidden(face)
            if apart:
                blocked[row] = set(_persons_of(db, apart).values())
            if label is not None:
                # лица других ручных персон — другие люди
                others = {f for f, p in cons.pins.items() if p != label}
                if others:
                    blocked.setdefault(row, set()).update(_persons_of(db, others).values())
            if row in forced and forced[row] in blocked.get(row, ()):
                del forced[row]  # противоречие ручных решений — решает модель (там, куда можно)
    low = low_threshold(model, threshold) if consensus else None
    agree = None
    if low is not None:
        checker = Consensus(db, consensus_models(model))

        def agree(face: int, person: int) -> bool:
            members = [int(r["face_id"]) for r in db.query_all(
                "SELECT face_id FROM face_person WHERE person_id = ?", (person,))]
            return checker.agree([face], members)

    return assign_image_faces(face_ids, vectors, index, threshold, forced=forced, blocked=blocked, low=low,
                              agree=agree)


# --- годность лица сменилась: персоны и очередь (п. 10 ревью 2026-12-04) ------------------------

_IMAGE_OK_SQL = "a.near_dup_of IS NULL AND COALESCE(a.status, '') != 'rejected'"


def sync_eligibility(db: Database, face_ids: Iterable[int], now: float, *,
                     model: Optional[str] = None) -> dict[str, object]:
    """Согласовать лица с персонами после смены ``reject_reason`` (этап качества, «всё же годное»,
    перепроверки порогов). Без своей транзакции (вызывать внутри транзакции вызывающего).

    * Лицо стало негодным (причина из ``CLUSTER_EXCLUDED``, снимок отбракован или почти-дубль) и
      состоит в персоне — убрать из персоны (``detach_faces``): лучшим кадром оно больше не будет.
    * Лицо годное и без персоны — снова в очередь: есть вектор основной модели — этап cluster,
      нет — этап embed (досчитает вектор и поставит cluster).

    Лучшие кадры после этого — ``update_best_shots`` (вызывающий, после своей транзакции).
    Вернуть ``{"detached": [лица], "persons": [задетые персоны], "queued": {sha: этап}}``."""
    from .jobs import STAGE_CLUSTER, STAGE_EMBED, JobQueue

    ids = sorted({int(f) for f in face_ids})
    out: dict[str, object] = {"detached": [], "persons": [], "queued": {}}
    if not ids:
        return out
    model = primary_model(db, model)
    rows = []
    for start in range(0, len(ids), 900):
        chunk = ids[start:start + 900]
        rows += db.query_all(
            f"SELECT f.face_id, f.sha256, f.reject_reason, ({_IMAGE_OK_SQL}) AS image_ok, "
            f"fp.person_id AS person_id, "
            f"EXISTS (SELECT 1 FROM face_embeddings e WHERE e.face_id = f.face_id AND e.model_name = ?) AS has_vec "
            f"FROM faces f LEFT JOIN analysis_images a ON a.sha256 = f.sha256 "
            f"LEFT JOIN face_person fp ON fp.face_id = f.face_id "
            f"WHERE f.face_id IN ({','.join('?' * len(chunk))})", (model, *chunk))
    detach = [int(r["face_id"]) for r in rows
              if r["person_id"] is not None and not (is_cluster_eligible(r["reject_reason"]) and r["image_ok"])]
    if detach:
        out["persons"] = detach_faces(db, detach, now, model=model)
        out["detached"] = detach
    queue = JobQueue(db, now=lambda: now)
    queued: dict[str, str] = {}
    for r in rows:
        if r["person_id"] is not None or not is_cluster_eligible(r["reject_reason"]) or not r["image_ok"]:
            continue
        sha = str(r["sha256"])
        stage = STAGE_CLUSTER if r["has_vec"] else STAGE_EMBED
        if queued.get(sha) == STAGE_EMBED:
            continue
        queue.requeue_one(sha, stage)
        queued[sha] = stage
    out["queued"] = queued
    return out


def requeue_face(db: Database, face_id: int, *, now: Optional[float] = None,
                 model: Optional[str] = None) -> Optional[str]:
    """Лицо стало годным — поставить его снимок туда, где лицо попадёт в персону (вместо ``enqueue``,
    который уже выполненное задание не трогает). Вернуть этап (cluster / embed) или None — лицо уже
    в персоне или негодно (тогда, если было в персоне, оно убрано оттуда). Без своей транзакции."""
    import time as _time

    result = sync_eligibility(db, [face_id], _time.time() if now is None else now, model=model)
    queued = result["queued"]
    assert isinstance(queued, dict)
    return next(iter(queued.values()), None)


def requeue_missing_vectors(db: Database, model: Optional[str] = None) -> int:
    """Годные лица без вектора основной модели — их снимки на этап embed (смена модели, ручные лица)."""
    from .jobs import STAGE_EMBED, JobQueue

    model = primary_model(db, model)
    if not db.query_one("SELECT 1 AS x FROM face_embeddings WHERE model_name = ? LIMIT 1", (model,)):
        return 0  # векторов модели личности ещё нет вовсе — ждать этапа embed как обычно
    rows = db.query_all(
        f"SELECT DISTINCT f.sha256 FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 "
        f"WHERE (f.reject_reason IS NULL OR f.reject_reason NOT IN ({_EXCLUDED_SQL})) AND {_IMAGE_OK_SQL} "
        f"AND NOT EXISTS (SELECT 1 FROM face_embeddings e WHERE e.face_id = f.face_id AND e.model_name = ?)",
        (model,))
    queue = JobQueue(db)
    return sum(int(queue.requeue_one(str(r["sha256"]), STAGE_EMBED)) for r in rows)


def membership_problems(db: Database, model: Optional[str] = None) -> dict[str, int]:
    """Для проверки полноты: негодные лица в персонах, годные с вектором вне персон, нарушенные ручные
    решения (лица «разные люди» в одной персоне; перенесённое лицо не в своей персоне)."""
    model = primary_model(db, model)
    row = db.query_one(
        f"SELECT COUNT(*) AS n FROM face_person fp JOIN faces f ON f.face_id = fp.face_id "
        f"LEFT JOIN analysis_images a ON a.sha256 = f.sha256 "
        f"WHERE (f.reject_reason IN ({_EXCLUDED_SQL}) OR a.sha256 IS NULL OR NOT ({_IMAGE_OK_SQL}))")
    ineligible = int(row["n"]) if row else 0
    row = db.query_one(
        f"SELECT COUNT(*) AS n FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 "
        f"WHERE (f.reject_reason IS NULL OR f.reject_reason NOT IN ({_EXCLUDED_SQL})) AND {_IMAGE_OK_SQL} "
        f"AND f.face_id NOT IN (SELECT face_id FROM face_person) "
        f"AND EXISTS (SELECT 1 FROM face_embeddings e WHERE e.face_id = f.face_id AND e.model_name = ?)", (model,))
    orphans = int(row["n"]) if row else 0
    return {"ineligible_in_persons": ineligible, "eligible_outside": orphans, **manual_violations(db)}


def manual_violations(db: Database, constraints: Optional[IdentityConstraints] = None) -> dict[str, int]:
    """Где персоны расходятся с ручными решениями: перенесённое лицо не в своей персоне, лица
    «разные люди» в одной персоне, группа «один человек» в разных персонах. Ручное решение,
    записанное после последней кластеризации (флаг «тот же человек?», пара «не один человек»),
    так и выглядит — его применит полная перекластеризация (``recluster_reason``)."""
    cons = constraints if constraints is not None else load_identity_constraints(db)
    moved = apart = split = 0
    if cons:
        where = _persons_of(db, cons._parent)
        moved = sum(1 for f, p in cons.pins.items() if f in where and where[f] != p)
        by_person: dict[int, list[int]] = defaultdict(list)
        for f, p in where.items():
            by_person[p].append(f)
        for faces in by_person.values():
            apart += sum(1 for i, a in enumerate(faces) for b in faces[i + 1:] if cons.cannot(a, b))
        split = sum(1 for group in cons.groups() if len({where[f] for f in group if f in where}) > 1)
    return {"manual_moved_elsewhere": moved, "manual_apart_together": apart, "manual_same_split": split}


def prune_empty_persons(db: Database, person_ids: Iterable[int]) -> list[int]:
    """Персоны без лиц (после переноса/объединения) — убрать: производные строки, как в
    ``recluster_all``; иначе число людей завышено, а лучший кадр указывал бы на чужое лицо."""
    out = []
    for person_id in sorted({int(p) for p in person_ids}):
        if db.query_one("SELECT 1 AS x FROM face_person WHERE person_id = ? LIMIT 1", (person_id,)) is None:
            db.execute("DELETE FROM persons WHERE person_id = ?", (person_id,))
            out.append(person_id)
    return out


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
        # негодное лицо (не лицо, мелкое, не живое…) лучшим кадром не бывает, даже если ещё в персоне
        kept = [m for m in members if m.face_id not in excluded and is_cluster_eligible(m.reject_reason)]
        # человек сам оставил лицо в группе дублей: «одно лицо» (D-064) скрывает остальные, новые тоже
        # (face_groups._one_per_person) — лучший кадр из оставленных им, иначе ★ стояла бы на скрытом (D-078)
        by_human = [m for m in kept if m.face_id in kept_by_human]
        chosen = manual.get(person_id)
        if chosen is not None and any(m.face_id == chosen and is_cluster_eligible(m.reject_reason) for m in members):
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
