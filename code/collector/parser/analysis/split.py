"""Разбиение выгрузки на train / val / test без утечки человека (решение владельца 4.12.2026).

Один человек — **компонента личности**: персоны (``face_person``), связанные

* ручным «один человек» (``manual_face_constraints`` вида ``same_person``, действующие);
* сходством выше порога слияния — пары лиц ``face_pairs`` с согласием всех моделей личности
  (``models_agree = 1``: ArcFace не ниже порога по LFW 0.2444 и SFace с FaceNet согласны), если
  человек не сказал про эту пару «это другой человек» (``different_person`` / ``not_same_person``).

Лицо без персоны — само по себе (или в компоненте, с которой связано парой). Вся компонента целиком
попадает в одну часть: лица одного человека с разных снимков и сайтов не окажутся и в обучении, и в
проверке.

Часть — по хэшу ``seed`` и **стабильного ключа компоненты** (наименьший ``face_id`` среди её лиц), а не
по порядку или числу людей: новые люди (новые лица — большие номера) не сдвигают уже разложенных.
Человек «переезжает» в другую часть, только если его компонента слилась с другой (новая связь — тогда
обе части человека обязаны оказаться вместе) или потеряла своё наименьшее лицо (перенос вручную). Доли
выполняются в среднем: на сотнях людей отклонение — несколько человек; точные числа — в манифесте.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

ALGO_VERSION = "identity-components/1"
PARTS = ("train", "val", "test")
DEFAULT_FRACTIONS = (0.8, 0.1, 0.1)
DEFAULT_SEED = 0
DEFINITION = ("компонента личности: персоны, связанные ручным «один человек» (manual_face_constraints "
              "same_person) или парой лиц с согласием всех моделей личности (face_pairs.models_agree = 1, "
              "без ручного «другой человек»); часть — по sha256(seed:наименьший face_id компоненты)")


@dataclass(frozen=True)
class SplitSettings:
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS
    seed: int = DEFAULT_SEED

    @classmethod
    def parse(cls, text: Optional[str] = None, seed: Optional[int] = None) -> "SplitSettings":
        """``80/10/10``, ``0.8,0.1,0.1`` или ``8:1:1`` → доли (сумма — 1). Пусто — 80/10/10."""
        fractions = DEFAULT_FRACTIONS
        if text not in (None, ""):
            raw = str(text).replace(",", "/").replace(":", "/").split("/")
            try:
                nums = [float(x) for x in raw]
            except ValueError:
                raise ValueError(f"доли {text!r}: нужно три числа, например 80/10/10") from None
            if len(nums) != 3 or any(x < 0 for x in nums) or sum(nums) <= 0:
                raise ValueError(f"доли {text!r}: нужно три неотрицательных числа, например 80/10/10")
            total = sum(nums)
            fractions = tuple(round(x / total, 6) for x in nums)  # type: ignore[assignment]
        return cls(fractions=fractions, seed=DEFAULT_SEED if seed is None else int(seed))

    def public(self) -> dict[str, Any]:
        return {"algorithm": ALGO_VERSION, "seed": self.seed, "parts": list(PARTS),
                "fractions": dict(zip(PARTS, self.fractions, strict=True)), "definition": DEFINITION}


Query = Callable[[str, Sequence[Any]], list[Any]]


def _query(source: Any) -> Query:
    """База анализа (``Database``) или ``sqlite3.Connection`` → функция «запрос → строки»."""
    if hasattr(source, "query_all"):
        return lambda sql, params=(): source.query_all(sql, tuple(params))
    return lambda sql, params=(): source.execute(sql, tuple(params)).fetchall()


def _rows(q: Query, sql: str) -> list[Any]:
    try:
        return q(sql, ())
    except Exception:  # noqa: BLE001 — таблицы нет в старой базе: связей этого вида нет
        return []


class _Union:
    def __init__(self) -> None:
        self.parent: dict[Any, Any] = {}

    def find(self, x: Any) -> Any:
        parent = self.parent
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: Any, b: Any) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb, key=repr)] = min(ra, rb, key=repr)


def identity_components(source: Any) -> tuple[dict[int, Any], dict[Any, int]]:
    """→ (лицо → узел, узел-корень компоненты → ключ компоненты = наименьший face_id).

    Узел — ``("p", person_id)`` для лица в персоне, иначе ``("f", face_id)``."""
    q = _query(source)
    node_of: dict[int, Any] = {}
    low: dict[Any, int] = {}
    for r in _rows(q, "SELECT face_id, person_id FROM face_person"):
        fid, node = int(r[0]), ("p", int(r[1]))
        node_of[fid] = node
        low[node] = min(low.get(node, fid), fid)

    def node(fid: int) -> Any:
        got = node_of.get(fid)
        if got is None:
            got = node_of[fid] = ("f", fid)
            low[got] = fid
        return got

    uf = _Union()
    for n in list(low):
        uf.find(n)
    forbidden = {(min(int(r[0]), int(r[1])), max(int(r[0]), int(r[1]))) for r in _rows(
        q, "SELECT face_a, face_b FROM manual_face_constraints WHERE superseded_by IS NULL "
           "AND kind = 'different_person'")}
    forbidden |= {(min(int(r[0]), int(r[1])), max(int(r[0]), int(r[1]))) for r in _rows(
        q, "SELECT face_a, face_b FROM face_dup_decisions WHERE superseded_by IS NULL "
           "AND decision = 'not_same_person'")}
    for r in _rows(q, "SELECT face_a, face_b FROM manual_face_constraints WHERE superseded_by IS NULL "
                      "AND kind = 'same_person'"):
        uf.union(node(int(r[0])), node(int(r[1])))
    for r in _rows(q, "SELECT face_a, face_b FROM face_pairs WHERE models_agree = 1"):
        a, b = int(r[0]), int(r[1])
        if (min(a, b), max(a, b)) in forbidden:
            continue
        uf.union(node(a), node(b))
    key: dict[Any, int] = {}
    for n, fid in low.items():
        root = uf.find(n)
        key[root] = min(key.get(root, fid), fid)
    roots = {n: uf.find(n) for n in low}
    return {fid: roots[n] for fid, n in node_of.items()}, key


def part_of(component_key: int, settings: SplitSettings) -> str:
    """Часть компоненты: равномерное число из sha256(seed:ключ) — по накопленным долям."""
    digest = hashlib.sha256(f"{settings.seed}:{int(component_key)}".encode()).hexdigest()
    u = int(digest[:15], 16) / float(16 ** 15)
    edge = 0.0
    for name, share in zip(PARTS, settings.fractions, strict=True):
        edge += share
        if u < edge:
            return name
    return next(name for name, share in reversed(list(zip(PARTS, settings.fractions, strict=True))) if share > 0)


def face_groups(source: Any, face_ids: Iterable[int]) -> dict[int, int]:
    """Лицо → ключ его компоненты личности (для кросс-проверки по группам и разбиения)."""
    roots, key = identity_components(source)
    return {int(f): key[roots[int(f)]] if int(f) in roots else int(f) for f in face_ids}


def assign(source: Any, face_ids: Iterable[int], settings: Optional[SplitSettings] = None
           ) -> tuple[dict[int, str], dict[str, Any]]:
    """Лицо → часть (train / val / test) и сводка для манифеста (числа лиц и компонент по частям)."""
    settings = settings or SplitSettings()
    groups = face_groups(source, face_ids)
    out = {f: part_of(k, settings) for f, k in groups.items()}
    faces = {p: 0 for p in PARTS}
    comps: dict[str, set[int]] = {p: set() for p in PARTS}
    for f, p in out.items():
        faces[p] += 1
        comps[p].add(groups[f])
    summary = {**settings.public(), "faces": faces, "components": {p: len(v) for p, v in comps.items()}}
    return out, summary
