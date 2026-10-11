"""Поиск почти-дубликатов по 64-битному dHash за сублинейное время.

Наивно каждую новую картинку сравнивают со всеми уже пройденными: O(n) на
картинку, O(n²) на прогон. Здесь — мульти-индекс (multi-index hashing):
хэш режется на 4 полосы по 16 бит, у каждой полосы свой словарь
«значение полосы → картинки». Если полное расстояние Хэмминга ≤ t, то по
принципу Дирихле хотя бы в одной полосе расстояние ≤ ⌊t/4⌋. Поэтому запрос
перебирает в каждой полосе все значения на расстоянии ≤ ⌊t/4⌋ от своего
(для t = 6 это 1 + 16 = 17 ключей на полосу, 68 обращений к словарям), и
точное расстояние считается только для найденных кандидатов.

Сложность: построение O(n·4) один раз за прогон; запрос — 4·Σₖ≤ᵣC(16,k)
обращений к словарям плюс проверка кандидатов. Для случайных хэшей при t = 6
кандидатов ≈ 4·17·n/65536 ≈ n/960 (на 100 тыс. картинок — около сотни);
реальные dHash кучнее, но порядок тот же. Индекс строится из analysis_images
при старте этапа и дальше пополняется в памяти.

Каноном группы остаётся картинка с наибольшим разрешением (w·h); при
равенстве — та, что пришла раньше.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Optional

HASH_BITS = 64
BAND_BITS = 16
BAND_COUNT = HASH_BITS // BAND_BITS
_BAND_MASK = (1 << BAND_BITS) - 1


@dataclass(frozen=True)
class Match:
    key: str
    distance: int
    area: int


def band_radius(threshold: int) -> int:
    """В какой окрестности искать внутри полосы: ⌊t / число полос⌋."""
    return max(threshold, 0) // BAND_COUNT


def flip_masks(radius: int) -> list[int]:
    """Все 16-битные маски с числом единиц ≤ radius (0 — сама полоса)."""
    masks = [0]
    for count in range(1, min(radius, BAND_BITS) + 1):
        for bits in combinations(range(BAND_BITS), count):
            mask = 0
            for bit in bits:
                mask |= 1 << bit
            masks.append(mask)
    return masks


def parse_hash(value: Optional[str]) -> Optional[int]:
    if not value:
        return None
    try:
        return int(value, 16)
    except (TypeError, ValueError):
        return None


class NearDupIndex:
    """Канонические картинки: ключ (sha256) → хэш и площадь."""

    def __init__(self, threshold: int):
        self.threshold = int(threshold)
        self.enabled = self.threshold >= 0
        self._flips = flip_masks(band_radius(self.threshold)) if self.enabled else []
        self._buckets: list[dict[int, set[str]]] = [dict() for _ in range(BAND_COUNT)]
        self._hashes: dict[str, int] = {}
        self._areas: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._hashes)

    def __contains__(self, key: str) -> bool:
        return key in self._hashes

    @staticmethod
    def _band(value: int, index: int) -> int:
        return (value >> (index * BAND_BITS)) & _BAND_MASK

    def add(self, key: str, phash: str, area: int) -> None:
        value = parse_hash(phash)
        if value is None or not self.enabled:
            return
        if key in self._hashes:
            self.remove(key)
        self._hashes[key] = value
        self._areas[key] = int(area or 0)
        for index, bucket in enumerate(self._buckets):
            bucket.setdefault(self._band(value, index), set()).add(key)

    def remove(self, key: str) -> None:
        value = self._hashes.pop(key, None)
        self._areas.pop(key, None)
        if value is None:
            return
        for index, bucket in enumerate(self._buckets):
            band = self._band(value, index)
            members = bucket.get(band)
            if members is not None:
                members.discard(key)
                if not members:
                    del bucket[band]

    def query(self, phash: str, *, exclude: Optional[str] = None) -> list[Match]:
        """Все каноны в пределах порога, ближайшие первыми (при равенстве — крупнее)."""
        value = parse_hash(phash)
        if value is None or not self.enabled or not self._hashes:
            return []
        candidates: set[str] = set()
        for index, bucket in enumerate(self._buckets):
            band = self._band(value, index)
            for flip in self._flips:
                members = bucket.get(band ^ flip)
                if members:
                    candidates.update(members)
        candidates.discard(exclude or "")
        matches = []
        for key in candidates:
            distance = (value ^ self._hashes[key]).bit_count()
            if distance <= self.threshold:
                matches.append(Match(key, distance, self._areas.get(key, 0)))
        matches.sort(key=lambda m: (m.distance, -m.area, m.key))
        return matches


@dataclass(frozen=True)
class DupDecision:
    """Итог для новой картинки: она дубликат ``canonical`` или сама канон.

    ``demote`` — бывшие каноны в пределах порога, которые меньше новой картинки
    и теперь становятся её дубликатами (все, а не только ближайший).
    """

    canonical: Optional[str]
    demote: tuple[str, ...] = ()


def decide(new_key: str, new_area: int, matches: list[Match]) -> DupDecision:
    """Канон группы — самая крупная картинка, а не ближайшая по хэшу.

    Ревью: при выборе по расстоянию новая картинка могла разжаловать маленький
    близкий канон и стать каноном рядом с более крупным, но дальним — два канона
    в пределах порога, одно лицо дважды в персоне.
    """
    if not matches:
        return DupDecision(canonical=None)
    best = max(matches, key=lambda m: (m.area, -m.distance, m.key))
    if int(new_area) > best.area:
        smaller = tuple(m.key for m in matches if m.area < int(new_area))
        return DupDecision(canonical=None, demote=smaller)
    return DupDecision(canonical=best.key)
