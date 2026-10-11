"""Поиск почти-дубликатов по 64-битному dHash за сублинейное время.

Наивно каждую новую картинку сравнивают со всеми уже пройденными: O(n) на
картинку, O(n²) на прогон. Здесь — мульти-индекс по полосам (принцип
Дирихле): хэш режется на ``t + 1`` непересекающихся полос; если расстояние
Хэмминга ≤ t, то хотя бы одна полоса совпадает точно. Значит, кандидаты —
только картинки, у которых совпала какая-то полоса, и точное расстояние
считается лишь для них.

Сложность: построение O(n·(t+1)); запрос — O(t+1) обращений к словарям плюс
проверка кандидатов. Для случайных хэшей при t = 6 полоса ≈ 9 бит, и на
запрос приходится ≈ 7·n/512 кандидатов; на реальных фото хэши кучнее, но
порядок тот же. Индекс строится один раз за прогон из analysis_images
и дальше пополняется в памяти.

Каноном группы остаётся картинка с наибольшим разрешением (w·h); при
равенстве — та, что пришла раньше.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

HASH_BITS = 64


@dataclass(frozen=True)
class Match:
    key: str
    distance: int
    area: int


def _bands(threshold: int) -> list[tuple[int, int]]:
    """(сдвиг, маска) для t + 1 полос, покрывающих 64 бита почти поровну."""
    count = min(max(threshold, 0) + 1, HASH_BITS)
    base, extra = divmod(HASH_BITS, count)
    bands: list[tuple[int, int]] = []
    shift = 0
    for index in range(count):
        width = base + (1 if index < extra else 0)
        bands.append((shift, (1 << width) - 1))
        shift += width
    return bands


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
        self._bands = _bands(self.threshold) if self.enabled else []
        self._buckets: list[dict[int, set[str]]] = [dict() for _ in self._bands]
        self._hashes: dict[str, int] = {}
        self._areas: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._hashes)

    def __contains__(self, key: str) -> bool:
        return key in self._hashes

    def add(self, key: str, phash: str, area: int) -> None:
        value = parse_hash(phash)
        if value is None or not self.enabled:
            return
        if key in self._hashes:
            self.remove(key)
        self._hashes[key] = value
        self._areas[key] = int(area or 0)
        for (shift, mask), bucket in zip(self._bands, self._buckets):
            bucket.setdefault((value >> shift) & mask, set()).add(key)

    def remove(self, key: str) -> None:
        value = self._hashes.pop(key, None)
        self._areas.pop(key, None)
        if value is None:
            return
        for (shift, mask), bucket in zip(self._bands, self._buckets):
            band = (value >> shift) & mask
            members = bucket.get(band)
            if members is not None:
                members.discard(key)
                if not members:
                    del bucket[band]

    def query(self, phash: str, *, exclude: Optional[str] = None) -> list[Match]:
        """Все каноны в пределах порога, ближайшие первыми (при равенстве — крупнее)."""
        value = parse_hash(phash)
        if value is None or not self.enabled:
            return []
        candidates: set[str] = set()
        for (shift, mask), bucket in zip(self._bands, self._buckets):
            members = bucket.get((value >> shift) & mask)
            if members:
                candidates.update(members)
        candidates.discard(exclude or "")
        matches = []
        for key in candidates:
            distance = bin(value ^ self._hashes[key]).count("1")
            if distance <= self.threshold:
                matches.append(Match(key, distance, self._areas.get(key, 0)))
        matches.sort(key=lambda m: (m.distance, -m.area, m.key))
        return matches


@dataclass(frozen=True)
class DupDecision:
    """Итог для новой картинки: она дубликат ``canonical`` или сама канон.

    ``demote`` — бывший канон, который теперь становится дубликатом новой
    (новая картинка крупнее).
    """

    canonical: Optional[str]
    demote: Optional[str]


def decide(new_key: str, new_area: int, matches: list[Match]) -> DupDecision:
    if not matches:
        return DupDecision(canonical=None, demote=None)
    best = matches[0]
    if int(new_area) > best.area:
        return DupDecision(canonical=None, demote=best.key)
    return DupDecision(canonical=best.key, demote=None)
