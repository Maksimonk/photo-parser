"""Функции анализа поодиночке и в любом сочетании: вход → результат + решение keep/reject + причина.

Функция — модуль с общим интерфейсом (``base.Feature``). Полный анализ — их композиция;
``--only pose,quality`` / ``--skip dedup`` выбирают подмножество. Зависимости
(поза и качество работают по найденным лицам) добавляются сами и помечаются как
служебные: их решения не применяются, если функцию не просили явно.

Функции:

* ``dedup`` — одинаковые и почти одинаковые снимки (sha256, dHash) внутри прогона;
* ``detect`` — лица (детекторы профиля → консенсус) и фильтр «лицо по делу»;
* ``pose`` — поза головы и фильтр «анфас» (конус); у неё несколько оценщиков:
  ``--pose-backend имя|ensemble|auto|all``;
* ``quality`` — резкость, экспозиция, размер, поза по 5 точкам (как в анализе);
* ``attributes`` — модели атрибутов профиля и их ансамбль (очки, маска, возраст…).
"""

from __future__ import annotations

from typing import Iterable, Optional

from .base import Feature, FeatureResult, FaceItem, ImageItem, RunContext

ORDER = ("dedup", "detect", "pose", "quality", "attributes")
REQUIRES = {"dedup": (), "detect": (), "pose": ("detect",), "quality": ("detect",), "attributes": ("detect",)}

__all__ = ["ORDER", "REQUIRES", "Feature", "FeatureResult", "FaceItem", "ImageItem", "RunContext",
           "create", "resolve"]


def parse_list(text: Optional[str]) -> list[str]:
    return [p.strip() for p in (text or "").split(",") if p.strip()]


def resolve(only: Iterable[str] = (), skip: Iterable[str] = ()) -> tuple[list[str], set[str]]:
    """(функции по порядку выполнения, запрошенные явно). Неизвестное имя — ValueError.

    ``only`` пусто — все; ``skip`` вычитается. Зависимости добавляются, но в «запрошенные»
    не входят (их решения не применяются).
    """
    only, skip = list(only), set(skip)
    for name in (*only, *skip):
        if name not in ORDER:
            raise ValueError(f"нет функции {name!r}; есть: {', '.join(ORDER)}")
    wanted = set(only or ORDER) - skip
    needed = set(wanted)
    for name in list(wanted):
        needed.update(REQUIRES[name])
    return [n for n in ORDER if n in needed], wanted


def create(name: str, ctx: RunContext) -> Feature:
    if name == "dedup":
        from .dedup import DedupFeature

        return DedupFeature(ctx)
    if name == "detect":
        from .detect import DetectFeature

        return DetectFeature(ctx)
    if name == "pose":
        from .pose import PoseFeature

        return PoseFeature(ctx)
    if name == "quality":
        from .quality import QualityFeature

        return QualityFeature(ctx)
    if name == "attributes":
        from .attributes import AttributesFeature

        return AttributesFeature(ctx)
    raise ValueError(f"нет функции {name!r}")
