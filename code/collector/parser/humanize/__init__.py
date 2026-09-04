"""Человекоподобные паузы, мышь и прокрутка.

Не антидетект «как в браузере пользователя», а чтобы скролл и клики
не были идеально ровными: джиттер пауз, колесо маленькими шагами,
иногда чуть назад, курсор по кривой к стрелке карусели.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .pointer import click_locator, move_to
from .scroll import human_scroll_down, inner_size
from .timing import GESTURE_SPEED, jitter_ms, wait_ms


@dataclass
class Humanize:
    """Параметры движения. ``enabled=False`` — старый ровный скролл/клик."""

    enabled: bool = True
    rng: random.Random = field(default_factory=random.Random)
    # база паузы после шага скролла (уже с GESTURE_SPEED); сверху extra_pause_max_ms
    pause_ms: int = 300
    extra_pause_max_ms: int = 730
    reverse_chance: float = 0.22
    wheel_ticks: tuple[int, int] = (2, 4)


def from_flag(enabled: bool) -> Humanize:
    return Humanize(enabled=bool(enabled))


__all__ = [
    "GESTURE_SPEED",
    "Humanize",
    "click_locator",
    "from_flag",
    "human_scroll_down",
    "inner_size",
    "jitter_ms",
    "move_to",
    "wait_ms",
]
