"""Случайные паузы между шагами."""

from __future__ import annotations

import random
from typing import Optional

# курсор / колесо / клик. Не применяется к settle/wait/quiet в начале страницы.
GESTURE_SPEED = 3.0


def scale_ms(milliseconds: int, speed: float = GESTURE_SPEED, *, floor: int = 1) -> int:
    """Сократить паузу жеста в ``speed`` раз."""
    if milliseconds <= 0:
        return 0
    return max(floor, int(round(milliseconds / speed)))


def scaled_randint(
    rng: random.Random,
    lo: int,
    hi: int,
    speed: float = GESTURE_SPEED,
) -> int:
    a = scale_ms(lo, speed)
    b = max(a, scale_ms(hi, speed))
    return rng.randint(a, b)


def jitter_ms(
    base: int,
    rng: Optional[random.Random] = None,
    *,
    lo: float = 0.55,
    hi: float = 2.1,
    extra_max: int = 0,
    floor: int = 120,
) -> int:
    """Пауза вокруг ``base``: коэффициент lo…hi плюс 0…extra_max мс."""
    rng = rng or random
    base = max(0, int(base))
    ms = int(base * rng.uniform(lo, hi)) if base else 0
    if extra_max > 0:
        ms += rng.randint(0, extra_max)
    return max(floor, ms) if ms or extra_max else 0


def wait_ms(page, milliseconds: int) -> None:
    ms = int(milliseconds)
    if ms <= 0:
        return
    try:
        page.wait_for_timeout(ms)
    except Exception:  # noqa: BLE001
        import time

        time.sleep(ms / 1000.0)
