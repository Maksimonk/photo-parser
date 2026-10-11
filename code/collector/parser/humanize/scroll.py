"""Прокрутка колесом: несколько мини-шагов и иногда чуть назад."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Optional

from .pointer import last_xy, move_to
from .timing import jitter_ms, scaled_randint, wait_ms

if TYPE_CHECKING:
    from . import Humanize


def inner_size(page) -> tuple[int, int]:
    try:
        size = page.evaluate(
            "() => [window.innerWidth || 1200, window.innerHeight || 800]"
        )
        return int(size[0]), int(size[1])
    except Exception:  # noqa: BLE001
        vp = getattr(page, "viewport_size", None) or {}
        return int(vp.get("width") or 1200), int(vp.get("height") or 800)


def _wheel(page, dy: int) -> None:
    if not dy:
        return
    from .input_guard import own_input

    try:
        with own_input(page):
            page.mouse.wheel(0, dy)
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        page.evaluate("dy => window.scrollBy(0, dy)", dy)
    except Exception:  # noqa: BLE001
        pass


def _pointer_in_page(page, rng: random.Random) -> None:
    width, height = inner_size(page)
    x, y = last_xy(page)
    nx = min(max(40, x + rng.randint(-36, 36)), max(80, width - 40))
    ny = min(max(40, y + rng.randint(-28, 28)), max(80, height - 40))
    if abs(nx - x) < 4 and abs(ny - y) < 4:
        nx = rng.randint(int(width * 0.25), int(width * 0.75))
        ny = rng.randint(int(height * 0.28), int(height * 0.72))
    move_to(page, nx, ny, rng)


def human_scroll_down(page, motion: Optional["Humanize"] = None) -> int:
    """Один «экран» вниз мини-шагами колеса. Возвращает нетто пикселей вниз."""
    from . import Humanize

    motion = motion or Humanize()
    rng = motion.rng
    _pointer_in_page(page, rng)
    _, height = inner_size(page)
    total = int(max(280, height * rng.uniform(0.52, 0.92)))
    lo, hi = motion.wheel_ticks
    ticks = rng.randint(lo, hi)
    remaining = total
    for i in range(ticks):
        if remaining <= 0:
            break
        if i == ticks - 1:
            part = remaining
        else:
            part = max(48, min(remaining, int(remaining * rng.uniform(0.22, 0.5))))
        _wheel(page, part)
        remaining -= part
        wait_ms(page, scaled_randint(rng, 45, 190))
    net = total
    if rng.random() < motion.reverse_chance:
        back = int(total * rng.uniform(0.08, 0.22))
        wait_ms(page, scaled_randint(rng, 70, 240))
        _wheel(page, -back)
        net -= back
        wait_ms(page, scaled_randint(rng, 50, 160))
    wait_ms(
        page,
        jitter_ms(
            motion.pause_ms,
            rng,
            extra_max=motion.extra_pause_max_ms,
        ),
    )
    return net
