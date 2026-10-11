"""Курсор: ломаная/кривая к цели, не телепорт."""

from __future__ import annotations

import math
import random
from typing import Optional

from .timing import scaled_randint, wait_ms

# Playwright не показывает системный курсор: красная точка ездит за mouse.move
# парсера. Мышь человека до неё не доходит — её гасит щит (input_guard).
CURSOR_OVERLAY_JS = """
() => {
  if (window.__photoParserCursor) return;
  const el = document.createElement('div');
  el.setAttribute('data-photo-parser-cursor', '1');
  el.style.cssText = [
    'position:fixed',
    'left:0',
    'top:0',
    'width:18px',
    'height:18px',
    'margin:-4px 0 0 -4px',
    'border:2px solid #111',
    'border-radius:50%',
    'background:#ff3b30',
    'box-shadow:0 0 0 2px #fff, 0 2px 10px rgba(0,0,0,.45)',
    'pointer-events:none',
    'z-index:2147483647',
  ].join(';');
  const mount = () => {
    const root = document.documentElement || document.body;
    if (root && el.parentNode !== root) root.appendChild(el);
  };
  mount();
  document.addEventListener('mousemove', (e) => {
    mount();
    el.style.transform = 'translate(' + e.clientX + 'px,' + e.clientY + 'px)';
  }, true);
  window.__photoParserCursor = el;
}
"""

_last_xy: dict[int, tuple[float, float]] = {}


def _key(page) -> int:
    return id(page)


def last_xy(page, default: tuple[float, float] = (96.0, 120.0)) -> tuple[float, float]:
    return _last_xy.get(_key(page), default)


def remember_xy(page, x: float, y: float) -> None:
    _last_xy[_key(page)] = (float(x), float(y))


def bezier2(
    start: tuple[float, float],
    control: tuple[float, float],
    end: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    return (
        u * u * start[0] + 2 * u * t * control[0] + t * t * end[0],
        u * u * start[1] + 2 * u * t * control[1] + t * t * end[1],
    )


def path_points(
    start: tuple[float, float],
    end: tuple[float, float],
    rng: random.Random,
    *,
    steps: Optional[int] = None,
) -> list[tuple[float, float]]:
    """Точки квадратичной кривой со случайной «пузо» перпендикулярно отрезку."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dist = math.hypot(dx, dy) or 1.0
    if steps is None:
        steps = max(6, min(22, int(dist / 28) + rng.randint(4, 9)))
    nx, ny = -dy / dist, dx / dist
    bulge = dist * rng.uniform(0.08, 0.28) * rng.choice((-1.0, 1.0))
    mid = (0.5 * (start[0] + end[0]), 0.5 * (start[1] + end[1]))
    control = (mid[0] + nx * bulge, mid[1] + ny * bulge)
    points = [bezier2(start, control, end, i / steps) for i in range(1, steps + 1)]
    points[-1] = end
    return points


def move_to(
    page,
    x: float,
    y: float,
    rng: Optional[random.Random] = None,
) -> None:
    from .input_guard import own_input

    rng = rng or random.Random()
    start = last_xy(page)
    points = path_points(start, (float(x), float(y)), rng)
    for px, py in points:
        try:
            with own_input(page):
                page.mouse.move(px, py)
        except Exception:  # noqa: BLE001
            break
        wait_ms(page, scaled_randint(rng, 6, 22))
        remember_xy(page, px, py)
    remember_xy(page, x, y)


def click_locator(page, locator, rng: Optional[random.Random] = None) -> bool:
    """Довести курсор к центру элемента и кликнуть. False — запасной locator.click."""
    from .input_guard import own_input

    with own_input(page):
        return _click_locator(page, locator, rng)


def _click_locator(page, locator, rng: Optional[random.Random] = None) -> bool:
    rng = rng or random.Random()
    try:
        box = locator.bounding_box(timeout=800)
    except Exception:  # noqa: BLE001
        box = None
    if not box or box.get("width", 0) < 2 or box.get("height", 0) < 2:
        try:
            locator.click(timeout=1200)
            return True
        except Exception:  # noqa: BLE001
            return False
    tx = box["x"] + box["width"] * rng.uniform(0.35, 0.65)
    ty = box["y"] + box["height"] * rng.uniform(0.35, 0.65)
    move_to(page, tx, ty, rng)
    wait_ms(page, scaled_randint(rng, 40, 160))
    try:
        page.mouse.down()
        wait_ms(page, scaled_randint(rng, 35, 110))
        page.mouse.up()
        return True
    except Exception:  # noqa: BLE001
        try:
            locator.click(timeout=1200)
            return True
        except Exception:  # noqa: BLE001
            return False
