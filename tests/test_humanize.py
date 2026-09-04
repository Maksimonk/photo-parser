"""Человекоподобные паузы, кривая мыши, откат скролла."""

from __future__ import annotations

import random

from parser.humanize import Humanize, human_scroll_down
from parser.humanize.pointer import CURSOR_OVERLAY_JS, bezier2, move_to, path_points
from parser.humanize.timing import jitter_ms, scale_ms


def test_jitter_stays_around_base():
    rng = random.Random(0)
    samples = [jitter_ms(900, rng, extra_max=0) for _ in range(40)]
    assert min(samples) >= 120
    assert max(samples) <= 900 * 2.1 + 1
    assert min(samples) != max(samples)


def test_bezier_path_is_not_a_straight_line():
    rng = random.Random(1)
    start, end = (10.0, 10.0), (400.0, 200.0)
    points = path_points(start, end, rng, steps=12)
    assert points[-1] == end
    assert len(points) == 12
    # хотя бы одна точка заметно не на прямой start→end
    dx, dy = end[0] - start[0], end[1] - start[1]
    off = 0.0
    for x, y in points[:-1]:
        # расстояние до прямой
        t = ((x - start[0]) * dx + (y - start[1]) * dy) / (dx * dx + dy * dy)
        px, py = start[0] + t * dx, start[1] + t * dy
        off = max(off, ((x - px) ** 2 + (y - py) ** 2) ** 0.5)
    assert off > 8
    mid = bezier2(start, (200, 400), end, 0.5)
    assert mid[1] > 150  # выпуклость вверх от контрольной точки


class FakePage:
    def __init__(self):
        self.wheels: list[int] = []
        self.moves: list[tuple[float, float]] = []
        self.waits: list[int] = []

    def evaluate(self, script, *args):
        if "innerWidth" in str(script):
            return [1280, 720]
        return None

    @property
    def mouse(self):
        return self

    def move(self, x, y):
        self.moves.append((x, y))

    def wheel(self, dx, dy):
        self.wheels.append(dy)

    def wait_for_timeout(self, ms):
        self.waits.append(ms)


def test_human_scroll_splits_and_sometimes_reverses():
    page = FakePage()
    rng = random.Random(3)
    motion = Humanize(enabled=True, rng=rng, pause_ms=200, extra_pause_max_ms=0, reverse_chance=1.0)
    net = human_scroll_down(page, motion)
    assert any(d > 0 for d in page.wheels)
    assert any(d < 0 for d in page.wheels)
    assert net < sum(d for d in page.wheels if d > 0)
    assert page.moves
    assert page.waits


def test_scale_ms_is_three_times_faster():
    assert scale_ms(900) == 300
    assert scale_ms(22) == 7


def test_cursor_steps_are_three_times_faster():
    page = FakePage()
    move_to(page, 400.0, 300.0, random.Random(0))
    assert page.moves and page.waits
    assert max(page.waits) <= scale_ms(22)


def test_cursor_overlay_script_tracks_mousemove():
    assert "mousemove" in CURSOR_OVERLAY_JS
    assert "data-photo-parser-cursor" in CURSOR_OVERLAY_JS
