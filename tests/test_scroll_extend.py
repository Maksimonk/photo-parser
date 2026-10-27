"""Лимит ленты: статистика захода и сколько ещё сделать."""

from __future__ import annotations

from parser.browser import (
    adaptive_scroll,
    ask_extend_feed,
    format_duration,
    format_feed_batch,
    parse_extend_amount,
    ru_count,
)


class FakeStore:
    def __init__(self, n: int = 0) -> None:
        self.saved = [None] * n


class FakePage:
    url = "https://example.com/feed"

    def __init__(self, store: FakeStore | None = None) -> None:
        self.store = store
        self.height = 8000
        self.at_bottom = False
        self.scroll_calls = 0

    def evaluate(self, script: str, arg=None):
        # главная область прокрутки (scroller.py): здесь всегда окно
        if "window.__ppScroller = " in script:
            return True
        if "__ppScroller.metrics" in script:
            return {"target": "window", "height": self.height, "top": 0, "client": 800, "atBottom": self.at_bottom}
        if "__ppScroller.rect" in script or "__ppScroller.reset" in script:
            return None
        if "__ppScroller.step" in script or "scrollBy" in script:
            self.scroll_calls += 1
            if self.store is not None:
                self.store.saved.append(None)
            return "window"
        if "scrollY" in script:
            return self.at_bottom
        if "scrollHeight" in script:
            return self.height
        return None

    def wait_for_timeout(self, ms: int) -> None:
        return None


def _scroll(page, store, **kwargs):
    return adaptive_scroll(
        page,
        capture=None,
        store=store,
        idle_rounds=99,
        pause_ms=0,
        reveal_carousels=False,
        humanize=None,
        **kwargs,
    )


def test_format_duration_and_batch():
    assert format_duration(12) == "12 с"
    assert format_duration(600) == "10 мин"
    assert format_duration(612) == "10 мин 12 с"
    assert ru_count(1, "прокрутка", "прокрутки", "прокруток") == "1 прокрутка"
    assert ru_count(2, "прокрутка", "прокрутки", "прокруток") == "2 прокрутки"
    assert ru_count(5, "прокрутка", "прокрутки", "прокруток") == "5 прокруток"
    assert ru_count(21, "картинка", "картинки", "картинок") == "21 картинка"
    line = format_feed_batch(500, 180, 603)
    assert line == "500 прокруток, 180 картинок за 10 мин 3 с"


def test_parse_extend_amount():
    assert parse_extend_amount("", 300) == (True, 300)
    assert parse_extend_amount("y", 300) == (True, 300)
    assert parse_extend_amount("0", 300) == (True, None)
    assert parse_extend_amount("n", 300) == (True, None)
    assert parse_extend_amount("120", 300) == (True, 120)
    assert parse_extend_amount("нет", 300) == (True, None)
    assert parse_extend_amount("abc", 300) == (False, None)


def test_scroll_limit_declined_stops(capsys):
    store = FakeStore()
    page = FakePage(store)
    asked: list[tuple] = []

    def confirm(kind: str, amount: int, batch: dict) -> bool:
        asked.append((kind, amount, batch["scrolls"], batch["images"]))
        return False

    scrolls, limited = _scroll(
        page, store, max_scrolls=3, max_seconds=0, max_images=0, confirm_extend=confirm
    )
    assert asked == [("scrolls", 3, 3, 3)]
    assert scrolls == 3
    assert limited
    assert page.scroll_calls == 3
    out = capsys.readouterr().out
    assert "лимит прокруток 3" in out
    assert "За этот заход:" in out
    assert "3 прокрутки" in out


def test_scroll_limit_custom_amount():
    store = FakeStore()
    page = FakePage(store)
    answers = [2, 0]

    def confirm(kind: str, amount: int, batch: dict) -> int:
        assert kind == "scrolls"
        return answers.pop(0)

    scrolls, limited = _scroll(
        page, store, max_scrolls=2, max_seconds=0, max_images=0, confirm_extend=confirm
    )
    assert scrolls == 4
    assert limited
    assert not answers


def test_image_limit_yes_then_no():
    store = FakeStore()
    page = FakePage(store)
    answers = [True, False]
    asked: list[tuple[str, int]] = []

    def confirm(kind: str, amount: int, batch: dict) -> bool:
        asked.append((kind, amount))
        return answers.pop(0)

    scrolls, limited = _scroll(
        page, store, max_scrolls=50, max_seconds=0, max_images=2, confirm_extend=confirm
    )
    assert asked == [("images", 2), ("images", 2)]
    assert scrolls == 4
    assert limited
    assert len(store.saved) == 4


def test_image_limit_declined_does_not_scroll():
    store = FakeStore(n=5)
    page = FakePage(store)

    scrolls, limited = _scroll(
        page,
        store,
        max_scrolls=20,
        max_seconds=0,
        max_images=5,
        confirm_extend=lambda kind, amount, batch: False,
    )
    assert scrolls == 0
    assert limited
    assert page.scroll_calls == 0


def test_time_limit_asks_scrolls_not_seconds(monkeypatch, capsys):
    store = FakeStore()
    page = FakePage(store)
    calls = {"n": 0}

    def now() -> float:
        calls["n"] += 1
        if calls["n"] == 1:
            return 0.0
        return 600.0

    monkeypatch.setattr("parser.browser.time.monotonic", now)
    asked: list[tuple] = []

    def confirm(kind: str, amount: int, batch: dict) -> bool:
        asked.append((kind, amount, round(batch["elapsed"]), batch["hit"]))
        return False

    scrolls, limited = _scroll(
        page, store, max_scrolls=50, max_seconds=10, max_images=0, confirm_extend=confirm
    )
    assert limited
    assert scrolls == 0
    assert asked == [("scrolls", 50, 600, "seconds")]
    out = capsys.readouterr().out
    assert "За этот заход:" in out
    assert "10 мин" in out


def test_time_limit_continue_by_scrolls(monkeypatch):
    store = FakeStore()
    page = FakePage(store)
    calls = {"n": 0}

    def now() -> float:
        calls["n"] += 1
        if calls["n"] == 1:
            return 0.0
        return 20.0

    monkeypatch.setattr("parser.browser.time.monotonic", now)
    answers = [3, 0]

    def confirm(kind: str, amount: int, batch: dict) -> int:
        assert kind == "scrolls"
        return answers.pop(0)

    scrolls, limited = _scroll(
        page, store, max_scrolls=50, max_seconds=10, max_images=0, confirm_extend=confirm
    )
    assert limited
    assert scrolls == 3
    assert not answers


def test_end_of_feed_does_not_ask():
    store = FakeStore()
    page = FakePage()
    page.at_bottom = True
    asked = []

    scrolls, limited = adaptive_scroll(
        page,
        capture=None,
        store=store,
        idle_rounds=1,
        max_scrolls=50,
        max_seconds=0,
        max_images=0,
        pause_ms=0,
        reveal_carousels=False,
        humanize=None,
        confirm_extend=lambda kind, amount, batch: asked.append((kind, amount)) or True,
    )
    assert asked == []
    assert not limited
    assert scrolls >= 1


def test_ask_extend_feed_without_tty(monkeypatch, capsys):
    monkeypatch.setattr("parser.browser.sys.stdin", None)
    assert ask_extend_feed("scrolls", 2000) is None
    assert "не спрашиваю" in capsys.readouterr().out


def test_ask_extend_feed_yes_uses_default(monkeypatch, capsys):
    monkeypatch.setattr("parser.browser.sys.stdin.isatty", lambda: True)

    def fake_input(prompt=""):
        print(prompt, end="")
        return "y"

    monkeypatch.setattr("builtins.input", fake_input)
    assert ask_extend_feed("images", 500) == 500
    out = capsys.readouterr().out
    assert "спарсить ещё 500 картинок? y/n" in out
    assert "или своё число" in out
    assert "Продолжаю ещё 500 картинок" in out
