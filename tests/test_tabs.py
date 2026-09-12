"""Новая вкладка до закрытия старой; чужие popup режутся."""

from __future__ import annotations

import pytest

from parser.tabs import (
    install_popup_guard,
    open_url_in_new_tab,
    owned_new_page,
    set_popup_recorder,
)


class FakePage:
    def __init__(self, context, url="about:blank", boom=False):
        self.context = context
        self.url = url
        self.closed = False
        self.gotos: list[str] = []
        self.boom = boom
        self.attached = False
        self.opener = None

    def goto(self, url, **kwargs):
        if self.boom:
            raise RuntimeError("net down")
        self.gotos.append(url)
        self.url = url

    def close(self):
        self.closed = True

    def bring_to_front(self):
        pass

    def wait_for_function(self, *args, **kwargs):
        return None


class FakeContext:
    def __init__(self, boom_next=False):
        self.handlers: list = []
        self.created: list[FakePage] = []
        self.boom_next = boom_next

    def on(self, event, fn):
        self.handlers.append((event, fn))

    def new_page(self):
        page = FakePage(self, boom=self.boom_next)
        self.boom_next = False
        self.created.append(page)
        for event, fn in list(self.handlers):
            if event == "page":
                fn(page)
        return page


def test_unexpected_page_is_closed():
    ctx = FakeContext()
    install_popup_guard(ctx)
    popup = ctx.new_page()
    assert popup.closed


def test_unexpected_http_popup_is_recorded():
    ctx = FakeContext()
    install_popup_guard(ctx)
    seen: list[tuple[str, str]] = []
    set_popup_recorder(ctx, lambda url, source: seen.append((url, source)))
    opener = FakePage(ctx, url="https://site.example/page")
    popup = FakePage(ctx, url="https://ads.example/click")
    popup.opener = opener
    ctx.created.append(popup)
    for event, fn in list(ctx.handlers):
        if event == "page":
            fn(popup)
    assert popup.closed
    assert seen == [("https://ads.example/click", "https://site.example/page")]


def test_about_blank_popup_is_not_recorded():
    ctx = FakeContext()
    install_popup_guard(ctx)
    seen: list[tuple[str, str]] = []
    set_popup_recorder(ctx, lambda url, source: seen.append((url, source)))
    popup = ctx.new_page()
    assert popup.closed
    assert seen == []


def test_owned_page_is_kept():
    ctx = FakeContext()
    install_popup_guard(ctx)
    page = owned_new_page(ctx)
    assert not page.closed
    assert page.url == "about:blank"


def test_open_next_then_close_old():
    ctx = FakeContext()
    install_popup_guard(ctx)
    old = owned_new_page(ctx)
    old.url = "https://old.example/"
    attached: list = []

    nxt = open_url_in_new_tab(
        old,
        "https://new.example/",
        timeout_ms=1000,
        on_created=attached.append,
    )
    assert nxt.gotos == ["https://new.example/"]
    assert attached == [nxt]
    assert old.closed
    assert not nxt.closed


def test_failed_new_tab_keeps_old():
    ctx = FakeContext()
    install_popup_guard(ctx)
    old = owned_new_page(ctx)
    ctx.boom_next = True
    with pytest.raises(RuntimeError, match="net down"):
        open_url_in_new_tab(old, "https://new.example/", timeout_ms=1000)
    assert not old.closed
    assert ctx.created[-1].closed
