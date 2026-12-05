"""Вкладку / браузер сбора закрыли руками (D-121): открыть заново, не тратя лимит перезапусков; больше 3 закрытий
за 10 минут — домены (со всеми ссылками, и текущей) в конец очереди, и так сколько угодно раз."""

from __future__ import annotations

import pytest

from parser import manual_close
from parser.crawl import crawl_site
from parser.db import LinkRepository
from parser.db.repository import SiteRepository
from parser.outcomes import BrowserCrashed


class _Browser:
    def __init__(self, connected=True):
        self.connected = connected

    def is_connected(self):
        return self.connected


class _Ctx:
    def __init__(self, browser=None, pages=()):
        self.browser, self.pages = browser, list(pages)


class _Page:
    def __init__(self, closed=False, ctx=None):
        self.closed, self.context = closed, ctx

    def is_closed(self):
        return self.closed


def test_classify(monkeypatch):
    monkeypatch.setitem(manual_close._own_close, "at", 0.0)
    gone = RuntimeError("Target page, context or browser has been closed")
    assert manual_close.classify(_Page(True, _Ctx(_Browser(True))), gone) == "tab"
    assert manual_close.classify(_Page(True, _Ctx(_Browser(False))), gone) == "browser"
    other = _Page(False)
    assert manual_close.classify(_Page(True, _Ctx(None, [other])), gone) == "tab"  # постоянный профиль
    assert manual_close.classify(_Page(True, _Ctx(None, [])), gone) == "browser"
    assert manual_close.classify(_Page(True, _Ctx(_Browser(True))), RuntimeError("Target crashed")) is None
    assert manual_close.classify(object(), gone) is None  # не смогли спросить — сбой, не закрытие
    manual_close.note_own_close()  # вкладку закрыл сторож
    assert manual_close.classify(_Page(True, _Ctx(_Browser(True))), gone) is None


def test_more_than_three_closes_in_ten_minutes_demote_and_count_restarts(dataset):
    t = 1000.0
    for i in range(3):
        assert manual_close.record("tab", [f"d{i}.ru"], now=t + i) == []
    assert manual_close.record("browser", ["x.ru"], now=t + 3) == []  # другой вид — свой счёт
    assert manual_close.record("tab", ["d0.ru"], now=t + 4) == ["d0.ru", "d1.ru", "d2.ru"]
    assert manual_close.record("tab", ["d5.ru"], now=t + 5) == []  # счёт с нуля — и снова, сколько угодно
    # старше 10 минут — не в счёт
    later = t + 5 + manual_close.WINDOW_SECONDS
    for i in range(3):
        assert manual_close.record("tab", ["e.ru"], now=later + i) == []


def test_one_shared_browser_close_seen_by_all_tabs_is_one_event(dataset):
    t = 5000.0
    for n in range(3):  # три закрытия браузера, каждое видят 4 вкладки-процесса
        for w in range(4):
            assert manual_close.record("browser", [f"w{w}.ru"], now=t + n * 60 + w) == []
    out = manual_close.record("browser", ["last.ru"], now=t + 300)
    assert set(out) == {"w0.ru", "w1.ru", "w2.ru", "w3.ru", "last.ru"}


def test_demoted_domain_goes_to_the_end_of_the_queue(db):
    links, sites = LinkRepository(db), SiteRepository(db)
    links.add_discovered(["https://a.ru/1"], source_url="https://a.ru/", depth=1)
    links.add_discovered(["https://b.ru/1"], source_url="https://b.ru/", depth=2)
    first = links.next_unparsed("a.ru", 5, min_depth=1)["domain"]
    assert first == "a.ru"  # неглубокая страница — первой
    sites.demote(["a.ru"], 3600, reason="тест")
    assert sites.is_demoted("a.ru") and not sites.is_demoted("b.ru")
    assert links.next_unparsed("a.ru", 5, min_depth=1)["domain"] == "b.ru"
    keys = [links.get(u)["url_key"] for u in ("https://a.ru/1", "https://b.ru/1")]
    assert links.next_queued("a.ru", keys)["domain"] == "b.ru"
    db.execute("UPDATE links SET status = 'parsed' WHERE domain = 'b.ru'")
    assert links.next_unparsed("a.ru", 5, min_depth=1)["domain"] == "a.ru"  # других нет — и его черёд


class _Holder:
    """Как main._BrowserHolder для crawl: restart и last_manual."""

    def __init__(self, on_restart):
        self.last_manual, self.on_restart = None, on_restart

    def restart(self, exc):
        self.last_manual = "tab"
        self.on_restart()
        return True


def test_current_page_of_demoted_domain_waits_and_other_sites_go_first(db):
    links, sites = LinkRepository(db), SiteRepository(db)
    links.add_discovered(["https://a.ru/1"], source_url="https://a.ru/", depth=1)
    links.add_discovered(["https://b.ru/1"], source_url="https://b.ru/", depth=2)
    seen = []
    closed = {"n": 0}

    def visit(url, depth, is_first, record_hrefs=None):
        seen.append(url)
        if url == "https://a.ru/1" and closed["n"] == 0:
            closed["n"] += 1
            raise BrowserCrashed("Target page, context or browser has been closed")
        return []

    holder = _Holder(lambda: sites.demote(["a.ru"], 3600, reason="тест"))
    crawl_site("https://a.ru/1", visit=visit, links=links, crawl_depth=5, resume=True, run_id=1,
               idle_wait_seconds=0, on_browser_crash=holder.restart)
    # после закрытия — другой сайт, страница a.ru — в конце очереди
    assert seen == ["https://a.ru/1", "https://b.ru/1", "https://a.ru/1"]
    assert links.is_parsed("https://a.ru/1")


def test_manual_close_keeps_attempts_and_restart_limit(monkeypatch, dataset):
    import main as collector_main

    monkeypatch.setattr(collector_main, "kill_browser_processes", lambda: None)
    pages = []

    class _Session:
        def __enter__(self):
            page = _Page(False, _Ctx(_Browser(True)))
            pages.append(page)
            return page

        def __exit__(self, *exc):
            return False

    holder = collector_main._BrowserHolder(lambda: _Session(), max_restarts=1)
    holder.open()
    demoted = []
    holder.on_demote = lambda domains, kind: demoted.append((domains, kind))
    holder.current_url = "https://a.ru/p"
    for _ in range(4):  # вкладку закрывают руками 4 раза — всякий раз открываем снова
        pages[-1].closed = True
        assert holder.restart(RuntimeError("Target page, context or browser has been closed"))
        assert holder.last_manual == "tab"
    assert holder.manual_closes == 4 and demoted == [(["a.ru"], "tab")]
    assert holder.restart(RuntimeError("Target crashed"))  # настоящий сбой — лимит не потрачен закрытиями
    assert holder.last_manual is None
    assert not holder.restart(RuntimeError("Target crashed"))  # а вот второй сбой — уже предел (1)


@pytest.mark.parametrize("url,closed", [("chrome://newtab/", True), ("about:blank#photo-parser-1-1", False),
                                         ("https://site.ru/", False)])
def test_shared_browser_closes_only_hand_opened_blank_tabs(monkeypatch, url, closed):
    from parser import shared_browser

    class _Tab:
        def __init__(self):
            self.url, self.closed = url, False

        def is_closed(self):
            return self.closed

        def opener(self):
            return None

        def close(self):
            self.closed = True

    host = object.__new__(shared_browser.SharedBrowserHost)
    host.page = object()
    tab = _Tab()
    t = {"now": 100.0}
    monkeypatch.setattr(shared_browser.time, "monotonic", lambda: t["now"])
    host._foreign = [(tab, 100.0)]
    assert host._close_foreign_tabs() == 0 and not tab.closed  # ещё не прошла пауза
    t["now"] += shared_browser.FOREIGN_TAB_GRACE + 0.1
    host._close_foreign_tabs()
    assert tab.closed is closed and host._foreign == []
