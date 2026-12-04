"""Правила «не страница», временные ошибки, «выход» шаблонов (F2), пагинация (F3) — в очереди ссылок."""

from __future__ import annotations

import time

import pytest

from parser import link_rules
from parser.db import LinkRepository
from parser.db.repository import empty_patterns, policy_block_reason, refresh_patterns

START = "https://example.com/"


# --- правила по адресу ----------------------------------------------------------------------------


@pytest.mark.parametrize("url, reason", [
    ("https://ru.wikipedia.org/wiki/Служебная:Вход", "служебная страница вики"),
    ("https://en.wikipedia.org/wiki/Talk:Moscow", "служебная страница вики"),
    ("https://wiki.example.org/index.php?title=Обсуждение:Иванов", "служебная страница вики"),
    ("https://wiki.example.org/index.php?title=Иванов&action=edit", "служебная страница вики"),
    ("https://wiki.example.org/index.php?title=Иванов&oldid=123", "служебная страница вики"),
    ("https://wiki.example.org/index.php?title=Иванов&diff=5&oldid=4", "служебная страница вики"),
    ("https://wiki.example.org/wiki/Иванов?uselang=en", "языковая копия"),
    ("https://ads.adfox.ru/254364/goLink?p1=1", "рекламный клик"),
    ("https://smi2.ru/newdata/news?ad=1", "рекламный клик"),
    ("https://vk.com/share.php?url=https://example.com/a", "кнопка «поделиться»"),
    ("https://t.me/share/url?url=https://example.com/a", "кнопка «поделиться»"),
    ("https://twitter.com/intent/tweet?url=x", "кнопка «поделиться»"),
    ("https://www.facebook.com/sharer/sharer.php?u=x", "кнопка «поделиться»"),
    ("https://declarator.org/office/453?active-tab=year-2021", "вкладка той же страницы"),
    ("https://example.com/person/1?tab=bio", "вкладка той же страницы"),
    ("https://example.com/forum?action=register", "вход или регистрация"),
    ("https://example.com/personal/?register=yes", "вход или регистрация"),
    ("https://declarator.org/accounts/signup/", "вход или регистрация"),
])
def test_not_page_rules(url, reason):
    assert link_rules.not_page_reason(url) == reason


@pytest.mark.parametrize("url", [
    "https://example.com/news/123",
    "https://example.com/person/1?tab=photos",  # вкладка с фото — может быть другая лента
    "https://ru.uefa.com/api/v1/linkrules/player/250/",  # /api/ не отсекаем (там фото)
    "https://vk.com/id1",
    "https://ru.wikipedia.org/wiki/Москва",
    "https://example.com/en/about",  # основной язык неизвестен — не трогаем
])
def test_ordinary_pages_are_not_cut(url):
    assert link_rules.not_page_reason(url) is None


def test_language_copy_only_against_known_main_language():
    assert link_rules.not_page_reason("https://example.com/en/office/1", main_prefix="") == "языковая копия"
    assert link_rules.not_page_reason("https://example.com/office/1", main_prefix="") is None
    assert link_rules.not_page_reason("https://example.com/en/office/1", main_prefix="en") is None
    assert link_rules.language_twin("https://example.com/en/office/1?x=1", "") == "https://example.com/office/1?x=1"
    assert link_rules.language_twin("https://example.com/en/office/1", "ru") == "https://example.com/ru/office/1"
    assert link_rules.main_language_prefix(["https://e.com/a"] * 3) is None  # мало адресов


@pytest.mark.parametrize("error, status, kind", [
    ("TimeoutError: Page.goto: Timeout 45000ms exceeded.", None, link_rules.TRANSIENT),
    ("Error: Page.goto: net::ERR_CONNECTION_CLOSED at https://x", None, link_rules.TRANSIENT),
    ("net::ERR_NAME_NOT_RESOLVED", None, link_rules.TRANSIENT),
    ("browser crashed: TargetClosedError: Target page, context or browser has been closed", None,
     link_rules.TRANSIENT),
    ("HTTP 503", 503, link_rules.TRANSIENT),
    ("HTTP 429", 429, link_rules.TRANSIENT),
    ("капча/антибот: селектор iframe", None, link_rules.TRANSIENT),
    ("HTTP 404", 404, link_rules.PERMANENT),
    ("HTTP 410", 410, link_rules.PERMANENT),
    ("Protocol error (Page.navigate): Cannot navigate to invalid URL", None, link_rules.PERMANENT),
    ("Error: Page.goto: Download is starting", None, link_rules.NOT_PAGE),
    ("renderer exploded", None, link_rules.OTHER),
])
def test_error_kind(error, status, kind):
    assert link_rules.error_kind(error, status) == kind


def test_transient_retry_grows_to_a_day():
    class Fixed:
        @staticmethod
        def uniform(a, b):
            return 1.0

    pauses = [link_rules.transient_retry_seconds(n, rng=Fixed) for n in range(1, 12)]
    assert pauses[0] == 600 and pauses[1] == 1200
    assert pauses == sorted(pauses) and pauses[-1] == link_rules.TRANSIENT_RETRY_MAX_SECONDS


def test_url_pattern():
    assert link_rules.url_pattern("https://e.com/office/453?active-tab=year-2021") == "/office/N?active-tab"
    assert link_rules.url_pattern("https://e.com/en/person/368632/") == "/en/person/N"
    assert link_rules.url_pattern("https://e.com/a?utm_source=x&b=2&a=1") == "/a?a&b"


@pytest.mark.parametrize("candidate, source, same", [
    ("https://e.com/news?page=2", "https://e.com/news", True),
    ("https://e.com/news?PAGEN_1=3", "https://e.com/news?PAGEN_1=2", True),
    ("https://e.com/news/page/3/", "https://e.com/news/", True),
    ("https://e.com/news?from=40", "https://e.com/news", True),
    ("https://e.com/news?page=2&cat=1", "https://e.com/news?cat=2", False),
    ("https://e.com/news/123", "https://e.com/news", False),
    ("https://other.com/news?page=2", "https://e.com/news", False),
])
def test_pagination_link(candidate, source, same):
    assert link_rules.is_pagination_link(candidate, source) is same


# --- очередь ---------------------------------------------------------------------------------------


def test_found_junk_is_blocked_on_add_with_reason(db):
    links = LinkRepository(db)
    n = links.add_discovered(
        ["https://example.com/a", "https://vk.com/share.php?url=https://example.com/a",
         "https://example.com/p?active-tab=2"], source_url=START, depth=1)
    assert n == 1 and links.last_blocked == 2
    row = links.get("https://example.com/p?active-tab=2")
    assert row["status"] == "blocked" and row["last_error"] == "не страница: вкладка той же страницы"
    assert links.next_unparsed("example.com", max_depth=3)["url"] == "https://example.com/a"


def test_owner_link_is_never_cut_and_lifts_crawl_block(db):
    links = LinkRepository(db)
    junk = "https://example.com/p?active-tab=2"
    links.add_discovered([junk], source_url=START, depth=1)
    assert links.get(junk)["status"] == "blocked"
    links.add_discovered([junk], source_url=junk, depth=0)  # человек вписал сам
    row = links.get(junk)
    assert row["status"] is None and row["depth"] == 0 and row["last_error"] is None


def test_language_copy_is_replaced_by_original(db):
    links = LinkRepository(db)
    links.add_discovered([f"https://example.com/office/{i}" for i in range(20)], source_url=START, depth=1)
    links._lang_cache.clear()
    links.add_discovered(["https://example.com/en/office/99"], source_url=START, depth=1)
    assert links.get("https://example.com/en/office/99")["status"] == "blocked"
    assert links.get("https://example.com/office/99")["status"] is None


def test_policy_block_reason_on_add(db):
    class Hit:
        def __init__(self, skip):
            self.skip, self.external, self.matched_lines = skip, None, ("example.com/secret",)

    class Policy:
        def evaluate(self, url):
            return Hit("secret" in url)

    links = LinkRepository(db)
    links.add_discovered(["https://example.com/secret/1", "https://example.com/ok"], source_url=START, depth=1,
                         block_reason=policy_block_reason(Policy()))
    row = links.get("https://example.com/secret/1")
    assert row["status"] == "blocked" and row["last_error"].startswith("в запрете: ")
    assert links.get("https://example.com/ok")["status"] is None


def test_sync_queue_rules_blocks_existing_junk_once_and_is_reversible(db, monkeypatch):
    links = LinkRepository(db)
    junk = "https://example.com/p?active-tab=2"
    # ссылка попала в очередь до правил (старые данные)
    links.add_discovered([junk, "https://example.com/a"], source_url=START, depth=1, apply_rules=False)
    links.mark_parsing("https://example.com/a", depth=1)
    links.mark_parsed("https://example.com/a")
    assert links.get(junk)["status"] is None
    assert links.sync_queue_rules(None) == {"blocked": 1, "reopened": 0}
    assert links.sync_queue_rules(None) == {}  # правила те же — без прохода
    assert links.get(junk)["status"] == "blocked"
    assert links.get("https://example.com/a")["status"] == "parsed"  # разобранные не трогаются
    # правило убрали (новая версия правил) — ссылка снова в очереди
    monkeypatch.setattr(link_rules, "RULES_VERSION", "test-2")
    monkeypatch.setattr(link_rules, "_TAB_PARAMS", frozenset())
    assert links.sync_queue_rules(None) == {"blocked": 0, "reopened": 1}
    assert links.get(junk)["status"] is None


def test_transient_failure_never_dead(db):
    links = LinkRepository(db)
    url = "https://example.com/slow"
    links.add_discovered([url], source_url=START, depth=1)
    pauses = []
    for _ in range(10):
        db.execute("UPDATE links SET next_retry_at = NULL")
        links.mark_parsing(url, depth=1)
        status = links.mark_failed(url, error="TimeoutError: Page.goto: Timeout 45000ms exceeded.")
        assert status == "failed"
        pauses.append(links.get(url)["next_retry_at"] - time.time())
    assert 400 < pauses[0] < 800 and pauses[-1] > 16 * 3600 and max(pauses) <= 24 * 3600 * 1.2 + 5
    # срок не наступил — ссылка не выдаётся и не держит прогон
    assert links.next_unparsed("example.com", max_depth=3) is None


def test_permanent_and_unknown_errors_still_become_dead(db):
    links = LinkRepository(db)
    url = "https://example.com/bug"
    links.add_discovered([url], source_url=START, depth=1)
    for _ in range(3):
        links.mark_parsing(url, depth=1)
        status = links.mark_failed(url, error="renderer exploded")
    assert status == "dead"


def test_captcha_is_never_dead(db):
    links = LinkRepository(db)
    url = "https://example.com/c"
    links.add_discovered([url], source_url=START, depth=1)
    for _ in range(6):
        db.execute("UPDATE links SET next_retry_at = NULL, status = NULL")
        links.mark_parsing(url, depth=1)
        assert links.mark_outcome(url, "captcha", error="капча") == "captcha"
    assert links.get(url)["next_retry_at"] > time.time() + 3600


def test_reset_links_of_big_domain_in_one_statement(db):
    links = LinkRepository(db)
    many = [f"https://example.com/p{i}" for i in range(2500)]
    links.add_discovered(many, source_url=START, depth=1)
    db.execute("UPDATE links SET status = 'parsed'")
    links.add_discovered(["https://example.com/x?active-tab=1"], source_url=START, depth=1)
    assert links.reset_links(domain="example.com") == 2500  # отсечённая «не страница» не считается
    assert links.get("https://example.com/x?active-tab=1")["status"] == "blocked"  # «не страница» — как была


def test_drop_new_unparsed_by_max_id(db):
    links = LinkRepository(db)
    links.add_discovered(["https://example.com/old"], source_url=START, depth=1)
    top = links.max_link_id()
    links.add_discovered([f"https://example.com/n{i}" for i in range(1500)] + ["https://example.com/q?tab=x"],
                         source_url=START, depth=1)
    links.mark_parsing("https://example.com/n1", depth=1)
    assert links.drop_new_unparsed(top) == 1500  # 1499 новых + отсечённая; взятая в работу остаётся
    assert links.get("https://example.com/old") is not None
    assert links.get("https://example.com/n1")["status"] == "parsing"


def test_owner_reinsert_puts_head_first_and_clears_penalty(db):
    links = LinkRepository(db)
    links.add_discovered(["https://example.com/a", "https://example.com/head"], source_url=START, depth=2)
    db.execute("UPDATE links SET penalty = 1 WHERE url LIKE '%/head'")
    links.add_discovered(["https://example.com/head"], source_url="https://example.com/head", depth=0)
    row = links.get("https://example.com/head")
    assert row["depth"] == 0 and row["penalty"] == 0
    assert links.next_unparsed("example.com", max_depth=3, min_depth=0)["url"] == "https://example.com/head"


# --- F2: шаблоны без фото -----------------------------------------------------------------------------


def _parsed(db, links, url):
    links.add_discovered([url], source_url=START, depth=1)
    links.mark_parsing(url, depth=1)
    links.mark_parsed(url)


def test_empty_pattern_goes_to_end_of_domain_queue_not_skipped(db):
    links = LinkRepository(db)
    for i in range(10):
        _parsed(db, links, f"https://example.com/tag/{i}")
    links.add_discovered(["https://example.com/tag/100", "https://example.com/news/1"],
                         source_url=START, depth=1)
    out = refresh_patterns(db, "example.com")
    assert out["deferred"] >= 1 and out["penalized"] == 1
    assert links.get("https://example.com/tag/100")["penalty"] == 1
    # новая ссылка шаблона сразу в конце
    links._deferred_cache.clear()
    links.add_discovered(["https://example.com/tag/101"], source_url=START, depth=1)
    assert links.get("https://example.com/tag/101")["penalty"] == 1
    assert links.next_unparsed("example.com", max_depth=3)["url"] == "https://example.com/news/1"
    empty = empty_patterns(db, domain="example.com")
    assert empty[0]["pattern"] == "/tag/N" and empty[0]["pages"] == 10 and empty[0]["queued"] == 2
    # не пропускается: когда другого нет — берётся
    links.mark_parsing("https://example.com/news/1", depth=1)
    links.mark_parsed("https://example.com/news/1")
    assert links.next_unparsed("example.com", max_depth=3)["url"].startswith("https://example.com/tag/10")
