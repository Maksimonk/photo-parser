"""Фоновый загрузчик шлёт сохранённые куки общего браузера (``cookie_jar.for_url``): с ними загрузка
выглядит как та же сессия. Модуля или таблицы нет — без кук и без ошибок. Кэш на хост."""

from __future__ import annotations

import sqlite3
import sys
import types

from test_downloader_prefilter import _jpeg, _make, _row

from parser import downloader as D


def _stub_jar(monkeypatch, answer):
    calls = []

    def for_url(conn, url):
        calls.append(url)
        if isinstance(answer, Exception):
            raise answer
        return dict(answer)

    module = types.ModuleType("parser.cookie_jar")
    module.for_url = for_url
    monkeypatch.setitem(sys.modules, "parser.cookie_jar", module)
    import parser

    monkeypatch.setattr(parser, "cookie_jar", module, raising=False)
    return calls


def _download(db, paths, cookies=()):
    dl, repo, _store, client = _make(db, {p: (200, "image/jpeg", _jpeg((i * 40, 9, 9)))
                                          for i, p in enumerate(paths)})
    dl.start()
    try:
        dl.enqueue([(f"https://img.example{p}", "img") for p in paths], page_url=None, run_id=1,
                   cookies=list(cookies))
        assert dl.drain(timeout=20)
    finally:
        dl.stop()
    for p in paths:
        assert _row(repo, f"https://img.example{p}")["status"] == "done"
    return client.requests


def test_saved_browser_cookies_are_sent_and_cached_per_host(db, monkeypatch):
    calls = _stub_jar(monkeypatch, {"sid": "s1", "yandexuid": "u1"})
    requests = _download(db, ["/a.jpg", "/b.jpg"],
                         cookies=[{"domain": "img.example", "name": "sid", "value": "fresh"}])
    for _url, _headers, cookies in requests:
        assert cookies == {"sid": "fresh", "yandexuid": "u1"}  # со страницы — свежее сохранённого
    assert calls == ["https://img.example/"]  # вторая картинка — из кэша, база не читается


def test_cache_expires(db, monkeypatch):
    calls = _stub_jar(monkeypatch, {"sid": "s1"})
    dl, _repo, _store, _client = _make(db, {})
    assert dl._cookies_for("https://img.example/a.jpg") == {"sid": "s1"}
    monkeypatch.setattr(D, "JAR_CACHE_SECONDS", 0.0)
    dl._jar_cache.clear()
    dl._cookies_for("https://img.example/a.jpg")
    dl._cookies_for("https://img.example/b.jpg")
    assert len(calls) == 3


def test_no_module_means_no_cookies(db, monkeypatch):
    monkeypatch.setitem(sys.modules, "parser.cookie_jar", None)  # import → ImportError
    requests = _download(db, ["/c.jpg"])
    (_url, _headers, cookies), = requests
    assert cookies == {}


def test_missing_table_means_no_cookies(db, monkeypatch):
    _stub_jar(monkeypatch, sqlite3.OperationalError("no such table: browser_cookies"))
    requests = _download(db, ["/d.jpg"])
    (_url, _headers, cookies), = requests
    assert cookies == {}
