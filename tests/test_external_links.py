"""Внешние базы ссылок (D-089): ссылки из других баз рабочая база не берёт — JSONL, CSV, Excel, ODS, SQL."""

from __future__ import annotations

import json
import sqlite3
import zipfile

import pytest

from parser import external_links as ext


@pytest.fixture(autouse=True)
def _paths(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_EXTERNAL_SOURCES", str(tmp_path / "sources.json"))
    monkeypatch.setenv("PHOTO_PARSER_EXTERNAL_INDEX", str(tmp_path / "index.sqlite"))


def _keys(src):
    return {k for v in ext.values(src) for k in ext.keys_of(v, src.get("match", "auto"))}


def test_keys_auto_url_domain():
    assert set(ext.keys_of("https://www.Mipt.ru/news/1/?utm_source=x", "auto")) == {("url", "mipt.ru/news/1")}
    assert set(ext.keys_of("mipt.ru", "auto")) == {("domain", "mipt.ru")}
    assert set(ext.keys_of("https://mipt.ru/news/1", "domain")) == {("domain", "mipt.ru")}
    assert set(ext.keys_of("см. a.ru/x и https://b.com/y, c.org", "auto")) == {
        ("url", "a.ru/x"), ("url", "b.com/y"), ("domain", "c.org")}
    assert list(ext.keys_of("просто текст", "auto")) == [] and list(ext.keys_of("", "auto")) == []


def test_jsonl_field_path_and_plain_json(tmp_path):
    p = tmp_path / "links.jsonl"
    p.write_text('{"data": {"url": "https://a.ru/1"}, "n": 1}\n\n{"data": {"url": ["https://a.ru/2", "b.ru"]}}\n',
                 encoding="utf-8")
    assert _keys({"kind": "jsonl", "path": str(p), "field": "data.url", "match": "auto"}) == {
        ("url", "a.ru/1"), ("url", "a.ru/2"), ("domain", "b.ru")}
    j = tmp_path / "links.json"
    j.write_text(json.dumps([{"link": "https://c.ru/p"}, {"link": "d.ru"}]), encoding="utf-8")
    assert _keys({"kind": "jsonl", "path": str(j), "field": "link", "match": "auto"}) == {
        ("url", "c.ru/p"), ("domain", "d.ru")}


def test_csv_column_by_name_letter_and_any_cell(tmp_path):
    p = tmp_path / "base.csv"
    p.write_bytes("id;Ссылка;заметка\n1;https://a.ru/1;x\n2;https://a.ru/2;см. b.ru\n".encode("cp1251"))
    base = {"kind": "csv", "path": str(p), "match": "auto"}
    assert _keys({**base, "column": "ссылка"}) == {("url", "a.ru/1"), ("url", "a.ru/2")}
    assert _keys({**base, "column": "B"}) == {("url", "a.ru/1"), ("url", "a.ru/2")}
    assert _keys(base) == {("url", "a.ru/1"), ("url", "a.ru/2"), ("domain", "b.ru")}  # любой ячейке
    with pytest.raises(ext.SourceError, match="нет столбца"):
        _keys({**base, "column": "адрес"})


def test_xlsx_sheet_and_column(tmp_path):
    from parser.dashboard.xlsx import build_xlsx

    p = tmp_path / "base.xlsx"
    p.write_bytes(build_xlsx(["Сайт", "URL"], [["a", "https://a.ru/1"], ["b", "b.ru"]], sheet_name="Ссылки"))
    src = {"kind": "xlsx", "path": str(p), "sheet": "Ссылки", "column": "URL", "match": "auto"}
    assert _keys(src) == {("url", "a.ru/1"), ("domain", "b.ru")}
    info = ext.describe(ext.clean_source({**src, "name": "x"}))
    assert info["sheets"][0]["name"] == "Ссылки" and info["sheets"][0]["header"] == ["Сайт", "URL"] and info["found"] == 2
    with pytest.raises(ext.SourceError, match="нет листа"):
        _keys({**src, "sheet": "Другой"})


def test_ods(tmp_path):
    content = ('<?xml version="1.0"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
               'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
               'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet>'
               '<table:table table:name="Лист1"><table:table-row><table:table-cell><text:p>url</text:p></table:table-cell>'
               '</table:table-row><table:table-row><table:table-cell><text:p>https://o.ru/x</text:p></table:table-cell>'
               '</table:table-row></table:table></office:spreadsheet></office:body></office:document-content>')
    p = tmp_path / "base.ods"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("mimetype", "application/vnd.oasis.opendocument.spreadsheet")
        zf.writestr("content.xml", content)
    assert _keys({"kind": "ods", "path": str(p), "column": "url", "match": "auto"}) == {("url", "o.ru/x")}


def test_sqlite_table_where_and_query_read_only(tmp_path):
    p = tmp_path / "other.sqlite"
    conn = sqlite3.connect(p)
    conn.execute("CREATE TABLE pages (url TEXT, done INTEGER)")
    conn.executemany("INSERT INTO pages VALUES (?, ?)", [("https://s.ru/1", 1), ("https://s.ru/2", 0)])
    conn.commit()
    conn.close()
    base = {"kind": "sqlite", "path": str(p), "match": "auto"}
    assert _keys({**base, "table": "pages", "column": "url", "where": "done = 1"}) == {("url", "s.ru/1")}
    assert _keys({**base, "query": "SELECT url FROM pages"}) == {("url", "s.ru/1"), ("url", "s.ru/2")}
    with pytest.raises(ValueError, match="один SELECT"):
        ext.clean_source({**base, "name": "x", "query": "DELETE FROM pages"})
    with pytest.raises(ValueError, match="имя"):
        ext.clean_source({**base, "name": "x", "table": "pages; drop table x", "column": "url"})
    info = ext.describe(ext.clean_source({**base, "name": "x", "table": "pages", "column": "url"}))
    assert info["tables"] == [{"name": "pages", "columns": ["url", "done"]}] and info["found"] == 2


class _FakeCursor:
    def __init__(self, log):
        self.log, self.rows = log, []

    def execute(self, sql):
        self.log.append(sql)
        if sql.startswith("SELECT"):
            self.rows = [("https://pg.ru/1",), ("pg2.ru",)]

    def fetchmany(self, _n):
        rows, self.rows = self.rows, []
        return rows


class _FakeConn:
    def __init__(self):
        self.log = []

    def cursor(self):
        return _FakeCursor(self.log)

    def rollback(self):
        self.log.append("ROLLBACK")

    def close(self):
        self.log.append("CLOSE")


@pytest.mark.parametrize("kind,quote,ro", [("postgres", '"', "SET TRANSACTION READ ONLY"),
                                           ("mysql", "`", "START TRANSACTION READ ONLY")])
def test_server_sql_is_read_only_and_quoted(kind, quote, ro):
    conn = _FakeConn()
    src = ext.clean_source({"name": "x", "kind": kind, "host": "db", "table": "public.links", "column": "url"})
    got = {k for v in ext.read_server_sql(src, connect=lambda _s: conn) for k in ext.keys_of(v, "auto")}
    assert got == {("url", "pg.ru/1"), ("domain", "pg2.ru")}
    assert conn.log[0] == ro and conn.log[1] == f"SELECT DISTINCT {quote}url{quote} FROM {quote}public{quote}.{quote}links{quote}"
    assert conn.log[-2:] == ["ROLLBACK", "CLOSE"]


def test_sync_index_match_and_policy(tmp_path):
    from parser.block.lists import Blocklist
    from parser.block.policy import BlockPolicy

    p = tmp_path / "base.csv"
    p.write_text("url\nhttps://www.taken.ru/page/1\nwhole.ru\n", encoding="utf-8")
    ext.save_sources([{"id": "csv1", "name": "Старая база", "kind": "csv", "path": str(p), "column": "url"}])
    assert ext.sync()[0]["urls"] == 1
    assert ext.sync() == []  # файл не менялся — не перечитывается
    index = ext.ExternalIndex()
    assert index.match("https://taken.ru/page/1/") == "Старая база"
    assert index.match("https://taken.ru/page/2") is None
    assert index.match("https://news.whole.ru/a") == "Старая база"  # домен целиком, с поддоменами
    hit = BlockPolicy(Blocklist(), external=index).evaluate("https://whole.ru/b")
    assert hit.skip and hit.external == "Старая база" and hit.matched
    assert not BlockPolicy(Blocklist(), external=index).evaluate("https://free.ru/").skip
    index.close()
    # источник выключили — его ссылки больше не мешают
    ext.save_sources([{"id": "csv1", "name": "Старая база", "kind": "csv", "path": str(p), "column": "url",
                       "enabled": False}])
    ext.sync()
    index = ext.ExternalIndex()
    assert index.match("https://whole.ru/b") is None
    index.close()
    status = ext.status()
    assert status[0]["enabled"] is False and "password" not in status[0]


def test_broken_source_keeps_previous_list(tmp_path):
    p = tmp_path / "base.csv"
    p.write_text("url\nhttps://keep.ru/1\n", encoding="utf-8")
    ext.save_sources([{"id": "a", "name": "A", "kind": "csv", "path": str(p), "column": "url"}])
    ext.sync()
    p.write_text("другое\nhttps://x.ru\n", encoding="utf-8")  # столбца больше нет
    res = ext.sync()
    assert res[0]["error"] and "нет столбца" in res[0]["error"]
    index = ext.ExternalIndex()
    assert index.match("https://keep.ru/1") == "A"  # прежний список остался
    index.close()


def test_cyrillic_domain_in_a_cell_matches_punycode_link():
    """Домен по-русски в ячейке внешней базы и ссылка браузера в punycode — одно и то же."""
    from parser.external_links import keys_of

    assert list(keys_of("сайт.рф", "auto")) == [("domain", "xn--80aswg.xn--p1ai")]
    assert list(keys_of("см. https://сайт.рф/news", "auto")) == [("url", "xn--80aswg.xn--p1ai/news")]
