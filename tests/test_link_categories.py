"""Ссылки по категориям (D-083): список, подсказка по домену, сводка из базы, раскладка."""

from __future__ import annotations

import sqlite3

import pytest

from parser import link_categories as L


def test_suggest_by_domain():
    assert L.suggest("www.gosuslugi.ru") == "gov" and L.suggest("data.gov") == "gov"
    assert L.suggest("minfin.gov.ru") == "gov" and L.suggest("ria.ru") == "news"
    assert L.suggest("afisha.yandex.ru") == "events" and L.suggest("example.org") is None


def test_normalize_validates_and_dedups():
    cats = L.normalize([{"name": " Новости ", "urls": "ria.ru\nRIA.ru/\n# комментарий\n\nlenta.ru"},
                        {"id": "bad id!", "name": "Госсайты", "urls": ["gov.ru"]}])
    assert cats[0]["name"] == "Новости" and cats[0]["urls"] == ["ria.ru", "lenta.ru"]
    assert cats[1]["id"] and " " not in cats[1]["id"]
    with pytest.raises(ValueError):
        L.normalize([{"name": "A"}, {"name": "a"}])  # имя повторяется
    with pytest.raises(ValueError):
        L.normalize([{"name": ""}])


def test_view_counts_and_assign(tmp_path):
    db = tmp_path / "database.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE links (url TEXT, domain TEXT, status TEXT)")
    conn.execute("CREATE TABLE images (domain TEXT, download_status TEXT)")
    conn.executemany("INSERT INTO links VALUES (?, ?, 'parsed')",
                     [("https://ria.ru/1", "ria.ru"), ("https://ria.ru/2", "ria.ru"), ("https://x.gov/1", "x.gov"),
                      ("https://shop.com/1", "shop.com")])
    conn.executemany("INSERT INTO images VALUES (?, ?)", [("ria.ru", "downloaded"), ("ria.ru", "failed"),
                                                          ("x.gov", "downloaded")])
    conn.commit()
    conn.close()
    file = str(tmp_path / "cats.json")
    assert [c["id"] for c in L.load(file)] == ["news", "gov", "events", "other"]  # по умолчанию — пустые
    L.save([{"id": "news", "name": "Новости", "urls": ["https://ria.ru/politics"]},
            {"id": "gov", "name": "Госсайты", "urls": []}], file)
    v = L.view(file, str(db))
    news = v["categories"][0]
    assert news["stats"] == {"domains": 1, "in_db": 1, "pages": 2, "images": 1}
    assert {r["domain"]: r["suggest"] for r in v["unassigned"]} == {"x.gov": "gov", "shop.com": None}
    assert L.assign_suggested(file, str(db)) == {"moved": 1}
    assert L.load(file)[1]["urls"] == ["x.gov"]
    assert (tmp_path / "cats.json.bak").is_file()
