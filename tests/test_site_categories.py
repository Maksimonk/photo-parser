"""Категории сайтов (D-099): метки в строках ввода, приоритет источников, вкладка, модель (подменная)."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from parser import config, consent_llm, monitor
from parser import site_categories as sc
from parser import site_classifier as clf
from parser.dashboard import control_api
from parser.db import LinkRepository
from parser.queuefile import add_urls


def _cat(db, domain):
    row = db.query_one("SELECT category, source FROM site_categories WHERE domain = ?", (domain,))
    return (row["category"], row["source"]) if row else None


# --- метки в строках --------------------------------------------------------------------------


@pytest.mark.parametrize("token,code", [
    ("3", 3), ("#3", 3), ("03", 3), ("3.0", 3), ("news", 3), ("#gov", 1), ("СМИ", 3), ("новостные", 3),
    ("3. Новостные порталы, СМИ", 3), ("Образование", 2), ("11", None), ("", None), ("абв", None),
])
def test_parse_label(token, code):
    assert sc.parse_label(token) == code


def test_split_and_with_label():
    assert sc.split_label("https://ria.ru #3") == ("https://ria.ru", 3)
    assert sc.split_label("https://ria.ru 15 60 #news") == ("https://ria.ru 15 60", 3)
    assert sc.split_label("https://site.ru/#page=2") == ("https://site.ru/#page=2", None)  # якорь — не метка
    assert sc.split_label("https://ria.ru #нечто") == ("https://ria.ru #нечто", None)
    assert sc.with_label("https://ria.ru", 3) == "https://ria.ru #3"
    assert sc.with_label("https://ria.ru", None) == "https://ria.ru"


# --- приоритет источников ---------------------------------------------------------------------


def test_source_priority(db):
    assert sc.set_site(db, "ria.ru", 10, "rules")
    assert sc.set_site(db, "ria.ru", 2, "model", confidence=0.4)
    assert _cat(db, "ria.ru") == (2, "model")
    assert sc.set_site(db, "ria.ru", 3, "link")
    assert not sc.set_site(db, "ria.ru", 1, "model")  # младший не перезаписывает
    assert not sc.set_site(db, "ria.ru", 1, "rules")
    assert _cat(db, "ria.ru") == (3, "link")
    assert sc.set_site(db, "https://www.ria.ru/news/1", 4, "manual")  # адрес → домен
    assert not sc.set_site(db, "ria.ru", 3, "link")
    assert _cat(db, "ria.ru") == (4, "manual")
    assert sc.set_site(db, "ria.ru", 5, "manual")  # ручная правка — всегда
    assert not sc.set_site(db, "ria.ru", None, "link")  # снять может только ручная
    assert sc.set_site(db, "ria.ru", None, "manual")
    assert _cat(db, "ria.ru") is None
    with pytest.raises(ValueError):
        sc.set_site(db, "ria.ru", 42, "manual")


def test_labels_from_add_and_queue(db):
    links = LinkRepository(db)
    add_urls(links, ["https://ria.ru/news #3", "https://mos.ru/ #gov", "https://plain.ru/"])
    queued = {r["url"] for r in db.query_all("SELECT url FROM links")}
    assert not any("#" in u for u in queued)  # метка в адрес не попадает
    assert _cat(db, "ria.ru") == (3, "link") and _cat(db, "mos.ru") == (1, "link")
    assert _cat(db, "plain.ru") is None
    row = db.query_one("SELECT category, domain FROM link_labels WHERE url LIKE 'https://ria.ru/news%'")
    assert row["category"] == 3 and row["domain"] == "ria.ru"


def test_monitor_lines_keep_label(dataset):
    sites, bad = monitor.parse_lines("https://ria.ru 15 60 #3\nmos.ru #gov\n")
    assert not bad and [s.category for s in sites] == [3, 1]
    assert "#3" in monitor.format_lines(sites)
    assert monitor.record_categories(sites) == 2


def test_xlsx_category_column_pairs_by_row():
    from parser.dashboard.xlsx import build_xlsx

    data = build_xlsx(["Ссылка", "Категория"], [["https://ria.ru", "3. Новостные порталы, СМИ"],
                                                ["https://mos.ru", "gov"], ["https://plain.ru", ""]])
    lines = control_api._xlsx_lines(data)
    assert "https://ria.ru #3" in lines and "https://mos.ru #1" in lines and "https://plain.ru" in lines


# --- перенос прежней вкладки и правила --------------------------------------------------------


def test_import_legacy_once(db):
    path = os.path.join(config.database_dir(), sc.LEGACY_FILENAME)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"categories": [{"id": "news", "name": "Новости", "urls": ["https://ria.ru/a", "lenta.ru"]},
                                  {"id": "x", "name": "Мои любимые", "urls": ["fav.ru"]}]}, fh)
    assert sc.import_legacy(db) == 3
    assert _cat(db, "ria.ru") == (3, "manual") and _cat(db, "fav.ru") == (10, "manual")
    sc.set_site(db, "ria.ru", 4, "manual")
    assert sc.import_legacy(db) == 0  # второй раз — ничего
    assert _cat(db, "ria.ru") == (4, "manual")
    assert os.path.isfile(path)  # файл не трогается


def test_rules_only_for_unlabelled(db):
    add_urls(LinkRepository(db), ["https://www.gosuslugi.gov.ru/", "https://youtube.com/watch?v=1",
                                  "https://ria.ru/ #3"])
    sc.set_site(db, "youtube.com", 10, "manual")
    n = sc.apply_rules(db)
    assert n >= 1 and _cat(db, "gosuslugi.gov.ru")[0] == 1
    assert _cat(db, "youtube.com") == (10, "manual") and _cat(db, "ria.ru") == (3, "link")


# --- модель (подменный эмбеддер) --------------------------------------------------------------

_WORDS = ("министерств", "университет", "новост")


def _fake_embedder():
    def embed(texts):
        out = []
        for t in texts:
            body = t[len(clf.QUERY):] if t.startswith(clf.QUERY) else t
            v = np.array([body.lower().count(w) for w in _WORDS] + [0.05], dtype=np.float32)
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)
    return embed


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(clf, "_override", _fake_embedder)


def test_classify_stores_model_without_touching_manual(db, fake_model):
    add_urls(LinkRepository(db), ["https://news-a.ru/", "https://uni-b.ru/", "https://own.ru/"])
    for domain, title in (("news-a.ru", "Последние новости города, новости дня"),
                          ("uni-b.ru", "Университет: приём, университет"), ("own.ru", "новости новости")):
        sc.note_title(db, domain, title)
    sc.set_site(db, "own.ru", 7, "manual")
    items = clf.pending_items(db)
    assert {i.domain for i in items} == {"news-a.ru", "uni-b.ru"}
    verdicts = clf.classify(db, items, log=lambda _m: None)
    with db.transaction():
        for v in verdicts:
            clf.store(db, v)
    assert _cat(db, "news-a.ru") == (3, "model") and _cat(db, "uni-b.ru") == (2, "model")
    assert _cat(db, "own.ru") == (7, "manual")
    assert clf.pending_items(db) == []
    assert {i.domain for i in clf.pending_items(db, redo=True)} == {"news-a.ru", "uni-b.ru"}


def test_cli_categorize(dataset, fake_model, capsys):
    from parser.cli import main
    from parser.db import initialize_database

    db = initialize_database()
    try:
        add_urls(LinkRepository(db), ["https://zarya-a.ru/", "https://minfin.gov.ru/"])
        sc.note_title(db, "zarya-a.ru", "новости региона")
    finally:
        db.close()
    assert main(["categorize", "--no-model"]) == 0
    assert main(["categorize"]) == 0
    out = capsys.readouterr().out
    assert "по правилам адреса: 1" in out and "модель разметила сайтов: 1" in out
    assert main(["categorize", "--list"]) == 0


# --- вкладка дашборда -------------------------------------------------------------------------


def test_dashboard_tab(db, monkeypatch):
    add_urls(LinkRepository(db), ["https://ria.ru/", "https://mos.ru/", "https://x.ru/"])
    sc.set_site(db, "x.ru", 3, "model", confidence=0.3)
    ctx = SimpleNamespace(db_path=config.db_path())
    head = {"X-Photo-Parser": "1"}
    code, view = control_api.handle_get("/api/control/categories", {}, ctx)
    assert code == 200 and len(view["categories"]) == 10 and view["total"] == 3 and view["doubtful"] == 1
    code, out = control_api.handle_post("/api/control/categories/set", {"domains": ["ria.ru", "mos.ru"],
                                                                        "category": 3}, head, ctx)
    assert code == 200 and out["changed"] == 2
    assert control_api.handle_post("/api/control/categories/set", {"domains": ["ria.ru"], "category": 77},
                                   head, ctx)[0] == 400
    code, view = control_api.handle_get("/api/control/categories", {"category": ["3"], "q": ["ri"]}, ctx)
    assert [s["domain"] for s in view["sites"]] == ["ria.ru"] and view["sites"][0]["source"] == "manual"
    code, view = control_api.handle_get("/api/control/categories", {"category": ["doubt"]}, ctx)
    assert [s["domain"] for s in view["sites"]] == ["x.ru"]
    code, out = control_api.handle_post("/api/control/categories/add",
                                        {"lines": "https://lenta.ru #3\nhttps://y.ru\n# заметка", "category": "edu"},
                                        head, ctx)
    assert code == 200 and out == {"labelled": 2, "without_category": 0}
    assert _cat(db, "y.ru") == (2, "link")
    code, view = control_api.handle_get("/api/control/categories", {"category": ["none"]}, ctx)
    assert view["sites"] == []
    assert control_api.handle_post("/api/control/categories/set", {"domains": ["ria.ru"], "category": None},
                                   head, ctx)[1]["changed"] == 1
    assert _cat(db, "ria.ru") is None


# --- маленькая LLM окон согласия: выгрузка после N вызовов ---------------------------------------


def test_consent_llm_unloads_after_calls(monkeypatch):
    monkeypatch.setattr(consent_llm, "_override", None)
    freed = []
    monkeypatch.setattr(consent_llm, "_return_memory", lambda: freed.append(1))
    monkeypatch.setattr(consent_llm, "activity_log", lambda *a, **k: None)
    monkeypatch.setitem(consent_llm._state, "chooser", object())
    monkeypatch.setitem(consent_llm._state, "calls", 0)
    for _ in range(consent_llm.RELOAD_AFTER_CALLS - 1):
        consent_llm._after_call()
    assert consent_llm._state["chooser"] is not None and not freed
    consent_llm._after_call()
    assert consent_llm._state["chooser"] is None and freed == [1] and consent_llm._state["calls"] == 0

