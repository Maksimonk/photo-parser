"""Дашборд: скачивание PDF и export/best (F15), xlsx без управляющих символов, фильтры по датам на «Базах»,
объём карантина файлов и «пустые» шаблоны адресов (модули других частей — ленивым импортом)."""

from __future__ import annotations

import io
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from types import SimpleNamespace

import pytest

from parser import config
from parser.dashboard import control_api, db_api, review_api, server
from parser.dashboard.xlsx import build_xlsx
from parser.db import initialize_database


@pytest.fixture
def export_dir(dataset, tmp_path, monkeypatch):
    folder = tmp_path / "export"
    folder.mkdir()
    monkeypatch.setenv("PHOTO_PARSER_EXPORT_DIR", str(folder))
    return folder


def test_pdf_report_downloadable_and_listed(export_dir):
    (export_dir / "background-report-20261204-101010.pdf").write_bytes(b"%PDF-1.4 x")
    (export_dir / "faces-export-20261204-101010.zip").write_bytes(b"PK")
    (export_dir / "secret.pdf").write_bytes(b"no")
    path = review_api.export_file("background-report-20261204-101010.pdf")
    assert path and review_api.export_type(path) == "application/pdf"
    assert review_api.export_file("secret.pdf") is None
    assert review_api.export_file("../background-report-20261204-101010.pdf") is None
    items = control_api.exports()["items"]
    assert sorted(i["kind"] for i in items) == ["pdf", "zip"]


def test_best_folder_streams_as_zip(export_dir):
    best = export_dir / "best"
    (best / "person_1").mkdir(parents=True)
    (best / "person_1" / "a.jpg").write_bytes(b"\xff\xd8" + b"x" * 3_000_000)
    (best / "manifest.csv").write_text("id,file\n1,person_1/a.jpg\n", encoding="utf-8")
    (best / "link.jpg").symlink_to(best / "person_1" / "a.jpg")
    assert control_api.exports()["best_download"] == "/export/best.zip"
    data = b"".join(review_api.best_zip_chunks(review_api.best_dir()))
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        assert sorted(zf.namelist()) == ["best/manifest.csv", "best/person_1/a.jpg"]
        assert zf.read("best/person_1/a.jpg").startswith(b"\xff\xd8") and zf.testzip() is None


def test_best_zip_route_404_without_folder(export_dir):
    from tests.test_dashboard_http import _get

    status, _, body = _get("/export/best.zip")
    assert status == 404 and "export/best" in json.loads(body)["error"]


def test_xlsx_strips_control_chars_and_nan():
    data = build_xlsx(["title", "x"], [["Новости\x0b\x1b[1m дня\x00", float("nan")], ["ok", 1.5]],
                      sheet_name="Лист\x01")
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        sheet = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        ET.fromstring(zf.read("xl/workbook.xml"))
    root = ET.fromstring(sheet)  # раньше: ParseError (Excel: «файл повреждён»)
    texts = [t.text for t in root.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")]
    assert "Новости[1m дня" in texts
    assert "nan" not in sheet and "<v>1.5</v>" in sheet


# --- «Базы данных»: фильтры по штампам «дд.мм.гггг» -------------------------------------------


@pytest.fixture
def links_ctx(dataset):
    db = initialize_database()
    for i, stamp in enumerate(("11.10.2026 08:00:00 UTC", "30.11.2026 23:59:00 UTC", "01.12.2026 00:00:01 UTC",
                               "19.11.2026 12:00:00 UTC", "2026-12-02T10:00:00")):
        db.execute("INSERT INTO links (url, url_key, source_url, domain, discovered_at) VALUES (?, ?, 'https://a.ru/', 'a.ru', ?)",
                   (f"https://a.ru/{i}", f"a.ru/{i}", stamp))
    db.close()
    return SimpleNamespace(db_path=config.db_path(), analysis_path=config.analysis_db_path())


def _urls(ctx, **filters) -> list[str]:
    query = {f"f.{k}": v if isinstance(v, list) else [v] for k, v in filters.items()}
    query["limit"] = ["100"]
    status, data = db_api.handle_get("/api/db/collector/links/rows", query, ctx)
    assert status == 200, data
    cols = [c["name"] if isinstance(c, dict) else c for c in data["columns"]]
    i = cols.index("url")
    return sorted(row[i] for row in data["rows"])


def test_stamp_filters_compare_dates_not_strings(links_ctx):
    assert _urls(links_ctx, discovered_at="ge:01.12.2026") == ["https://a.ru/2", "https://a.ru/4"]
    assert _urls(links_ctx, discovered_at="le:30.11.2026") == ["https://a.ru/0", "https://a.ru/1", "https://a.ru/3"]
    assert _urls(links_ctx, discovered_at="range:15.11.2026..30.11.2026") == ["https://a.ru/1", "https://a.ru/3"]
    assert _urls(links_ctx, discovered_at="eq:2026-11-19") == ["https://a.ru/3"]
    assert _urls(links_ctx, discovered_at="gt:30.11.2026 23:59") == ["https://a.ru/2", "https://a.ru/4"]
    assert _urls(links_ctx, discovered_at="lt:01.12.2026") == ["https://a.ru/0", "https://a.ru/1", "https://a.ru/3"]


def test_stamp_bounds():
    assert db_api.stamp_bounds("1.2.2026") == ("2026-02-01 00:00:00", "2026-02-01 23:59:59")
    assert db_api.stamp_bounds("2026-12-01 10:05") == ("2026-12-01 10:05:00", "2026-12-01 10:05:59")
    assert db_api.stamp_bounds("01.12.2026 10:05:07 UTC") == ("2026-12-01 10:05:07",) * 2
    assert db_api.stamp_bounds("вчера") is None


# --- карантин файлов и пустые шаблоны -----------------------------------------------------------


def test_quarantine_files_view_501_without_module(dataset, monkeypatch):
    import parser

    monkeypatch.setitem(sys.modules, "parser.quarantine_files", None)
    # уже импортированный модуль — и атрибут пакета: «from .. import x» взял бы его, минуя sys.modules
    monkeypatch.delattr(parser, "quarantine_files", raising=False)
    status, data = control_api.handle_get("/api/control/quarantine-files", {}, SimpleNamespace())
    assert status == 501 and "недоступен" in data["error"]


def test_quarantine_files_view_and_overview(dataset, monkeypatch):
    import parser
    import time

    calls = []
    fake = SimpleNamespace(summary=lambda data_dir: calls.append(data_dir) or {
        "files": 3, "bytes": 10, "oldest": None, "older_than": {"30": {"files": 1, "bytes": 4}}})
    monkeypatch.setitem(sys.modules, "parser.quarantine_files", fake)
    monkeypatch.setattr(parser, "quarantine_files", fake, raising=False)
    status, data = control_api.handle_get("/api/control/quarantine-files", {}, SimpleNamespace())
    assert status == 200 and data["files"] == 3 and data["min_days"] == 30
    server._quarantine_files.clear()
    ctx = SimpleNamespace(db_path=config.db_path(), data_dir=config.data_dir(), analysis_path=config.analysis_db_path())
    first = server.live_overview(ctx.db_path, ctx.data_dir, ctx.analysis_path)
    assert "quarantine_files" in first  # первый раз — считается в фоне
    deadline = time.time() + 5
    while time.time() < deadline and server._quarantine_volume(ctx.data_dir) is None:
        time.sleep(0.02)
    again = server.live_overview(ctx.db_path, ctx.data_dir, ctx.analysis_path)
    assert again["quarantine"]["files"] == 3 and again["quarantine_files"] == again["quarantine"]
    server._quarantine_files.clear()


def test_empty_patterns_endpoint(dataset, monkeypatch):
    from parser.db import repository

    initialize_database().close()
    ctx = SimpleNamespace(db_path=config.db_path())
    monkeypatch.delattr(repository, "empty_patterns", raising=False)
    assert control_api.handle_get("/api/control/empty-patterns", {}, ctx)[0] == 501
    seen = {}

    def fake(db, *, domain=None, limit=100):
        seen.update(domain=domain, limit=limit, ro=db.read_only if hasattr(db, "read_only") else None)
        return [{"domain": "a.ru", "pattern": "/tag/*", "pages": 12, "photos": 0}]

    monkeypatch.setattr(repository, "empty_patterns", fake, raising=False)
    status, data = control_api.handle_get("/api/control/empty-patterns", {"domain": ["A.ru"], "limit": ["5"]}, ctx)
    assert status == 200 and data["items"][0]["pattern"] == "/tag/*"
    assert seen["domain"] == "a.ru" and seen["limit"] == 5
    assert control_api.handle_get("/api/control/empty-patterns", {"limit": ["x"]}, ctx)[0] == 400
