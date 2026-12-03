"""Excel/domains.xlsx: какие домены «спарсены или парсятся сейчас», сверка с базой и починка файла."""

from __future__ import annotations

import os
import socket
import time
import zipfile

from parser import domains_file
from parser.db import initialize_database


def _db(tmp_path):
    db = initialize_database(str(tmp_path / "database.sqlite"))
    now = time.time()
    with db.transaction():
        for i, (url, status, lease) in enumerate((
                ("https://a.ru/1", "parsed", None),            # разобрана
                ("https://b.ru/1", "parsing", now + 600),      # парсится сейчас (живая аренда)
                ("https://c.ru/1", "parsing", now - 600),      # оборвалась, ничего не взято
                ("https://d.ru/1", None, None),                # просто найдена — не в счёт
                ("https://e.ru/1", "failed", None)), 1):       # упала, но картинки с неё есть
            db.execute("INSERT INTO links (link_id, url, source_url, status, url_key, domain, discovered_at, "
                       "lease_expires_at) VALUES (?, ?, ?, ?, ?, ?, 'x', ?)",
                       (i, url, url, status, url, url.split("/")[2], lease))
        # domain картинки со страницей — домен страницы (не CDN); без страницы — домен картинки, не сайт
        db.execute("INSERT INTO images (image_id, source_url, source_url_key, page_url, domain, path, "
                   "sha256, download_status, created_at, updated_at) VALUES "
                   "(1, 'https://cdn.e.ru/p.jpg', 'k1', 'https://e.ru/1', 'e.ru', 'x.jpg', 's', "
                   "'downloaded', 'x', 'x'), (2, 'https://cdn.z.ru/q.jpg', 'k2', NULL, 'cdn.z.ru', 'y.jpg', 't', "
                   "'downloaded', 'x', 'x')")
        host = socket.gethostname()
        for run_id, status, url, pid in ((1, "finished", "https://www.f.ru/", None),
                                         (2, "running", "https://g.ru/", 999999),   # процесс умер — не «сейчас»
                                         (3, "failed", "https://h.ru/", None),
                                         (4, "running", "https://i.ru/", os.getppid())):  # живой прогон
            db.execute("INSERT INTO runs (run_id, status, url, started_at, pid, host, heartbeat_at) "
                       "VALUES (?, ?, ?, 'x', ?, ?, ?)", (run_id, status, url, pid, host, now))
    return db


def test_only_parsed_or_parsing_now_domains(tmp_path):
    db = _db(tmp_path)
    assert domains_file.parsed_domains(db) == ["a.ru", "b.ru", "e.ru", "f.ru", "i.ru"]
    db.close()


def _shared_strings_xlsx(path, rows, *, extra_sheet=False):
    """Файл, как его сохраняет Excel/LibreOffice: общие строки и адреса ячеек."""
    strings = sorted({v for row in rows for v in row})
    idx = {v: i for i, v in enumerate(strings)}
    sheet = "".join(f'<row r="{r}">' + "".join(f'<c r="{chr(65 + c)}{r}" t="s"><v>{idx[v]}</v></c>'
                                               for c, v in enumerate(row)) + "</row>"
                    for r, row in enumerate(rows, 1))
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", f"<sst {ns}>" + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>")
        zf.writestr("xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData>{sheet}</sheetData></worksheet>")
        if extra_sheet:
            zf.writestr("xl/worksheets/sheet2.xml", f"<worksheet {ns}><sheetData/></worksheet>")


def test_sync_creates_checks_and_repairs_without_touching_the_database(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_EXCEL_DIR", str(tmp_path / "Excel"))
    db = _db(tmp_path)
    path = domains_file.domains_path()
    assert path.endswith(os.path.join("Excel", "domains.xlsx"))
    res = domains_file.sync(db)
    assert res["changed"] and res["added"] == ["a.ru", "b.ru", "e.ru", "f.ru", "i.ru"]
    assert domains_file.read(path) == [[(f"A{i}", d) for i, d in enumerate(["a.ru", "b.ru", "e.ru", "f.ru", "i.ru"], start=1)]]
    assert not domains_file.sync(db)["checked"]  # ничего не менялось — файл не перечитывается
    # коллега сохранил файл в Excel: тот же список (общие строки, адреса A1…) — это не расхождение
    _shared_strings_xlsx(path, [[d] for d in ["a.ru", "b.ru", "e.ru", "f.ru", "i.ru"]])
    assert domains_file.sync(db, force=True)["changed"] is False
    # дописали заголовок, лишний домен, второй столбец — файл приводится к базе
    _shared_strings_xlsx(path, [["Домены"], ["a.ru", "заметка"], ["vk.com"]])
    res = domains_file.sync(db, force=True)
    assert res["changed"] and set(res["removed"]) == {"Домены", "vk.com", "заметка"}
    assert domains_file.matches_file(path, domains_file.parsed_domains(db))
    _shared_strings_xlsx(path, [[d] for d in ["a.ru", "b.ru", "e.ru", "f.ru", "i.ru"]], extra_sheet=True)
    assert domains_file.sync(db, force=True)["changed"]  # второй лист — лишнее
    os.remove(path)
    assert domains_file.sync(db)["reason"] == "файла не было"  # удалили — появится снова
    with open(path, "wb") as fh:
        fh.write(b"not a zip")
    assert domains_file.sync(db, force=True)["reason"] == "не читается"
    # из файла в базу ничего не идёт
    assert db.query_one("SELECT COUNT(*) AS n FROM links")["n"] == 5
    db.close()


def test_write_failure_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_EXCEL_DIR", str(tmp_path / "Excel"))
    os.makedirs(os.path.join(tmp_path, "Excel", "domains.xlsx"))  # на месте файла — папка: записать нельзя
    db = _db(tmp_path)
    res = domains_file.sync(db, force=True)
    assert res["changed"] is False and res["error"]
    db.close()
