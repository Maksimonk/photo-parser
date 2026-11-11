"""Страница «Базы данных»: только чтение, проверка имён, постраничный просмотр, CSV."""

from __future__ import annotations

import csv
import io
import json
import socket
import sqlite3
import time
import urllib.error
import urllib.request
from types import SimpleNamespace
from urllib.parse import quote, urlencode

import pytest

from parser import config
from parser.analysis_db import initialize_analysis_database
from parser.dashboard import db_api
from parser.db import initialize_database


@pytest.fixture
def ctx(dataset):
    collector = initialize_database()
    for i in range(1, 8):
        collector.execute(
            "INSERT INTO runs (run_id, status, started_at, metadata_json) VALUES (?, ?, ?, ?)",
            (i, "finished" if i % 2 else "running", f"0{i}.10.2026 10:00:00 UTC", None))
    collector.close()
    analysis = initialize_analysis_database()
    analysis.execute("INSERT INTO analysis_images (sha256, status) VALUES (?, 'done')", ("a" * 64,))
    for i in range(1, 121):
        analysis.execute(
            "INSERT INTO faces (face_id, sha256, det_score, landmarks_json, created_at, reject_reason) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (i, "a" * 64, (i % 10) / 10, json.dumps({"p": [i, i]}), 1_790_000_000 + i,
             None if i % 3 else "too_small"))
        analysis.execute(
            "INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
            "VALUES (?, 'arcface', '1', 4, ?, 0)", (i, b"\x00" * 16))
    analysis.execute("INSERT INTO review_flags (face_id, attribute_or_check, reason, created_at) "
                     "VALUES (5, 'gender', 'low_conf', 1790000000)")
    analysis.close()
    return SimpleNamespace(db_path=config.db_path(), analysis_path=config.analysis_db_path())


def _get(ctx, path, **query):
    q = {k.replace("__", "."): (v if isinstance(v, list) else [v]) for k, v in query.items()}
    return db_api.handle_get(path, q, ctx)


def test_list_shows_both_databases_with_counts_sizes_and_views(ctx):
    status, data = _get(ctx, "/api/db")
    assert status == 200
    by = {d["name"]: d for d in data["databases"]}
    objects = {o["name"]: o for o in by["analysis"]["objects"]}
    assert objects["faces"]["rows"] == 120
    assert objects["faces"]["last_modified"].endswith("UTC")
    assert objects["v_face_full"]["type"] == "view" and objects["v_face_full"]["rows"] == 120
    runs = next(o for o in by["collector"]["objects"] if o["name"] == "runs")
    assert runs["rows"] == 7 and runs["last_modified"] == "07.10.2026 10:00:00 UTC"
    if by["analysis"]["dbstat"]:
        assert objects["faces"]["bytes"] > 0 and any(i["name"] == "idx_faces_sha256" for i in objects["faces"]["indexes"])
    assert by["collector"]["user_version"] == by["collector"]["schema_version"]


def test_schema_has_descriptions_fk_links_and_fill(ctx):
    status, data = _get(ctx, "/api/db/analysis/faces/schema", fill="1")
    assert status == 200
    cols = {c["name"]: c for c in data["columns"]}
    assert cols["face_id"]["pk"] == 1 and cols["face_id"]["description"]
    assert cols["sha256"]["fk"] == {"table": "analysis_images", "column": "sha256"}
    assert cols["face_id"]["deprecated"] is False
    assert cols["created_at"]["unit"] == "epoch"
    assert cols["face_id"]["link"]["kind"] == "face"
    assert data["fill"]["total"] == 120 and data["fill"]["columns"]["reject_reason"] == pytest.approx(40 / 120)
    assert "face_id" in data["sortable"] and "det_score" not in data["sortable"]


def test_keyset_pages_cover_all_rows_once(ctx):
    seen, after = [], None
    while True:
        q = {"limit": "50", "sort": "sha256", "dir": "desc"}
        if after:
            q["after"] = after
        status, data = _get(ctx, "/api/db/analysis/faces/rows", **q)
        assert status == 200
        seen += [r[0] for r in data["rows"]]
        after = data["next"]
        if not after:
            break
    assert sorted(seen) == list(range(1, 121)) and len(seen) == 120
    assert seen[:3] == [120, 119, 118]  # один sha256 — порядок по ключу, убывание


def test_rows_encode_blob_and_filters(ctx):
    status, data = _get(ctx, "/api/db/analysis/faces/rows", f__reject_reason="notnull", f__det_score="range:0.5..0.7",
                        limit="200")
    assert status == 200
    ids = [r[0] for r in data["rows"]]
    assert ids and all(i % 3 == 0 and 5 <= i % 10 <= 7 for i in ids)
    status, blobs = _get(ctx, "/api/db/analysis/face_embeddings/rows", limit="5")
    idx = blobs["columns"].index("vector")
    assert status == 200 and blobs["rows"] and all(r[idx] == {"$blob": 16} for r in blobs["rows"])
    assert data["units"]["created_at"] == "epoch" and data["links"]["sha256"]["kind"] == "sha"
    _, like = _get(ctx, "/api/db/analysis/faces/rows", f__reject_reason="like:small")
    assert like["rows"]
    _, eq = _get(ctx, "/api/db/analysis/v_face_full/rows", f__excluded="eq:0", limit="5")
    assert len(eq["rows"]) == 5 and eq["next"]  # представление: по смещению


def test_names_are_validated_and_injection_is_refused(ctx):
    bad = [
        ("/api/db/analysis/faces;DROP TABLE faces/rows", {}),
        ('/api/db/analysis/faces" --/schema', {}),
        ("/api/db/other/faces/rows", {}),
        ("/api/db/analysis/sqlite_master/rows", {}),
        ("/api/db/analysis/faces/rows", {"sort": "face_id; DROP TABLE faces"}),
        ("/api/db/analysis/faces/rows", {"sort": "det_score"}),  # нет индекса
        ("/api/db/analysis/faces/rows", {'f.face_id" OR 1=1 --': "eq:1"}),
        ("/api/db/analysis/faces/rows", {"f.face_id": "drop:1"}),
        ("/api/db/analysis/faces/rows", {"dir": "asc; DROP"}),
        ("/api/db/analysis/faces/rows", {"after": "!!!"}),
        ("/api/db/analysis/faces/rows", {"after": db_api._encode_cursor({"k": ["1); DROP TABLE faces; --", 2]})}),
    ]
    for path, query in bad:
        status, data = db_api.handle_get(path, {k: [v] for k, v in query.items()}, ctx)
        assert status in (400, 404), (path, query, data)
    # значения — параметрами: «инъекция» в значении просто ничего не находит
    status, data = _get(ctx, "/api/db/analysis/faces/rows", f__sha256="eq:x' OR '1'='1")
    assert status == 200 and data["rows"] == []
    _, ok = _get(ctx, "/api/db/analysis/faces/schema")
    assert ok["table"] == "faces"


def test_connections_are_read_only(ctx):
    conn = db_api.open_ro(ctx.analysis_path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM faces")
    finally:
        conn.close()


def test_csv_export_respects_filters_and_cap(ctx, monkeypatch):
    name, chunks = db_api.table_csv(ctx, "analysis", "faces", {"f.reject_reason": ["notnull"]})
    text = b"".join(chunks).decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    assert name == "analysis-faces.csv" and rows[0][0] == "face_id" and len(rows) == 41
    _, blobs = db_api.table_csv(ctx, "analysis", "face_embeddings", {})
    vectors = list(csv.reader(io.StringIO(b"".join(blobs).decode("utf-8-sig"))))
    assert vectors[1][vectors[0].index("vector")] == "<blob 16 байт>"
    monkeypatch.setattr(db_api, "CSV_MAX_ROWS", 10)
    _, chunks = db_api.table_csv(ctx, "analysis", "faces", {})
    assert len(list(csv.reader(io.StringIO(b"".join(chunks).decode("utf-8-sig"))))) == 11
    with pytest.raises(db_api.ApiError):
        db_api.table_csv(ctx, "analysis", "nope", {})


# --- через HTTP ----------------------------------------------------------------------------------


def _free_port() -> int:
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
    except PermissionError:
        sock.close()
        pytest.skip("нельзя открыть локальный порт (песочница)")
    port = sock.getsockname()[1]
    sock.close()
    return port


def test_http_routes_page_json_and_streamed_csv(ctx):
    from parser.dashboard import start_dashboard, stop_dashboard

    handle = start_dashboard(port=_free_port())
    try:
        deadline = time.time() + 3
        while True:
            try:
                urllib.request.urlopen(f"{handle.url}api/health", timeout=1).read()
                break
            except (urllib.error.URLError, OSError):
                if time.time() > deadline:
                    raise
                time.sleep(0.05)
        page = urllib.request.urlopen(f"{handle.url}db", timeout=2).read().decode("utf-8")
        assert "Базы данных" in page
        index = urllib.request.urlopen(handle.url, timeout=2).read().decode("utf-8")
        assert 'href="/db"' in index
        data = json.loads(urllib.request.urlopen(f"{handle.url}api/db", timeout=5).read())
        assert {d["name"] for d in data["databases"]} == {"collector", "analysis"}
        with urllib.request.urlopen(f"{handle.url}api/db/analysis/faces.csv?"
                                    + urlencode({"f.face_id": "le:3"}), timeout=5) as resp:
            assert resp.headers["Transfer-Encoding"] == "chunked"
            assert "attachment" in resp.headers["Content-Disposition"]
            lines = resp.read().decode("utf-8-sig").strip().splitlines()
        assert len(lines) == 4
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(f"{handle.url}api/db/analysis/{quote('x; drop')}/rows", timeout=2)
        assert err.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(f"{handle.url}api/db/analysis/{quote('nope')}.csv", timeout=2)
        assert err.value.code == 404
        # после выгрузки соединение живо: следующий запрос отвечает
        assert urllib.request.urlopen(f"{handle.url}api/health", timeout=2).status == 200
    finally:
        stop_dashboard(handle)
