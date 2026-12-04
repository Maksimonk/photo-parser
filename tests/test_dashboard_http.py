"""HTTP-обработчик дашборда без открытия порта (socketpair): ошибки → 500 JSON, Content-Length, защита, кэш картинок."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from parser import config
from parser.dashboard import server
from parser.db import initialize_database


def _ctx():
    initialize_database().close()
    return server._DashboardContext(db_path=config.db_path(), data_dir=config.data_dir(),
                                    analysis_path=config.analysis_db_path(), port=8765)


def _exchange(raw: bytes, *, ctx=None, timeout: float = 5.0, half_close: bool = False) -> tuple[int, dict, bytes]:
    """Один запрос к обработчику через пару сокетов: (код, заголовки, тело). Код 0 — ответа не было."""
    handler = server._make_handler(ctx or _ctx())
    a, b = socket.socketpair()
    stub = SimpleNamespace(server_address=("127.0.0.1", 8765))
    thread = threading.Thread(target=lambda: _serve(handler, b, stub), daemon=True)
    thread.start()
    a.sendall(raw)
    if half_close:
        a.shutdown(socket.SHUT_WR)
    a.settimeout(timeout)
    data = b""
    try:
        while b"\r\n\r\n" not in data:
            chunk = a.recv(65536)
            if not chunk:
                break
            data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        if not lines[0]:
            return 0, {}, b""
        status = int(lines[0].split()[1])
        headers = {k.strip().lower(): v.strip() for k, v in (x.split(":", 1) for x in lines[1:] if ":" in x)}
        need = int(headers.get("content-length", "0"))
        while len(body) < need:
            chunk = a.recv(65536)
            if not chunk:
                break
            body += chunk
        return status, headers, body
    finally:
        a.close()


def _serve(handler, sock, stub) -> None:
    try:
        handler(sock, ("127.0.0.1", 1), stub)
    except Exception:  # noqa: BLE001 — разрыв со стороны теста
        pass
    finally:
        sock.close()


def _get(path: str, headers: dict | None = None, **kw):
    lines = [f"GET {path} HTTP/1.1", "Host: 127.0.0.1:8765", "Connection: close"]
    lines += [f"{k}: {v}" for k, v in (headers or {}).items()]
    return _exchange(("\r\n".join(lines) + "\r\n\r\n").encode(), **kw)


def _post(path: str, body: bytes, headers: dict | None = None, **kw):
    base = {"Host": "127.0.0.1:8765", "Content-Type": "application/json", "X-Photo-Parser": "1",
            "Connection": "close", "Content-Length": str(len(body))}
    base.update(headers or {})
    lines = [f"POST {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in base.items()]
    return _exchange(("\r\n".join(lines) + "\r\n\r\n").encode() + body, **kw)


def test_unexpected_error_answers_500_json(dataset, monkeypatch):
    from parser.dashboard import control_api

    def boom(*_a, **_k):
        raise TypeError("неожиданно")

    monkeypatch.setattr(control_api, "handle_post", boom)
    status, headers, body = _post("/api/control/tasks", b"{}")
    assert status == 500
    data = json.loads(body)
    assert data["server_error"] is True and "TypeError: неожиданно" in data["error"]
    monkeypatch.setattr(control_api, "handle_get", boom)
    status, _, body = _get("/api/control/status")
    assert status == 500 and "неожиданно" in json.loads(body)["error"]
    from parser.errors import read_entries

    assert any("неожиданно" in e.get("error", "") for e in read_entries(limit=10))


def test_database_locked_has_human_message(dataset, monkeypatch):
    import sqlite3

    from parser.dashboard import control_api

    def locked(*_a, **_k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(control_api, "handle_get", locked)
    status, _, body = _get("/api/control/status")
    assert status == 500 and "база занята" in json.loads(body)["error"]


@pytest.mark.parametrize("length", ["-1", "abc", "1e3"])
def test_bad_content_length_does_not_hang(dataset, length):
    started = time.monotonic()
    status, _, body = _post("/api/control/tasks", b"{}", {"Content-Length": length})
    assert status == 400 and "Content-Length" in json.loads(body)["error"]
    assert time.monotonic() - started < 3


def test_short_body_is_rejected_not_waited_forever(dataset):
    status, _, _ = _post("/api/control/tasks", b"{}", {"Content-Length": "50"}, half_close=True)
    assert status == 400


def test_socket_timeout_is_set():
    handler = server._make_handler(SimpleNamespace())
    assert 0 < handler.timeout <= 300


def test_security_headers_on_pages_and_api(dataset):
    for path in ("/", "/api/health"):
        status, headers, _ = _get(path)
        assert status == 200
        assert headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in headers["content-security-policy"]
        assert headers["x-content-type-options"] == "nosniff"


def test_cross_site_requests_rejected_but_tunnel_and_links_work(dataset):
    # чужая страница: картинка/fetch → 403
    status, _, _ = _get("/api/overview", {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors",
                                          "Sec-Fetch-Dest": "image"})
    assert status == 403
    # встроить в iframe — тоже нет (и X-Frame-Options)
    status, _, _ = _get("/control", {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate",
                                     "Sec-Fetch-Dest": "iframe"})
    assert status == 403
    # переход по ссылке из другого места — можно
    status, _, _ = _get("/control", {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate",
                                     "Sec-Fetch-Dest": "document"})
    assert status == 200
    # через SSH-туннель на localhost:9000 — свой адрес (same-origin)
    status, _, _ = _get("/api/overview", {"Host": "localhost:9000", "Sec-Fetch-Site": "same-origin"})
    assert status == 200
    # запись с соседней страницы на localhost (same-site) — нет; со своей — да
    status, _, _ = _post("/api/control/tasks", b"{}", {"Sec-Fetch-Site": "same-site"})
    assert status == 403
    status, _, body = _post("/api/control/tasks", b"{}", {"Sec-Fetch-Site": "same-origin",
                                                          "Origin": "http://127.0.0.1:8765"})
    assert status == 400 and "нет в списке" in json.loads(body)["error"]


def test_heavy_get_from_other_page_rejected(dataset, monkeypatch):
    from parser.dashboard import review_api

    calls = []
    monkeypatch.setattr(review_api, "face_bg_preview", lambda *a, **k: calls.append(a) or b"png")
    status, _, _ = _get("/face_bg/1.png", {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Mode": "no-cors",
                                           "Sec-Fetch-Dest": "image"})
    assert status == 403 and not calls
    status, headers, body = _get("/face_bg/1.png", {"Sec-Fetch-Site": "same-origin"})
    assert status == 200 and body == b"png" and calls


def test_heavy_requests_limited(dataset, monkeypatch):
    from parser.dashboard import review_api

    monkeypatch.setattr(server, "HEAVY_WAIT", 0.05)
    monkeypatch.setattr(review_api, "face_bg_preview", lambda *a, **k: b"png")
    for _ in range(server.HEAVY_SLOTS):
        assert server._heavy.acquire(timeout=1)
    try:
        status, headers, _ = _get("/face_bg/1.png")
        assert status == 503 and headers["retry-after"] == "5"
    finally:
        for _ in range(server.HEAVY_SLOTS):
            server._heavy.release()
    assert _get("/face_bg/1.png")[0] == 200


def test_images_cached_with_etag(dataset, monkeypatch):
    from parser.dashboard import review_api

    monkeypatch.setattr(review_api, "image_thumbnail", lambda sha, ctx: b"jpeg-bytes")
    monkeypatch.setattr(review_api, "face_thumbnail", lambda face_id, ctx: b"face-" + str(face_id).encode())
    status, headers, body = _get("/thumb/" + "a" * 64 + ".jpg")
    assert status == 200 and body == b"jpeg-bytes"
    assert "no-store" not in headers["cache-control"] and "max-age" in headers["cache-control"]
    tag = headers["etag"]
    status, headers, body = _get("/thumb/" + "a" * 64 + ".jpg", {"If-None-Match": tag})
    assert status == 304 and body == b"" and headers["etag"] == tag
    status, headers, _ = _get("/face/7.jpg")
    assert status == 200 and headers["cache-control"] == server.CACHE_REVALIDATE
    # кроп поменялся — другой ETag, браузер получит новый
    monkeypatch.setattr(review_api, "face_thumbnail", lambda face_id, ctx: b"face-new")
    status, _, body = _get("/face/7.jpg", {"If-None-Match": headers["etag"]})
    assert status == 200 and body == b"face-new"
    # JSON — как раньше, без кэша
    assert "no-store" in _get("/api/health")[1]["cache-control"]


def test_health_checks_optional_and_501_without_module(dataset, monkeypatch):
    import sys

    import parser

    server._health_cache.clear()
    monkeypatch.setitem(sys.modules, "parser.health", None)  # модуля нет — ImportError
    # уже импортированный модуль — и атрибут пакета: «from .. import health» взял бы его, минуя sys.modules
    monkeypatch.delattr(parser, "health", raising=False)
    status, _, body = _get("/api/health")
    data = json.loads(body)
    assert status == 200 and data["app"] == server.APP_NAME and data["ok"] is True and "checks" not in data
    status, _, body = _get("/api/health?deep=1")
    assert status == 501 and json.loads(body)["app"] == server.APP_NAME
    calls = []

    def collect(data_dir, deep=False):
        calls.append(deep)
        return {"ok": False, "at": "2026-12-04T10:00:00+00:00", "deep": deep,
                "checks": [{"name": "Диск", "ok": False, "level": "fail", "detail": "мало места"}]}

    fake = SimpleNamespace(collect=collect)
    monkeypatch.setitem(sys.modules, "parser.health", fake)
    monkeypatch.setattr(parser, "health", fake, raising=False)
    status, _, body = _get("/api/health")
    data = json.loads(body)
    # как ждёт интерфейс: checks/at наверху; ok — «сервер жив», итог проверок — healthy
    assert status == 200 and data["ok"] is True and data["healthy"] is False
    assert data["checks"][0]["level"] == "fail" and data["at"].startswith("2026-12-04") and data["pid"]
    _get("/api/health")
    assert calls == [False]  # быстрые проверки — из кэша
    status, _, body = _get("/api/health?deep=1")
    assert status == 200 and json.loads(body)["health"]["deep"] is True and calls == [False, True]
    status, _, body = _get("/api/health?probe=1")
    assert "checks" not in json.loads(body) and calls == [False, True]
    server._health_cache.clear()


def test_health_reports_interrupted_upgrade(dataset, monkeypatch):
    from parser import upgrade

    monkeypatch.setitem(__import__("sys").modules, "parser.health", None)
    state = {"status": "running", "step": "migrate", "interrupted": True, "alive": False}
    monkeypatch.setattr(upgrade, "read_state", lambda: state, raising=False)
    monkeypatch.setattr(upgrade, "describe_state",
                        lambda s: "обновление прервано на шаге «migrate»" if s and s.get("interrupted") else None,
                        raising=False)
    data = json.loads(_get("/api/health")[2])
    assert data["upgrade"]["interrupted"] is True and "migrate" in data["upgrade"]["detail"]
    state["interrupted"] = False
    assert "upgrade" not in json.loads(_get("/api/health")[2])


def test_facets_report_capped_columns(monkeypatch):
    rows = [{"domain": f"d{i}.ru", "status": "ok"} for i in range(server.FACET_CAP + 5)]
    monkeypatch.setitem(server._TABLE_FACETS, "links", ("domain", "status"))
    monkeypatch.setattr(server, "_rows_for_kind", lambda kind, db, data: rows)
    data = server.live_facets("links", "/x/db", "/x")
    assert len(data["facets"]["domain"]) == server.FACET_CAP
    assert data["capped"] == {"domain": True, "status": False}
    rows[:] = rows[: server.FACET_CAP]  # ровно столько, сколько помещается, — не «обрезано»
    assert server.live_facets("links", "/x/db", "/x")["capped"]["domain"] is False


def test_restart_fallback_keeps_host(monkeypatch):
    seen = {}
    monkeypatch.setattr(server, "stop_dashboard", lambda handle=None: None)
    monkeypatch.setattr(server, "start_dashboard", lambda **kw: seen.update(kw))
    from parser import service

    monkeypatch.setattr(service, "inside_service", lambda: False)
    handle = server.DashboardHandle(url="", port=8765, db_path="/x/db", data_dir="/x", server=None, thread=None,
                                    analysis_path="/x/a", host="0.0.0.0", allow_hosts=("box.lan",))

    def fail(*_a):
        raise OSError("exec failed")

    assert server.restart_in_place(handle, "тест", execv=fail, exit_=lambda code: None) is False
    assert seen["host"] == "0.0.0.0" and seen["allow_hosts"] == ("box.lan",) and seen["analysis_path"] == "/x/a"
    monkeypatch.delenv("PHOTO_PARSER_DASHBOARD_PORT", raising=False)
    os.environ.pop("PHOTO_PARSER_DASHBOARD_PORT", None)


def test_external_upload_raw_streams_to_disk(dataset):
    from parser.dashboard import control_api

    body = b"SQLite format 3\x00" + b"x" * 3_000_000
    status, _, resp = _post("/api/control/external/upload-raw?name=links%20db.sqlite", body,
                            {"Content-Type": "application/octet-stream"})
    data = json.loads(resp)
    assert status == 200 and data["bytes"] == len(body)
    with open(data["path"], "rb") as fh:
        assert fh.read() == body
    assert data["path"].endswith("links db.sqlite") and not os.path.exists(data["path"] + ".part")
    # без заголовка записи, не тот тип, большой файл, кривое имя — отказ
    octet = {"Content-Type": "application/octet-stream"}
    assert _post("/api/control/external/upload-raw?name=a.db", b"x", {**octet, "X-Photo-Parser": "0"})[0] == 403
    assert _post("/api/control/external/upload-raw?name=a.db", b"x")[0] == 415
    big = str(control_api.EXTERNAL_UPLOAD_LIMIT + 1)
    assert _post("/api/control/external/upload-raw?name=a.db", b"x", {**octet, "Content-Length": big})[0] == 413
    assert _post("/api/control/external/upload-raw?name=.hidden", b"x", octet)[0] == 400


def test_log_chunk_does_not_split_ansi_sequence():
    from parser.dashboard import control_api

    data = "строка один\n".encode() + b"\x1b[1"
    text, used = control_api._decode_chunk(data, at_end=False)
    assert text == "строка один\n" and used == len("строка один\n".encode())
    text, _ = control_api._decode_chunk(b"\x1b[1mok\x1b[0m\n", at_end=False)
    assert text == "ok\n"


def test_filtered_rows_cached_until_database_changes(dataset, monkeypatch):
    from parser.db import ImageRecord, ImageRepository

    db = initialize_database()
    ImageRepository(db).save(ImageRecord(source_url="https://cdn.example.com/a.png", download_status="failed"))
    db.close()
    builds = []
    real = server._build_images
    monkeypatch.setattr(server, "_build_images", lambda *a: builds.append(1) or real(*a))
    server._rows_cache.clear()
    filters = {"download_status": {"in": ["failed"]}}
    first = server.live_images(config.db_path(), config.data_dir(), 50, 0, filters)
    again = server.live_images(config.db_path(), config.data_dir(), 50, 0, filters)
    assert first["total"] == again["total"] == 1 and len(builds) == 1  # база не менялась — без перебора
    db = initialize_database()
    ImageRepository(db).save(ImageRecord(source_url="https://cdn.example.com/b.png", download_status="failed"))
    db.close()
    assert server.live_images(config.db_path(), config.data_dir(), 50, 0, filters)["total"] == 2
    assert len(builds) == 2
    # медленная сборка при идущей записи — не чаще раза в 10× её время
    key = ("images", config.db_path(), config.data_dir())
    stamp, at, _cost, rows = server._rows_cache[key]
    server._rows_cache[key] = ("old-stamp", time.monotonic(), 0.5, rows)
    assert server.live_images(config.db_path(), config.data_dir(), 50, 0, filters)["total"] == 2
    assert len(builds) == 2
    server._rows_cache.clear()


def test_runs_page_without_filter_from_sql(dataset):
    from parser.db import ImageRecord, ImageRepository, RunRepository

    db = initialize_database()
    runs = RunRepository(db)
    for n in (1, 2, 3):
        runs.ensure(n, all_dir=config.raw_all_dir())
    ImageRepository(db).save(ImageRecord(source_url="https://cdn.example.com/a.png", download_status="downloaded",
                                         run_id=3))
    db.close()
    page = server.live_runs(config.db_path(), 2, 0)
    assert page["total"] == 3 and [r["run_id"] for r in page["items"]] == [3, 2]
    assert page["items"][0]["saved"] == 1
    assert server.live_runs(config.db_path(), 2, 2)["items"][0]["run_id"] == 1


def test_block_snapshots_pruned(dataset, monkeypatch):
    from parser.dashboard import control_api

    monkeypatch.setattr(control_api, "KEEP_SETTING_BACKUPS", 3)
    for i in range(6):
        control_api.save_collector_settings({"blocklist": {"domains": f"bad{i}.example"}})
    folder = os.path.join(config.database_dir(), "settings_backups")
    assert len([n for n in os.listdir(folder) if n.startswith("block-")]) == 3
