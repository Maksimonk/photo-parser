"""Веб-дашборд: живые выборки из SQLite и занятый порт прошлого запуска."""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from urllib.parse import quote

import pytest

from parser import config
from parser.console import append as append_console
from parser.dashboard import start_dashboard, stop_dashboard
from parser.dashboard.server import APP_NAME, _parse_page_limit, resolve_photo_path
from parser.activity import log as activity_log
from parser.errors import report
from parser.db import (
    BlockedAttemptRepository,
    ImageRecord,
    ImageRepository,
    LinkRepository,
    RunRepository,
    initialize_database,
)


def _get(url: str, timeout: float = 2.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        body = resp.read()
        return resp.status, resp.headers, body


def _json(url: str):
    status, headers, body = _get(url)
    assert status == 200
    assert "no-store" in (headers.get("Cache-Control") or "")
    return json.loads(body.decode("utf-8"))


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
    except PermissionError:
        sock.close()
        pytest.skip("нельзя открыть локальный порт (песочница)")
    port = sock.getsockname()[1]
    sock.close()
    return port


def _wait_health(url: str, timeout: float = 3.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            _json(f"{url}api/health")
            return
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last = exc
            time.sleep(0.05)
    raise AssertionError(f"dashboard did not start: {last}")


@pytest.fixture
def dashboard(dataset):
    handle = start_dashboard(port=_free_port())
    try:
        _wait_health(handle.url)
        yield handle
    finally:
        stop_dashboard(handle)


def test_overview_reads_current_sqlite_not_a_snapshot(dashboard, images, runs):
    empty = _json(f"{dashboard.url}api/overview")
    assert empty["images"]["total"] == 0
    assert empty["db_path"] == os.path.abspath(config.db_path())

    runs.ensure(1, all_dir=config.raw_all_dir())
    images.save(
        ImageRecord(
            source_url="https://cdn.example.com/a.png",
            page_url="https://example.com/page",
            download_status="downloaded",
            run_id=1,
        )
    )

    live = _json(f"{dashboard.url}api/overview")
    assert live["images"]["total"] == 1
    assert live["images"]["by_download_status"]["downloaded"] == 1
    assert live["current_run"]["run_id"] == 1
    assert live["current_run"]["status"] == "running"
    assert live["current_run"]["saved"] == 1
    assert _json(f"{dashboard.url}api/runs")["items"][0]["saved"] == 1


def test_replaced_database_is_visible_without_restart(dashboard):
    first = initialize_database()
    ImageRepository(first).save(ImageRecord(source_url="https://cdn.example.com/old.png"))
    path = first.path
    first.close()
    assert _json(f"{dashboard.url}api/overview")["images"]["total"] == 1

    os.remove(path)
    for suffix in ("-wal", "-shm"):
        extra = path + suffix
        if os.path.isfile(extra):
            os.remove(extra)
    second = initialize_database()
    ImageRepository(second).save(ImageRecord(source_url="https://cdn.example.com/new.png"))
    ImageRepository(second).save(ImageRecord(source_url="https://cdn.example.com/newer.png"))
    second.close()

    live = _json(f"{dashboard.url}api/overview")
    assert live["images"]["total"] == 2
    urls = {item["source_url"] for item in _json(f"{dashboard.url}api/images")["items"]}
    assert urls == {"https://cdn.example.com/new.png", "https://cdn.example.com/newer.png"}


def test_images_and_links_are_paginated(dashboard, images):
    for i in range(5):
        images.save(ImageRecord(source_url=f"https://cdn.example.com/{i}.png"))
    LinkRepository(images.db).add_discovered(
        [f"https://example.com/p{i}" for i in range(5)],
        source_url="https://example.com/",
        depth=1,
    )

    first = _json(f"{dashboard.url}api/images?limit=2&offset=0")
    second = _json(f"{dashboard.url}api/images?limit=2&offset=2")
    assert first["total"] == 5 and first["limit"] == 2 and first["offset"] == 0
    assert len(first["items"]) == 2 and len(second["items"]) == 2
    assert first["items"][0]["image_id"] > second["items"][0]["image_id"]
    assert {row["image_id"] for row in first["items"]}.isdisjoint(
        {row["image_id"] for row in second["items"]}
    )

    links = _json(f"{dashboard.url}api/links?limit=2&offset=2")
    assert links["total"] == 5 and len(links["items"]) == 2

    all_rows = _json(f"{dashboard.url}api/images?limit=all")
    assert all_rows["total"] == 5
    assert all_rows["limit"] is None
    assert len(all_rows["items"]) == 5


def test_links_runs_and_blocked_are_live(dashboard, images):
    db = images.db
    LinkRepository(db).add_discovered(
        ["https://example.com/a"], source_url="https://example.com/", depth=1
    )
    RunRepository(db).start(
        7,
        url="https://example.com/",
        all_dir="x",
        parser_version="test",
    )
    BlockedAttemptRepository(db).record(
        "https://ads.example.com/", by_domain=True, run_id=7
    )

    links = _json(f"{dashboard.url}api/links")["items"]
    runs = _json(f"{dashboard.url}api/runs")["items"]
    blocked = _json(f"{dashboard.url}api/blocked")["items"]
    assert links[0]["url"] == "https://example.com/a"
    assert runs[0]["run_id"] == 7
    assert blocked[0]["by_domain"] == 1


def test_blocked_tab_shows_blocklist_files(dashboard):
    from parser.block import Blocklist, save_blocklist

    save_blocklist(
        Blocklist(
            domains=["youtube.com", "ads.example.com"],
            urls=["https://example.com/login"],
            patterns=["gclid"],
        )
    )
    data = _json(f"{dashboard.url}api/blocked")
    assert data["lists"]["domains"] == ["ads.example.com", "youtube.com"]
    assert "https://example.com/login" in data["lists"]["urls"]
    assert "gclid" in data["lists"]["patterns"]
    overview = _json(f"{dashboard.url}api/overview")
    assert overview["blocklist"]["domains"] == 2
    assert overview["blocklist"]["urls"] == 1
    assert overview["blocklist"]["patterns"] == 1


def test_photo_is_served_only_from_dataset(dashboard, dataset, images):
    raw = dataset / "collector" / "raw_all"
    raw.mkdir(parents=True)
    photo = raw / "0001.png"
    photo.write_bytes(b"\x89PNG\r\n\x1a\nphoto")
    rel = os.path.join("collector", "raw_all", "0001.png")
    image_id = images.save(
        ImageRecord(
            source_url="https://cdn.example.com/0001.png",
            path=rel,
            download_status="downloaded",
        )
    )

    status, headers, body = _get(f"{dashboard.url}photo/{image_id}")
    assert status == 200 and body.startswith(b"\x89PNG")

    with pytest.raises(urllib.error.HTTPError) as missing:
        _get(f"{dashboard.url}photo/999999")
    assert missing.value.code == 404

    sneaky = images.save(
        ImageRecord(
            source_url="https://cdn.example.com/escape.png",
            path="../outside.png",
            download_status="downloaded",
        )
    )
    with pytest.raises(urllib.error.HTTPError) as escaped:
        _get(f"{dashboard.url}photo/{sneaky}")
    assert escaped.value.code == 404


def test_recent_photos_show_only_real_photos(dashboard, dataset, images):
    """«Последние фото» (photos=1): только скачанные фото с файлом — без failed, skipped, без файла."""
    raw = dataset / "collector" / "raw_all"
    raw.mkdir(parents=True)
    (raw / "ok.png").write_bytes(b"\x89PNG\r\n\x1a\nphoto")
    ok = images.save(ImageRecord(source_url="https://cdn.example.com/ok.png",
                                 path=os.path.join("collector", "raw_all", "ok.png"), download_status="downloaded"))
    images.save(ImageRecord(source_url="https://cdn.example.com/bad.png", download_status="failed"))
    images.save(ImageRecord(source_url="https://cdn.example.com/gone.png",
                            path=os.path.join("collector", "raw_all", "gone.png"), download_status="downloaded"))
    recent = _json(f"{dashboard.url}api/images?limit=12&offset=0&photos=1")
    assert [i["image_id"] for i in recent["items"]] == [ok]
    assert len(_json(f"{dashboard.url}api/images?limit=12&offset=0")["items"]) == 3  # таблица — все строки


def test_resolve_photo_path_rejects_escape(dataset):
    root = str(dataset)
    inside = os.path.join("collector", "raw_all", "a.jpg")
    os.makedirs(os.path.join(root, "collector", "raw_all"), exist_ok=True)
    open(os.path.join(root, inside), "wb").close()
    assert resolve_photo_path(root, inside)
    assert resolve_photo_path(root, "../outside.jpg") is None
    assert resolve_photo_path(root, "/etc/passwd") is None


def test_busy_foreign_port_does_not_kill_and_picks_next(dataset):
    _free_port()  # пропуск, если bind запрещён песочницей
    occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    occupied.bind(("127.0.0.1", 0))
    occupied.listen(1)
    busy = occupied.getsockname()[1]
    handle = None
    try:
        handle = start_dashboard(port=busy)
        assert handle.port == busy + 1
        health = _json(f"{handle.url}api/health")
        assert health["app"] == APP_NAME and health["pid"] == os.getpid()
    finally:
        if handle is not None:
            stop_dashboard(handle)
        occupied.close()


def test_stale_lock_with_dead_pid_is_ignored(dataset):
    preferred = _free_port()
    lock = config.dashboard_lock_path()
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    with open(lock, "w", encoding="utf-8") as fh:
        json.dump({"app": APP_NAME, "pid": 999_999_999, "port": preferred}, fh)

    handle = start_dashboard(port=preferred)
    try:
        assert handle.port == preferred
        assert _json(f"{handle.url}api/health")["ok"] is True
    finally:
        stop_dashboard(handle)


def test_kills_leftover_dashboard_and_reuses_port(dataset):
    port = _free_port()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.copy()
    env["PHOTO_PARSER_DATA_DIR"] = str(dataset)
    env["PHOTO_PARSER_DASHBOARD"] = "1"
    env["PHOTO_PARSER_ROOT"] = root
    env["DASH_PORT"] = str(port)
    script = (
        "import os, sys, time\n"
        "root = os.environ['PHOTO_PARSER_ROOT']\n"
        "sys.path.insert(0, root)\n"
        "sys.path.insert(0, os.path.join(root, 'code', 'collector'))\n"
        "from parser.dashboard import start_dashboard\n"
        "h = start_dashboard(port=int(os.environ['DASH_PORT']))\n"
        "print('READY', h.port, flush=True)\n"
        "time.sleep(45)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    handle = None
    try:
        deadline = time.time() + 8
        ready = False
        while time.time() < deadline:
            try:
                health = _json(f"http://127.0.0.1:{port}/api/health")
                if health.get("pid") == proc.pid:
                    ready = True
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                time.sleep(0.1)
        assert ready, proc.stderr.read() if proc.stderr else "child did not start"

        handle = start_dashboard(port=port)
        assert handle.port == port
        health = _json(f"{handle.url}api/health")
        assert health["pid"] == os.getpid()

        child_deadline = time.time() + 5
        while time.time() < child_deadline and proc.poll() is None:
            time.sleep(0.05)
        assert proc.poll() is not None
    finally:
        if handle is not None:
            stop_dashboard(handle)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)


def test_index_page_is_served(dashboard):
    status, headers, body = _get(dashboard.url)
    assert status == 200
    assert b"photo-parser" in body
    assert "Просмотр терминала".encode("utf-8") in body
    assert "Журнал".encode("utf-8") in body
    assert "Ошибки".encode("utf-8") in body
    assert "только просмотр".encode("utf-8") in body
    assert "Списки запретов".encode("utf-8") in body
    assert "Попытки запретов".encode("utf-8") in body
    assert "Попытки в прогонах".encode("utf-8") not in body
    assert "пока пусто".encode("utf-8") not in body
    assert "text/html" in (headers.get("Content-Type") or "")


def test_console_and_errors_are_live_and_readonly(dashboard, capsys):
    append_console("[*] открываю https://example.com/page\n")
    append_console("[+] сохранено картинок: 3\n")
    append_console("scroll  None  \033[32mtrue\033[0m  boolean\n")
    report("page_open", "https://example.com/x", "TimeoutError: net::ERR")
    activity_log("image_saved", "https://cdn.example.com/a.jpg", "file=0001.jpg", level="ok")
    capsys.readouterr()

    console = _json(f"{dashboard.url}api/console")
    texts = [item["text"] for item in console["items"]]
    assert any("открываю https://example.com/page" in line for line in texts)
    assert console["items"][-1]["kind"] in ("ok", "error", "info", "plain")
    assert any(item["kind"] == "ok" for item in console["items"])
    colored = next(item for item in console["items"] if "true" in item.get("plain", ""))
    assert "[32m" not in colored["html"]
    assert 'class="ansi-green">true</span>' in colored["html"]

    errors = _json(f"{dashboard.url}api/errors")
    assert errors["total"] >= 1
    assert errors["items"][0]["code"] == "page_open"
    assert errors["items"][0]["where"] == "https://example.com/x"

    activity = _json(f"{dashboard.url}api/activity")
    assert activity["total"] >= 2
    assert activity["items"][0]["action"] == "image_saved"
    assert activity["items"][0]["level"] == "ok"
    assert any(item["action"] == "page_open" for item in activity["items"])

    overview = _json(f"{dashboard.url}api/overview")
    assert overview["readonly"] is True
    assert overview["errors"]["total"] >= 1
    assert overview["activity"]["total"] >= 2

    req = urllib.request.Request(
        f"{dashboard.url}api/overview", data=b"{}", method="POST"
    )
    with pytest.raises(urllib.error.HTTPError) as denied:
        urllib.request.urlopen(req, timeout=2)
    assert denied.value.code == 405
    assert "GET" in (denied.value.headers.get("Allow") or "")


def test_export_all_and_filtered(dashboard, images, db):
    images.save(ImageRecord(source_url="https://cdn.example.com/a.png", domain="one.com"))
    images.save(ImageRecord(source_url="https://cdn.example.com/b.png", domain="two.com"))
    LinkRepository(db).add_discovered(
        ["https://one.com/a", "https://two.com/b"],
        source_url="https://one.com/",
        depth=1,
    )
    activity_log("image_saved", "one.com", "ok", level="ok")
    activity_log("link_known", "two.com", "skip")

    raw = _get(f"{dashboard.url}api/export/images.xlsx")
    assert raw[0] == 200
    assert raw[1].get("Content-Type", "").startswith(
        "application/vnd.openxmlformats-officedocument.spreadsheetml"
    )
    assert raw[2][:2] == b"PK"
    with zipfile.ZipFile(io.BytesIO(raw[2])) as zf:
        all_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
    assert "one.com" in all_xml and "two.com" in all_xml

    filtered = quote(json.dumps({"domain": {"in": ["one.com"]}}))
    body = _get(f"{dashboard.url}api/export/images.xlsx?filters={filtered}")[2]
    with zipfile.ZipFile(io.BytesIO(body)) as zf:
        xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
    assert "one.com" in xml
    assert "two.com" not in xml

    all_links = _json(f"{dashboard.url}api/links?limit=50")
    assert all_links["total"] == 2
    one = _json(f"{dashboard.url}api/links?limit=50&filters={filtered}")
    assert one["total"] == 1
    assert one["items"][0]["domain"] == "one.com"

    facets = _json(f"{dashboard.url}api/facets/images")
    assert "one.com" in facets["facets"]["domain"]
    assert "two.com" in facets["facets"]["domain"]

    activity = _json(
        f"{dashboard.url}api/activity?filters="
        + quote(json.dumps({"action": {"in": ["image_saved"]}}))
    )
    assert activity["total"] >= 1
    assert all(item["action"] == "image_saved" for item in activity["items"])


def test_page_limit_all_means_unlimited():
    assert _parse_page_limit("all") is None
    assert _parse_page_limit("ALL") is None
    assert _parse_page_limit("50") == 50
    assert _parse_page_limit("999") == 200
    assert _parse_page_limit(None) == 50


def test_index_has_excel_and_reset(dashboard):
    body = _get(dashboard.url)[2].decode("utf-8")
    assert body.count("Скачать Excel · вся база по фильтрам (all:") >= 5
    assert body.count("Сбросить фильтры") >= 5
    assert 'value="all">all</option>' in body
    assert 'value="50" selected' in body
    assert "Больше, чем" in body
    assert "Меньше, чем" in body
    assert "/api/export/" in body
    assert "resetFilterPopUi" in body
    assert "refresh({ force: true })" in body


def test_running_collector_is_never_killed_by_new_dashboard(dataset):
    """Процесс, который держит блокировку сборщика, — идущий сбор: его не убиваем."""
    port = _free_port()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.copy()
    env["PHOTO_PARSER_DATA_DIR"] = str(dataset)
    env["PHOTO_PARSER_DASHBOARD"] = "1"
    env["PHOTO_PARSER_ROOT"] = root
    env["DASH_PORT"] = str(port)
    script = (
        "import os, sys, time\n"
        "root = os.environ['PHOTO_PARSER_ROOT']\n"
        "sys.path.insert(0, root)\n"
        "sys.path.insert(0, os.path.join(root, 'code', 'collector'))\n"
        "from parser import config\n"
        "from parser.locks import ProcessLock\n"
        "from parser.dashboard import start_dashboard\n"
        "lock = ProcessLock(config.collector_lock_path(), purpose='collector').acquire()\n"
        "h = start_dashboard(port=int(os.environ['DASH_PORT']))\n"
        "print('READY', h.port, flush=True)\n"
        "time.sleep(45)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", script], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    handle = None
    try:
        deadline = time.time() + 8
        ready = False
        while time.time() < deadline:
            try:
                if _json(f"http://127.0.0.1:{port}/api/health").get("pid") == proc.pid:
                    ready = True
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                time.sleep(0.1)
        assert ready, proc.stderr.read() if proc.stderr else "child did not start"

        handle = start_dashboard(port=port)
        assert handle.port != port  # порт занят сбором — взяли соседний
        time.sleep(0.5)
        assert proc.poll() is None  # сбор жив
    finally:
        if handle is not None:
            stop_dashboard(handle)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)


def test_feature_scripts_are_served_from_static_only(dashboard):
    status, headers, body = _get(dashboard.url.rstrip("/") + "/static/agegender.js")
    assert status == 200 and b"FACE_AG" in body and "javascript" in (headers.get("Content-Type") or "")
    for bad in ("/static/..%2Fserver.py", "/static/review.html", "/static/nope.js"):
        with pytest.raises(urllib.error.HTTPError):
            _get(dashboard.url.rstrip("/") + bad)
    status, _, body = _get(dashboard.url.rstrip("/") + "/review")
    assert b'<script src="/static/agegender.js">' in body


def test_overview_counts_last_hour_and_day(db, images):
    """Главная: «за час / за сутки» — по времени скачивания фото и разбора страниц (формат clock.stamp и ISO)."""
    from datetime import timedelta

    from parser import clock
    from parser.dashboard import server
    from parser.db import LinkRepository

    now = clock.now_utc()
    for i, age in enumerate((timedelta(minutes=5), timedelta(hours=3), timedelta(days=3))):
        image_id = images.save(ImageRecord(source_url=f"https://cdn.example.com/{i}.png",
                                           page_url="https://example.com/p", download_status="downloaded"))
        db.execute("UPDATE images SET downloaded_at = ? WHERE image_id = ?", (clock.stamp(now - age), image_id))
    from parser.queuefile import add_urls

    add_urls(LinkRepository(db), ["https://example.com/a", "https://example.com/b"])
    db.execute("UPDATE links SET status = 'parsed', parsed_at = ? WHERE url LIKE '%/a'",
               ((now - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S"),))  # старая запись — ISO
    db.execute("UPDATE links SET status = 'parsed', parsed_at = ? WHERE url LIKE '%/b'",
               (clock.stamp(now - timedelta(hours=5)),))
    server._recent_cache.clear()
    got = server._recent_counts(db, "t")
    assert got == {"images_hour": 1, "images_day": 2, "pages_hour": 1, "pages_day": 2}


def _write_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)


def test_overview_shows_each_running_collect(db, images):
    """Главная (D-104): два идущих сбора — по карточке на замок. Воркеры новых строк узнаются по
    collect_lock, старых (без новых ключей) — по pid из замка воркера; ничьи — «сбор (старый формат)»."""
    import socket

    from parser import clock
    from parser.dashboard import collects, server
    from parser.locks import ProcessLock
    from parser.queuefile import add_urls

    base = config.collector_lock_path()
    alive_a, alive_b = os.getppid(), 1  # живые чужие pid (свой pid — строка «без владельца»)
    host = socket.gethostname()
    held = [ProcessLock(base, purpose="coordinator x4").acquire(),
            ProcessLock(base + ".run2", purpose="coordinator x2 (сбор 2)").acquire(),
            ProcessLock(base + ".run2.w0", purpose="worker 0").acquire()]
    try:
        started = time.time() - 60  # оба сбора начались минуту назад
        _write_json(base, {"pid": os.getpid(), "purpose": "coordinator x4", "started_at": started,
                           "argv": ["run", "--tabs", "4", "--batch", "7"]})
        _write_json(base + ".run2", {"pid": os.getpid(), "purpose": "coordinator x2 (сбор 2)",
                                     "started_at": started, "argv": ["run", "--tabs", "2"]})
        _write_json(base + ".run2.w0", {"pid": alive_b, "purpose": "worker 0"})
        _write_json(base + ".tabs.json", {"allowed": 3, "max": 4, "note": "разгон"})
        _write_json(base + ".live.json", {"updated": 1.0, "values": {"paused": True}})

        now = clock.stamp()
        new_cfg = json.dumps({"url": "воркер 0", "collect_lock": "collector.lock", "batch_id": 7})
        rows = [  # run_id, status, url, pid, config_json, started_at
            (1, "finished", "https://old.example/", None, None, "01.01.2026 00:00:00 UTC"),
            (2, "running", "воркер 0", alive_a, new_cfg, now),
            (3, "running", "воркер 1", alive_a, new_cfg, now),
            (4, "finished", "воркер 2", alive_a, new_cfg, now),  # воркер этого сбора, перезапускался
            (5, "running", "воркер 0", alive_b, json.dumps({"url": "воркер 0"}), now),  # старая строка
            (6, "running", "https://legacy.example/", alive_a, json.dumps({"url": "x"}), now),  # ничья
            (7, "running", "воркер 9", None, None, now),  # давняя строка без pid — карточки нет
        ]
        for run_id, status, url, pid, cfg, at in rows:
            db.execute("INSERT INTO runs (run_id, status, url, started_at, pid, host, heartbeat_at, config_json) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (run_id, status, url, at, pid, host if pid else None, time.time() if pid else None, cfg))
        for i, (run_id, status) in enumerate([(2, "downloaded"), (2, "downloaded"), (3, "duplicate"),
                                              (4, "downloaded"), (5, "downloaded"), (1, "downloaded")]):
            images.save(ImageRecord(source_url=f"https://cdn.example.com/c{i}.png", page_url="https://e.com/p",
                                    download_status=status, run_id=run_id))
        add_urls(LinkRepository(db), [f"https://e.com/p{i}" for i in range(4)])
        db.execute("UPDATE links SET status = 'parsed', last_run_id = 2 WHERE url LIKE '%/p0'")
        db.execute("UPDATE links SET status = 'parsed', last_run_id = 5 WHERE url LIKE '%/p1'")
        db.execute("UPDATE links SET status = 'parsing', last_run_id = 3 WHERE url LIKE '%/p2'")

        collects.clear_cache()
        payload = server.live_overview(config.db_path(), config.data_root(), config.analysis_db_path())
        got = payload["active_collects"]
        assert [c["lock"] for c in got] == ["collector.lock", "collector.lock.run2", None]
        first, second, old = got
        assert first["tabs"] == {"running": 2, "allowed": 3, "max": 4, "note": "разгон", "congested": False,
                                 "timeout_factor": None, "extra": {}}
        assert first["paused"] is True and first["lock_seen"] is True
        assert first["photos"] == 3 and first["duplicates"] == 1  # с перезапущенным воркером № 4
        assert first["pages"] == 1
        assert first["target"] == {"kind": "batch", "batch_id": 7}
        assert first["kind"] == "tabs" and first["elapsed_s"] >= 59
        assert second["tabs"]["running"] == 1 and second["tabs"]["allowed"] is None
        assert second["paused"] is False
        assert second["photos"] == 1 and second["pages"] == 1
        assert second["target"] == {"kind": "queue"}
        assert old["purpose"] == collects.OLD_FORMAT and old["run_ids"] == [6]
        assert old["target"] == {"kind": "url", "url": "https://legacy.example/"}
        assert payload["current_run"]["run_id"] == 7  # «Последний прогон» в ответе остаётся
        # кэш: повторный опрос не пересчитывает, только время «идёт»
        assert server.live_overview(config.db_path(), config.data_root(),
                                    config.analysis_db_path())["active_collects"][0]["photos"] == 3
    finally:
        for lock in held:
            lock.release()
    collects.clear_cache()
    left = server.live_overview(config.db_path(), config.data_root(), config.analysis_db_path())["active_collects"]
    assert left and not any(c["lock_seen"] for c in left)  # замки свободны: строки running — без замка


def test_index_has_running_collects_and_no_bottom_panels():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "collector", "parser",
                        "dashboard", "static", "index.html")
    with open(path, encoding="utf-8") as fh:
        page = fh.read()
    assert "Идущие сборы" in page and 'id="collects"' in page and "active_collects" in page
    for gone in ("overview-console", "overview-activity", "overview-errors"):
        assert gone not in page
    assert 'id="console-log"' in page and 'id="error-table"' in page and 'id="activity-table"' in page


def test_link_domains_endpoint(dashboard):
    status, _headers, body = _get(dashboard.url.rstrip("/") + "/api/link-domains?status=parsed")
    data = json.loads(body)
    assert status == 200
    assert data["status"] == "parsed" and "domains" in data
