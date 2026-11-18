"""«Управление» дашборда: белый список задач, запуск, журнал, остановка, защита записи, настройки."""

from __future__ import annotations

import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request

import pytest

from parser.dashboard import control_api, start_dashboard, stop_dashboard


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


@pytest.fixture
def dash(dataset):
    handle = start_dashboard(port=_free_port())
    base = handle.url.rstrip("/")
    deadline = time.time() + 3
    while time.time() < deadline:
        try:
            urllib.request.urlopen(base + "/api/health", timeout=1).read()
            break
        except OSError:
            time.sleep(0.05)
    try:
        yield base
    finally:
        stop_dashboard(handle)


def _get(base: str, path: str, headers: dict | None = None):
    req = urllib.request.Request(base + path, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def _post(base: str, path: str, body: dict, *, header: bool = True, ctype: str = "application/json",
          extra: dict | None = None):
    headers = {"Content-Type": ctype, **({"X-Photo-Parser": "1"} if header else {}), **(extra or {})}
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def _wait_done(base: str, task_id: str, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status, state = _get(base, f"/api/control/tasks/{task_id}")
        assert status == 200
        if not state["running"]:
            return state
        time.sleep(0.2)
    raise AssertionError(f"задача {task_id} не закончилась")


def _sleeper(monkeypatch, seconds: int = 30) -> None:
    """Безобидная долгая задача: подменяем только команду процесса, остальное — настоящее."""
    code = (f"import time, sys; print('начало', flush=True); "
            f"[(print('шаг', i, flush=True), time.sleep(0.2)) for i in range({seconds * 5})]")
    monkeypatch.setattr(control_api, "command_steps", lambda kind, values: [[sys.executable, "-c", code]])


# --- белый список и аргументы ----------------------------------------------------------------


def test_catalog_lists_only_whitelisted_kinds():
    cat = control_api.catalog()
    ids = {k["id"] for k in cat["kinds"]}
    assert {"collect", "queue", "watch", "analyze", "follow", "photos", "export_zip", "pose_select",
            "agegender_select", "attributes_select", "quality_select", "identity_select", "models_download",
            "datasets_download", "doctor", "upgrade", "calibrate", "train"} <= ids
    for kind in control_api.KIND_LIST:
        assert kind.group in dict(control_api.GROUPS)


def test_arguments_built_from_validated_fields_only():
    kind = control_api.KINDS["queue"]
    values = control_api.validate(kind, {"depth": 2, "max_pages": "50", "window": "headless", "fast": True,
                                         "wait_captcha": True, "analysis": "manual"})
    steps = control_api.command_steps(kind, values)
    assert steps == [[sys.executable, "-m", "scraper", "run", "--depth", "2", "--max-pages", "50", "--headless",
                      "--fast", "--analysis", "manual"]]
    with pytest.raises(ValueError, match="неизвестные поля"):
        control_api.validate(kind, {"cmd": "rm -rf /"})
    with pytest.raises(ValueError, match="не больше"):
        control_api.validate(kind, {"depth": 10_000})
    with pytest.raises(ValueError, match="целое"):
        control_api.validate(kind, {"depth": 1.5})
    with pytest.raises(ValueError, match="выберите"):
        control_api.validate(kind, {"window": "--remote-debugging-port=1"})
    with pytest.raises(ValueError, match="выберите"):
        control_api.validate(control_api.KINDS["analyze"], {"only": ["pose", "$(id)"]})
    with pytest.raises(ValueError):
        control_api.validate(control_api.KINDS["watch"], {"until": "07:30; rm -rf ~"})
    with pytest.raises(ValueError):
        control_api.validate(control_api.KINDS["export_zip"], {"domain": "--include-originals"})


def test_collect_links_normalized_and_kept_after_double_dash():
    kind = control_api.KINDS["collect"]
    values = control_api.validate(kind, {"urls": "example.com\n--headless\nftp://x.org/a\nhttps://a.org/p\n# c\n"
                                                 "javascript:alert(1)\nhttps://a.org/p/"})
    assert values["urls"] == ["https://example.com", "https://a.org/p"]
    assert set(values["_skipped"]) == {"--headless", "ftp://x.org/a", "javascript:alert(1)"}
    step = control_api.command_steps(kind, dict(values))[0]
    assert step[step.index("--") + 1:] == ["https://example.com", "https://a.org/p"]
    with pytest.raises(ValueError, match="ни одной ссылки"):
        control_api.validate(kind, {"urls": "просто текст"})


def test_many_links_go_through_import_file(tmp_path):
    kind = control_api.KINDS["collect"]
    links = "\n".join(f"https://site{i}.example.com/" for i in range(control_api.MAX_URLS_IN_ARGV + 5))
    values = control_api.validate(kind, {"urls": links, "depth": 1})
    values["_urls_file"] = str(tmp_path / "x.urls.txt")
    steps = control_api.build_steps(kind, values)
    assert steps == [["import", str(tmp_path / "x.urls.txt")], ["run", "--depth", "1"]]


# --- API задач ---------------------------------------------------------------------------------


def test_start_harmless_task_log_and_history(dash):
    status, task = _post(dash, "/api/control/tasks", {"kind": "status_all", "params": {}})
    assert status == 200, task
    assert task["display"] == ["python -m scraper status --all"]
    state = _wait_done(dash, task["id"])
    assert state["status"] == "done" and state["exit_code"] == 0
    status, log = _get(dash, f"/api/control/tasks/{task['id']}/log?offset=0")
    assert status == 200
    assert "$ python -m scraper status --all" in log["text"]
    assert "готово: код выхода 0" in log["text"]
    # дочитали — следующий кусок пуст
    status, more = _get(dash, f"/api/control/tasks/{task['id']}/log?offset={log['offset']}")
    assert more["text"] == "" and more["offset"] == log["offset"]
    status, hist = _get(dash, "/api/control/tasks")
    assert hist["items"][0]["id"] == task["id"]


def test_stop_long_task_and_conflict_while_running(dash, monkeypatch):
    _sleeper(monkeypatch)
    status, task = _post(dash, "/api/control/tasks", {"kind": "doctor", "params": {}})
    assert status == 200, task
    deadline = time.time() + 10
    while time.time() < deadline:
        _, log = _get(dash, f"/api/control/tasks/{task['id']}/log?offset=0")
        if "шаг" in log["text"]:
            break
        time.sleep(0.1)
    assert "начало" in log["text"]
    # та же задача второй раз — отказ, пока идёт
    status, err = _post(dash, "/api/control/tasks", {"kind": "doctor", "params": {}})
    assert status == 409 and "уже идёт" in err["error"]
    status, stopped = _post(dash, f"/api/control/tasks/{task['id']}/stop", {"mode": "soft"})
    assert status == 200, stopped
    state = _wait_done(dash, task["id"], timeout=15)
    assert state["status"] == "stopped"
    assert state["stop"]["mode"] == "soft"
    status, err = _post(dash, f"/api/control/tasks/{task['id']}/stop", {"mode": "soft"})
    assert status == 409


def test_kill_task_and_state_survives_server_restart(dataset, monkeypatch):
    _sleeper(monkeypatch)
    handle = start_dashboard(port=_free_port())
    base = handle.url.rstrip("/")
    try:
        status, task = _post(base, "/api/control/tasks", {"kind": "doctor", "params": {}})
        assert status == 200
        deadline = time.time() + 10
        while time.time() < deadline and _get(base, f"/api/control/tasks/{task['id']}")[1]["status"] != "running":
            time.sleep(0.1)
    finally:
        stop_dashboard(handle)
    # сервера нет — задача живёт сама; новый сервер видит её по файлам
    handle = start_dashboard(port=_free_port())
    base = handle.url.rstrip("/")
    try:
        status, state = _get(base, f"/api/control/tasks/{task['id']}")
        assert status == 200 and state["status"] == "running"
        status, _ = _post(base, f"/api/control/tasks/{task['id']}/stop", {"mode": "kill"})
        assert status == 200
        state = _wait_done(base, task["id"], timeout=10)
        assert state["status"] == "killed"
    finally:
        stop_dashboard(handle)


def test_second_collect_runs_alongside_and_upgrade_refused(dash):
    from parser import config
    from parser.locks import ProcessLock

    with ProcessLock(config.collector_lock_path(), purpose="watch"):
        # D-082: второй сбор не отказывает — встаёт рядом своим замком и браузером
        status, task = _post(dash, "/api/control/tasks", {"kind": "queue", "params": {}})
        assert status == 200, task
        _post(dash, f"/api/control/tasks/{task['id']}/stop", {"mode": "kill"})
        # обновление при идущем сборе — по-прежнему нет
        status, err = _post(dash, "/api/control/tasks", {"kind": "upgrade", "params": {"_confirm": "обновить"}})
        assert status == 409
    status, err = _post(dash, "/api/control/tasks", {"kind": "stop_collector", "params": {}})
    assert status == 409 and "не идёт" in err["error"]


def test_unknown_kind_and_upgrade_needs_confirmation(dash):
    status, err = _post(dash, "/api/control/tasks", {"kind": "rm", "params": {}})
    assert status == 400 and "нет в списке" in err["error"]
    status, err = _post(dash, "/api/control/tasks", {"kind": "upgrade", "params": {}})
    assert status == 400 and "обновить" in err["error"]
    status, err = _post(dash, "/api/control/tasks", {"kind": "status_all", "params": {"x": 1}})
    assert status == 400


def test_write_requires_header_json_and_local_host(dash):
    body = {"kind": "status_all", "params": {}}
    assert _post(dash, "/api/control/tasks", body, header=False)[0] == 403
    assert _post(dash, "/api/control/tasks", body, ctype="text/plain")[0] == 415
    # DNS rebinding: чужое имя на 127.0.0.1 — ни записи, ни чтения
    assert _post(dash, "/api/control/tasks", body, extra={"Host": "evil.example:80"})[0] == 403
    assert _get(dash, "/api/control/status", {"Host": "evil.example"})[0] == 403
    # чужая страница в том же браузере
    assert _post(dash, "/api/control/tasks", body, extra={"Origin": "https://evil.example"})[0] == 403
    assert _post(dash, "/api/review/label", {}, extra={"Origin": "https://evil.example"})[0] == 403
    assert _get(dash, "/api/control/tasks")[1]["items"] == []  # ничего не запустилось


def test_static_assets_only_by_safe_names(dash):
    with urllib.request.urlopen(dash + "/static/nav.js", timeout=5) as resp:
        assert resp.headers["Content-Type"].startswith("text/javascript")
    for bad in ("/static/../server.py", "/static/..%2fserver.py", "/static/control.html", "/static/x/nav.js"):
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(dash + bad, timeout=5)
        assert exc.value.code == 404
    with urllib.request.urlopen(dash + "/control", timeout=5) as resp:
        page = resp.read().decode()
    assert "/static/control.js" in page and "/static/nav.js" in page
    for path in ("/", "/review", "/db"):
        with urllib.request.urlopen(dash + path, timeout=5) as resp:
            assert '<script src="/static/nav.js" defer></script>' in resp.read().decode()


def test_status_and_parse_list(dash):
    status, data = _get(dash, "/api/control/status")
    assert status == 200
    assert data["collector"]["running"] is False and data["tasks"] == []
    status, res = _post(dash, "/api/control/parse-list", {"text": "a.com\nhttps://b.org/x\nне ссылка\na.com/"})
    assert status == 200
    assert res["urls"] == ["https://a.com", "https://b.org/x"]
    assert res["skipped"] == ["не ссылка"]


def test_parse_xlsx_upload(dash):
    import base64

    from parser.dashboard.xlsx import build_xlsx

    data = build_xlsx(None, [["example.com"], ["https://foo.org/page"], ["заголовок"]], sheet_name="s")
    status, res = _post(dash, "/api/control/parse-list", {"name": "list.xlsx",
                                                          "data": base64.b64encode(data).decode()})
    assert status == 200, res
    assert res["urls"] == ["https://example.com", "https://foo.org/page"]


# --- настройки ---------------------------------------------------------------------------------


def test_analysis_settings_validated_atomic_with_backup(dash):
    from parser.analysis.config import load_config, settings_path

    status, res = _post(dash, "/api/control/settings/analysis", {"set": {"face_crop_expand": 0.5, "pose_max_cone": 12}})
    assert status == 200 and res["saved"]
    cfg = load_config()
    assert cfg.face_crop_expand == 0.5 and cfg.pose_max_cone == 12.0
    status, res = _post(dash, "/api/control/settings/analysis", {"set": {"face_crop_expand": 0.6}})
    assert res["backup"] and os.path.isfile(res["backup"])
    assert json.load(open(res["backup"], encoding="utf-8"))["face_crop_expand"] == 0.5
    for bad in ({"face_crop_expand": 9}, {"face_crop_mode": "huge"}, {"profile": "turbo"}, {"min_side": 1.5},
                {"lease_seconds": 1}, {"pose_filter": "yes"}):
        status, err = _post(dash, "/api/control/settings/analysis", {"set": bad})
        assert status == 400, bad
    status, res = _post(dash, "/api/control/settings/analysis", {"reset": ["face_crop_expand"],
                                                                  "set": {"pose_max_roll": None}})
    assert status == 200
    raw = json.load(open(settings_path(), encoding="utf-8"))
    assert "face_crop_expand" not in raw and raw["pose_max_roll"] is None and raw["pose_max_cone"] == 12
    assert not [n for n in os.listdir(os.path.dirname(settings_path())) if ".tmp" in n]


def test_collector_settings_and_blocklist(dash):
    from parser.block import load_blocklist
    from parser.settings import load_settings

    status, res = _post(dash, "/api/control/settings/collector", {
        "set": {"max_pages": "25", "headed": False, "analysis_mode": "manual"},
        "blocklist": {"domains": "ads.example.com\n# комментарий", "patterns": "/(login|cart)(/|$)"}})
    assert status == 200 and res["saved"], res
    s = load_settings()
    assert s.max_pages == 25 and s.headed is False and s.analysis_mode == "manual"
    bl = load_blocklist()
    assert bl.domains == ["ads.example.com"] and bl.patterns == ["/(login|cart)(/|$)"]
    for bad in ({"set": {"max_pages": "0"}}, {"set": {"analysis_mode": "sometimes"}},
                {"set": {"cdp": "http://evil.example:9222"}}, {"set": {"nope": "1"}},
                {"blocklist": {"patterns": "(unclosed"}}):
        assert _post(dash, "/api/control/settings/collector", bad)[0] == 400, bad
    status, res = _post(dash, "/api/control/settings/collector", {"reset": ["max_pages"]})
    assert load_settings().max_pages is None


def test_attended_env_makes_captcha_wait(monkeypatch):
    """Сбор кнопкой (без терминала) с галочкой «я у компьютера» ждёт капчу, без неё — откладывает."""
    import argparse

    from parser import cli

    ns = argparse.Namespace(urls=["https://example.com"], depth=None, max_pages=None, whole_site=False,
                            time_limit=None, max_attempts=None, headed=None, no_profile=False, fast=False,
                            captcha_timeout=None, video_mode=None, analysis_mode=None, slot=None,
                            pause_after_load=False)
    monkeypatch.setattr(cli, "_has_tty", lambda: False)
    monkeypatch.delenv("PHOTO_PARSER_ATTENDED", raising=False)
    assert cli.build_run_args(ns, None).unattended is True
    monkeypatch.setenv("PHOTO_PARSER_ATTENDED", "1")
    assert cli.build_run_args(ns, None).unattended is False
    kind = control_api.KINDS["collect"]
    values = control_api.validate(kind, {"urls": "example.com", "wait_captcha": False})
    assert "PHOTO_PARSER_ATTENDED" not in control_api._child_env(object(), values, kind)
    values = control_api.validate(kind, {"urls": "example.com"})
    assert control_api._child_env(object(), values, kind)["PHOTO_PARSER_ATTENDED"] == "1"
