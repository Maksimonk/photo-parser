"""Карантин доменов после капчи (D-086): срок, список, «продолжить сейчас», автопродолжение."""

from __future__ import annotations

import time
from types import SimpleNamespace

from parser.captcha import quarantine
from parser.db import LinkRepository, initialize_database


def test_quarantine_seconds_default_hour_doubles_up_to_a_day():
    assert quarantine.quarantine_seconds(None, 0) == 3600
    assert quarantine.quarantine_seconds(60, 1) == 7200  # снова капча подряд — вдвое дольше
    assert quarantine.quarantine_seconds(5, 0) == 300  # своё время из настроек
    assert quarantine.quarantine_seconds(60, 10) == 24 * 3600


def test_backoff_of_strong_captcha_is_the_quarantine():
    import main
    from parser.outcomes import CaptchaBlocked

    strong = CaptchaBlocked("капча", strong=True)
    assert main._site_backoff_seconds(strong, 0, 5, 60) == 3600  # не от числа капч за всё время
    assert main._site_backoff_seconds(strong, 0, 0, 10) == 600
    assert main._site_backoff_seconds(CaptchaBlocked("виджет", strong=False), 0, 0, 60) == 60


def _world(dataset, *, until: float):
    db = initialize_database()
    links = LinkRepository(db)
    links.add_discovered([f"https://declarator.org/en/person/{i}/" for i in range(4)],
                         source_url="https://declarator.org/", depth=1)
    db.execute("UPDATE links SET status = 'captcha', last_error = 'капча/антибот', last_attempt_at = ? "
               "WHERE url LIKE '%/person/0/'", (time.time(),))
    db.execute("INSERT INTO sites (domain, backoff_until, captcha_hits, updated_at) VALUES ('declarator.org', ?, 1, 'x')",
               (until,))
    return db


def test_view_due_and_release(dataset):
    from parser import config

    db = _world(dataset, until=time.time() + 600)
    try:
        rows = quarantine.view(config.db_path())
        assert [r["domain"] for r in rows] == ["declarator.org"]
        row = rows[0]
        assert row["captcha_pages"] == 1 and row["left_pages"] == 4 and 500 < row["left_seconds"] <= 600
        assert row["stopped_url"].endswith("/person/0/")
        assert quarantine.due(config.db_path()) == []  # карантин ещё идёт
        db.execute("UPDATE sites SET backoff_until = ?", (time.time() - 1,))
        assert [r["domain"] for r in quarantine.due(config.db_path())] == ["declarator.org"]
        assert quarantine.release(db, "declarator.org") == ["https://declarator.org/en/person/0/"]
        assert db.query_one("SELECT backoff_until FROM sites")["backoff_until"] is None
        assert db.query_one("SELECT COUNT(*) AS n FROM links WHERE status = 'captcha'")["n"] == 0
        assert quarantine.view(config.db_path()) == []  # снят
    finally:
        db.close()


def test_resume_now_and_auto_resume_start_a_whole_site_collect(dataset, monkeypatch):
    from parser import config
    from parser.dashboard import control_api

    started = []

    def fake_start(kind, params, ctx, **kw):
        started.append((kind, params))
        return {"id": f"t{len(started)}", "status": "running"}

    monkeypatch.setattr(control_api, "start_task", fake_start)
    running: list[dict] = []
    monkeypatch.setattr(control_api, "running_tasks", lambda: running)
    ctx = SimpleNamespace(db_path=config.db_path())
    db = _world(dataset, until=time.time() + 600)
    db.close()
    status, view = control_api.handle_get("/api/control/quarantine", {}, ctx)
    assert status == 200 and view["minutes"] == 60 and view["auto"] is True and len(view["domains"]) == 1
    # карантин ещё идёт — автопродолжение ждёт
    resumer = control_api.QuarantineResumer(ctx)
    assert resumer.tick() == [] and not started
    status, out = control_api.handle_post("/api/control/quarantine/resume",
                                          {"domain": "declarator.org", "wait_captcha": True},
                                          {"X-Photo-Parser": "1"}, ctx)
    assert status == 200 and out["start_urls"] == 1
    kind, params = started[0]
    assert kind == "collect" and params["whole_site"] is True and params["wait_captcha"] is True
    assert "window" not in params  # человек у компьютера — окно как в настройках
    assert params["urls"] == "https://declarator.org/en/person/0/"
    assert control_api.handle_post("/api/control/quarantine/resume", {"domain": "declarator.org"},
                                   {"X-Photo-Parser": "1"}, ctx)[0] == 404  # уже не в карантине
    # снова капча, карантин истёк — дашборд продолжает сам (без ожидания человека), один раз
    db = initialize_database()
    db.execute("UPDATE links SET status = 'captcha' WHERE url LIKE '%/person/1/'")
    db.execute("UPDATE sites SET backoff_until = ?, captcha_hits = 2", (time.time() - 1,))
    db.close()
    assert resumer.tick() == ["declarator.org"]
    assert started[-1][1]["wait_captcha"] is False
    assert started[-1][1]["window"] == "headless"  # в фоне — ни одного окна
    running.append({"id": started and f"t{len(started)}"})  # автозапуск ещё идёт
    db = initialize_database()
    db.execute("UPDATE links SET status = 'captcha' WHERE url LIKE '%/person/2/'")
    db.execute("UPDATE sites SET backoff_until = ?", (time.time() - 1,))
    db.close()
    assert resumer.tick() == []  # свой прошлый запуск этого домена ещё идёт — второй не нужен
    running.clear()
    assert resumer.tick() == ["declarator.org"]


def test_background_resume_command_has_no_window():
    """Фоновое продолжение: в команде --headless, ожидания человека (PHOTO_PARSER_ATTENDED) нет."""
    from parser.dashboard.control_api import KINDS, build_steps, validate

    kind = KINDS["collect"]
    values = validate(kind, {"urls": "https://declarator.org/en/person/1/", "whole_site": True,
                             "wait_captcha": False, "window": "headless"})
    step = build_steps(kind, values)[0]
    assert "--headless" in step and "--headed" not in step and values.get("wait_captcha") is False


def test_auto_resume_runs_at_most_two_collects_and_queues_the_rest(dataset, monkeypatch):
    """Раньше — отдельный сбор с браузером на каждый истёкший домен без предела (ревью 04.12, раздел 4)."""
    from parser import config
    from parser.dashboard import control_api

    started: list[tuple[str, dict]] = []

    def fake_start(kind, params, ctx, **kw):
        started.append((kind, params))
        return {"id": f"t{len(started)}", "status": "running"}

    monkeypatch.setattr(control_api, "start_task", fake_start)
    running: list[dict] = []
    monkeypatch.setattr(control_api, "running_tasks", lambda: running)
    db = initialize_database()
    links = LinkRepository(db)

    def captcha_on(domains):
        for d in domains:
            links.add_discovered([f"https://{d}/p/{len(started)}/"], source_url=f"https://{d}/", depth=1)
            db.execute("UPDATE links SET status = 'captcha' WHERE domain = ?", (d,))
            db.execute("INSERT INTO sites (domain, backoff_until, captcha_hits, updated_at) VALUES (?, ?, 1, 'x') "
                       "ON CONFLICT(domain) DO UPDATE SET backoff_until = excluded.backoff_until, captcha_hits = 1",
                       (d, time.time() - 1))

    resumer = control_api.QuarantineResumer(SimpleNamespace(db_path=config.db_path()))
    captcha_on(["a.ru", "b.ru", "c.ru"])
    first = resumer.tick()
    assert sorted(first) == ["a.ru", "b.ru", "c.ru"] and len(started) == 2  # 3 домена — на 2 места
    assert len(set(resumer.launched.values())) == 2 and resumer.waiting == []
    running[:] = [{"id": "t1"}, {"id": "t2"}]
    captcha_on(["d.ru", "e.ru"])
    assert resumer.tick() == [] and len(started) == 2  # оба места заняты — ждут
    assert sorted(resumer.waiting) == ["d.ru", "e.ru"]
    assert len(quarantine.due(config.db_path())) == 2  # из карантина не сняты, пока не запущены
    running[:] = [{"id": "t2"}]  # одно место освободилось
    assert sorted(resumer.tick()) == ["d.ru", "e.ru"] and len(started) == 3  # одним сбором
    assert started[-1][1]["urls"].count("\n") == 1 and resumer.waiting == []
    running[:] = [{"id": "t2"}, {"id": "t3"}]
    captcha_on(["f.ru"])
    assert resumer.tick() == [] and resumer.waiting == ["f.ru"]
    live = {t["id"] for t in running}
    assert len({tid for tid in resumer.launched.values() if tid in live}) <= control_api.AUTO_RESUME_MAX
    db.close()


def test_stop_holds_auto_resume_until_a_collect_is_started_by_hand(dataset, monkeypatch):
    """Остановили сбор — автопродолжение после карантина не запускает новый сбор «с одной ссылкой»,
    пока человек сам не запустит сбор (сервер, 05.12.2026: остановленный сбор шёл дальше)."""
    from parser import config
    from parser.dashboard import control_api

    started = []
    real_start = control_api.start_task
    monkeypatch.setattr(control_api.subprocess, "Popen", lambda *a, **k: None)
    monkeypatch.setattr(control_api, "systemd_run_available", lambda: False)

    def spy(kind, params, ctx, **kw):
        started.append((kind, kw))
        return real_start(kind, params, ctx, **kw)

    monkeypatch.setattr(control_api, "start_task", spy)
    monkeypatch.setattr(control_api, "running_tasks", lambda: [])
    ctx = SimpleNamespace(db_path=config.db_path(), analysis_path=config.analysis_db_path(),
                          data_dir=config.data_dir())
    db = _world(dataset, until=time.time() - 1)  # карантин уже истёк
    db.close()
    quarantine.hold_auto("тест: остановили сбор")
    resumer = control_api.QuarantineResumer(ctx)
    assert resumer.tick() == [] and not started and resumer.waiting == ["declarator.org"]
    assert control_api.quarantine_view(ctx)["auto_held"]
    real_start("queue", {}, ctx)  # человек сам запустил сбор — пауза снята
    assert quarantine.auto_held() is None
    assert resumer.tick() == ["declarator.org"]
    kind, kw = started[-1]
    assert kw["auto"] is True and kw["title"].startswith("Автопродолжение после капчи: declarator.org")
