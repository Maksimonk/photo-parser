"""scraper watch / stop / status --all и общие имена флагов."""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager

import pytest

import main as collector_main
from parser import config
from parser.cli import build_parser, main as scraper_main
from parser.db import Database, LinkRepository, initialize_database
from parser.locks import ProcessLock, is_locked
from parser.watch import (
    StopFileRequested,
    parse_until,
    request_stop,
    requeue_stale_seeds,
    stop_check,
    stop_requested,
    watch_loop,
)


@contextmanager
def fake_browser(**kwargs):
    yield object()


def stub_browser(monkeypatch, on_visit=None):
    visited: list[str] = []

    def on_page(page, url, store, capture, **kw):
        visited.append(url)
        if on_visit is not None:
            on_visit(url)
        return page

    monkeypatch.setattr(collector_main, "browser_session", fake_browser)
    monkeypatch.setattr(collector_main, "_run_capture_on_page", on_page)
    monkeypatch.setattr(collector_main, "collect_site_links", lambda page: [])
    return visited


def append_queue(url: str) -> None:
    config.ensure_data_layout()
    with open(config.queue_file_path(), "a", encoding="utf-8") as fh:
        fh.write(url + "\n")


def wait_for(predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_watch_loop_sleeps_when_idle_and_wakes_on_queue_change(tmp_path):
    queue = tmp_path / "queue.txt"
    queue.write_text("")
    state = {"due": 0, "runs": 0, "imports": 0, "slept": 0.0}
    clock = [1000.0]

    def sleep(seconds):
        state["slept"] += seconds
        clock[0] += seconds
        if state["slept"] == 2.0:  # во время сна появилась новая ссылка
            queue.write_text("https://example.com/new\n")

    def run_once():
        state["runs"] += 1
        state["due"] = 0
        return 0

    def do_import():
        state["imports"] += 1
        if "new" in queue.read_text() and not state["runs"]:
            state["due"] = 1  # новая строка — в очередь (один раз, как настоящий импорт)

    code = watch_loop(due=lambda: state["due"], run_once=run_once, import_queue=do_import,
                      started=time.time(), interval=5, queue_path=str(queue), sleep=sleep,
                      clock=lambda: clock[0], log=lambda _m: None, max_cycles=3)
    assert code == 0
    assert state["runs"] == 1  # разбор только когда есть работа
    assert state["imports"] >= 2  # на старте, после изменения файла и после прогона
    assert state["slept"] < 5 + 5  # проснулся по изменению, а не досыпал интервал


def test_watch_loop_stops_on_request_and_until(tmp_path, dataset):
    queue = tmp_path / "q.txt"
    started = time.time()
    request_stop()
    code = watch_loop(due=lambda: 1, run_once=lambda: pytest.fail("не должен разбирать"),
                      import_queue=lambda: None, started=started - 10, interval=1,
                      queue_path=str(queue), log=lambda _m: None)
    assert code == 0
    # старая просьба (до начала сессии) не в счёт
    assert not stop_requested(time.time() + 5)
    code = watch_loop(due=lambda: 0, run_once=lambda: 0, import_queue=lambda: None,
                      started=time.time() + 5, interval=1, until=0, queue_path=str(queue),
                      log=lambda _m: None)
    assert code == 0


def test_watch_command_holds_lock_and_processes_new_lines(dataset, monkeypatch):
    visited = stub_browser(monkeypatch)
    append_queue("https://example.com/first")
    result = {}

    def run():
        result["code"] = scraper_main(["watch", "--interval", "1", "--no-profile", "--headless"])

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert wait_for(lambda: visited == ["https://example.com/first"])
    assert is_locked(config.collector_lock_path())  # блокировка — на всю сессию
    append_queue("https://example.com/second")
    assert wait_for(lambda: "https://example.com/second" in visited)
    request_stop()
    thread.join(20)
    assert not thread.is_alive() and result["code"] == 0
    assert not is_locked(config.collector_lock_path())
    db = Database(config.db_path())
    try:
        assert LinkRepository(db).is_parsed("https://example.com/second")
    finally:
        db.close()
    text = open(config.queue_file_path(), encoding="utf-8").read()
    assert "# спарсено" in text and "second" in text


def test_stop_request_finishes_current_page_then_exits(dataset, monkeypatch):
    def on_visit(url):
        request_stop()  # «scraper stop» из другого окна, пока страница собирается

    visited = stub_browser(monkeypatch, on_visit)
    assert scraper_main(["add", "https://example.com/1", "https://example.com/2"]) == 0
    code = scraper_main(["run", "--no-profile", "--headless"])
    assert code == collector_main.EXIT_INTERRUPTED
    assert visited == ["https://example.com/1"]
    db = Database(config.db_path())
    try:
        links = LinkRepository(db)
        assert links.is_parsed("https://example.com/1")  # текущая страница дособрана
        assert links.get("https://example.com/2")["status"] is None
    finally:
        db.close()


def test_stop_command(dataset, capsys):
    assert scraper_main(["stop"]) == 0
    assert "не идёт" in capsys.readouterr().out
    with ProcessLock(config.collector_lock_path(), purpose="watch"):
        since = time.time() - 1
        assert scraper_main(["stop", "--wait", "0"]) == 0
        assert "после текущей страницы" in capsys.readouterr().out
        assert stop_requested(since)
        with pytest.raises(StopFileRequested):
            stop_check(since)()


def test_requeue_stale_seeds(dataset):
    db = initialize_database()
    try:
        links = LinkRepository(db)
        links.mark_parsed("https://example.com/seed", depth=0)
        links.mark_parsed("https://example.com/deep", depth=1)
        assert requeue_stale_seeds(links, 1, now=time.time() + 2 * 86400) == 1
        assert links.get("https://example.com/seed")["status"] is None
        assert links.get("https://example.com/deep")["status"] == "parsed"
    finally:
        db.close()


def test_parse_until():
    from datetime import datetime

    now = datetime(2026, 10, 19, 22, 0)
    assert parse_until("23:30", now=now) == datetime(2026, 10, 19, 23, 30).timestamp()
    assert parse_until("06:00", now=now) == datetime(2026, 10, 20, 6, 0).timestamp()
    with pytest.raises(ValueError):
        parse_until("25:00")


def test_status_all(dataset, capsys):
    initialize_database().close()
    append_queue("https://example.com/not-yet")
    assert scraper_main(["status", "--all"]) == 0
    out = capsys.readouterr().out
    assert "Всё сразу" in out and "queue.txt: активных строк 1, ещё не в очереди 1" in out
    assert "Сбор: не идёт" in out
    assert scraper_main(["status", "--all", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["overview"]["queue"]["queue_file_not_imported"] == 1
    assert data["overview"]["collector"]["running"] is False


def test_old_and_new_flag_names_mean_the_same(capsys):
    old = collector_main.build_parser().parse_args(
        ["--crawl-depth", "2", "--time-limit-seconds", "5", "--crawl-whole-site",
         "--no-user-data-dir", "--dashboard-port", "9"])
    new = collector_main.build_parser().parse_args(
        ["--depth", "2", "--time-limit", "5", "--whole-site", "--no-profile", "--port", "9"])
    for ns in (old, new):
        assert (ns.crawl_depth, ns.time_limit_seconds, ns.crawl_whole_site, ns.no_user_data_dir,
                ns.dashboard_port) == (2, 5, True, True, 9)
    assert "прежнее имя" in capsys.readouterr().err
    ns = build_parser().parse_args(["run", "--crawl-depth", "3", "--time-limit-seconds", "7",
                                    "--crawl-whole-site", "--no-user-data-dir"])
    assert (ns.depth, ns.time_limit, ns.whole_site, ns.no_profile) == (3, 7, True, True)
    assert build_parser().parse_args(["serve", "--dashboard-port", "5"]).port == 5
    assert build_parser().parse_args(["run"]).headed is None
    assert build_parser().parse_args(["run", "--headed"]).headed is True
    help_text = collector_main.build_parser().format_help()
    assert "--depth" in help_text and "--crawl-depth" not in help_text


def test_settings_headed_false_is_respected_and_flag_wins(dataset, monkeypatch):
    from parser import cli
    from parser.settings import RunSettings, save_settings

    save_settings(RunSettings(headed=False))

    class FakeDb:
        def query_one(self, *a, **k):
            return None

    monkeypatch.setattr(cli, "_has_tty", lambda: True)
    assert cli.build_run_args(build_parser().parse_args(["run"]), FakeDb()).headed is False
    assert cli.build_run_args(build_parser().parse_args(["run", "--headed"]), FakeDb()).headed is True


def test_workers_get_analysis_and_window_flags():
    from parser import cli

    ns = build_parser().parse_args(["run", "--workers", "2", "--analysis", "manual", "--headless",
                                    "--video", "frames", "--whole-site"])
    args = collector_main.build_parser().parse_args([])
    args.crawl_depth, args.max_pages, args.headed, args.time_limit_seconds = 1, 10, False, None
    args.analysis_mode, args.video_mode = "manual", "frames"
    flags = cli.worker_flags(ns, args)
    assert flags[flags.index("--analysis") + 1] == "manual"
    assert "--headless" in flags and "--whole-site" in flags and "--no-profile" in flags
    worker = build_parser().parse_args(["worker", "--slot", "0", *flags])
    assert worker.analysis_mode == "manual" and worker.headed is False


def test_analysis_fallback_lists_every_command(monkeypatch):
    import builtins

    from parser import cli

    real = builtins.__import__

    def no_analysis(name, *args, **kwargs):
        if name.endswith("analysis.cli"):
            raise ImportError("нет numpy")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_analysis)
    for name in cli.ANALYSIS_COMMANDS:
        assert scraper_main([name, "--что-угодно"]) == cli.EXIT_PROBLEMS
    with pytest.raises(SystemExit):
        scraper_main(["status", "--что-угодно"])  # у обычных команд лишнее — ошибка
    assert "train" in cli.ANALYSIS_COMMANDS and "dups" in cli.ANALYSIS_COMMANDS


def test_watch_loop_runs_housekeeping_and_survives_its_failure(tmp_path):
    calls: list[int] = []

    def housekeeping():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("диск занят")

    logs: list[str] = []
    code = watch_loop(due=lambda: 0, run_once=lambda: 0, import_queue=lambda: None, started=time.time(),
                      interval=1.0, housekeeping=housekeeping, queue_path=str(tmp_path / "q.txt"),
                      sleep=lambda s: None, log=logs.append, max_cycles=2)
    assert code == 0 and len(calls) == 2
    assert any("обслуживание не удалось" in line for line in logs)


def test_db_command_backup_and_archive(dataset, capsys):
    from parser.analysis_db import initialize_analysis_database

    initialize_database().close()
    initialize_analysis_database().close()
    assert scraper_main(["db", "backup"]) == 0
    out = capsys.readouterr().out
    assert out.count("сделана, проверка ok") == 2
    assert scraper_main(["db", "backup"]) == 0
    assert capsys.readouterr().out.count("за сегодня уже есть") == 2
    assert scraper_main(["db", "archive-predictions"]) == 0
    assert "Перенесено" in capsys.readouterr().out
    assert scraper_main(["db", "dedupe-flags"]) == 0
    assert "Закрыто повторов" in capsys.readouterr().out
