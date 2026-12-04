"""Мягкая остановка сбора по сигналу (п. 3 ревью 4.12): флаг остановки, срок от выхода из обхода,
повторный сигнал, сохранение прогона, статистика прерванного прогона."""

from __future__ import annotations

import json
import os
import signal
import time

import pytest

import main as collector_main
from parser import outcomes, stopflag
from parser.cli import main as scraper_main
from parser.db import Database
from test_watch_stop import stub_browser


@pytest.fixture(autouse=True)
def _clean_stop_state():
    outcomes._cancel()
    outcomes.STOP.update(since=None, crawl_done=False)
    stopflag.reset()
    yield
    outcomes._cancel()
    outcomes.STOP.update(since=None, crawl_done=False)
    stopflag.reset()


def _armed(monkeypatch) -> list[float]:
    """Подменить таймер: записывать, на сколько секунд его ставят."""
    armed: list[float] = []
    monkeypatch.setattr(outcomes, "_arm", lambda seconds: armed.append(seconds))
    return armed


def test_first_signal_sets_flag_and_only_safety_timer(monkeypatch, capsys):
    armed = _armed(monkeypatch)
    with outcomes.graceful_signals(safety_seconds=999):
        outcomes.crawl_started()
        os.kill(os.getpid(), signal.SIGTERM)
        assert outcomes.stop_pending() and stopflag.requested()
        # пока идёт обход — только страховочный срок, не 60 с от сигнала
        assert armed == [999]
        outcomes.crawl_finished()
        assert armed == [999, outcomes.STOP_FALLBACK_SECONDS]
        outcomes.crawl_finished()  # повтор срок не продлевает
        assert armed == [999, outcomes.STOP_FALLBACK_SECONDS]
    assert "страница дособирается" in capsys.readouterr().out
    # сессия кончилась: всё сброшено для следующего прогона (меню, автосбор)
    assert not outcomes.stop_pending() and not stopflag.requested()


def test_signal_after_crawl_exit_arms_fallback_at_once(monkeypatch):
    armed = _armed(monkeypatch)
    with outcomes.graceful_signals(safety_seconds=999):
        outcomes.crawl_started()
        outcomes.crawl_finished()  # обход вышел, идёт докачка
        os.kill(os.getpid(), signal.SIGTERM)
        assert armed == [outcomes.STOP_FALLBACK_SECONDS]


def test_duplicate_sigterm_within_gap_is_ignored_later_one_forces(monkeypatch):
    _armed(monkeypatch)
    with outcomes.graceful_signals():
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGTERM)  # systemd + координатор: тот же «стоп»
        assert outcomes.stop_pending()
        outcomes.STOP["since"] = time.time() - outcomes.SECOND_SIGNAL_GAP_SECONDS - 1
        with pytest.raises(outcomes.StopRequested):
            os.kill(os.getpid(), signal.SIGTERM)


def test_ctrl_c_is_soft_then_hard(monkeypatch):
    _armed(monkeypatch)
    with outcomes.graceful_signals():
        os.kill(os.getpid(), signal.SIGINT)  # не KeyboardInterrupt посреди Playwright
        assert outcomes.stop_pending()
        with pytest.raises(outcomes.StopRequested):
            os.kill(os.getpid(), signal.SIGINT)  # второй Ctrl+C — сразу


def test_worker_ignores_terminal_signals(monkeypatch):
    monkeypatch.setenv(outcomes.SIGNALS_FROM_PARENT_ENV, "1")
    with outcomes.graceful_signals():
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
        assert callable(signal.getsignal(signal.SIGTERM))
    assert signal.getsignal(signal.SIGINT) != signal.SIG_IGN


def test_nested_session_keeps_outer_stop(monkeypatch):
    _armed(monkeypatch)
    with outcomes.graceful_signals():  # автосбор
        with outcomes.graceful_signals():  # прогон внутри автосбора
            os.kill(os.getpid(), signal.SIGTERM)
        assert outcomes.stop_pending() and stopflag.requested()  # автосбор видит сигнал
    assert not outcomes.stop_pending()


def test_fallback_saves_run_and_restores_terminal_before_exit(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(os, "_exit", lambda code: calls.append(f"exit {code}"))
    monkeypatch.setattr("parser.watchdog.kill_browser_processes", lambda: calls.append("kill") or 0)
    monkeypatch.setattr("parser.watchdog.kill_own_driver", lambda: 0)
    monkeypatch.setattr(outcomes, "restore_terminal", lambda: calls.append("tty"))
    with outcomes.last_resort(lambda: calls.append("save")):
        outcomes._fallback_exit()
    assert calls == ["save", "tty", "kill", f"exit {outcomes.STOP_EXIT_CODE}"]


def _last_run() -> dict:
    from parser import config

    db = Database(config.db_path())
    try:
        row = db.query_one("SELECT * FROM runs ORDER BY run_id DESC LIMIT 1")
        return dict(row)
    finally:
        db.close()


def test_signal_mid_run_keeps_pages_in_stats_and_closes_run(dataset, monkeypatch):
    seen_flag: list[bool] = []

    def on_visit(url):
        seen_flag.append(stopflag.requested())
        if url.endswith("/2"):
            os.kill(os.getpid(), signal.SIGTERM)  # «Стоп» посреди второй страницы

    visited = stub_browser(monkeypatch, on_visit)
    urls = [f"https://example.com/{n}" for n in range(1, 5)]
    assert scraper_main(["add", *urls]) == 0
    code = scraper_main(["run", "--no-profile", "--headless"])
    assert code == collector_main.EXIT_INTERRUPTED
    assert visited == urls[:2]  # вторая дособрана, дальше — нет
    run = _last_run()
    assert run["status"] == "interrupted"
    stats = json.loads(run["stats_json"])
    assert stats["pages"] == 2  # раньше: 0 у любого прерванного прогона
    assert seen_flag == [False, False]  # флаг ставит только сигнал
    assert outcomes._timer["t"] is None and not stopflag.requested()


def test_scroll_limit_changed_on_the_fly_moves_watchdog_and_lease(dataset, monkeypatch):
    from parser import config, live_tune
    from parser.db import LinkRepository
    from parser.watchdog import PageWatchdog

    armed: list[float] = []
    leases: list[float] = []
    real_arm, real_mark = PageWatchdog.arm, LinkRepository.mark_parsing

    def arm(self, label, seconds=None):
        armed.append(seconds or self.deadline_seconds)
        return real_arm(self, label, seconds)

    def mark_parsing(self, url, **kw):
        leases.append(kw.get("lease_seconds"))
        return real_mark(self, url, **kw)

    monkeypatch.setattr(PageWatchdog, "arm", arm)
    monkeypatch.setattr(LinkRepository, "mark_parsing", mark_parsing)

    def on_visit(url):
        if url.endswith("/1"):  # tune max_scroll_seconds=1800, пока идёт первая страница
            live_tune.write_values(live_tune.live_path(config.collector_lock_path()),
                                   {"max_scroll_seconds": 1800})

    stub_browser(monkeypatch, on_visit)
    assert scraper_main(["add", "https://example.com/1", "https://example.com/2"]) == 0
    assert scraper_main(["run", "--no-profile", "--headless"]) == 0
    before = 600 + 2 * (600 + 120)
    after = 600 + 2 * (1800 + 120)
    assert armed[0] == before and armed[-1] == after
    assert leases[0] == before + 300 and leases[-1] == after + 300


def test_watchdog_waits_longer_while_network_is_congested(dataset, monkeypatch):
    """Перегрузка (tabs_pace.congestion, ×3): загрузка до 180 с — сторож не снимает такую страницу."""
    from parser import tabs_pace
    from parser.watchdog import PageWatchdog

    armed: list[float] = []
    real_arm = PageWatchdog.arm

    def arm(self, label, seconds=None):
        armed.append(seconds or self.deadline_seconds)
        return real_arm(self, label, seconds)

    monkeypatch.setattr(PageWatchdog, "arm", arm)
    factor = {"value": 1.0}
    monkeypatch.setattr(tabs_pace, "congestion", lambda path=None: {
        "congested": factor["value"] > 1, "timeout_factor": factor["value"], "since": None})

    def on_visit(url):
        factor["value"] = 3.0  # координатор заметил перегрузку во время первой страницы

    stub_browser(monkeypatch, on_visit)
    assert scraper_main(["add", "https://example.com/1", "https://example.com/2"]) == 0
    assert scraper_main(["run", "--no-profile", "--headless"]) == 0
    base = 600 + 2 * (600 + 120)
    assert armed[0] == base and armed[-1] == base + 2 * collector_main.CONGESTION_EXTRA_SECONDS_PER_FACTOR


def test_page_summary_line_has_stage_times(dataset, monkeypatch, capsys):
    from parser import tabs_pace

    def on_page(page, url, store, capture, **kw):
        timing = tabs_pace.begin_page()
        timing.started -= 10.0  # будто страница идёт уже 10 с
        timing.idle_s = 2.0
        timing.stages.update(scrolled=7.0, candidates=7.5, drained=9.5)
        return page

    stub_browser(monkeypatch)
    monkeypatch.setattr(collector_main, "_run_capture_on_page", on_page)
    assert scraper_main(["add", "https://example.com/1"]) == 0
    assert scraper_main(["run", "--no-profile", "--headless"]) == 0
    out = capsys.readouterr().out
    line = next(t for t in out.splitlines() if t.startswith("[+] Страница за"))
    assert "загрузка 2.0 с" in line and "прокрутка 5.0 с" in line
    assert "кандидаты 0.5 с" in line and "докачка 2.0 с" in line and "фото +0" in line


def test_stage_seconds_without_marks():
    from parser import tabs_pace

    assert tabs_pace.stage_seconds(tabs_pace.PageTiming(), total=3)["load"] is None


def test_watch_idle_wait_ends_on_signal(tmp_path):
    """SIGTERM автосбору, который ждёт новых ссылок: выйти, а не спать до следующей проверки."""
    from parser.watch import watch_loop

    slept: list[float] = []

    def sleep(seconds):
        slept.append(seconds)
        if len(slept) == 3:
            outcomes.STOP["since"] = time.time()  # пришёл сигнал

    logs: list[str] = []
    code = watch_loop(due=lambda: 0, run_once=lambda: 0, import_queue=lambda: None, started=time.time(),
                      interval=3600, queue_path=str(tmp_path / "q.txt"), sleep=sleep, log=logs.append)
    assert code == 0 and len(slept) == 3
    assert any("по сигналу" in line for line in logs)


def test_watch_live_time_limit_ends_idle_session(tmp_path):
    from parser.watch import watch_loop

    clock = [1000.0]
    limit = {"value": None}

    def sleep(seconds):
        clock[0] += seconds
        if clock[0] >= 1010:
            limit["value"] = 30  # tune time_limit=30s на ходу

    logs: list[str] = []
    code = watch_loop(due=lambda: 0, run_once=lambda: 0, import_queue=lambda: None, started=1000.0,
                      interval=3600, queue_path=str(tmp_path / "q.txt"), sleep=sleep, clock=lambda: clock[0],
                      log=logs.append, time_limit=lambda: limit["value"])
    assert code == 0 and 1030 <= clock[0] <= 1032
    assert any("лимит времени" in line for line in logs)
