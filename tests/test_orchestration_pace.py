"""Подбор вкладок до 100: ресурсы машины, пропускная способность сети, «медленный старт», перегрузка."""

from __future__ import annotations

import json

from parser import tabs_pace
from parser.tabs_pace import TabController

GB = 1024 ** 3


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def window(ctl, clock, pages, *, load=1.0, seconds=30.0, kb=100):
    for i in range(pages):
        ctl.feed({"domain": f"s{i % 5}.ru", "load_s": load, "loaded": True, "idle": True, "timeout": False,
                  "nav": {"kb": kb}})
    clock.t += seconds
    return ctl.decide()


def fine_machine():
    return {"cpu": 0.3, "mem_available": 16 * GB, "mem_total": 32 * GB}


def test_slow_start_reaches_100_tabs_in_reasonable_windows():
    clock = Clock()
    ctl = TabController(100, clock=clock, resources=fine_machine)
    windows = 0
    while ctl.allowed < 100 and windows < 40:
        window(ctl, clock, 3 * ctl.allowed)  # страниц за окно — пропорционально вкладкам
        windows += 1
    assert ctl.allowed == 100 and windows <= 20


def _lowered(ctl, clock):
    for _ in range(2):
        window(ctl, clock, 3 * ctl.allowed, load=1.0)
    for _ in range(2):  # всё стало втрое медленнее — сбавить
        window(ctl, clock, 3 * ctl.allowed, load=3.0)
    assert not ctl.slow_start and ctl.reason == "сеть"
    return ctl.allowed


def test_after_decrease_quick_return_to_most_of_the_old_level_then_one_by_one():
    """D-126: после сбавления — ускоренно почти к прежнему уровню (×0.85), дальше по одной (машина занята на 70 %)."""
    clock = Clock()
    machine = {"cpu": 0.7, "mem_available": 16 * GB, "mem_total": 32 * GB}
    ctl = TabController(100, start=20, clock=clock, resources=lambda: machine)
    lowered = _lowered(ctl, clock)
    target = ctl.recover_to
    assert target > lowered
    windows = 0
    while ctl.allowed < target and windows < 10:
        window(ctl, clock, 3 * ctl.allowed, load=1.0)
        windows += 1
    assert ctl.allowed == target and windows <= 3
    window(ctl, clock, 3 * ctl.allowed, load=1.0)
    assert ctl.allowed == target + 1


def test_after_decrease_big_headroom_ramps_by_quarter():
    """D-126: процессор почти свободен, загрузка как обычно — разгон ×1.25 и после сбавления."""
    clock = Clock()
    ctl = TabController(100, start=20, clock=clock, resources=fine_machine)
    lowered = _lowered(ctl, clock)
    window(ctl, clock, 3 * ctl.allowed, load=1.0)
    assert ctl.allowed >= lowered + max(2, lowered // 4)


def test_waiting_tabs_hold_without_plateau_or_decrease():
    """D-126: вкладки ждут работы (сайтов мало) — держать: не сбавлять, не ставить потолок «плато сети»."""
    clock = Clock()
    supply = {"alive": 20, "busy": 10, "ready": 0}
    ctl = TabController(100, start=20, clock=clock, resources=fine_machine, supply=lambda: supply)
    for pages in (60, 30, 20, 20):  # страниц всё меньше — без учёта очереди это было бы «плато» и откат
        assert window(ctl, clock, pages) == "hold"
    assert ctl.allowed == 20 and ctl.ceiling is None and ctl.reason == "очередь" and ctl.state()["starved"]
    assert "ждут работы" in ctl.note
    supply.update(busy=20, ready=15)  # работа появилась — снова разгон
    assert window(ctl, clock, 60) == "up"


def test_idle_tabs_with_work_left_are_between_pages_not_starved():
    """D-126: вкладки «ждут», но мест для страниц больше, чем их, — это вкладки между страницами, разгон идёт;
    на одной-двух вкладках «ждёт» — шум замера (сбор одного сайта по 4 страницы сразу не вставал на 1 вкладке)."""
    clock = Clock()
    supply = {"alive": 20, "busy": 10, "ready": 30}
    ctl = TabController(100, start=20, clock=clock, resources=fine_machine, supply=lambda: supply)
    assert window(ctl, clock, 60) == "up" and not ctl.starved
    clock2 = Clock()
    small = {"alive": 1, "busy": 0, "ready": 3}
    ctl2 = TabController(2, start=1, clock=clock2, resources=fine_machine, supply=lambda: small)
    assert window(ctl2, clock2, 20) == "up" and ctl2.allowed == 2


def test_timeouts_on_one_site_are_the_site_not_us():
    """D-126: тайм-ауты только на одном сайте окна — не сбавлять (раньше: ×0.7)."""
    clock = Clock()
    ctl = TabController(100, start=20, clock=clock, resources=fine_machine)
    ctl.domain_opened.add("dead.example")  # сайт открывался раньше (иначе — D-130: тайм-ауты сайта)
    for i in range(40):
        bad = i % 4 == 0
        ctl.feed({"domain": "dead.example" if bad else f"s{i % 5}.ru", "load_s": None if bad else 1.0,
                  "loaded": not bad, "idle": not bad, "timeout": bad, "nav": {}})
    clock.t += 30
    assert ctl.decide() == "hold" and ctl.allowed == 20 and ctl.reason == "сайты"


def test_site_errors_are_not_incomplete_pages():
    """D-126: мгновенные ошибки сайтов (DNS, отказ соединения) — не «страницы не догружаются»."""
    clock = Clock()
    ctl = TabController(100, start=20, clock=clock, resources=fine_machine)
    for i in range(40):
        bad = i % 2 == 0
        ctl.feed({"domain": f"s{i % 7}.ru", "load_s": None if bad else 1.0, "loaded": not bad, "idle": not bad,
                  "timeout": False, "error": "net::ERR_NAME_NOT_RESOLVED" if bad else "", "nav": {}})
    clock.t += 30
    assert ctl.decide() == "up" and ctl.last["errors"] == 0.5 and ctl.last["incomplete"] == 0.0


def test_move_list_makes_a_tab_yield(tmp_path):
    """D-126: координатор переносит вкладку в другой браузер — она уступает место, как лишняя."""
    path = str(tmp_path / "c.tabs.json")
    tabs_pace.write_allowed({"allowed": 10, "move": [3]}, path)
    assert tabs_pace.over_limit(3, path) == 10 and tabs_pace.moving(3, path)
    assert tabs_pace.over_limit(2, path) is None and not tabs_pace.moving(2, path)
    assert tabs_pace.over_limit(12, path) == 10


def test_busy_cpu_holds_and_critical_cpu_lowers():
    clock = Clock()
    machine = {"cpu": 0.9, "mem_available": 16 * GB, "mem_total": 32 * GB}
    ctl = TabController(50, start=10, clock=clock, resources=lambda: machine)
    assert window(ctl, clock, 30) == "hold" and ctl.allowed == 10
    assert ctl.state()["reason"] == "процессор" and "процессор" in ctl.note
    machine["cpu"] = 0.99
    assert window(ctl, clock, 30) == "hold"  # одно окно — ещё не повод
    assert window(ctl, clock, 30) == "down" and ctl.allowed == 7
    assert ctl.state()["congested"]


def test_low_memory_holds_and_critical_memory_lowers():
    clock = Clock()
    machine = {"cpu": 0.2, "mem_available": int(1.5 * GB), "mem_total": 8 * GB}
    ctl = TabController(50, start=10, clock=clock, resources=lambda: machine)
    assert window(ctl, clock, 30) == "hold" and ctl.reason == "память"
    machine["mem_available"] = int(0.5 * GB)
    assert window(ctl, clock, 30) == "down" and ctl.allowed == 7 and "памяти" in ctl.note


def test_throughput_plateau_stops_ramp_and_worse_goes_back_to_best():
    clock = Clock()
    ctl = TabController(100, start=8, clock=clock, resources=fine_machine)
    assert window(ctl, clock, 40) == "up"  # 8 → 10: 80 страниц/мин
    window(ctl, clock, 40)  # 10 вкладок, а страниц в минуту столько же — плато 1
    assert ctl.allowed > 10 or ctl.plateau_windows == 1
    allowed = ctl.allowed
    window(ctl, clock, 40)  # плато 2 — дальше не разгоняться
    assert ctl.allowed <= allowed + 3
    held = ctl.allowed
    assert window(ctl, clock, 40) == "hold" and "страниц в минуту" in ctl.note
    assert ctl.allowed == held
    # страниц в минуту стало меньше, чем было при 8 вкладках, — вернуться к лучшему числу
    window(ctl, clock, 2 * held, seconds=60)
    window(ctl, clock, 2 * held, seconds=60)
    assert ctl.allowed == 8 and ctl.state()["congested"]


def test_congestion_api_reads_coordinator_file(tmp_path):
    path = str(tmp_path / "collector.lock.tabs.json")
    assert tabs_pace.congestion(path) == {"congested": False, "timeout_factor": 1.0, "since": None}
    ctl = TabController(10, start=4)
    ctl._congest(9.0)
    tabs_pace.write_allowed(ctl.state(), path)
    got = tabs_pace.congestion(path)
    assert got["congested"] and got["timeout_factor"] == tabs_pace.MAX_TIMEOUT_FACTOR and got["since"]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"allowed": 3, "congested": False, "timeout_factor": 2.5}, fh)
    assert tabs_pace.congestion(path)["timeout_factor"] == 1.0


def test_machine_resources_reads_something():
    data = tabs_pace.machine_resources()
    assert "cpu" in data
    if "mem_available" in data:
        assert data["mem_available"] > 0


def test_cli_accepts_up_to_100_tabs():
    import pytest

    from parser.cli import build_parser

    ns = build_parser().parse_args(["run", "--tabs", "100"])
    assert ns.tabs == 100
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "--workers", "101"])
