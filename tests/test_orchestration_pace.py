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


def test_after_first_decrease_ramp_is_one_by_one():
    clock = Clock()
    ctl = TabController(100, start=20, clock=clock, resources=fine_machine)
    for _ in range(2):
        window(ctl, clock, 3 * ctl.allowed, load=1.0)
    for _ in range(2):  # всё стало втрое медленнее — сбавить
        window(ctl, clock, 3 * ctl.allowed, load=3.0)
    lowered = ctl.allowed
    assert not ctl.slow_start and ctl.reason == "сеть"
    for _ in range(3):
        window(ctl, clock, 3 * ctl.allowed, load=1.0)
    assert ctl.allowed == lowered + 3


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
