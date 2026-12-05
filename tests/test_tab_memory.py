"""D-128: сторож памяти, свои группы процессов вкладок, объяснение молчаливой смерти сбора, закрытие
падающего браузера."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

from parser import collect_life, mem_guard, tab_scopes, tabs_pace
from parser.mem_guard import GIB, MemoryGuard, Reading, level_of
from parser.tab_shards import FAILED_HOST_COOLDOWN, BrowserShards
from parser.tabs_pace import TabController


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


TOTAL = 128 * GIB  # пороги: тесно < 19.2 ГБ (15 %), мало < 10.2 ГБ (8 %), на грани < 5.1 ГБ (4 %)


def reading(free_gib=None, psi=None):
    return Reading(available=None if free_gib is None else int(free_gib * GIB), total=TOTAL, psi_full=psi)


# --- уровни ----------------------------------------------------------------------------------------


def test_levels_by_free_memory_and_pressure():
    assert level_of(reading(100)) == "ok"
    assert level_of(reading(15)) == "tight"
    assert level_of(reading(9)) == "high"
    assert level_of(reading(4)) == "critical"
    assert level_of(reading(100, psi=0.06)) == "tight"
    assert level_of(reading(100, psi=0.2)) == "high"
    assert level_of(reading(100, psi=0.35)) == "critical"  # давление — как у systemd-oomd
    assert level_of(Reading()) == "ok"  # не знаем — не мешаем
    # маленькая машина: пороги не меньше 4 / 3 / 2 ГБ
    small = Reading(available=int(2.5 * GIB), total=8 * GIB)
    assert level_of(small) == "high"


def test_user_service_cgroup_is_what_oomd_watches():
    text = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/photo-parser-collect-x.service\n"
    assert mem_guard.user_service_cgroup(text) == "/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service"
    assert mem_guard.user_service_cgroup("0::/system.slice/cron.service\n") is None


# --- сторож ----------------------------------------------------------------------------------------


def make_guard(levels, clock, *, rss=20 * GIB):
    feed = iter(levels)
    downs, kills = [], []

    def down(why):
        downs.append(why)
        return "down"

    guard = MemoryGuard(down=down, log=lambda _l: None, reader=lambda: next(feed), clock=clock,
                        heaviest=lambda: (4242, 2 * GIB), kill=lambda pid: kills.append(pid) or True,
                        rss_of_tabs=lambda: rss, root=1, enabled=True)
    return guard, downs, kills


def test_guard_steps_down_then_closes_heaviest_page_with_rate_limits():
    clock = Clock()
    guard, downs, kills = make_guard([reading(4)] * 10, clock)
    first = guard.step(10)
    assert downs and not kills  # один замер «на грани» — только сбавить
    assert "вкладок сразу меньше" in first
    assert guard.step(10) is None  # раньше SAMPLE_SECONDS — без замера
    clock.t += 2
    second = guard.step(10)
    assert kills == [4242] and "закрыл самую тяжёлую страницу" in second
    assert len(downs) == 1  # сбавлять — не чаще раза в 20 с
    clock.t += 4
    guard.step(10)
    assert kills == [4242]  # закрывать — не чаще раза в 10 с
    clock.t += 8
    guard.step(10)
    assert kills == [4242, 4242]
    clock.t += 10
    guard.step(10)
    assert len(downs) == 2
    assert guard.state()["mem_kills"] == 3 and guard.state()["mem_level"] == "critical"


def test_guard_does_not_step_below_one_tab_and_silent_when_fine():
    clock = Clock()
    guard, downs, kills = make_guard([reading(9), reading(100)], clock)
    assert guard.step(1) is None and downs == []  # одна вкладка — сбавлять некуда
    clock.t += 2
    assert guard.step(5) is None and not guard.hold() and guard.note == ""


def test_hold_and_room_for_by_memory_per_tab():
    clock = Clock()
    guard, _downs, _kills = make_guard([reading(15), reading(30)], clock, rss=20 * GIB)
    guard.step(10)
    assert guard.hold() and "новых вкладок не добавляю" in guard.note
    clock.t += 40
    guard.step(10)  # RSS: 2 ГБ на вкладку; свободно 30, запас 19.2 → ещё 5 вкладок
    assert not guard.hold()
    assert guard.per_tab == 2 * GIB
    assert guard.room_for(5) and not guard.room_for(6)


def test_per_tab_takes_real_growth_when_rss_double_counts():
    """Сумма RSS Chromium считает общую память многократно — берётся меньшая оценка: прирост занятой памяти."""
    clock = Clock()
    guard, _d, _k = make_guard([reading(30)], clock, rss=40 * GIB)
    guard.base_used = TOTAL - 80 * GIB  # до вкладок свободно было 80 ГБ: прирост 50 ГБ на 25 вкладок
    guard.step(25)
    assert guard.per_tab == 40 * GIB // 25  # RSS: 1.6 ГБ < прирост 2 ГБ
    clock2 = Clock()
    guard2, _d2, _k2 = make_guard([reading(30)], clock2, rss=100 * GIB)
    guard2.base_used = TOTAL - 80 * GIB
    guard2.step(25)
    assert guard2.per_tab == 50 * GIB // 25  # прирост 2 ГБ < RSS 4 ГБ


def test_guard_off_does_nothing():
    guard = MemoryGuard(down=lambda why: pytest.fail("не должно"), reader=lambda: reading(1), enabled=False)
    assert guard.step(10) is None and not guard.hold() and guard.room_for(100)


def test_heaviest_renderer_only_own_page_processes():
    procs = {
        2: SimpleNamespace(pid=2, ppid=1, rss=500 * 1024 ** 2, args="python -m scraper run"),
        3: SimpleNamespace(pid=3, ppid=2, rss=900 * 1024 ** 2, args="chrome --type=renderer"),
        4: SimpleNamespace(pid=4, ppid=2, rss=2 * GIB, args="chrome --type=renderer --extension-process"),
        5: SimpleNamespace(pid=5, ppid=3, rss=1200 * 1024 ** 2, args="chrome --type=renderer"),
        6: SimpleNamespace(pid=6, ppid=99, rss=5 * GIB, args="chrome --type=renderer"),  # чужой
        7: SimpleNamespace(pid=7, ppid=2, rss=100 * 1024 ** 2, args="chrome --type=renderer"),
    }
    best = mem_guard.heaviest_renderer(1, snap=lambda: procs, args_of=lambda p: p.args)
    assert best == (5, 1200 * 1024 ** 2)
    assert mem_guard.tree_rss(1, snap=lambda: procs) == sum(p.rss for k, p in procs.items() if k != 6)


# --- подбор вкладок со сторожем ---------------------------------------------------------------------


class FakeGuard:
    def __init__(self, *, hold=False, room=10 ** 6, level="ok"):
        self._hold, self.room, self.level = hold, room, level
        self.note = "тесно: свободно 1000 МБ"
        self.per_tab = 2 * GIB

    def hold(self):
        return self._hold

    def room_for(self, n):
        return n <= self.room


def page(i):
    return {"domain": f"s{i % 4}.ru", "load_s": 1.0, "loaded": True, "idle": True, "timeout": False}


def window(ctl, clock):
    for i in range(max(tabs_pace.MIN_WINDOW_PAGES, tabs_pace.PAGES_PER_TAB * ctl.allowed)):
        ctl.feed(page(i))
    clock.t += 30
    return ctl.decide()


def test_force_down_at_once_and_not_below_one():
    clock = Clock()
    ctl = TabController(40, start=20, clock=clock)
    assert ctl.force_down("мало памяти") == "down" and ctl.allowed == 16
    assert "мало памяти" in ctl.note and ctl.reason == "память"
    one = TabController(4, start=1, clock=clock)
    assert one.force_down("мало памяти") is None and one.allowed == 1


def test_ramp_holds_while_guard_says_tight():
    clock = Clock()
    ctl = TabController(40, start=10, clock=clock)
    ctl.guard = FakeGuard(hold=True)
    assert window(ctl, clock) == "hold" and ctl.allowed == 10
    assert "тесно" in ctl.note


def test_ramp_adds_only_what_memory_fits():
    clock = Clock()
    ctl = TabController(40, start=10, clock=clock)
    ctl.guard = FakeGuard(room=1)
    assert window(ctl, clock) == "up" and ctl.allowed == 11
    ctl.guard = FakeGuard(room=0)
    assert window(ctl, clock) == "hold" and "памяти не хватит ещё на одну вкладку" in ctl.note
    assert ctl.allowed == 11


# --- группы процессов ------------------------------------------------------------------------------


def test_unit_names():
    cgroup = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/photo-parser-collect-2026-12-05-ab.service\n"
    assert tab_scopes.own_unit(cgroup) == "photo-parser-collect-2026-12-05-ab.service"
    assert tab_scopes.collect_id("photo-parser-collect-2026-12-05-ab.service", 7) == "2026_12_05_ab"
    assert tab_scopes.collect_id("", 77) == "p77"
    assert tab_scopes.slice_name("x", 1) == "photoparser-x-b2.slice"
    assert tab_scopes.slice_name("x") == "photoparser-x.slice"


def test_wrap_puts_tab_in_its_own_scope_inside_browser_slice():
    scopes = tab_scopes.TabScopes(enabled=True, collect="abc")
    cmd = [sys.executable, "-m", "scraper", "run"]
    wrapped = scopes.wrap(cmd, slot=3, browser=1)
    assert wrapped[:4] == ["systemd-run", "--user", "--scope", "--quiet"]
    assert "--unit=photoparser-abc-b2-tab4-1.scope" in wrapped
    assert "--slice=photoparser-abc-b2.slice" in wrapped
    assert wrapped[-4:] == cmd and wrapped[-5] == "--"
    assert scopes.env({"A": "1"})[tab_scopes.COORDINATOR_ENV] == str(os.getpid())
    off = tab_scopes.TabScopes(enabled=False, collect="abc")
    assert off.wrap(cmd, slot=3, browser=1) == cmd and tab_scopes.COORDINATOR_ENV not in off.env({})


def test_probe_switch_and_failed_systemd_run(monkeypatch):
    monkeypatch.setenv(tab_scopes.ENV_SWITCH, "0")
    assert not tab_scopes.TabScopes(collect="x").enabled
    monkeypatch.delenv(tab_scopes.ENV_SWITCH)
    monkeypatch.setattr(tab_scopes.sys, "platform", "linux")
    monkeypatch.setattr(tab_scopes.shutil, "which", lambda name: "/usr/bin/" + name)
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, "", "Failed to connect to bus: No medium found\n")

    scopes = tab_scopes.TabScopes(collect="x", runner=runner)
    assert not scopes.enabled and "Failed to connect to bus" in scopes.reason
    assert calls[0][:3] == ["systemd-run", "--user", "--scope"]
    ok = tab_scopes.TabScopes(collect="x", runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    assert ok.enabled and "systemd-oomd" in ok.describe()


def test_scopes_switch_off_after_quick_failures():
    clock = Clock()
    lines = []
    scopes = tab_scopes.TabScopes(enabled=True, collect="x", clock=clock)
    for pid in (1, 2):
        scopes.spawned(pid)
        scopes.exited(pid, 1, lines.append)
    scopes.spawned(3)
    scopes.exited(3, 0, lines.append)  # нормальный выход — счёт сначала
    assert scopes.enabled and scopes.quick_fails == 0
    for pid in (4, 5, 6):
        scopes.spawned(pid)
        scopes.exited(pid, 1, lines.append)
    assert not scopes.enabled and lines and "как раньше" in lines[0]
    scopes2 = tab_scopes.TabScopes(enabled=True, collect="x", clock=clock)
    for pid in (7, 8, 9):
        scopes2.spawned(pid)
        clock.t += 60  # упала через минуту — это не systemd-run
        scopes2.exited(pid, 1, lines.append)
    assert scopes2.enabled


def test_bind_without_coordinator_is_as_before(monkeypatch):
    monkeypatch.delenv(tab_scopes.COORDINATOR_ENV, raising=False)
    assert tab_scopes.bind_to_coordinator() is None


# --- признак жизни и объяснение смерти ---------------------------------------------------------------


def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def write_life(folder, **info):
    data = {"pid": dead_pid(), "host": socket.gethostname(), "boot_id": "", "proc_start": None,
            "started": 1764950000.0, "heartbeat": 1764960000.0, "kind": "run",
            "unit": "photo-parser-collect-20261205-184027-e1c9df.service", "cgroup": ""}
    data.update(info)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"collect-{data['pid']}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    return path, data


def test_life_file_lives_while_collect_runs(tmp_path):
    life = collect_life.begin("run", directory=str(tmp_path))
    assert life is not None
    with open(life.path, encoding="utf-8") as fh:
        assert json.load(fh)["pid"] == os.getpid()
    # свой признак (живой процесс) — не «прошлый сбор»
    assert collect_life.check_previous(directory=str(tmp_path), log=lambda _l: None) == []
    life.end()
    assert not os.path.exists(life.path)


def test_silent_death_is_reported_with_journal_reason(dataset, tmp_path):
    path, _data = write_life(str(tmp_path))
    lines = []
    found = collect_life.check_previous(
        directory=str(tmp_path), log=lines.append,
        explain_fn=lambda info: collect_life.Verdict("systemd-oomd, нехватка памяти",
                                                     "systemd-oomd[812]: Killed ... due to memory pressure"))
    assert len(found) == 1
    assert lines[0].startswith("[!] Прошлый сбор убит (systemd-oomd, нехватка памяти)")
    assert "из системного журнала: systemd-oomd[812]" in lines[1]
    assert not os.path.exists(path)  # сообщено один раз


def test_alive_and_foreign_collects_are_left_alone(tmp_path):
    alive_path, _ = write_life(str(tmp_path), pid=os.getppid())
    foreign_path, _ = write_life(str(tmp_path), host="other-host")
    assert collect_life.check_previous(directory=str(tmp_path), log=lambda _l: None,
                                       explain_fn=lambda info: pytest.fail("не должно")) == []
    assert os.path.exists(alive_path) and os.path.exists(foreign_path)


UNIT = "photo-parser-collect-20261205-184027-e1c9df.service"
OOMD = (f"2026-12-05T21:41:15+03:00 vm systemd-oomd[812]: Killed /user.slice/user-1000.slice/user@1000.service/"
        f"app.slice/{UNIT} due to memory pressure for /user.slice/user-1000.slice/user@1000.service being 54.85% "
        "> 50.00% for > 20s with reclaim activity")


def fake_journal(table):
    def journal(args, since, until):
        key = "unit" if "-u" in args else ("oomd" if "-t" in args else ("kernel" if "-k" in args else ""))
        return list(table.get(key, []))
    return journal


def explain(table, *, pid=4242, tail=lambda path, needles: []):
    info = {"pid": pid, "unit": UNIT, "heartbeat": 1764960000.0, "boot_id": ""}
    return collect_life.explain(info, journal=fake_journal(table), tail=tail, files=("/x/syslog",),
                                now=1764990000.0)


def test_explain_oomd_kernel_sigkill_and_unknown():
    oomd = explain({"oomd": [OOMD, "systemd-oomd[812]: Killed /other.service due to memory pressure"]})
    assert oomd.reason == "systemd-oomd, нехватка памяти" and "54.85%" in oomd.evidence and oomd.silent
    kernel = explain({"kernel": ["Out of memory: Killed process 4242 (python3) total-vm:1kB, anon-rss:4.7GB"]})
    assert kernel.reason.startswith("ядро (OOM killer)") and "4242" in kernel.evidence
    other_pid = explain({"kernel": ["Out of memory: Killed process 42421 (chrome)"]})
    assert "не найдена" in other_pid.reason  # чужой процесс — не причина
    killed = explain({"unit": [f"{UNIT}: Main process exited, code=killed, status=9/KILL"]})
    assert killed.reason.startswith("убит сигналом")
    failed = explain({"unit": [f"{UNIT}: Failed with result 'exit-code'."]})
    assert failed.reason == "юнит сбора завершился с ошибкой"
    assert "не найдена" in explain({}).reason


def test_explain_falls_back_to_syslog_without_journal_access():
    lines = [OOMD.replace("2026-12-05T21:41:15+03:00", "Dec  5 21:41:15")]
    verdict = explain({}, tail=lambda path, needles: [l for l in lines if any(n in l for n in needles)])
    assert verdict.reason == "systemd-oomd, нехватка памяти"


def test_explain_reboot_and_dashboard_kill(dataset, monkeypatch):
    monkeypatch.setattr(collect_life, "boot_id", lambda: "new-boot")
    info = {"pid": 1, "unit": UNIT, "heartbeat": 1764960000.0, "boot_id": "old-boot"}
    assert "перезагружался" in collect_life.explain(info, journal=fake_journal({}), tail=lambda p, n: []).reason
    from parser.dashboard.control_api import tasks_dir

    os.makedirs(tasks_dir(), exist_ok=True)
    with open(os.path.join(tasks_dir(), "20261205-184027-e1c9df.stop"), "w", encoding="utf-8") as fh:
        json.dump({"mode": "kill"}, fh)
    info["boot_id"] = "new-boot"
    verdict = collect_life.explain(info, journal=fake_journal({"oomd": [OOMD]}), tail=lambda p, n: [])
    assert verdict.reason.startswith("прерван кнопкой") and not verdict.silent


# --- браузер падает слишком часто ------------------------------------------------------------------


class FakeHost:
    def __init__(self, index):
        self.index = index
        self.path = f"/run/c.b{index + 1}.cdp.json"
        self.page = None
        self.released = False
        self.idle_closed = False
        self._closed = False
        self._recent = [1.0, 2.0]

    def open(self):
        self.page = object()

    def release(self):
        self.released = True
        self.page = None

    def close(self):
        self.page = None


def test_start_per_browser_from_dashboard_split_keeps_auto():
    shards = BrowserShards(FakeHost, start=8, log=lambda _l: None)
    assert shards.auto and shards.per_browser == 8


def test_retired_browser_is_not_reopened_until_cooldown(dataset):
    clock = Clock()
    first = FakeHost(0)
    first.open()
    shards = BrowserShards(FakeHost, first=first, per_browser=2, clock=clock, log=lambda _l: None)
    alive = []
    for slot in range(4):
        assert shards.place(slot, alive)
        alive.append(slot)
    assert shards.counts(alive) == {0: 2, 1: 2}
    shards.retire(1)
    retired = shards.hosts[1]
    assert retired.released and retired.idle_closed and retired._recent == []
    alive = [0, 1]  # вкладки браузера 2 умерли вместе с ним
    assert shards.place(2, alive) == "/run/c.b3.cdp.json"  # не браузер 2 — новый
    clock.t += FAILED_HOST_COOLDOWN + 1
    alive.append(2)
    shards.hosts[2].release()
    shards.hosts[2].idle_closed = True
    assert shards.place(3, [0, 1]) == "/run/c.b2.cdp.json"  # пауза вышла — открыт снова
