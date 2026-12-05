"""Кто сколько процессора и памяти берёт во время сбора вкладками (D-126) — только стандартная библиотека.

Linux — ``/proc`` (одно чтение ``stat`` на процесс, ``cmdline`` — только у браузеров); macOS и прочие — один
вызов ``ps``. Процессор — разница процессорного времени между двумя замерами, в ядрах (1.0 — одно ядро
занято целиком). Нужно, чтобы видеть, где потолок вкладок: сам браузер (его главный процесс принимает
события всех вкладок), драйверы Playwright (у каждой вкладки свой, и он разбирает события *всех* вкладок
своего браузера — нагрузка растёт как квадрат числа вкладок в браузере), сами вкладки, фоновый анализ.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Proc:
    pid: int
    ppid: int
    name: str
    cpu_s: float              # процессорное время с запуска, с
    rss: int = 0              # байт
    nice: int = 0
    args: Optional[str] = None  # командная строка (читается лениво на Linux)


def _clock_ticks() -> int:
    try:
        return int(os.sysconf("SC_CLK_TCK"))
    except (ValueError, OSError, AttributeError):
        return 100


def _page_size() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 4096


def _linux_snapshot() -> dict[int, Proc]:
    hz, page = _clock_ticks(), _page_size()
    out: dict[int, Proc] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as fh:
                raw = fh.read().decode("latin-1")
        except OSError:
            continue
        left, right = raw.find("("), raw.rfind(")")
        if left < 0 or right < 0:
            continue
        fields = raw[right + 2:].split()
        try:
            out[int(name)] = Proc(pid=int(name), ppid=int(fields[1]), name=raw[left + 1:right],
                                  cpu_s=(int(fields[11]) + int(fields[12])) / hz, rss=int(fields[21]) * page,
                                  nice=int(fields[16]))
        except (IndexError, ValueError):
            continue
    return out


def _linux_args(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            return fh.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        return ""


def _ps_time(text: str) -> float:
    """``[[дд-]чч:]мм:сс[.доли]`` → секунды."""
    days = 0
    if "-" in text:
        head, text = text.split("-", 1)
        days = int(head or 0)
    parts = [float(p) for p in text.split(":")]
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + part
    return days * 86400 + seconds


def _ps_snapshot() -> dict[int, Proc]:
    try:
        text = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,nice=,rss=,time=,args="],
                              capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001 — нет ps: замера не будет
        return {}
    out: dict[int, Proc] = {}
    for line in text.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
            nice = int(parts[2]) if parts[2].lstrip("-").isdigit() else 0
            args = parts[5]
            out[pid] = Proc(pid=pid, ppid=ppid, name=os.path.basename(args.split(" ", 1)[0]),
                            cpu_s=_ps_time(parts[4]), rss=int(parts[3]) * 1024, nice=nice, args=args)
        except ValueError:
            continue
    return out


def snapshot() -> dict[int, Proc]:
    return _linux_snapshot() if sys.platform.startswith("linux") and os.path.isdir("/proc") else _ps_snapshot()


def args_of(proc: Proc) -> str:
    if proc.args is None:
        proc.args = _linux_args(proc.pid)
    return proc.args


def _is_driver(proc: Proc) -> bool:
    """Драйвер Playwright: ``node … cli.js run-driver`` (имя процесса — node)."""
    return proc.name in ("node", "node.exe") or proc.name.startswith("node")


def _is_browser_main(proc: Proc) -> bool:
    """Главный процесс Chromium: в командной строке свой ``--user-data-dir`` и нет ``--type=`` (у дочерних есть)."""
    if proc.name.startswith("node") or proc.name.lower().startswith("python"):
        return False
    text = args_of(proc)
    return "--user-data-dir=" in text and "--type=" not in text and "chrom" in text.lower()


@dataclass
class Sample:
    """Один замер: ядра и память по группам; ``hosts`` — по браузерам (ключ — каталог профиля)."""

    seconds: float = 0.0
    hosts: dict[str, dict] = field(default_factory=dict)
    browsers_cpu: float = 0.0
    browsers_rss: int = 0
    drivers_cpu: float = 0.0
    tabs_cpu: float = 0.0          # сами процессы вкладок (Python)
    coordinator_cpu: float = 0.0
    nice_cpu: float = 0.0          # процессы с пониженным приоритетом (фоновый анализ)

    def as_dict(self) -> dict:
        return {"browsers_cpu": round(self.browsers_cpu, 2), "browsers_rss_mb": self.browsers_rss // (1024 * 1024),
                "drivers_cpu": round(self.drivers_cpu, 2), "tabs_cpu": round(self.tabs_cpu, 2),
                "coordinator_cpu": round(self.coordinator_cpu, 2), "nice_cpu": round(self.nice_cpu, 2)}


class ProcessSampler:
    """Разница между замерами → ядра. ``sample(workers, profiles)``: ``workers`` — pid вкладки → ключ её
    браузера; ``profiles`` — ключ браузера → каталог профиля (по ``--user-data-dir`` находится его главный
    процесс). Первый вызов — только запоминает (разницы ещё нет)."""

    def __init__(self, *, root: Optional[int] = None, clock=time.monotonic, snap=snapshot):
        self.root = os.getpid() if root is None else root
        self.clock = clock
        self.snap = snap
        self._prev: Optional[dict[int, float]] = None
        self._prev_at = 0.0
        self._mains: dict[str, int] = {}

    def sample(self, workers: dict[int, str], profiles: dict[str, str]) -> Optional[Sample]:
        procs = self.snap()
        now = self.clock()
        prev, prev_at = self._prev, self._prev_at
        self._prev = {pid: p.cpu_s for pid, p in procs.items()}
        self._prev_at = now
        if prev is None or now <= prev_at:
            return None
        span = now - prev_at

        def cores(pid: int) -> float:
            p = procs.get(pid)
            if p is None:
                return 0.0
            return max(0.0, p.cpu_s - prev.get(pid, p.cpu_s)) / span

        children: dict[int, list[int]] = {}
        for p in procs.values():
            children.setdefault(p.ppid, []).append(p.pid)

        def tree(pid: int) -> list[int]:
            out, stack = [], [pid]
            while stack:
                cur = stack.pop()
                out.append(cur)
                stack.extend(children.get(cur, ()))
            return out

        out = Sample(seconds=span)
        mine = set(tree(self.root))
        main_of_dir: dict[str, int] = {}
        for pid in mine:
            p = procs.get(pid)
            if p is not None and _is_browser_main(p):
                text = args_of(p)
                for key, folder in profiles.items():
                    if folder and f"--user-data-dir={folder}" in text:
                        main_of_dir[key] = pid
        counted: set[int] = set()
        for key in profiles:
            main = main_of_dir.get(key)
            info = {"main_cpu": 0.0, "cpu": 0.0, "rss_mb": 0, "drivers_cpu": 0.0, "tabs": 0, "renderers": 0}
            if main is not None:
                members = tree(main)
                counted.update(members)
                info["main_cpu"] = round(cores(main), 2)
                info["cpu"] = round(sum(cores(pid) for pid in members), 2)
                rss = sum(procs[pid].rss for pid in members if pid in procs)
                info["rss_mb"] = rss // (1024 * 1024)
                info["renderers"] = sum(1 for pid in members if pid in procs and "--type=renderer" in args_of(procs[pid]))
                out.browsers_cpu += info["cpu"]
                out.browsers_rss += rss
                driver = procs[main].ppid  # браузер запущен драйвером Playwright координатора
                if driver in procs and _is_driver(procs[driver]):
                    info["drivers_cpu"] += cores(driver)
                    counted.add(driver)
            out.hosts[key] = info
        for pid, key in workers.items():
            if pid not in procs:
                continue
            out.tabs_cpu += cores(pid)
            counted.add(pid)
            info = out.hosts.setdefault(key, {"main_cpu": 0.0, "cpu": 0.0, "rss_mb": 0, "drivers_cpu": 0.0,
                                              "tabs": 0, "renderers": 0})
            info["tabs"] += 1
            for child in tree(pid)[1:]:
                if child in procs and _is_driver(procs[child]) and child not in counted:
                    info["drivers_cpu"] += cores(child)
                    counted.add(child)
        for info in out.hosts.values():
            info["drivers_cpu"] = round(info["drivers_cpu"], 2)
            out.drivers_cpu += info["drivers_cpu"]
        out.coordinator_cpu = cores(self.root)
        out.nice_cpu = sum(cores(p.pid) for p in procs.values() if p.nice > 0 and p.pid not in mine)
        return out


def pressure(kind: str = "cpu") -> Optional[float]:
    """Linux PSI: доля времени за 10 с, когда хоть одна задача ждала ``kind`` (cpu / memory / io); нет — None."""
    try:
        with open(f"/proc/pressure/{kind}", encoding="ascii") as fh:
            first = fh.readline()
    except OSError:
        return None
    for part in first.split():
        if part.startswith("avg10="):
            try:
                return round(float(part[6:]) / 100.0, 3)
            except ValueError:
                return None
    return None


def open_files(pid: int) -> Optional[tuple[int, int]]:
    """Linux: (открыто файлов, мягкий лимит) у процесса ``pid``; не узнать — None."""
    try:
        count = len(os.listdir(f"/proc/{pid}/fd"))
        with open(f"/proc/{pid}/limits", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("Max open files"):
                    soft = line.split()[3]
                    return count, (int(soft) if soft.isdigit() else 0)
    except OSError:
        return None
    return None


def raise_open_files_limit(want: int = 65536) -> Optional[tuple[int, int]]:
    """Поднять мягкий лимит открытых файлов до жёсткого (не выше ``want``) — без sudo; браузеры с сотней
    вкладок упираются в 1024 по умолчанию. Наследуют дочерние процессы. → (было, стало) или None."""
    try:
        import resource
    except ImportError:
        return None
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = want if hard == resource.RLIM_INFINITY else min(want, hard)
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            return soft, target
    except (ValueError, OSError):
        return None
    return None

