"""Сторож памяти координатора вкладок (D-128): не довести машину до OOM.

5 декабря на сервере (130 ГБ, 48 вкладок) память кончилась: ядро 9 раз убивало процессы страниц
Chromium (по 0,6–4,7 ГБ), а потом systemd-oomd (давление памяти 55 % > 50 % дольше 20 с) убил весь
сбор. Подбор числа вкладок (``tabs_pace``) смотрит на память раз в окно и сбавляет мягко: лишние вкладки
доделывают страницу, а бесконечная лента «доделывается» долго. Сторож смотрит каждые ``SAMPLE_SECONDS``:

* «тесно» — свободной памяти меньше ``TIGHT`` или давление памяти (PSI full) растёт: подбор не добавляет
  вкладок (``TabController.guard_hold``);
* «много» — свободно меньше ``HIGH`` или давление высокое: число вкладок сразу ×``DOWN_FACTOR``, не
  дожидаясь окна подбора (не чаще раза в ``DOWN_EVERY_SECONDS``);
* «на грани» — свободно меньше ``CRITICAL`` или давление ``PSI_CRITICAL`` два замера подряд: закрыть самую
  тяжёлую страницу — SIGKILL её процессу (renderer Chromium), как сделало бы ядро, но раньше и только
  своей. Вкладка повторит страницу, уже скачанные фото не перечитываются (D-128); не чаще раза в
  ``KILL_EVERY_SECONDS``.

Давление памяти — то, на что смотрит systemd-oomd: ``memory.pressure`` службы пользователя (user@UID.service)
и общее ``/proc/pressure/memory``, строка ``full``, среднее за 10 с. Только Linux: на Mac MemAvailable нет,
и закрывать страницы по приблизительной оценке нельзя.
"""

from __future__ import annotations

import os
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

GIB = 1024 ** 3
SAMPLE_SECONDS = 2.0
# пороги свободной памяти: больше из «байт» и «доли от всей памяти»
TIGHT_BYTES, TIGHT_SHARE = 4 * GIB, 0.15
HIGH_BYTES, HIGH_SHARE = 3 * GIB, 0.08
CRITICAL_BYTES, CRITICAL_SHARE = 2 * GIB, 0.04
# давление памяти (PSI full avg10, доля 0…1): systemd-oomd на сервере убивает при 50 % дольше 20 с
PSI_TIGHT = 0.05
PSI_HIGH = 0.15
PSI_CRITICAL = 0.30
CRITICAL_SAMPLES = 2
DOWN_FACTOR = 0.8
DOWN_EVERY_SECONDS = 20.0
KILL_EVERY_SECONDS = 10.0
# процесс страницы меньше этого не трогаем: мелкий ничего не освободит
KILL_MIN_RSS = 300 * 1024 * 1024
# память на одну вкладку (браузер + драйвер + процесс вкладки) — пересчёт не чаще
PER_TAB_SECONDS = 30.0

LEVELS = ("ok", "tight", "high", "critical")


@dataclass
class Reading:
    available: Optional[int] = None    # MemAvailable, байт
    total: Optional[int] = None
    psi_full: Optional[float] = None   # max(общее, службы пользователя), 0…1
    psi_some: Optional[float] = None
    at: float = field(default_factory=time.monotonic)

    def free_mb(self) -> Optional[int]:
        return None if self.available is None else int(self.available // (1024 * 1024))


def _threshold(total: Optional[int], floor: int, share: float) -> int:
    return int(max(floor, share * float(total))) if total else floor


def level_of(reading: Reading) -> str:
    """Уровень по одному замеру: ok / tight / high / critical."""
    avail, total, psi = reading.available, reading.total, reading.psi_full
    if avail is None and psi is None:
        return "ok"

    def short(floor: int, share: float) -> bool:
        return avail is not None and avail < _threshold(total, floor, share)

    if short(CRITICAL_BYTES, CRITICAL_SHARE) or (psi is not None and psi >= PSI_CRITICAL):
        return "critical"
    if short(HIGH_BYTES, HIGH_SHARE) or (psi is not None and psi >= PSI_HIGH):
        return "high"
    if short(TIGHT_BYTES, TIGHT_SHARE) or (psi is not None and psi >= PSI_TIGHT):
        return "tight"
    return "ok"


# --- чтение (Linux) ------------------------------------------------------------------------------


def _meminfo() -> tuple[Optional[int], Optional[int]]:
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            info = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in fh if ":" in line}
    except (OSError, ValueError, IndexError):
        return None, None
    return info.get("MemAvailable"), info.get("MemTotal")


def _psi_line(path: str, kind: str) -> Optional[float]:
    try:
        with open(path, encoding="ascii") as fh:
            for line in fh:
                if not line.startswith(kind + " "):
                    continue
                for part in line.split():
                    if part.startswith("avg10="):
                        return round(float(part[6:]) / 100.0, 4)
    except (OSError, ValueError):
        return None
    return None


def user_service_cgroup(text: Optional[str] = None) -> Optional[str]:
    """Каталог cgroup службы пользователя (``…/user@1000.service``), за которой следит systemd-oomd; нет — None."""
    if text is None:
        try:
            with open("/proc/self/cgroup", encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            return None
    for line in text.splitlines():
        if not line.startswith("0::"):
            continue
        parts = [p for p in line[3:].split("/") if p]
        for i, part in enumerate(parts):
            if part.startswith("user@") and part.endswith(".service"):
                return "/sys/fs/cgroup/" + "/".join(parts[: i + 1])
    return None


def read_linux(service_dir: Optional[str] = None) -> Reading:
    avail, total = _meminfo()
    full = [v for v in (_psi_line("/proc/pressure/memory", "full"),
                        _psi_line(os.path.join(service_dir, "memory.pressure"), "full") if service_dir else None)
            if v is not None]
    some = _psi_line("/proc/pressure/memory", "some")
    return Reading(available=avail, total=total, psi_full=max(full) if full else None, psi_some=some)


def supported() -> bool:
    return sys.platform.startswith("linux") and os.path.isfile("/proc/meminfo")


# --- самый тяжёлый процесс страницы ----------------------------------------------------------------


def heaviest_renderer(root: int, *, snap: Optional[Callable[[], dict]] = None,
                      args_of: Optional[Callable[[Any], str]] = None) -> Optional[tuple[int, int]]:
    """(pid, rss) самого большого процесса страницы Chromium среди потомков ``root``; нет — None."""
    from . import proc_stats

    procs = (snap or proc_stats.snapshot)()
    read_args = args_of or proc_stats.args_of
    children: dict[int, list[int]] = {}
    for p in procs.values():
        children.setdefault(p.ppid, []).append(p.pid)
    best: Optional[tuple[int, int]] = None
    stack = list(children.get(root, ()))
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, ()))
        proc = procs.get(pid)
        if proc is None or proc.rss < KILL_MIN_RSS:
            continue
        if "--type=renderer" not in read_args(proc) or "--extension-process" in read_args(proc):
            continue
        if best is None or proc.rss > best[1]:
            best = (pid, int(proc.rss))
    return best


def tree_rss(root: int, *, snap: Optional[Callable[[], dict]] = None) -> int:
    """Память всех потомков ``root`` (браузеры, драйверы, вкладки), байт — для оценки «на вкладку»."""
    from . import proc_stats

    procs = (snap or proc_stats.snapshot)()
    children: dict[int, list[int]] = {}
    for p in procs.values():
        children.setdefault(p.ppid, []).append(p.pid)
    total, stack, seen = 0, list(children.get(root, ())), set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, ()))
        if pid in procs:
            total += int(procs[pid].rss)
    return total


# --- сторож ----------------------------------------------------------------------------------------


class MemoryGuard:
    """Замер раз в ``SAMPLE_SECONDS`` → уровень → действие.

    ``step(alive_tabs)`` вызывает координатор; ``down(why)`` — сразу сбавить вкладки (TabController.force_down),
    ``kill(pid)`` — закрыть страницу. ``reader``/``clock``/``heaviest`` — для проверки без Linux."""

    def __init__(self, *, down: Callable[[str], Any], log: Callable[[str], None] = print,
                 reader: Optional[Callable[[], Reading]] = None, clock: Callable[[], float] = time.monotonic,
                 heaviest: Optional[Callable[[], Optional[tuple[int, int]]]] = None,
                 kill: Optional[Callable[[int], bool]] = None, rss_of_tabs: Optional[Callable[[], int]] = None,
                 root: Optional[int] = None, enabled: Optional[bool] = None):
        self.root = os.getpid() if root is None else root
        self.enabled = supported() if enabled is None else enabled
        service = user_service_cgroup() if self.enabled and reader is None else None
        self.reader = reader or (lambda: read_linux(service))
        self.clock = clock
        self.down_fn = down
        self.log = log
        self.heaviest = heaviest or (lambda: heaviest_renderer(self.root))
        self.kill_fn = kill or _sigkill
        self.rss_of_tabs = rss_of_tabs or (lambda: tree_rss(self.root))
        self.level = "ok"
        self.last: Optional[Reading] = None
        self.critical_streak = 0
        self.sampled_at = -1e18
        self.down_at = -1e18
        self.kill_at = -1e18
        self.per_tab_at = -1e18
        self.per_tab: Optional[int] = None
        # занято памяти до вкладок (MemTotal − MemAvailable): прирост / вкладки — вторая оценка «на вкладку»
        self.base_used: Optional[int] = None
        if self.enabled and reader is None:
            try:
                self.base_used = _used(self.reader())
            except Exception:  # noqa: BLE001
                self.base_used = None
        self.kills = 0
        self.downs = 0
        self.note = ""

    def _describe(self, reading: Reading) -> str:
        parts = []
        if reading.available is not None:
            parts.append(f"свободно {reading.free_mb()} МБ")
            if reading.total:
                parts[-1] += f" из {int(reading.total // (1024 * 1024))}"
        if reading.psi_full is not None:
            parts.append(f"давление памяти {reading.psi_full * 100:.0f} %")
        return ", ".join(parts) or "память"

    def step(self, alive_tabs: int) -> Optional[str]:
        """Раз в SAMPLE_SECONDS: замер и действие. Вернёт строку для вывода (что сделано) или None."""
        if not self.enabled:
            return None
        now = self.clock()
        if now - self.sampled_at < SAMPLE_SECONDS:
            return None
        self.sampled_at = now
        try:
            reading = self.reader()
        except Exception:  # noqa: BLE001 — /proc недоступен: сторож молчит
            return None
        self.last = reading
        level = level_of(reading)
        self.level = level
        self.critical_streak = self.critical_streak + 1 if level == "critical" else 0
        if alive_tabs and now - self.per_tab_at >= PER_TAB_SECONDS:
            self.per_tab_at = now
            self.per_tab = self._per_tab(reading, alive_tabs)
        message = None
        what = self._describe(reading)
        if level == "critical" and self.critical_streak >= CRITICAL_SAMPLES and now - self.kill_at >= KILL_EVERY_SECONDS:
            target = None
            try:
                target = self.heaviest()
            except Exception:  # noqa: BLE001
                target = None
            if target is not None and self.kill_fn(target[0]):
                self.kill_at = now
                self.kills += 1
                message = (f"память на грани ({what}) — закрыл самую тяжёлую страницу (процесс {target[0]}, "
                           f"{target[1] // (1024 * 1024)} МБ): вкладка повторит её, уже скачанные фото не перечитываются")
                _activity("tabs_memory", "kill", message, level="warn")
        if level in ("high", "critical") and alive_tabs > 1 and now - self.down_at >= DOWN_EVERY_SECONDS:
            self.down_at = now
            self.downs += 1
            result = self.down_fn(f"мало памяти ({what})")
            if result:
                text = f"мало памяти ({what}) — вкладок сразу меньше, не дожидаясь окна подбора"
                message = f"{message}; {text}" if message else text
                _activity("tabs_memory", "down", text, level="warn")
        self.note = {"ok": "", "tight": f"тесно: {what} — новых вкладок не добавляю",
                     "high": f"мало: {what}", "critical": f"на грани: {what}"}[level]
        return message

    def _per_tab(self, reading: Reading, alive_tabs: int) -> Optional[int]:
        """Память на вкладку: меньшая из «сумма RSS потомков / вкладки» (общая память Chromium в сумме
        считается многократно — завышено) и «прирост занятой памяти с начала сбора / вкладки»."""
        estimates = []
        try:
            estimates.append(int(self.rss_of_tabs() / max(1, alive_tabs)))
        except Exception:  # noqa: BLE001
            pass
        used = _used(reading)
        if used is not None and self.base_used is not None and used > self.base_used:
            estimates.append(int((used - self.base_used) / max(1, alive_tabs)))
        estimates = [e for e in estimates if e > 0]
        return min(estimates) if estimates else None

    def hold(self) -> bool:
        """Подбору: не добавлять вкладок (тесно и хуже)."""
        return self.enabled and self.level != "ok"

    def room_for(self, more_tabs: int) -> bool:
        """Хватит ли памяти ещё на ``more_tabs`` вкладок (по средней памяти вкладки) — подбор не разгоняется
        выше того, что машина вместит; не знаем — да."""
        reading = self.last
        if not self.enabled or reading is None or reading.available is None or not self.per_tab or more_tabs <= 0:
            return True
        reserve = _threshold(reading.total, TIGHT_BYTES, TIGHT_SHARE)
        return reading.available - more_tabs * self.per_tab >= reserve

    def state(self) -> dict:
        reading = self.last or Reading()
        return {"mem_level": self.level, "mem_free_mb": reading.free_mb(),
                "mem_psi_full": reading.psi_full, "mem_per_tab_mb": (None if not self.per_tab
                                                                     else int(self.per_tab // (1024 * 1024))),
                "mem_kills": self.kills, "mem_downs": self.downs, "mem_note": self.note}


def _used(reading: Reading) -> Optional[int]:
    if reading.available is None or not reading.total:
        return None
    return int(reading.total - reading.available)


def _sigkill(pid: int) -> bool:
    try:
        os.kill(int(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    return True


def _activity(action: str, where: str, detail: str, level: str = "info") -> None:
    try:
        from .activity import log as activity_log

        activity_log(action, where, detail[:200], level=level)
    except Exception:  # noqa: BLE001 — журнал не мешает сбору
        pass
