"""Вкладки сбора — по нескольким браузерам, сколько вкладок на браузер — по замерам (D-126).

Почему: каждая вкладка — свой процесс со своим Playwright, подключённым к браузеру по CDP; такой клиент
получает события *всех* вкладок браузера. 16 вкладок в одном браузере — 16 драйверов, каждый разбирает
трафик всех 16: нагрузка растёт как квадрат числа вкладок в браузере, и упирается не машина (32 ядра,
130 ГБ), а главный процесс браузера и драйверы. Замер владельца (16 вкладок, локальные страницы): один
браузер — 10.5 страниц/с, 4 × 4 — 18.4, 16 × 1 — 31.5.

Как:

* координатор держит несколько общих браузеров (``SharedBrowserHost``) в *одном* Playwright
  (``SharedPlaywright``: два sync_playwright в одном потоке не живут, а запуск второго добивал браузеры
  первого). Первый — с постоянным профилем (как раньше), остальные — с одноразовыми; cookies у всех из базы;
* новая вкладка — в самый свободный открытый браузер, где меньше ``per_browser`` вкладок; таких нет —
  открывается ещё один браузер (закрытый за ненадобностью — снова). Браузер без вкладок закрывается сам;
* ``per_browser`` подбирается: раз в замер (``proc_stats``) смотрим главный процесс каждого браузера и
  драйверы его вкладок. Главный процесс занят ≥ ``MAIN_HOT_CORES`` ядра или драйверы берут ≥
  ``DRIVER_PER_TAB_HOT`` ядра на вкладку два замера подряд — вкладок на браузер меньше (×0.7), лишние
  вкладки переезжают в другие браузеры (по ``MOVE_AT_ONCE`` за раз: доделывают страницу, выходят,
  координатор тут же поднимает их в другом браузере — ``tabs_pace.over_limit`` по списку ``move``).
  Памяти мало, а браузеры давно не горячие — вкладок на браузер больше (меньше браузеров — меньше памяти).
"""

from __future__ import annotations

import math
import time
from collections import Counter
from contextlib import ExitStack
from typing import Any, Callable, Iterable, Optional

PER_BROWSER_START = 8
PER_BROWSER_MIN = 2
PER_BROWSER_MAX = 24
MAIN_HOT_CORES = 0.8          # главный процесс браузера: столько ядер — он не успевает разбирать события
DRIVER_PER_TAB_HOT = 0.25     # драйверы Playwright: столько ядер на вкладку — квадратичная нагрузка
HOT_SAMPLES = 2               # столько замеров подряд — не случайность
SHRINK_FACTOR = 0.7
COOLDOWN_SECONDS = 180.0      # после изменения — столько ждать следующего (вкладки переезжают)
GROW_COOL_SECONDS = 600.0     # памяти мало, а браузеры не горячие столько — больше вкладок на браузер
GROW_STEP = 2
MEM_TIGHT_SHARE = 0.15        # «памяти мало»: свободно меньше этой доли (как подбор вкладок)
MOVE_AT_ONCE = 4              # вкладок переезжает за раз (остальные — на следующих замерах)
# браузер, который падал чаще лимита перезапусков (D-128: его убивали systemd-oomd / ядро при нехватке памяти),
# закрывается, его вкладки переезжают в другие; открыть его снова можно не раньше чем через столько секунд
FAILED_HOST_COOLDOWN = 600.0


class SharedPlaywright:
    """Один Playwright координатора на все браузеры вкладок; запускается при первом браузере."""

    def __init__(self) -> None:
        self._stack: Optional[ExitStack] = None
        self._p: Any = None

    def get(self) -> Any:
        if self._p is None:
            from playwright.sync_api import sync_playwright

            from .browser import _playwright_session, recover_after_interrupted_playwright

            recover_after_interrupted_playwright()
            stack = ExitStack()
            self._p = stack.enter_context(_playwright_session(sync_playwright))
            self._stack = stack
        return self._p

    def close(self) -> None:
        stack, self._stack, self._p = self._stack, None, None
        if stack is not None:
            try:
                stack.close()
            except Exception:  # noqa: BLE001
                pass


def _activity(action: str, where: str, detail: str, level: str = "info") -> None:
    try:
        from .activity import log as activity_log

        activity_log(action, where, detail[:200], level=level)
    except Exception:  # noqa: BLE001 — журнал не мешает сбору
        pass


class BrowserShards:
    """Браузеры сбора вкладками и какая вкладка (место пула) в каком браузере.

    ``make_host(i)`` — новый ``SharedBrowserHost`` для браузера номер ``i`` (0 — первый, с постоянным
    профилем); ``first`` — уже открытый первый браузер. ``per_browser`` задан — подбор выключен."""

    def __init__(self, make_host: Callable[[int], Any], *, first: Any = None, per_browser: Optional[int] = None,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = print,
                 start: Optional[int] = None):
        self.make_host = make_host
        self.auto = per_browser is None
        # ``start`` — с какого числа вкладок на браузер начать подбор (D-128: «браузеров × вкладок» из дашборда —
        # стартовая раскладка, дальше сбор сам решает, сколько браузеров нужно)
        self.per_browser = max(1, int(per_browser or start or PER_BROWSER_START))
        self.clock = clock
        self.log = log
        self.hosts: dict[int, Any] = {}
        if first is not None:
            self.hosts[0] = first
        self.slot_host: dict[int, int] = {}
        self.cooldown: dict[int, float] = {}   # браузер → до какого времени не открывать (падал слишком часто)
        self.move: set[int] = set()
        self.hot: dict[int, int] = {}
        self.changed_at = -1e18
        self.cool_since: Optional[float] = None
        self.note = "" if self.auto else f"вкладок на браузер — {self.per_browser} (задано)"
        self.reason = ""

    # --- браузеры -------------------------------------------------------------------------------

    @staticmethod
    def _usable(host: Any) -> bool:
        return host.page is not None and not host.released and not getattr(host, "_closed", False)

    def open_hosts(self) -> list[int]:
        return [i for i, h in sorted(self.hosts.items()) if self._usable(h)]

    def counts(self, alive_slots: Iterable[int]) -> Counter:
        return Counter(self.slot_host[s] for s in alive_slots if s in self.slot_host)

    def _open(self, index: int) -> bool:
        host = self.hosts.get(index)
        if host is None:
            host = self.hosts[index] = self.make_host(index)
        elif host.released and not getattr(host, "idle_closed", False):
            return False  # остановка или браузер не поднять — не открываем
        try:
            host.open()
        except Exception as exc:  # noqa: BLE001
            self.log(f"[!] Браузер {index + 1} для вкладок не открылся: {type(exc).__name__}: {exc}")
            try:
                host.close()
            except Exception:  # noqa: BLE001
                pass
            return False
        host.released = host.idle_closed = False
        if index:
            self.log(f"[*] Открыл браузер {index + 1} для вкладок (в каждом — до {self.per_browser})")
        return True

    def place(self, slot: int, alive_slots: Iterable[int]) -> Optional[str]:
        """Браузер для вкладки ``slot`` (она сейчас запустится) → путь к адресу его отладочного порта;
        ни один браузер не открыть — None (вкладка подождёт)."""
        others = [s for s in alive_slots if s != slot]
        counts = self.counts(others)
        self.move.discard(slot)
        usable = self.open_hosts()
        room = [i for i in usable if counts.get(i, 0) < self.per_browser]
        if room:
            index = min(room, key=lambda i: (counts.get(i, 0), i))
        else:
            now = self.clock()
            reopen = [i for i, h in sorted(self.hosts.items())
                      if i not in usable and (h.page is None or getattr(h, "idle_closed", False))
                      and self.cooldown.get(i, -1e18) <= now]
            index = reopen[0] if reopen else (max(self.hosts) + 1 if self.hosts else 0)
            self.cooldown.pop(index, None)
            if not self._open(index):
                if not usable:
                    return None
                index = min(usable, key=lambda i: (counts.get(i, 0), i))  # лучше тесно, чем без вкладки
        self.slot_host[slot] = index
        return self.hosts[index].path

    def retire(self, index: int) -> None:
        """Браузер падал чаще лимита перезапусков (D-128): закрыть, вкладки переедут в другие браузеры; открыть
        снова — не раньше чем через FAILED_HOST_COOLDOWN (новым браузером с тем же номером)."""
        host = self.hosts.get(index)
        if host is None:
            return
        try:
            host.release()
        except Exception:  # noqa: BLE001
            pass
        host.idle_closed = True
        if hasattr(host, "_recent"):
            host._recent = []  # noqa: SLF001 — после паузы — новый счёт перезапусков
        self.cooldown[index] = self.clock() + FAILED_HOST_COOLDOWN
        _activity("tabs_browsers", f"браузер {index + 1}", "падал слишком часто — закрыт, вкладки переедут в другие",
                  level="warn")

    def profiles(self) -> dict[str, str]:
        return {str(i): getattr(h, "user_data_dir_used", "") for i, h in self.hosts.items() if self._usable(h)}

    def release_all(self) -> None:
        for host in self.hosts.values():
            try:
                host.release()
            except Exception:  # noqa: BLE001
                pass

    def close_all(self) -> None:
        for host in self.hosts.values():
            try:
                host.close()
            except Exception:  # noqa: BLE001
                pass

    # --- сколько вкладок на браузер -------------------------------------------------------------

    def _plan_moves(self, alive_slots: Iterable[int]) -> None:
        """Браузеры, где вкладок больше ``per_browser``: лишние — переезжают (не больше MOVE_AT_ONCE разом)."""
        alive = list(alive_slots)
        self.move &= set(alive)
        counts = self.counts(alive)
        budget = MOVE_AT_ONCE - len(self.move)
        for index in sorted(counts, key=lambda i: -counts[i]):
            extra = counts[index] - self.per_browser
            if extra <= 0 or budget <= 0:
                continue
            mine = sorted((s for s in alive if self.slot_host.get(s) == index and s not in self.move), reverse=True)
            for slot in mine[:min(extra, budget)]:
                self.move.add(slot)
                budget -= 1

    def adapt(self, sample: Any, machine: Optional[dict], alive_slots: Iterable[int]) -> Optional[str]:
        """Замер процессов (``proc_stats.Sample``) → поменять число вкладок на браузер? → строка для вывода."""
        alive = list(alive_slots)
        message = None
        if self.auto and sample is not None:
            now = self.clock()
            hot_hosts = []
            for index in self.open_hosts():
                info = sample.hosts.get(str(index)) or {}
                tabs = int(info.get("tabs") or 0)
                per_tab = float(info.get("drivers_cpu") or 0.0) / tabs if tabs else 0.0
                main = float(info.get("main_cpu") or 0.0)
                if tabs >= 2 and (main >= MAIN_HOT_CORES or per_tab >= DRIVER_PER_TAB_HOT):
                    self.hot[index] = self.hot.get(index, 0) + 1
                else:
                    self.hot[index] = 0
                if self.hot[index] >= HOT_SAMPLES:
                    hot_hosts.append((index, tabs, main, per_tab))
            if hot_hosts:
                self.cool_since = None
            elif self.cool_since is None:
                self.cool_since = now
            if hot_hosts and self.per_browser > PER_BROWSER_MIN and now - self.changed_at >= COOLDOWN_SECONDS:
                index, tabs, main, per_tab = max(hot_hosts, key=lambda h: h[1])
                before = self.per_browser
                self.per_browser = max(PER_BROWSER_MIN, min(before - 1, int(math.floor(tabs * SHRINK_FACTOR))))
                self.changed_at = now
                self.hot = {}
                why = (f"главный процесс браузера {index + 1} занят на {main:.1f} ядра" if main >= MAIN_HOT_CORES
                       else f"драйверы вкладок браузера {index + 1} берут {per_tab:.2f} ядра на вкладку")
                self.reason = "браузер"
                self.note = f"вкладок на браузер {before} → {self.per_browser}: {why}"
                message = self.note
            elif (not hot_hosts and machine and self.per_browser < PER_BROWSER_MAX
                  and now - self.changed_at >= COOLDOWN_SECONDS and self.cool_since is not None
                  and now - self.cool_since >= GROW_COOL_SECONDS and _mem_tight(machine)):
                before = self.per_browser
                self.per_browser = min(PER_BROWSER_MAX, before + GROW_STEP)
                self.changed_at = now
                self.reason = "память"
                self.note = f"вкладок на браузер {before} → {self.per_browser}: мало свободной памяти, браузеры не перегружены"
                message = self.note
        self._plan_moves(alive)
        if message:
            _activity("tabs_browsers", f"по {self.per_browser}", message)
        return message

    def state(self, alive_slots: Iterable[int]) -> dict:
        counts = self.counts(alive_slots)
        return {"browsers": len(self.open_hosts()), "per_browser": self.per_browser, "per_browser_auto": self.auto,
                "browser_tabs": {str(i + 1): counts.get(i, 0) for i in self.open_hosts()},
                "move": sorted(self.move), "browsers_note": self.note}


def _mem_tight(machine: dict) -> bool:
    avail, total = machine.get("mem_available"), machine.get("mem_total")
    return avail is not None and bool(total) and float(avail) < MEM_TIGHT_SHARE * float(total)
