"""Вкладки (воркеры) сбора под присмотром координатора (D-101).

Раньше координатор запускал N воркеров один раз и только ждал их. Воркер, упавший ночью
(«database is locked» при старте, пятый за жизнь перезапуск вкладки, убитый процесс), больше не
поднимался — и вкладок становилось меньше, чем просили. Теперь:

* упавший воркер (код не 0 и не «остановлен») поднимается заново с паузой 5…60 с, но не больше
  ``RESPAWN_LIMIT`` раз за ``RESPAWN_WINDOW_SECONDS`` на одно место — сломанное окружение не
  крутится бесконечно;
* воркер, вышедший с 0 («работы нет»), поднимается снова, когда в очереди появилась ссылка, которую
  можно взять (проверка не чаще раза в ``WORK_CHECK_SECONDS``);
* остановка (stop, Ctrl+C, лимит времени, место на диске — код «остановлен») — никого не поднимаем;
* число мест — подбор по скорости загрузки (``tabs_pace.TabController``): воркеры запускаются по
  мере разгона; при сбавлении лишние доделывают страницу и выходят (код «уступила») и
  поднимаются снова, когда место опять разрешено.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

RESPAWN_LIMIT = 6
RESPAWN_WINDOW_SECONDS = 30 * 60
RESPAWN_DELAYS = (5.0, 15.0, 30.0, 60.0)
WORK_CHECK_SECONDS = 20.0
# коды выхода воркера (см. main.py): вкладка/браузер падали чаще лимита — поднять заново;
# подбор сбавил число вкладок — эта уступила место, поднять, когда разрешат снова
EXIT_CRASHED = 5
EXIT_YIELDED = 6


class WorkerPool:
    def __init__(
        self,
        maximum: int,
        spawn: Callable[[int], object],
        *,
        allowed: Optional[Callable[[], int]] = None,
        has_work: Callable[[], bool] = lambda: False,
        deadline: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
        exit_interrupted: int = 4,
    ):
        self.maximum = max(1, int(maximum))
        self.spawn_fn = spawn
        self.allowed_fn = allowed or (lambda: self.maximum)
        self.has_work_fn = has_work
        self.deadline = deadline
        self.clock = clock
        self.log = log
        self.exit_interrupted = exit_interrupted
        self.procs: dict[int, object] = {}
        self.codes: dict[int, int] = {}          # последний код выхода места
        self.respawn_at: dict[int, float] = {}   # упавшее место: когда поднять
        self.history: dict[int, list[float]] = {}
        self.given_up: set[int] = set()
        self.stopped: set[int] = set()           # вышли «остановлен» — не поднимать
        self.idle: set[int] = set()              # вышли с 0 — поднять, когда будет работа
        self.yielded: set[int] = set()           # уступили место — поднять, когда место разрешат
        self.stopping = False
        self.spawning = True                     # False — браузер вкладок уже закрыт
        self._work_checked = -1e18
        self._work = False
        self.respawned = 0

    # --- состояние ---

    def alive(self) -> list[object]:
        return [p for p in self.procs.values() if p.poll() is None]

    def pending(self) -> bool:
        """Ещё есть живые воркеры или упавшие, которых скоро поднимем."""
        return bool(self.procs) or (bool(self.respawn_at) and self._may_spawn())

    def _may_spawn(self) -> bool:
        if self.stopping or not self.spawning or self.stopped:
            return False
        return self.deadline is None or self.clock() < self.deadline

    # --- шаг ---

    def start(self) -> None:
        for slot in range(min(self.maximum, max(1, self.allowed_fn()))):
            self._spawn(slot)

    def _spawn(self, slot: int) -> None:
        self.procs[slot] = self.spawn_fn(slot)
        self.respawn_at.pop(slot, None)
        self.idle.discard(slot)
        self.yielded.discard(slot)

    def poll(self) -> None:
        now = self.clock()
        for slot, proc in list(self.procs.items()):
            code = proc.poll()
            if code is None:
                continue
            del self.procs[slot]
            self.codes[slot] = int(code)
            self._exited(slot, int(code), now)
        if not self._may_spawn():
            return
        limit = min(self.maximum, max(1, self.allowed_fn()))
        for slot in range(limit):
            if slot in self.procs or slot in self.given_up:
                continue
            if slot in self.respawn_at:
                if now >= self.respawn_at[slot]:
                    self.log(f"[*] Вкладка {slot + 1} упала — поднимаю заново")
                    self.respawned += 1
                    self._spawn(slot)
                continue
            if slot in self.yielded:
                self._spawn(slot)  # место снова разрешено (разгон)
                continue
            if slot in self.idle or slot in self.codes:
                if self._work_available(now):
                    self.log(f"[*] В очереди снова есть ссылки — вкладка {slot + 1} снова в работе")
                    self._work = False  # одна вкладка за проверку: следующая — когда снова есть
                    self._spawn(slot)
                continue
            self._spawn(slot)  # место открылось разгоном

    def _exited(self, slot: int, code: int, now: float) -> None:
        if self.stopping:
            return
        if code == 0:
            self.idle.add(slot)
            return
        if code == EXIT_YIELDED:
            self.yielded.add(slot)
            return
        if code == self.exit_interrupted:
            # stop / лимит времени / место на диске / Ctrl+C — общий для всех, не поднимаем
            self.stopped.add(slot)
            return
        recent = [t for t in self.history.get(slot, []) if now - t < RESPAWN_WINDOW_SECONDS]
        if len(recent) >= RESPAWN_LIMIT:
            self.given_up.add(slot)
            self.log(f"[!] Вкладка {slot + 1} падает снова и снова (код {code}, {len(recent)} раз за "
                     f"{RESPAWN_WINDOW_SECONDS // 60} мин) — больше не поднимаю")
            return
        recent.append(now)
        self.history[slot] = recent
        delay = RESPAWN_DELAYS[min(len(recent) - 1, len(RESPAWN_DELAYS) - 1)]
        self.respawn_at[slot] = now + delay
        self.log(f"[!] Вкладка {slot + 1} завершилась с ошибкой (код {code}) — подниму через {int(delay)} с")

    def _work_available(self, now: float) -> bool:
        if now - self._work_checked >= WORK_CHECK_SECONDS:
            self._work_checked = now
            try:
                self._work = bool(self.has_work_fn())
            except Exception:  # noqa: BLE001 — база занята: проверим в следующий раз
                self._work = False
        return self._work

    def final_codes(self) -> list[int]:
        """Коды мест для итога прогона; упавшие и не поднятые — как «ошибка»."""
        mapped = {EXIT_CRASHED: 1, EXIT_YIELDED: 0}
        return [mapped.get(code, code) for _slot, code in sorted(self.codes.items())]
