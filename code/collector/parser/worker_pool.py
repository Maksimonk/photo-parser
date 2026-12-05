"""Вкладки (воркеры) сбора под присмотром координатора (D-101).

Раньше координатор запускал N воркеров один раз и только ждал их. Воркер, упавший ночью
(«database is locked» при старте, пятый за жизнь перезапуск вкладки, убитый процесс), больше не
поднимался — и вкладок становилось меньше, чем просили. Теперь:

* упавший воркер (код не 0 и не «остановлен») поднимается заново с паузой 5…60 с, но не больше
  ``RESPAWN_LIMIT`` раз за ``RESPAWN_WINDOW_SECONDS`` на одно место — сломанное окружение не
  крутится бесконечно;
* воркер, вышедший с 0 («работы нет»), поднимается снова, когда в очереди появилась ссылка, которую
  можно взять (проверка не чаще раза в ``WORK_CHECK_SECONDS``);
* остановка (stop, Ctrl+C, лимит времени) — никого не поднимаем; вкладка вышла «остановлен» или
  «свой лимит страниц/фото» — не поднимаем только её место; место, падавшее слишком часто, ждёт
  окно и пробует снова;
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
# работа появилась — поднять сразу до стольких вкладок (раньше — одну за проверку раз в 20 с, D-126);
# проверка, вернувшая число сайтов, где можно взять страницу, — не больше их
WORK_BURST = 8
# коды выхода воркера (см. main.py): вкладка/браузер падали чаще лимита — поднять заново;
# подбор сбавил число вкладок — эта уступила место, поднять, когда разрешат снова
EXIT_CRASHED = 5
EXIT_YIELDED = 6
# вкладка дошла до своего --max-pages / --max-images — место закончено, не поднимать
EXIT_LIMIT = 7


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
        ready: Optional[Callable[[], bool]] = None,
        place: Optional[Callable[[int], bool]] = None,
        on_exit: Optional[Callable[[int, object, int], None]] = None,
    ):
        self.maximum = max(1, int(maximum))
        self.spawn_fn = spawn
        self.allowed_fn = allowed or (lambda: self.maximum)
        self.has_work_fn = has_work
        self.deadline = deadline
        self.clock = clock
        self.log = log
        self.exit_interrupted = exit_interrupted
        self.ready_fn = ready  # перед запуском: всё ли готово (общий браузер открыт); False — позже
        self.place_fn = place  # перед запуском места: выбрать ему браузер (D-126); False — позже
        self.on_exit_fn = on_exit  # вкладка вышла (место, процесс, код) — группы процессов (D-128)
        self.procs: dict[int, object] = {}
        self.codes: dict[int, int] = {}          # последний код выхода места
        self.respawn_at: dict[int, float] = {}   # упавшее место: когда поднять
        self.history: dict[int, list[float]] = {}
        self.given_up: dict[int, float] = {}     # место падало слишком часто: с какого времени не поднимаем
        self.stopped: set[int] = set()           # вышли «остановлен» / «лимит» — это место не поднимать
        self.idle: set[int] = set()              # вышли с 0 — поднять, когда будет работа
        self.yielded: set[int] = set()           # уступили место — поднять, когда место разрешат
        self.stopping = False
        self.spawning = True                     # False — браузер вкладок уже закрыт
        self._work_checked = -1e18
        self._work = 0  # сколько ещё вкладок поднять по последней проверке работы
        self.respawned = 0

    # --- состояние ---

    def alive(self) -> list[object]:
        return [p for p in self.procs.values() if p.poll() is None]

    def _limit(self) -> int:
        return min(self.maximum, max(1, self.allowed_fn()))

    def pending(self) -> bool:
        """Ещё есть живые воркеры или упавшие (в пределах разрешённых мест), которых скоро поднимем."""
        if self.procs:
            return True
        limit = self._limit()
        return self._may_spawn() and any(slot < limit for slot in self.respawn_at)

    def _may_spawn(self) -> bool:
        # остановка одной вкладки (код «остановлен») не запрещает поднимать другие: общая остановка
        # приходит через ``stopping`` (сигнал, stop-файл) и ``deadline``
        if self.stopping or not self.spawning:
            return False
        return self.deadline is None or self.clock() < self.deadline

    # --- шаг ---

    def start(self) -> None:
        for slot in range(min(self.maximum, max(1, self.allowed_fn()))):
            self._spawn(slot)

    def _spawn(self, slot: int) -> bool:
        if self.stopping:
            return False
        if self.ready_fn is not None and not self.ready_fn():
            return False  # место остаётся в своём списке — попробуем на следующем шаге
        if self.place_fn is not None and not self.place_fn(slot):
            return False
        proc = self.spawn_fn(slot)
        self.procs[slot] = proc
        self.respawn_at.pop(slot, None)
        self.idle.discard(slot)
        self.yielded.discard(slot)
        if self.stopping:  # сигнал пришёл, пока процесс запускался — передать и ему
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
        return True

    def poll(self) -> None:
        now = self.clock()
        for slot, proc in list(self.procs.items()):
            code = proc.poll()
            if code is None:
                continue
            del self.procs[slot]
            self.codes[slot] = int(code)
            if self.on_exit_fn is not None:
                try:
                    self.on_exit_fn(slot, proc, int(code))
                except Exception:  # noqa: BLE001 — наблюдатель не мешает подъёму вкладок
                    pass
            self._exited(slot, int(code), now)
        for slot, since in list(self.given_up.items()):
            if now - since >= RESPAWN_WINDOW_SECONDS:  # окно прошло — попробовать снова
                del self.given_up[slot]
                self.history.pop(slot, None)
                self.respawn_at[slot] = now
        if not self._may_spawn():
            return
        limit = self._limit()
        for slot in [s for s in self.respawn_at if s >= limit]:
            # подбор сбавил вкладки, пока упавшая ждала подъёма: она — «уступившая»
            del self.respawn_at[slot]
            self.yielded.add(slot)
        for slot in range(limit):
            if slot in self.procs or slot in self.given_up or slot in self.stopped:
                continue
            if slot in self.respawn_at:
                if now >= self.respawn_at[slot] and self._spawn(slot):
                    self.log(f"[*] Вкладка {slot + 1} упала — подняла заново")
                    self.respawned += 1
                continue
            if slot in self.yielded:
                self._spawn(slot)  # место снова разрешено (разгон)
                continue
            if slot in self.idle or slot in self.codes:
                if self._work_available(now) and self._spawn(slot):
                    self.log(f"[*] В очереди снова есть ссылки — вкладка {slot + 1} снова в работе")
                    self._work -= 1  # не больше, чем есть работы: дальше — на следующей проверке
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
        if code in (self.exit_interrupted, EXIT_LIMIT):
            # stop / лимит времени / место на диске / свой лимит страниц — это место не поднимаем
            self.stopped.add(slot)
            return
        recent = [t for t in self.history.get(slot, []) if now - t < RESPAWN_WINDOW_SECONDS]
        if len(recent) >= RESPAWN_LIMIT:
            self.given_up[slot] = now
            self.log(f"[!] Вкладка {slot + 1} падает снова и снова (код {code}, {len(recent)} раз за "
                     f"{RESPAWN_WINDOW_SECONDS // 60} мин) — подниму через {RESPAWN_WINDOW_SECONDS // 60} мин")
            return
        recent.append(now)
        self.history[slot] = recent
        delay = RESPAWN_DELAYS[min(len(recent) - 1, len(RESPAWN_DELAYS) - 1)]
        self.respawn_at[slot] = now + delay
        self.log(f"[!] Вкладка {slot + 1} завершилась с ошибкой (код {code}) — подниму через {int(delay)} с")

    def _work_available(self, now: float) -> bool:
        if self._work <= 0 and now - self._work_checked >= WORK_CHECK_SECONDS:
            self._work_checked = now
            try:
                found = self.has_work_fn()
            except Exception:  # noqa: BLE001 — база занята: проверим в следующий раз
                found = 0
            # True — «есть» (старый ответ); число — сайтов, где можно взять страницу
            self._work = (WORK_BURST if found else 0) if isinstance(found, bool) else max(0, min(WORK_BURST, int(found)))
        return self._work > 0

    def final_codes(self) -> list[int]:
        """Коды мест для итога прогона; упавшие и не поднятые — как «ошибка»."""
        mapped = {EXIT_CRASHED: 1, EXIT_YIELDED: 0, EXIT_LIMIT: 0}
        return [mapped.get(code, code) for _slot, code in sorted(self.codes.items())]
