"""Вежливость по домену: пауза между запросами и число одновременных загрузок (AIMD).

Старт осторожный: не меньше ``min_delay`` секунд между запросами к домену и не
меньше ``Crawl-delay`` из robots.txt. Пока ошибок нет, пауза уменьшается на
``step`` (аддитивно), а параллелизм загрузчика растёт на 1 каждые
``grow_every`` успехов. На 429/503/таймаут/капчу пауза удваивается, параллелизм
делится пополам (мультипликативно) — классический AIMD, как в TCP.

Состояние живёт в памяти процесса и сохраняется в ``sites`` (``delay_s``,
``max_concurrency``), поэтому следующий прогон начинает с выученного темпа.
Один экземпляр на процесс; потокобезопасен (страницы и загрузчик в разных потоках).

``shared_pace`` (страницы): несколько процессов-воркеров на одном сайте (``--per-site``)
делят паузу домена через ``sites.last_page_at``: каждый занимает окно «прошлая страница +
пауза» атомарным UPDATE, поэтому crawl-delay соблюдается на домен в целом, а не на воркера.

Пауза домена и «человеческая» добавка считаются от КОНЦА прошлой страницы этого же домена, а не
прибавляются к каждой странице: при чередовании многих доменов к следующей странице сайта они
обычно уже прошли — ждать 0 с; один сайт подряд — ждёт max(пауза, добавка) после его страницы.
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from . import urls

# «домен» адреса без хоста (в очередь когда-то попал текст вместо URL): темп для него
# держится в памяти, но в ``sites`` не пишется — иначе там появляется строка ``domain='?'``
NO_DOMAIN = "?"


@dataclass
class DomainState:
    delay: float
    concurrency: int
    successes: int = 0
    last_request: float = 0.0
    in_flight: int = 0
    throttled: int = 0
    ok: int = 0
    gap: float = 0.0  # случайная «человеческая» добавка к паузе до следующей страницы (D-083)
    last_end: float = 0.0  # конец прошлой страницы домена (часы ``clock``), 0 — не было


class DomainThrottle:
    def __init__(
        self,
        *,
        min_delay: float = 1.0,
        max_delay: float = 120.0,
        step: float = 0.1,
        start_concurrency: int = 2,
        max_concurrency: int = 8,
        grow_every: int = 20,
        sites=None,
        crawl_delay: Optional[Callable[[str], Optional[float]]] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        shared_pace: bool = False,
        log: Optional[Callable[[str], None]] = None,
        human_gap: Optional[tuple[float, float]] = None,
        rng: Optional[random.Random] = None,
    ):
        self.min_delay = max(0.0, float(min_delay))
        self.max_delay = max(self.min_delay, float(max_delay))
        self.step = max(0.0, float(step))
        self.start_concurrency = max(1, int(start_concurrency))
        self.max_concurrency = max(self.start_concurrency, int(max_concurrency))
        self.grow_every = max(1, int(grow_every))
        self.sites = sites
        self.crawl_delay = crawl_delay
        self.sleep = sleep
        self.clock = clock
        self.shared_pace = bool(shared_pace) and sites is not None
        self.log = log
        # человек между страницами одного сайта читает: пауза не ровная, а случайная lo…hi с
        # (поверх выученной AIMD-паузы и crawl-delay). None — без добавки (--fast, тесты).
        self.human_gap = None
        if human_gap is not None:
            lo, hi = (max(0.0, float(v)) for v in human_gap)
            if hi > 0:
                self.human_gap = (min(lo, hi), max(lo, hi))
        self._rng = rng or random.Random()
        self._lock = threading.Condition()
        self._state: dict[str, DomainState] = {}
        self._floor: dict[str, float] = {}

    # --- состояние --------------------------------------------------------------

    def _floor_for(self, domain: str, url: str) -> float:
        if domain not in self._floor:
            floor = self.min_delay
            if self.crawl_delay is not None:
                try:
                    delay = self.crawl_delay(url)
                except Exception:  # noqa: BLE001 — robots недоступен: не тормозим сверх min
                    delay = None
                if delay:
                    floor = max(floor, float(delay))
            self._floor[domain] = min(floor, self.max_delay)
        return self._floor[domain]

    def _get(self, domain: str, url: str) -> DomainState:
        state = self._state.get(domain)
        if state is None:
            floor = self._floor_for(domain, url)
            delay, conc = floor, self.start_concurrency
            if self.sites is not None and domain != NO_DOMAIN:
                row = self.sites.get(domain)
                if row is not None:
                    if row["delay_s"] is not None:
                        delay = max(floor, float(row["delay_s"]))
                    if row["max_concurrency"]:
                        conc = max(1, min(self.max_concurrency, int(row["max_concurrency"])))
            state = DomainState(delay=delay, concurrency=conc)
            self._state[domain] = state
        return state

    def set_min_delay(self, value: float) -> None:
        """Пауза между страницами сайта изменена на ходу (D-103): нижняя граница всех доменов пересчитывается
        (crawl-delay robots.txt по-прежнему сильнее), выученная пауза домена — не ниже новой границы и не
        выше прежней, если границу опустили."""
        with self._lock:
            old = self.min_delay
            self.min_delay = max(0.0, float(value))
            self.max_delay = max(self.max_delay, self.min_delay)
            self._floor.clear()
            for domain, state in self._state.items():
                floor = self._floor_for(domain, f"https://{domain}/")
                if self.min_delay < old:
                    state.delay = max(floor, min(state.delay, floor + max(0.0, state.delay - old)))
                else:
                    state.delay = max(floor, state.delay)
            self._lock.notify_all()

    def snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {
                d: {"delay_s": round(s.delay, 3), "concurrency": s.concurrency,
                    "ok": s.ok, "throttled": s.throttled}
                for d, s in self._state.items()
            }

    # --- использование ----------------------------------------------------------

    def acquire(self, url: str) -> str:
        """Дождаться своей очереди к домену. Вернуть домен (для ``release``)."""
        domain = urls.normalize_domain(url) or NO_DOMAIN
        with self._lock:
            state = self._get(domain, url)
            while True:
                now = self.clock()
                wait = self._ready_at(state) - now
                if state.in_flight < state.concurrency and wait <= 0:
                    state.in_flight += 1
                    state.last_request = now
                    delay = max(state.delay, state.gap)
                    state.gap = self._draw_gap()
                    break
                timeout = wait if wait > 0 else 0.5
                # Condition.wait отпускает замок: другие домены не ждут этот
                if self.sleep is time.sleep:
                    self._lock.wait(timeout=min(timeout, 5.0))
                else:  # тесты: подменённые часы/сон
                    self._lock.release()
                    try:
                        self.sleep(max(timeout, 0.0))
                    finally:
                        self._lock.acquire()
        if self.shared_pace and domain != NO_DOMAIN:
            self._wait_shared(domain, delay)
        return domain

    @staticmethod
    def _ready_at(state: DomainState) -> float:
        """Когда можно начать следующую страницу домена: между началами — не меньше паузы домена
        (crawl-delay), после конца прошлой — не меньше max(пауза, «человеческая» добавка). Добавка —
        не сверх паузы, а вместо неё, если больше: время прошлой страницы в счёт уже идёт."""
        ready = state.last_request + state.delay
        if state.last_end:
            ready = max(ready, state.last_end + max(state.delay, state.gap))
        return ready

    def _draw_gap(self) -> float:
        if self.human_gap is None:
            return 0.0
        lo, hi = self.human_gap
        return self._rng.uniform(lo, hi)

    def _wait_shared(self, domain: str, delay: float) -> None:
        """Общее на все процессы окно начала загрузки страницы домена (``sites.last_page_at``)."""
        try:
            start = float(self.sites.reserve_page_start(domain, delay))
        except Exception:  # noqa: BLE001 — БД занята/старая схема: хватит паузы своего процесса
            return
        wait = start - time.time()
        if wait <= 0:
            return
        if wait >= 1.0 and self.log is not None:
            self.log(f"[*] {domain}: жду {wait:.1f} с — пауза домена общая для всех браузеров "
                     f"(не чаще раза в {delay:g} с)")
        self.sleep(wait)

    def busy_domains(self) -> list[str]:
        """Домены, к которым сейчас без ожидания нельзя: заняты все слоты или идёт пауза."""
        now = self.clock()
        with self._lock:
            return [d for d, s in self._state.items()
                    if s.in_flight >= s.concurrency or self._ready_at(s) > now]

    def release(self, domain: str, *, ok: bool, throttled: bool = False, opened: bool = True) -> None:
        """Итог запроса: успех ускоряет домен, троттлинг — резко тормозит.

        ``opened`` — страница открывалась (конец её — точка отсчёта паузы до следующей); False —
        не открывали (домен встал на паузу, пока ждали очереди)."""
        with self._lock:
            state = self._state.get(domain)
            if state is None:
                return
            state.in_flight = max(0, state.in_flight - 1)
            if opened:
                state.last_end = self.clock()
            floor = self._floor.get(domain, self.min_delay)
            if throttled:
                state.throttled += 1
                state.successes = 0
                state.delay = min(self.max_delay, max(state.delay, floor, 0.5) * 2)
                state.concurrency = max(1, state.concurrency // 2)
            elif ok:
                state.ok += 1
                state.successes += 1
                state.delay = max(floor, state.delay - self.step)
                if state.successes >= self.grow_every and state.concurrency < self.max_concurrency:
                    state.concurrency += 1
                    state.successes = 0
            self._persist(domain, state)
            if opened and self.shared_pace:
                self._mark_shared_end(domain)
            self._lock.notify_all()

    def _mark_shared_end(self, domain: str) -> None:
        """Конец страницы — в общее окно домена (``sites.last_page_at``): пауза соседей считается от него."""
        if domain == NO_DOMAIN:
            return
        try:
            self.sites.db.execute(
                "UPDATE sites SET last_page_at = MAX(COALESCE(last_page_at, 0), ?) WHERE domain = ?",
                (time.time(), domain),
            )
        except Exception:  # noqa: BLE001 — БД занята: хватит паузы своего процесса
            pass

    def _persist(self, domain: str, state: DomainState) -> None:
        if self.sites is None or domain == NO_DOMAIN:
            return
        try:
            self.sites.ensure(domain)
            self.sites.db.execute(
                "UPDATE sites SET delay_s = ?, max_concurrency = ?, updated_at = ? WHERE domain = ?",
                (state.delay, state.concurrency, time.time(), domain),
            )
        except Exception:  # noqa: BLE001 — темп не повод ронять сбор
            pass
