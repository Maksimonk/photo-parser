"""Сколько вкладок работает сразу — по скорости загрузки страниц (D-101).

Человек задаёт *максимум* вкладок. Координатор сбора стартует с ``START_TABS`` и «разгоняется»
по одной вкладке, пока страницы грузятся так же быстро и полностью; стали грузиться медленнее,
не догружаться или отваливаться по тайм-ауту — сразу сбавляет (AIMD, как TCP).

Обмен — два маленьких файла рядом с замком своего сбора (у параллельных сборов — свои):

* ``<замок>.pace.jsonl`` — вкладка (воркер) дописывает строку на каждую открытую страницу:
  сколько секунд от перехода до события ``load`` (все картинки и стили загружены), дошло ли
  до ``load`` и до тишины в сети (``networkidle``), не оборвался ли переход по тайм-ауту;
* ``<замок>.tabs.json`` — координатор пишет, сколько вкладок сейчас разрешено. Вкладка с
  номером не меньше разрешённого доделывает свою страницу и выходит (код «уступила»); при разгоне
  координатор поднимает её снова.

Скорость сравнивается с самим сайтом: у каждого домена своя обычная скорость (быстро учится
вниз, медленно вверх), «стало медленнее» — медиана отношений «эта страница / обычная для её
сайта». Пока сайтов с историей мало — с обычной скоростью всех страниц прогона.
"""

from __future__ import annotations

import json
import os
import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# с какого числа вкладок начинается разгон
START_TABS = 2
# решение — не чаще раза в столько секунд и не раньше, чем наберётся столько страниц
MIN_WINDOW_SECONDS = 20.0
MIN_WINDOW_PAGES = 8
# «медленнее обычного» решаем не меньше чем по стольким страницам с известной скоростью сайта
MIN_RATIOS = 5
# окно: столько страниц на каждую разрешённую вкладку (8 вкладок — 16 страниц)
PAGES_PER_TAB = 2
# медиана «медленнее обычного» — во столько раз уже плохо / ещё хорошо
SLOW_RATIO = 1.8
FINE_RATIO = 1.3
# доля страниц, оборванных тайм-аутом / не дождавшихся load
BAD_TIMEOUTS = 0.25
BAD_INCOMPLETE = 0.34
FINE_TIMEOUTS = 0.10
FINE_INCOMPLETE = 0.15
# сбавить: разрешённое × это (но хотя бы на одну)
DECREASE_FACTOR = 0.7
# «медленнее обычного» — сбавлять только после стольких окон подряд (тайм-ауты — сразу)
SLOW_WINDOWS = 2
# обычная скорость сайта — среднее в логарифмах (без перекоса к быстрым); первые страницы —
# простое среднее, дальше каждая новая сдвигает не больше чем на эту долю
LEARN_RATE = 0.05
# страница сильно медленнее обычной (≥ SLOW_RATIO) сдвигает обычную скорость вчетверо слабее:
# иначе за два окна замедление стало бы «обычным» и вкладки бы не сбавились
SLOW_LEARN_RATE = LEARN_RATE / 4
# после сбавления лишние вкладки доделывают страницу: окно не набирается, пока они не ушли,
# но не дольше стольких секунд (зависшая вкладка не морозит подбор)
SETTLE_MAX_SECONDS = 120.0

PACE_SUFFIX = ".pace.jsonl"
TABS_SUFFIX = ".tabs.json"


def pace_path(lock_path: str) -> str:
    return f"{lock_path}{PACE_SUFFIX}"


def tabs_path(lock_path: str) -> str:
    return f"{lock_path}{TABS_SUFFIX}"


def _lock_path() -> str:
    from . import config

    return config.collector_lock_path()


# --- вкладка (воркер) -------------------------------------------------------------------------


@dataclass
class PageTiming:
    """Загрузка одной страницы (заполняет browser._capture_page)."""

    started: float = 0.0                 # time.monotonic() перед переходом
    opened_s: Optional[float] = None     # переход дал документ (domcontentloaded)
    load_s: Optional[float] = None       # событие load (всё загружено)
    idle_s: Optional[float] = None       # тишина в сети
    timeout: bool = False                # переход оборвался по тайм-ауту
    nav: dict = field(default_factory=dict)  # Navigation Timing браузера, мс: ttfb, dcl, load
    # прочие этапы страницы (с начала перехода, с): scrolled — прокрутка кончилась, candidates — найдены
    # крупные версии в DOM, drained — докачка в браузере кончилась (итог страницы в журнале, F16)
    stages: dict = field(default_factory=dict)

    def as_record(self, *, slot: int, domain: str) -> dict:
        now = time.time()
        t0 = now - (time.monotonic() - self.started) if self.started else now
        return {"t": round(now, 3), "t0": round(t0, 3), "slot": int(slot), "domain": domain,
                "opened_s": _r(self.opened_s), "load_s": _r(self.load_s), "idle_s": _r(self.idle_s),
                "loaded": self.load_s is not None, "idle": self.idle_s is not None,
                "timeout": bool(self.timeout), "nav": self.nav or {}}


def _r(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 3)


# последняя страница этого процесса: воркер однопоточный, страница одна за раз
current = PageTiming()


def begin_page() -> PageTiming:
    global current
    current = PageTiming(started=time.monotonic())
    return current


def mark(stage: str) -> None:
    """Отметить этап текущей страницы: загрузка — ``opened`` / ``load`` / ``idle``; дальше — ``scrolled`` /
    ``candidates`` / ``drained`` (для итога страницы)."""
    if not current.started:
        return
    elapsed = time.monotonic() - current.started
    if stage in ("opened", "load", "idle"):
        setattr(current, f"{stage}_s", elapsed)
    else:
        current.stages[stage] = elapsed


def stage_seconds(timing: Optional["PageTiming"] = None, total: Optional[float] = None) -> dict[str, Optional[float]]:
    """Длительность этапов страницы, с: загрузка, прокрутка, кандидаты, докачка (этапа не было — None).

    Загрузка — до тишины в сети (или ``load`` / документа, что известно); остальное — между отметками.
    ``total`` — вся страница (вместе с тем, что после докачки: ожидание тишины, ссылки)."""
    timing = timing or current
    out: dict[str, Optional[float]] = {"load": None, "scroll": None, "candidates": None, "drain": None,
                                       "total": None if total is None else round(float(total), 1)}
    if not timing.started:
        return out
    load = next((v for v in (timing.idle_s, timing.load_s, timing.opened_s) if v is not None), None)
    out["load"] = _r1(load)
    previous = load
    for key, stage in (("scroll", "scrolled"), ("candidates", "candidates"), ("drain", "drained")):
        at = timing.stages.get(stage)
        if at is None:
            continue
        out[key] = _r1(max(0.0, at - (previous or 0.0)))
        previous = at
    return out


def _r1(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 1)


def is_timeout(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return "timeout" in text or "timed_out" in text or "timed out" in text


NAV_TIMING_JS = """() => {
  const e = performance.getEntriesByType('navigation')[0];
  if (!e) return null;
  const ms = v => (v > 0 ? Math.round(v) : null);
  return {ttfb: ms(e.responseStart), dcl: ms(e.domContentLoadedEventEnd), load: ms(e.loadEventEnd),
          kb: e.transferSize > 0 ? Math.round(e.transferSize / 1024) : null};
}"""


def read_nav_timing(page) -> None:
    """Navigation Timing из браузера (мс от начала перехода) — в текущую запись; ошибки молча."""
    try:
        nav = page.evaluate(NAV_TIMING_JS)
    except Exception:  # noqa: BLE001
        return
    if isinstance(nav, dict):
        current.nav = {k: v for k, v in nav.items() if v is not None}


def record_page(slot: int, domain: str, timing: Optional[PageTiming] = None,
                path: Optional[str] = None) -> None:
    """Дописать страницу в журнал скорости своего сбора (строка JSON; ошибки не мешают сбору)."""
    timing = timing or current
    if not timing.started:
        return
    line = json.dumps(timing.as_record(slot=slot, domain=domain or ""), ensure_ascii=False)
    try:
        with open(path or pace_path(_lock_path()), "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def read_allowed(path: Optional[str] = None) -> Optional[int]:
    """Сколько вкладок разрешено сейчас; файла нет (подбор выключен, старый координатор) — None."""
    try:
        with open(path or tabs_path(_lock_path()), encoding="utf-8") as fh:
            data = json.load(fh)
        return max(1, int(data["allowed"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def over_limit(slot: int, path: Optional[str] = None) -> Optional[int]:
    """Вкладке ``slot`` сейчас работать нельзя? → разрешённое число вкладок; можно (или подбор
    выключен, файла нет) — None. Лишняя вкладка доделывает страницу и выходит; при разгоне
    координатор поднимет её снова."""
    allowed = read_allowed(path)
    if allowed is None or slot < allowed:
        return None
    return allowed


# --- координатор ----------------------------------------------------------------------------


class PaceReader:
    """Новые строки журнала скорости с прошлого чтения."""

    def __init__(self, path: str):
        self.path = path
        self.offset = 0

    def read(self) -> list[dict]:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.offset)
                chunk = fh.read()
        except OSError:
            return []
        end = chunk.rfind(b"\n")
        if end < 0:
            return []
        self.offset += end + 1
        out = []
        for raw in chunk[:end].splitlines():
            try:
                item = json.loads(raw)
            except ValueError:
                continue
            if isinstance(item, dict):
                out.append(item)
        return out


class TabController:
    """AIMD над числом вкладок: +1, пока загрузка не хуже обычной; ×0.7 при замедлении и тайм-аутах."""

    def __init__(self, maximum: int, *, start: Optional[int] = None, clock: Callable[[], float] = time.monotonic):
        self.maximum = max(1, int(maximum))
        self.allowed = max(1, min(self.maximum, int(start if start is not None else START_TABS)))
        self.clock = clock
        self.window: list[dict] = []
        self.domain_base: dict[str, float] = {}   # обычная скорость сайта: ln(секунд)
        self.domain_seen: dict[str, int] = {}
        self.run_base: Optional[float] = None
        self.run_seen = 0
        self.changed_at = clock()
        self.changed_wall = time.time()           # страницы, начатые раньше, — при прежнем числе
        self.settle_since: Optional[float] = None
        self.slow_windows = 0
        self.note = "разгон: начинаю с малого числа вкладок"
        self.last: dict[str, Any] = {}

    # обычная скорость: среднее логарифмов — шум в обе стороны не сдвигает её к быстрому
    # (раньше «к быстрому — наполовину» давал медиану отношения ≈1.3 и ложное «медленнее»)
    @staticmethod
    def _learn(base: Optional[float], seen: int, value: float) -> float:
        log_value = math.log(max(value, 0.05))
        if base is None:
            return log_value
        if log_value - base >= math.log(SLOW_RATIO):
            rate = SLOW_LEARN_RATE
        else:
            rate = max(LEARN_RATE, 1.0 / (seen + 1))
        return base + (log_value - base) * rate

    def feed(self, record: dict) -> None:
        load = record.get("load_s")
        domain = record.get("domain") or ""
        item = {"timeout": bool(record.get("timeout")), "loaded": bool(record.get("loaded")),
                "idle": bool(record.get("idle")), "load": None, "ratio": None, "run_ratio": None}
        t0 = record.get("t0")
        if t0 is not None and float(t0) < self.changed_wall - 1.0:
            return  # страница начата до последнего изменения — о новом числе вкладок не говорит
        if load is not None and load > 0:
            load = float(load)
            item["load"] = load
            base = self.domain_base.get(domain)
            if base is not None:
                item["ratio"] = load / max(math.exp(base), 0.05)
            if self.run_base is not None:
                item["run_ratio"] = load / max(math.exp(self.run_base), 0.05)
            seen = self.domain_seen.get(domain, 0)
            self.domain_base[domain] = self._learn(base, seen, load)
            self.domain_seen[domain] = seen + 1
        self.window.append(item)

    def decide(self, *, settling: bool = False) -> Optional[str]:
        """Пора решить? Возвращает «up» / «down» / «hold» или None (окно ещё не набралось).

        ``settling`` — лишние после сбавления вкладки ещё доделывают страницы: их загрузка —
        от прежнего числа вкладок, решать по ней — сбавлять каскадом."""
        now = self.clock()
        if settling:
            self.settle_since = self.settle_since if self.settle_since is not None else now
            if now - self.settle_since < SETTLE_MAX_SECONDS:
                self.window = []
                self.changed_at = now
                return None
        self.settle_since = None
        need = max(MIN_WINDOW_PAGES, PAGES_PER_TAB * self.allowed)
        if len(self.window) < need or now - self.changed_at < MIN_WINDOW_SECONDS:
            return None
        window, self.window = self.window, []
        n = len(window)
        timeouts = sum(1 for w in window if w["timeout"]) / n
        opened = [w for w in window if not w["timeout"]]
        incomplete = (sum(1 for w in opened if not w["loaded"]) / len(opened)) if opened else 1.0
        idle = (sum(1 for w in opened if w["idle"]) / len(opened)) if opened else 0.0
        ratios = [w["ratio"] for w in window if w["ratio"] is not None]
        if len(ratios) < MIN_RATIOS:
            ratios = [w["run_ratio"] for w in window if w["run_ratio"] is not None]
        slow = statistics.median(ratios) if len(ratios) >= MIN_RATIOS else None
        loads = [w["load"] for w in window if w["load"] is not None]
        if loads:
            self.run_base = self._learn(self.run_base, self.run_seen, statistics.median(loads))
            self.run_seen += 1
        self.last = {"pages": n, "timeouts": round(timeouts, 2), "incomplete": round(incomplete, 2),
                     "idle": round(idle, 2), "slow": None if slow is None else round(slow, 2),
                     "median_load_s": round(statistics.median(loads), 2) if loads else None}
        self.changed_at = now
        is_slow = slow is not None and slow >= SLOW_RATIO
        self.slow_windows = self.slow_windows + 1 if is_slow else 0
        if is_slow and timeouts < BAD_TIMEOUTS and incomplete < BAD_INCOMPLETE \
                and self.slow_windows < SLOW_WINDOWS:
            self.note = f"держу {self.allowed}: загрузка в {slow:.1f} раза медленнее обычной — проверю ещё окно"
            return "hold"
        if timeouts >= BAD_TIMEOUTS or incomplete >= BAD_INCOMPLETE or is_slow:
            self.slow_windows = 0
            self.changed_wall = time.time()
            before = self.allowed
            self.allowed = max(1, min(before - 1, int(before * DECREASE_FACTOR)))
            why = ("тайм-ауты" if timeouts >= BAD_TIMEOUTS else
                   "страницы не догружаются" if incomplete >= BAD_INCOMPLETE else
                   f"загрузка в {slow:.1f} раза медленнее обычной")
            if self.allowed < before:
                self.note = f"сбавил {before} → {self.allowed}: {why}"
                return "down"
            self.note = f"одна вкладка: {why}"
            return "hold"
        fine = (timeouts <= FINE_TIMEOUTS and incomplete <= FINE_INCOMPLETE
                and (slow is None or slow <= FINE_RATIO))
        if fine and self.allowed < self.maximum:
            self.allowed += 1
            self.changed_wall = time.time()
            self.note = f"разгон → {self.allowed}: страницы грузятся полностью и не медленнее обычного"
            return "up"
        if fine:
            self.note = f"максимум {self.maximum}: страницы грузятся нормально"
        else:
            self.note = f"держу {self.allowed}: загрузка на грани (×{slow:.1f})" if slow is not None else \
                f"держу {self.allowed}: часть страниц догружается долго"
        return "hold"

    def state(self) -> dict:
        return {"allowed": self.allowed, "max": self.maximum, "note": self.note, "last": self.last,
                "updated": round(time.time(), 3)}


def write_allowed(state: dict, path: Optional[str] = None) -> None:
    """Записать разрешённое число вкладок атомарно (вкладки читают в любой момент)."""
    target = path or tabs_path(_lock_path())
    tmp = f"{target}.tmp{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False)
        os.replace(tmp, target)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass


def remove_files(lock_path: str) -> None:
    for path in (pace_path(lock_path), tabs_path(lock_path)):
        try:
            os.remove(path)
        except OSError:
            pass
