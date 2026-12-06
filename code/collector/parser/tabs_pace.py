"""Сколько вкладок работает сразу — по скорости загрузки страниц (D-101).

Человек задаёт *максимум* вкладок. Координатор сбора стартует с четверти максимума (``start_tabs``, не больше 30) и «разгоняется»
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

# с какого числа вкладок начинается разгон (решение владельца 05.12.2026): четверть максимума с округлением вверх,
# но не больше START_TABS_CAP сразу (раньше — всегда с 2)
START_SHARE = 0.25
START_TABS_CAP = 30


def start_tabs(maximum: int) -> int:
    """Сколько вкладок открыть сразу при максимуме ``maximum``: 25 % вверх, от 1 до 30."""
    import math

    return max(1, min(START_TABS_CAP, int(maximum), math.ceil(max(1, int(maximum)) * START_SHARE)))
# решение — не чаще раза в столько секунд и не раньше, чем наберётся столько страниц
MIN_WINDOW_SECONDS = 20.0
MIN_WINDOW_PAGES = 8
# «медленнее обычного» решаем не меньше чем по стольким страницам с известной скоростью сайта
MIN_RATIOS = 5
# окно: столько страниц на каждую разрешённую вкладку (D-126: было 2 — при 40 вкладках окно в 80 страниц
# тянулось минутами, и подбор после сбавления возвращался часами)
PAGES_PER_TAB = 1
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
# больше вкладок не бывает (CLI, параметры на ходу)
MAX_TABS = 100
# «медленный старт»: до первого сбавления разгон умножением (×1.25, но хотя бы +1), потом по одной
SLOW_START_FACTOR = 1.25
# ресурсы машины: не разгоняться, если процессор занят больше / памяти меньше; сбавлять — при критических
CPU_NO_RAMP = 0.85
CPU_CRITICAL = 0.95          # столько окон подряд — сбавить
CPU_CRITICAL_WINDOWS = 2
MEM_NO_RAMP_BYTES, MEM_NO_RAMP_SHARE = 2 * 1024 ** 3, 0.15
MEM_CRITICAL_BYTES, MEM_CRITICAL_SHARE = 1 * 1024 ** 3, 0.08
# после сбавления — снова ускоренный разгон до этой доли прежнего уровня (как ssthresh у TCP), дальше по одной
RECOVER_SHARE = 0.85
# запас машины большой (процессор занят меньше этого) и загрузка не медленнее обычного — разгон ×1.25 и после сбавления
CPU_HEADROOM = 0.60
HEADROOM_SLOW = 1.15
# запас очень большой (процессор занят меньше этого, сторож памяти спокоен и памяти хватит на прибавку) — ×1.5
# (D-128: «открывать ссылок побольше, следя за ресурсами» — до потолка быстрее)
CPU_PLENTY = 0.40
PLENTY_FACTOR = 1.5
# «очередь» (D-126): столько вкладок из живых ждут работы, а не грузят страницу, — новые вкладки ничего не дадут;
# подбор держит число (не сбавляет и не считает это плато сети). Только если и работы для них нет: свободных
# мест для страниц (с учётом «страниц одного сайта сразу») не больше, чем ждущих вкладок, — вкладка между двумя
# страницами тоже «ждёт». И только с STARVED_MIN_TABS вкладок: на одной-двух это шум замера
STARVED_IDLE_SHARE = 0.25
STARVED_MIN_TABS = 4
# плохие страницы окна (тайм-аут, недогрузка) — наша перегрузка, только если они хотя бы на стольких разных сайтах
# (или на всех сайтах окна, если сайтов меньше): один мёртвый сайт, отвечающий тайм-аутами, вкладки не сбавляет
BAD_SPREAD_DOMAINS = 3
# D-130: тайм-аут на сайте, который в этом сборе ещё ни разу не открылся, — сайт (лежит или глухо не пускает адрес
# сервера), а не наша перегрузка: так 6.12 сбор с 59 вкладок дошёл до одной (95 % тайм-аутов — такие сайты, и с
# одной вкладкой их доля не упала). Окно, где не открылась ни одна страница, — считать как раньше (сеть могла лечь)
# Страховка: сбавляли из-за тайм-аутов дважды подряд, а их доля не ниже NO_HELP_SHARE от начальной — это сайты:
# вернуть прежнее число вкладок, такую долю тайм-аутов SITE_TIMEOUTS_SECONDS считать фоном
NO_HELP_SHARE = 0.75
NO_HELP_CUTS = 2
SITE_TIMEOUTS_SECONDS = 30 * 60
# пропускная способность (страниц в минуту): вкладки добавили, а она не выросла хотя бы на столько —
# «плато»; столько окон подряд — дальше не разгоняться (и вернуться к лучшему числу, если стало хуже)
PLATEAU_GAIN = 0.05
PLATEAU_WINDOWS = 2
PLATEAU_WORSE = 0.95
# плато — не навсегда: сайты за ночь меняются, через столько секунд можно пробовать снова
PLATEAU_RETRY_SECONDS = 15 * 60
# при перегрузке (сеть/машина) страницы ждут дольше, а не бросаются: множитель тайм-аутов 1…3
MAX_TIMEOUT_FACTOR = 3.0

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
    # переход оборвался другой ошибкой (DNS, отказ соединения, SSL…): это сайт, а не наша скорость (D-126)
    error: str = ""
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
                "timeout": bool(self.timeout), "nav": self.nav or {},
                **({"error": self.error[:80]} if self.error else {})}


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


def _read_state(path: Optional[str] = None) -> Optional[dict]:
    try:
        with open(path or tabs_path(_lock_path()), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def over_limit(slot: int, path: Optional[str] = None) -> Optional[int]:
    """Вкладке ``slot`` сейчас работать нельзя? → разрешённое число вкладок; можно (или подбор
    выключен, файла нет) — None. Лишняя вкладка доделывает страницу и выходит; при разгоне
    координатор поднимет её снова.

    ``move`` в файле (D-126) — места, которые координатор переносит в другой браузер (в их браузере
    стало слишком много вкладок): такая вкладка тоже доделывает страницу и выходит, координатор тут же
    поднимает её в другом браузере."""
    allowed = read_allowed(path)
    if allowed is None:
        return None
    if slot >= allowed:
        return allowed
    state = _read_state(path) or {}
    move = state.get("move") or []
    try:
        moving = int(slot) in {int(v) for v in move}
    except (TypeError, ValueError):
        moving = False
    return allowed if moving else None


def moving(slot: int, path: Optional[str] = None) -> bool:
    """Место переносится в другой браузер (а не лишнее по числу вкладок) — для понятной строки в выводе."""
    state = _read_state(path) or {}
    try:
        return int(slot) in {int(v) for v in (state.get("move") or [])}
    except (TypeError, ValueError):
        return False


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
    """Число вкладок: разгон, пока страницы грузятся так же быстро и полностью, машине хватает
    процессора и памяти, а пропускная способность (страниц в минуту) растёт; сбавление ×0.7 при
    замедлении, тайм-аутах, нехватке ресурсов. До первого сбавления разгон «медленным стартом»
    (×1.25), потом по одной. ``resources()`` — ресурсы машины (``machine_resources``; None — не смотреть).

    Перегрузка сети или машины — ``congested`` в ``state()``: вкладки ждут загрузку дольше
    (``timeout_factor``), а не бросают сайты, и работают меньшим числом."""

    def __init__(self, maximum: int, *, start: Optional[int] = None, clock: Callable[[], float] = time.monotonic,
                 resources: Optional[Callable[[], dict]] = None, supply: Optional[Callable[[], dict]] = None):
        self.maximum = max(1, int(maximum))
        self.allowed = max(1, min(self.maximum, int(start if start is not None else start_tabs(self.maximum))))
        self.clock = clock
        self.resources = resources
        self.window: list[dict] = []
        self.domain_base: dict[str, float] = {}   # обычная скорость сайта: ln(секунд)
        self.domain_seen: dict[str, int] = {}
        self.domain_opened: set[str] = set()      # сайты, где в этом сборе открылась хоть одна страница
        self.timeout_series: Optional[dict] = None  # сбавления подряд из-за тайм-аутов: с какого числа, доля
        self.timeout_floor = 0.0                  # доля тайм-аутов — фон (сайты), не перегрузка
        self.timeout_floor_until = 0.0
        self.run_base: Optional[float] = None
        self.run_seen = 0
        self.changed_at = clock()
        self.changed_wall = time.time()           # страницы, начатые раньше, — при прежнем числе
        self.settle_since: Optional[float] = None
        self.slow_windows = 0
        self.cpu_hot_windows = 0
        self.slow_start = True
        self.throughput: dict[int, float] = {}    # вкладок → страниц в минуту (сглажено)
        self.plateau_windows = 0
        self.worse_windows = 0
        self.ceiling: Optional[int] = None        # выше не разгоняться до ceiling_until (плато)
        self.ceiling_until = 0.0
        self.congested = False
        self.timeout_factor = 1.0
        self.congested_since: Optional[float] = None
        self.reason = ""                          # почему сбавил/держу: сеть / процессор / память
        self.machine: dict[str, Any] = {}
        self.note = "разгон: начинаю с малого числа вкладок"
        self.last: dict[str, Any] = {}
        self.recover_to = 0                       # после сбавления — быстрый разгон до этого числа
        self.supply = supply                      # вкладки и работа: {"alive", "busy", "ready"} (D-126)
        self.starved = False
        # сторож памяти координатора (D-128, ``mem_guard.MemoryGuard``): hold() — тесно, не разгоняться;
        # room_for(n) — хватит ли памяти ещё на n вкладок; level — ok/tight/high/critical
        self.guard: Any = None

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
        nav = record.get("nav") if isinstance(record.get("nav"), dict) else {}
        item = {"timeout": bool(record.get("timeout")), "loaded": bool(record.get("loaded")),
                "idle": bool(record.get("idle")), "load": None, "ratio": None, "run_ratio": None,
                "kb": float(nav.get("kb") or 0), "domain": domain,
                # не тайм-аут, а ошибка сайта (DNS, отказ соединения): о нашей скорости не говорит
                "error": bool(record.get("error")) and not record.get("timeout") and not record.get("loaded"),
                "site_timeout": False}
        if item["loaded"] or (load is not None and load > 0):
            self.domain_opened.add(domain)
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

    def _machine(self) -> dict:
        """Ресурсы машины раз в окно; не прочитались — пусто (решаем без них)."""
        if self.resources is None:
            return {}
        try:
            data = dict(self.resources() or {})
        except Exception:  # noqa: BLE001 — ps/proc недоступны: подбор работает по скорости
            return {}
        self.machine = data
        return data

    def _supply(self) -> dict:
        """Вкладки и работа (D-126): живых, грузят страницу, сайтов можно взять; не узнать — пусто."""
        if self.supply is None:
            return {}
        try:
            return dict(self.supply() or {})
        except Exception:  # noqa: BLE001 — база занята: решаем без этого
            return {}

    @staticmethod
    def _mem_short(data: dict, floor: int, share: float) -> bool:
        avail, total = data.get("mem_available"), data.get("mem_total")
        if avail is None:
            return False
        need = max(floor, share * float(total)) if total else floor
        return float(avail) < need

    def _congest(self, factor: float) -> None:
        if not self.congested:
            self.congested_since = time.time()
        self.congested = True
        self.timeout_factor = round(max(1.0, min(MAX_TIMEOUT_FACTOR, factor)), 2)

    def _clear_congestion(self) -> None:
        self.congested = False
        self.timeout_factor = 1.0
        self.congested_since = None

    def _down(self, why: str, reason: str, *, to: Optional[int] = None) -> str:
        self.slow_windows = 0
        self.cpu_hot_windows = 0
        self.slow_start = False
        self.changed_wall = time.time()
        self.reason = reason
        before = self.allowed
        target = to if to is not None else int(before * DECREASE_FACTOR)
        self.allowed = max(1, min(before - 1, target))
        # вернуться быстро — почти к прежнему уровню; плато (``to``) — до лучшего уровня, не выше
        self.recover_to = self.allowed if to is not None else max(self.allowed, int(before * RECOVER_SHARE))
        if self.allowed < before:
            self.note = f"сбавил {before} → {self.allowed}: {why}"
            return "down"
        self.note = f"одна вкладка: {why}"
        return "hold"

    def _timeouts_are_sites(self, series: dict, share: float, now: float) -> str:
        """Сбавляли из-за тайм-аутов, а их не меньше (D-130): это сайты, а не сеть — вернуть прежнее число
        вкладок и такую долю тайм-аутов какое-то время считать фоном."""
        self.timeout_series = None
        self.timeout_floor = min(share, series["share"])
        self.timeout_floor_until = now + SITE_TIMEOUTS_SECONDS
        self._clear_congestion()
        before = self.allowed
        self.allowed = min(self.maximum, max(before, int(series["from"])))
        self.recover_to = self.allowed
        self.changed_wall = time.time()
        self.reason = "сайты"
        self.note = (f"сбавлял из-за тайм-аутов ({series['from']} → {before}), а их не меньше "
                     f"({series['share'] * 100:.0f} % → {share * 100:.0f} %) — это сайты, а не сеть: "
                     + (f"вернул {before} → {self.allowed}" if self.allowed > before else f"держу {before}"))
        return "up" if self.allowed > before else "hold"

    def force_down(self, why: str, factor: float = 0.8) -> Optional[str]:
        """Сторож памяти (D-128): сбавить сразу, не дожидаясь окна; разгон обратно — по одной вкладке.
        → «down» или None (уже одна вкладка)."""
        before = self.allowed
        if before <= 1:
            return None
        self._congest(1.5)
        self._down(why, "память", to=max(1, int(before * factor)))
        self.window = []
        self.changed_at = self.clock()
        return "down" if self.allowed < before else None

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
        duration = max(1.0, now - self.changed_at)
        n = len(window)
        if any(w["loaded"] for w in window):
            # тайм-аут на сайте, который в этом сборе ещё ни разу не открылся, — о сайте, а не о нашей скорости
            # (D-130); ни одна страница окна не открылась — не отличить сайты от упавшей сети: как раньше
            for w in window:
                if w["timeout"] and w.get("domain") not in self.domain_opened:
                    w["timeout"], w["error"], w["site_timeout"] = False, True, True
        site_timeouts = sum(1 for w in window if w.get("site_timeout") and not w["timeout"])
        raw_timeouts = sum(1 for w in window if w["timeout"]) / n
        if now >= self.timeout_floor_until:
            self.timeout_floor = 0.0
        timeouts = max(0.0, raw_timeouts - self.timeout_floor)
        opened = [w for w in window if not w["timeout"]]
        # ошибки сайтов (не тайм-аут) — не «недогрузка»: мёртвые сайты отвечают мгновенно и раздували долю
        judged = [w for w in opened if not w.get("error")]
        incomplete = (sum(1 for w in judged if not w["loaded"]) / len(judged)) if judged else (1.0 if not opened else 0.0)
        errors = (len(opened) - len(judged)) / n
        # плохие страницы — на скольких сайтах: на одном-двух — это сайты, а не мы
        bad_domains = {w.get("domain") for w in window if w["timeout"] or (not w["loaded"] and not w.get("error"))}
        window_domains = {w.get("domain") for w in window}
        spread_ok = len(bad_domains) >= min(BAD_SPREAD_DOMAINS, len(window_domains))
        idle = (sum(1 for w in opened if w["idle"]) / len(opened)) if opened else 0.0
        ratios = [w["ratio"] for w in window if w["ratio"] is not None]
        if len(ratios) < MIN_RATIOS:
            ratios = [w["run_ratio"] for w in window if w["run_ratio"] is not None]
        slow = statistics.median(ratios) if len(ratios) >= MIN_RATIOS else None
        loads = [w["load"] for w in window if w["load"] is not None]
        if loads:
            self.run_base = self._learn(self.run_base, self.run_seen, statistics.median(loads))
            self.run_seen += 1
        # пропускная способность окна: открытые страницы в минуту и КБ/с (Navigation Timing)
        pages_per_min = len(opened) * 60.0 / duration
        kb_per_s = sum(w["kb"] for w in window) / duration
        old = self.throughput.get(self.allowed)
        self.throughput[self.allowed] = pages_per_min if old is None else (old + pages_per_min) / 2
        lower = {k: v for k, v in self.throughput.items() if k < self.allowed}
        best_lower = max(lower.values()) if lower else None
        gain = PLATEAU_GAIN
        if lower:
            # +1 вкладка к 40 даёт от силы +2,5 %: ждём не больше половины пропорционального прироста
            best_level = max(lower, key=lambda k: lower[k])
            gain = min(PLATEAU_GAIN, 0.5 * (self.allowed / best_level - 1))
        if best_lower is not None and pages_per_min < best_lower * (1 + gain):
            self.plateau_windows += 1
        else:
            self.plateau_windows = 0
        if best_lower is not None and pages_per_min < best_lower * PLATEAU_WORSE:
            self.worse_windows += 1
        else:
            self.worse_windows = 0
        machine = self._machine()
        cpu = machine.get("cpu")
        cpu_high = cpu is not None and cpu > CPU_NO_RAMP
        self.cpu_hot_windows = self.cpu_hot_windows + 1 if cpu is not None and cpu > CPU_CRITICAL else 0
        mem_low = self._mem_short(machine, MEM_NO_RAMP_BYTES, MEM_NO_RAMP_SHARE)
        mem_critical = self._mem_short(machine, MEM_CRITICAL_BYTES, MEM_CRITICAL_SHARE)
        supply = self._supply()
        alive, busy = int(supply.get("alive") or 0), supply.get("busy")
        ready = supply.get("ready")
        idle_share = (max(0, alive - int(busy)) / alive) if alive and busy is not None else None
        # вкладки ждут работы (сайтов с готовыми ссылками меньше, чем вкладок): больше вкладок не даст больше
        idle_tabs = max(0, alive - int(busy)) if busy is not None else 0
        self.starved = ready == 0 or bool(
            idle_share is not None and idle_share >= STARVED_IDLE_SHARE and alive >= STARVED_MIN_TABS
            and (ready is None or int(ready) <= idle_tabs))
        self.last = {"pages": n, "timeouts": round(raw_timeouts, 2), "site_timeouts": site_timeouts,
                     "timeout_floor": round(self.timeout_floor, 2), "incomplete": round(incomplete, 2),
                     "errors": round(errors, 2), "bad_sites": len(bad_domains), "sites": len(window_domains),
                     "tabs_alive": alive or None, "tabs_busy": busy, "ready_sites": ready,
                     "idle": round(idle, 2), "slow": None if slow is None else round(slow, 2),
                     "median_load_s": round(statistics.median(loads), 2) if loads else None,
                     "pages_per_min": round(pages_per_min, 2), "kb_per_s": round(kb_per_s, 1),
                     "cpu": None if cpu is None else round(float(cpu), 2),
                     "mem_available_mb": (None if machine.get("mem_available") is None
                                          else int(machine["mem_available"] // (1024 * 1024)))}
        self.changed_at = now
        # 1) машина: память кончается / процессор занят до отказа два окна подряд — сбавить
        if mem_critical:
            self._congest(2.0)
            return self._down(f"мало свободной памяти ({self.last['mem_available_mb']} МБ)", "память")
        if self.cpu_hot_windows >= CPU_CRITICAL_WINDOWS:
            self._congest(2.0)
            return self._down(f"процессор занят на {cpu * 100:.0f} %", "процессор")
        # 2) сеть и сайты: тайм-ауты, недогрузки, страницы медленнее обычного
        if not spread_ok and (timeouts >= FINE_TIMEOUTS or incomplete > FINE_INCOMPLETE):
            # плохо только на одном-двух сайтах — это они, а не наша перегрузка: не сбавлять и не разгонять
            self.reason = "сайты"
            self.note = (f"держу {self.allowed}: тайм-ауты и недогрузки только на {len(bad_domains)} сайт(ах) "
                         "— это сайты, а не нехватка ресурсов")
            return "hold"
        is_slow = slow is not None and slow >= SLOW_RATIO
        self.slow_windows = self.slow_windows + 1 if is_slow else 0
        if is_slow and timeouts < BAD_TIMEOUTS and incomplete < BAD_INCOMPLETE \
                and self.slow_windows < SLOW_WINDOWS:
            self.reason = "сеть"
            self.note = f"держу {self.allowed}: загрузка в {slow:.1f} раза медленнее обычной — проверю ещё окно"
            return "hold"
        if timeouts >= BAD_TIMEOUTS or incomplete >= BAD_INCOMPLETE or is_slow:
            why = ("тайм-ауты" if timeouts >= BAD_TIMEOUTS else
                   "страницы не догружаются" if incomplete >= BAD_INCOMPLETE else
                   f"загрузка в {slow:.1f} раза медленнее обычной")
            series = self.timeout_series
            if why == "тайм-ауты" and series is not None and series["cuts"] >= NO_HELP_CUTS \
                    and raw_timeouts >= series["share"] * NO_HELP_SHARE:
                return self._timeouts_are_sites(series, raw_timeouts, now)
            if why == "тайм-ауты":
                if series is None:
                    self.timeout_series = {"from": self.allowed, "share": raw_timeouts, "cuts": 1}
                else:
                    series["cuts"] += 1
            self._congest(slow if slow is not None and slow > 1.5 else 1.5)
            return self._down(why, "сеть")
        if timeouts < FINE_TIMEOUTS:
            self.timeout_series = None  # сбавление помогло (или тайм-аутов нет) — серия кончилась
        if self.starved:
            # вкладки ждут работы: пропускная способность упирается в очередь, а не в сеть — без плато и отката
            self.plateau_windows = self.worse_windows = 0
            if timeouts <= FINE_TIMEOUTS and incomplete <= FINE_INCOMPLETE:
                self._clear_congestion()
            self.reason = "очередь"
            waiting = f"{alive - int(busy)} из {alive} вкладок ждут работы" if idle_share is not None else "работы нет"
            self.note = (f"держу {self.allowed}: {waiting}"
                         + (f" (сайтов, где можно взять страницу: {ready})" if ready is not None else "")
                         + " — больше вкладок не дадут больше страниц")
            return "hold"
        # 3) пропускная способность не растёт от новых вкладок — плато сети
        if self.worse_windows >= PLATEAU_WINDOWS and lower:
            best = max(lower, key=lambda k: lower[k])
            self.worse_windows = self.plateau_windows = 0
            self.ceiling, self.ceiling_until = best, now + PLATEAU_RETRY_SECONDS
            self._congest(1.5)
            return self._down(f"с {self.allowed} вкладками страниц в минуту меньше, чем с {best} "
                              f"({pages_per_min:.1f} против {lower[best]:.1f})", "сеть", to=best)
        fine = (timeouts <= FINE_TIMEOUTS and incomplete <= FINE_INCOMPLETE
                and (slow is None or slow <= FINE_RATIO))
        if fine:
            self._clear_congestion()
        if self.plateau_windows >= PLATEAU_WINDOWS and self.ceiling is None:
            self.ceiling, self.ceiling_until = self.allowed, now + PLATEAU_RETRY_SECONDS
        if self.ceiling is not None and now >= self.ceiling_until:
            self.ceiling = None  # срок плато вышел — можно пробовать снова
            self.plateau_windows = 0
        guard = self.guard
        if fine and self.allowed < self.maximum:
            if guard is not None and guard.hold():
                self.reason = "память"
                self.note = f"держу {self.allowed}: {guard.note or 'памяти мало'}"
                return "hold"
            if mem_low or cpu_high:
                self.reason = "память" if mem_low else "процессор"
                self.note = (f"держу {self.allowed}: " + (
                    f"свободной памяти {self.last['mem_available_mb']} МБ" if mem_low
                    else f"процессор занят на {cpu * 100:.0f} %"))
                return "hold"
            if self.ceiling is not None and self.allowed >= self.ceiling:
                self.reason = "сеть"
                self.note = (f"держу {self.allowed}: больше вкладок не дают больше страниц в минуту "
                             f"({pages_per_min:.1f}) — сеть или сайты на пределе")
                return "hold"
            fast = max(1, math.ceil(self.allowed * (SLOW_START_FACTOR - 1)))
            headroom = (cpu is not None and cpu < CPU_HEADROOM and not mem_low
                        and (slow is None or slow <= HEADROOM_SLOW) and timeouts <= FINE_TIMEOUTS / 2)
            plenty = (headroom and cpu is not None and cpu < CPU_PLENTY
                      and (guard is None or (getattr(guard, "level", "ok") == "ok"
                                             and guard.room_for(math.ceil(self.allowed * (PLENTY_FACTOR - 1))))))
            if plenty:
                fast = max(fast, math.ceil(self.allowed * (PLENTY_FACTOR - 1)))
            if self.slow_start or headroom:
                step = fast
            elif self.allowed < self.recover_to:
                step = min(fast, self.recover_to - self.allowed)  # быстро — к прежнему уровню
            else:
                step = 1
            if self.ceiling is not None:
                step = min(step, max(1, self.ceiling - self.allowed))
            if guard is not None and not guard.room_for(step):
                # памяти хватит не на всю прибавку (по средней памяти вкладки) — сколько влезет
                fit = 0
                while fit < step and guard.room_for(fit + 1):
                    fit += 1
                if fit == 0:
                    per_tab = getattr(guard, "per_tab", None)
                    self.reason = "память"
                    self.note = (f"держу {self.allowed}: памяти не хватит ещё на одну вкладку"
                                 + (f" (≈{int(per_tab) // (1024 * 1024)} МБ на вкладку)" if per_tab else ""))
                    return "hold"
                step = fit
            self.allowed = min(self.maximum, self.allowed + step)
            self.changed_wall = time.time()
            self.reason = ""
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
                "reason": self.reason, "congested": self.congested, "timeout_factor": self.timeout_factor,
                "congested_since": self.congested_since, "starved": self.starved,
                "updated": round(time.time(), 3)}


# --- ресурсы машины (только стандартная библиотека) ---------------------------------------------

_cpu_prev: dict[str, tuple[int, int]] = {}


def _proc_stat_cpu(key: str = "cpu") -> Optional[float]:
    """Linux: доля занятого процессора с прошлого вызова (с тем же ``key``) по /proc/stat."""
    try:
        with open("/proc/stat", encoding="ascii") as fh:
            fields = fh.readline().split()
    except OSError:
        return None
    if not fields or fields[0] != "cpu":
        return None
    values = [int(v) for v in fields[1:]]
    # свободно: простой, ожидание диска и nice — процессы с пониженным приоритетом (фоновый анализ лиц,
    # D-114) уступают процессор сбору сразу, это не наша нагрузка (D-126)
    idle = values[3] + (values[4] if len(values) > 4 else 0) + values[1]
    total = sum(values)
    prev = _cpu_prev.get(key)
    _cpu_prev[key] = (total, idle)
    if prev is None or total <= prev[0]:
        return None
    return max(0.0, min(1.0, 1.0 - (idle - prev[1]) / (total - prev[0])))


def _mem_linux() -> Optional[tuple[int, int]]:
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            info = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in fh if ":" in line}
    except (OSError, ValueError, IndexError):
        return None
    if "MemAvailable" not in info:
        return None
    return info["MemAvailable"], info.get("MemTotal", 0)


def _mem_macos() -> Optional[tuple[int, int]]:
    import re
    import subprocess

    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        total = 0
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return None
    size = re.search(r"page size of (\d+) bytes", out)
    page = int(size.group(1)) if size else 4096
    pages = {m.group(1).strip().lower(): int(m.group(2)) for m in re.finditer(r"^([^:]+):\s+(\d+)\.", out, re.M)}
    if not pages:
        return None
    free = sum(pages.get(k, 0) for k in ("pages free", "pages inactive", "pages speculative", "pages purgeable"))
    return free * page, total


def machine_resources(key: str = "cpu") -> dict:
    """{"cpu": 0…1, "mem_available": байт, "mem_total": байт}; чего не узнать — нет ключа.

    Процессор: /proc/stat (Linux), иначе средняя нагрузка за минуту на ядро (``os.getloadavg``).
    Память: /proc/meminfo MemAvailable (Linux), macOS — свободные+неактивные страницы ``vm_stat``."""
    out: dict[str, Any] = {}
    cpu = _proc_stat_cpu(key)  # у журнала метрик свой счёт: его замеры не сбивают окно подбора
    if cpu is None:
        try:
            cpu = os.getloadavg()[0] / max(1, os.cpu_count() or 1)
        except (OSError, AttributeError):
            cpu = None
    if cpu is not None:
        out["cpu"] = round(float(cpu), 3)
    mem = _mem_linux() if os.path.isfile("/proc/meminfo") else _mem_macos()
    if mem is not None:
        out["mem_available"], out["mem_total"] = mem
    return out


def congestion(path: Optional[str] = None) -> dict:
    """Перегрузка сети/машины по файлу координатора своего сбора (``<замок>.tabs.json``).

    → {"congested": bool, "timeout_factor": 1.0…3.0, "since": время|None}. При перегрузке страница не
    бросается: тайм-ауты страницы × ``timeout_factor``; тайм-аут во время перегрузки — ссылка обратно в
    очередь без попытки и без паузы домена. Файла нет (один браузер, старый координатор) — не перегружено."""
    quiet = {"congested": False, "timeout_factor": 1.0, "since": None}
    try:
        with open(path or tabs_path(_lock_path()), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return quiet
    if not isinstance(data, dict) or not data.get("congested"):
        return quiet
    try:
        factor = float(data.get("timeout_factor") or 1.0)
    except (TypeError, ValueError):
        factor = 1.0
    return {"congested": True, "timeout_factor": max(1.0, min(MAX_TIMEOUT_FACTOR, factor)),
            "since": data.get("congested_since")}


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
