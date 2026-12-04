"""Параметры идущего сбора — менять на ходу, без перезапуска (D-103).

Владелец: «добавь возможность изменить параметры парсинга прямо во время его работы».

Обмен — файл рядом с замком своего сбора (как ``.stop`` / ``.tabs.json``; у параллельных сборов
``.runN`` — свои): ``<замок>.live.json`` = ``{"updated": ts, "values": {ключ: значение}}``. Пишет
``python -m scraper tune ключ=значение …`` (или задача «Параметры идущего сбора» в дашборде),
атомарно и поверх прежних значений; пустое значение — вернуть к тому, с чем сбор начинался.

Читают:

* координатор вкладок (``cli._run_workers``) — раз в полсекунды: ``tabs`` (максимум вкладок),
  ``auto_tabs`` (подбор по скорости), ``time_limit`` (не поднимать вкладки после срока);
* вкладка / одиночный сбор (``main._run_capture_locked`` через ``RunTuner``) — перед каждой
  страницей: лимиты прогона, глубина, «страниц одного сайта», пауза, поведение страницы
  (быстро, скролл, тайм-ауты, видео), пауза домена.

Пауза отдельных сайтов — не файл, а общая база (``sites.backoff_until`` надолго, ``status='paused'``):
действует сразу на все сборы, снимается ``resume_domains``.

Сбор, запущенный старым кодом, файл не читает — значения просто не применятся (``tune --show``
показывает идущие сборы).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

LIVE_SUFFIX = ".live.json"
# пауза сбора: шаг ожидания между проверками «паузу сняли? стоп? срок?»
PAUSE_STEP_SECONDS = 2.0
# пауза сайта вручную: «надолго» — до снятия (дольше любых автоматических пауз, те — до суток)
MANUAL_PAUSE_SECONDS = 10 * 365 * 24 * 3600
MANUAL_PAUSE_STATUS = "paused"
MANUAL_PAUSE_REASON = "пауза вручную"


@dataclass(frozen=True)
class Spec:
    key: str
    kind: str  # int | float | bool | choice
    label: str
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: tuple[str, ...] = ()
    help: str = ""


def _max_per_site() -> int:
    from .db.repository import MAX_PER_SITE

    return MAX_PER_SITE


def _unlimited() -> int:
    from .settings import UNLIMITED_DEPTH

    return UNLIMITED_DEPTH


SPECS: tuple[Spec, ...] = (
    # вкладки и подбор
    Spec("tabs", "int", "вкладок (максимум)", 1, 100, help="сколько вкладок может работать сразу (до 100)"),
    Spec("auto_tabs", "bool", "подбор вкладок по скорости", help="on — подбирать, off — сразу все"),
    Spec("per_site", "int", "страниц одного сайта сразу", 1, 64),
    # лимиты прогона
    Spec("time_limit", "duration", "лимит времени от начала сбора", 0, 30 * 24 * 3600,
         help="секунды (или 30m, 2h); 0 — без лимита"),
    Spec("max_pages", "int", "страниц за прогон (на вкладку)", 1, 1_000_000),
    Spec("max_images", "int", "фото за прогон (0 — без предела)", 0, 100_000_000),
    Spec("depth", "int", "глубина обхода", 0, 1_000_000),
    # пауза
    Spec("paused", "bool", "пауза всего сбора", help="on — вкладки не берут новые ссылки, off — продолжить"),
    # поведение страниц
    Spec("fast", "bool", "быстро (без человеческих пауз)"),
    Spec("scroll", "bool", "скроллить страницу"),
    Spec("scroll_passes", "int", "проходов скролла", 1, 20),
    Spec("max_scroll_seconds", "int", "секунд скролла на страницу", 0, 4 * 3600),
    Spec("captcha_timeout", "int", "ждать капчу, с", 0, 24 * 3600),
    Spec("video", "choice", "видео", choices=("ignore", "frames")),
    Spec("page_timeout", "int", "тайм-аут открытия страницы, с", 5, 600),
    Spec("min_domain_delay", "float", "пауза между страницами сайта, с", 0, 600),
)
SPEC_BY_KEY: dict[str, Spec] = {s.key: s for s in SPECS}
DOMAIN_KEYS = ("pause_domains", "resume_domains")

_TRUE = ("on", "1", "true", "yes", "y", "да", "вкл", "+")
_FALSE = ("off", "0", "false", "no", "n", "нет", "выкл", "-")


def live_path(lock_path: str) -> str:
    return f"{lock_path}{LIVE_SUFFIX}"


def _lock_path() -> str:
    from . import config

    return config.collector_lock_path()


# --- значения ------------------------------------------------------------------------------------


def _duration(text: str) -> float:
    """``90``, ``90s``, ``30m``, ``2h``, ``1h30m``, ``1d`` → секунды."""
    raw = text.strip().lower().replace(" ", "")
    if re.fullmatch(r"\d+(\.\d+)?", raw):
        return float(raw)
    parts = re.findall(r"(\d+(?:\.\d+)?)([smhdсмчд])", raw)
    if not parts or "".join(a + b for a, b in parts) != raw:
        raise ValueError
    unit = {"s": 1, "с": 1, "m": 60, "м": 60, "h": 3600, "ч": 3600, "d": 86400, "д": 86400}
    return sum(float(n) * unit[u] for n, u in parts)


def parse_value(key: str, raw: Any) -> Any:
    """Значение ключа (строка из CLI или значение из файла) → проверенное. ``None`` / ``""`` — вернуть
    начальное (→ None). Неизвестный ключ или плохое значение — ``ValueError`` с понятным текстом."""
    spec = SPEC_BY_KEY.get(key)
    if spec is None:
        raise ValueError(f"неизвестный параметр «{key}»; можно: {', '.join(known_keys())}")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if spec.kind == "bool":
        if isinstance(raw, bool):
            return raw
        text = str(raw).strip().lower()
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
        raise ValueError(f"{key} ({spec.label}): нужно on или off, получено «{raw}»")
    if spec.kind == "choice":
        text = str(raw).strip().lower()
        if text not in spec.choices:
            raise ValueError(f"{key} ({spec.label}): одно из {', '.join(spec.choices)}, получено «{raw}»")
        return text
    if isinstance(raw, bool):
        raise ValueError(f"{key} ({spec.label}): нужно число")
    try:
        if spec.kind == "duration":
            number = _duration(raw) if isinstance(raw, str) else float(raw)
        else:
            number = float(str(raw).strip().replace(",", ".")) if isinstance(raw, str) else float(raw)
    except (TypeError, ValueError):
        hint = " (секунды или 30m / 2h)" if spec.kind == "duration" else ""
        raise ValueError(f"{key} ({spec.label}): нужно число{hint}, получено «{raw}»") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{key} ({spec.label}): нужно число")
    if spec.kind in ("int", "duration"):
        if number != int(number):
            raise ValueError(f"{key} ({spec.label}): нужно целое число, получено «{raw}»")
        number = int(number)
    maximum = spec.maximum
    if key == "per_site":
        maximum = _max_per_site()
    if key == "depth":
        maximum = _unlimited()
    if spec.minimum is not None and number < spec.minimum:
        raise ValueError(f"{key} ({spec.label}): не меньше {spec.minimum:g}, получено «{raw}»")
    if maximum is not None and number > maximum:
        raise ValueError(f"{key} ({spec.label}): не больше {maximum:g}, получено «{raw}»")
    return number


def known_keys() -> list[str]:
    return [s.key for s in SPECS] + list(DOMAIN_KEYS)


def parse_domains(raw: str) -> list[str]:
    """``a.ru,b.ru`` / ``https://www.a.ru/x`` → домены как в базе (без www); плохой — ``ValueError``."""
    from .crawl import page_domain

    out: list[str] = []
    for part in re.split(r"[\s,;]+", str(raw or "").strip()):
        if not part:
            continue
        domain = page_domain(part if "://" in part else f"https://{part}")
        if not domain or "." not in domain or not re.fullmatch(r"[a-z0-9.-]+", domain):
            raise ValueError(f"не похоже на домен: «{part}»")
        if domain not in out:
            out.append(domain)
    return out


@dataclass
class Request:
    """Разобранная команда ``tune``: значения сбора (None — к начальному) и домены."""

    values: dict[str, Any]
    pause_domains: list[str]
    resume_domains: list[str]


def parse_pairs(items: list[str]) -> Request:
    """``["tabs=4", "paused=on", "pause_domains=a.ru,b.ru"]`` → ``Request``; ошибка — ``ValueError``."""
    req = Request({}, [], [])
    for item in items:
        if "=" not in item:
            raise ValueError(f"нужно ключ=значение, получено «{item}»; ключи: {', '.join(known_keys())}")
        key, raw = item.split("=", 1)
        key = key.strip().lower().replace("-", "_")
        if key in DOMAIN_KEYS:
            domains = parse_domains(raw)
            if not domains:
                raise ValueError(f"{key}: нужен хотя бы один домен")
            (req.pause_domains if key == "pause_domains" else req.resume_domains).extend(domains)
            continue
        req.values[key] = parse_value(key, raw)
    return req


def _clean(values: Any) -> dict[str, Any]:
    """Значения из файла: только известные ключи с правильными значениями (чужое — молча мимо)."""
    out: dict[str, Any] = {}
    if not isinstance(values, dict):
        return out
    for key, raw in values.items():
        try:
            value = parse_value(str(key), raw)
        except ValueError:
            continue
        if value is not None:
            out[str(key)] = value
    return out


def read_file(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_values(path: str) -> dict[str, Any]:
    return _clean(read_file(path).get("values"))


def write_values(path: str, changes: dict[str, Any], *, since: Optional[float] = None,
                 reset: bool = False) -> dict[str, Any]:
    """Записать изменения поверх прежних значений (``None`` — убрать ключ: к начальному), атомарно.

    ``since`` — начало сбора (замок): значения, записанные до него (прошлый сбор с этим замком), не
    наследуются. ``reset`` — забыть все прежние. → итоговые значения."""
    data = read_file(path)
    current = {} if reset else _clean(data.get("values"))
    try:
        updated = float(data.get("updated") or 0)
    except (TypeError, ValueError):
        updated = 0.0
    if since is not None and updated < float(since):
        current = {}
    for key, value in changes.items():
        if value is None:
            current.pop(key, None)
        else:
            current[key] = parse_value(key, value)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"updated": round(time.time(), 3), "values": current}, fh, ensure_ascii=False)
    os.replace(tmp, path)
    return current


def clear(lock_path: str) -> None:
    """Новый сбор с этим замком: значения прошлого сбора не действуют."""
    try:
        os.remove(live_path(lock_path))
    except OSError:
        pass


class LiveReader:
    """Значения файла своего сбора; файл перечитывается, только когда изменился (mtime/размер)."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or live_path(_lock_path())
        self._stamp: Optional[tuple[int, int]] = None
        self._values: dict[str, Any] = {}

    def values(self) -> dict[str, Any]:
        try:
            st = os.stat(self.path)
        except OSError:
            self._stamp, self._values = None, {}
            return {}
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp != self._stamp:
            self._values = read_values(self.path)
            self._stamp = stamp
        return dict(self._values)


def show(key: str, value: Any) -> str:
    spec = SPEC_BY_KEY.get(key)
    label = spec.label if spec else key
    if isinstance(value, bool):
        text = "да" if value else "нет"
    elif key == "time_limit":
        text = "без лимита" if not value else _human_seconds(int(value))
    elif key == "max_images" and not value:
        text = "без предела"
    elif key == "depth" and value >= _unlimited():
        text = "весь сайт"
    elif isinstance(value, float):
        text = f"{value:g}"
    else:
        text = str(value)
    return f"{label}: {text}"


def describe(values: dict[str, Any]) -> str:
    return "; ".join(show(k, v) for k, v in values.items()) or "как при запуске"


def _human_seconds(seconds: int) -> str:
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    parts = [f"{hours} ч" if hours else "", f"{minutes} мин" if minutes else "", f"{secs} с" if secs else ""]
    return " ".join(p for p in parts if p) or "0 с"


def describe_changes(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Что поменялось: «вкладок (максимум): 4», «глубина обхода: как при запуске»."""
    out = []
    for key in [s.key for s in SPECS]:
        if before.get(key) == after.get(key):
            continue
        if key in after:
            out.append(show(key, after[key]))
        else:
            spec = SPEC_BY_KEY[key]
            out.append(f"{spec.label}: как при запуске")
    return out


# --- идущие сборы ---------------------------------------------------------------------------------


def collect_number(lock_path: str) -> int:
    """Номер сбора: 1 — основной замок, N — ``collector.lock.runN``."""
    match = re.search(r"\.run(\d+)$", lock_path)
    return int(match.group(1)) if match else 1


def running_collects() -> list[dict[str, Any]]:
    """Идущие сборы: номер, замок, pid, что это, с какого времени и их значения на ходу."""
    from .locks import collecting_holders

    out = []
    for holder in collecting_holders():
        path = holder["path"]
        out.append({"number": collect_number(path), "path": path, "pid": holder.get("pid"),
                    "purpose": holder.get("purpose") or "сбор", "started_at": holder.get("started_at"),
                    "values": read_values(live_path(path))})
    return sorted(out, key=lambda c: c["number"])


def select(collects: list[dict[str, Any]], which: Optional[str]) -> list[dict[str, Any]]:
    """``None`` / ``all`` — все; номер — только он (нет такого — ``ValueError``)."""
    if which in (None, "", "all", "все"):
        return collects
    try:
        number = int(str(which))
    except ValueError:
        raise ValueError(f"--collect: номер сбора или all, получено «{which}»") from None
    chosen = [c for c in collects if c["number"] == number]
    if not chosen:
        have = ", ".join(str(c["number"]) for c in collects) or "нет"
        raise ValueError(f"сбора {number} нет среди идущих (идут: {have})")
    return chosen


# --- пауза сайтов (общая база) ---------------------------------------------------------------------


def pause_domains(db: Any, domains: list[str]) -> list[str]:
    from .db.repository import SiteRepository

    sites = SiteRepository(db)
    for domain in domains:
        sites.pause_manual(domain, MANUAL_PAUSE_SECONDS, reason=MANUAL_PAUSE_REASON)
    return domains


def resume_domains(db: Any, domains: list[str]) -> list[str]:
    from .db.repository import SiteRepository

    sites = SiteRepository(db)
    return [d for d in domains if sites.resume_manual(d)]


def paused_domains(db: Any) -> list[str]:
    from .db.repository import SiteRepository

    return SiteRepository(db).manual_paused()


# --- вкладка / одиночный сбор ---------------------------------------------------------------------


class RunTuner:
    """Значения на ходу для одного процесса сбора (вкладка воркера или ``run`` одним браузером).

    ``refresh()`` — перед каждой страницей (``crawl_site(tune=…)``): переносит живые значения в
    ``page_kwargs`` и ``throttle``, считает лимиты; возвращает то, что нужно обходу (страниц сайта,
    страниц за прогон, глубина, сколько осталось времени, пауза). Ключа нет — значение, с которым
    процесс начинал. Время считается от начала сбора (``run_started_at``: у вкладок — старт
    координатора), лимит при запуске — от начала этого процесса, как раньше.
    """

    def __init__(self, reader: Optional[LiveReader], *, page_kwargs: dict[str, Any], throttle: Any = None,
                 per_site: int, max_pages: int, max_images: int, depth: int, whole_site: bool,
                 time_limit: Optional[float], run_started_at: float, started: Optional[float] = None,
                 page_defaults: Optional[dict[str, Any]] = None, log: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time):
        self.reader = reader
        self.page_kwargs = page_kwargs
        self.base_kwargs = dict(page_kwargs)
        self.throttle = throttle
        self.base_min_delay = float(getattr(throttle, "min_delay", 0.0) or 0.0) if throttle is not None else 0.0
        self.base = {"per_site": int(per_site or 1), "max_pages": int(max_pages if max_pages is not None else 200),
                     "max_images": int(max_images or 0), "depth": int(depth or 0)}
        self.whole_site = bool(whole_site)
        self.clock = clock
        self.wall = wall
        self.started = clock() if started is None else started
        self.run_started_at = float(run_started_at)
        self.base_deadline = (self.started + float(time_limit)) if time_limit is not None else None
        self.page_defaults = page_defaults or {}
        self.log = log
        self.live: dict[str, Any] = {}
        self.effective: dict[str, Any] = dict(self.base)
        self.deadline = self.base_deadline

    def _values(self) -> dict[str, Any]:
        if self.reader is None:
            return {}
        try:
            return self.reader.values()
        except Exception:  # noqa: BLE001 — файл на ходу не роняет сбор
            return {}

    def refresh(self) -> dict[str, Any]:
        live = self._values()
        if live != self.live:
            changes = describe_changes(self.live, live)
            self.live = live
            self._apply(live)
            if changes:
                self.log("[*] Параметры на ходу (со следующей страницы): " + "; ".join(changes))
                try:
                    from .activity import log as activity_log

                    activity_log("live_tune", _lock_path(), "; ".join(changes)[:300], level="ok")
                except Exception:  # noqa: BLE001
                    pass
        if "time_limit" in live:
            limit = int(live["time_limit"])
            self.deadline = None if limit <= 0 else \
                self.clock() + (self.run_started_at + limit - self.wall())
        else:
            self.deadline = self.base_deadline
        left = None if self.deadline is None else self.deadline - self.clock()
        return {"per_site": self.effective["per_site"], "max_pages": self.effective["max_pages"],
                "crawl_depth": self.effective["depth"], "time_left": left,
                "paused": bool(live.get("paused"))}

    def _apply(self, live: dict[str, Any]) -> None:
        eff = dict(self.base)
        for key in ("per_site", "max_pages", "max_images"):
            if key in live:
                eff[key] = int(live[key])
        if "depth" in live:
            depth = int(live["depth"])
            eff["depth"] = _unlimited() if self.whole_site and depth == 0 else depth
        self.effective = eff
        kw = dict(self.base_kwargs)
        kw["max_images"] = eff["max_images"]
        base_fast = self.base_kwargs.get("humanize") is False
        fast = live.get("fast", base_fast)
        if fast and not base_fast:
            kw.update(humanize=False, settle_ms=0, wait_ms=0,
                      quiet_ms=min(int(kw.get("quiet_ms") or 0), 800), scroll_passes=1)
        elif not fast and base_fast:
            kw["humanize"] = True
            for name in ("settle_ms", "wait_ms", "quiet_ms", "scroll_passes"):
                if name in self.page_defaults:
                    kw[name] = self.page_defaults[name]
        if "scroll" in live:
            kw["scroll"] = bool(live["scroll"])
        if "scroll_passes" in live:
            kw["scroll_passes"] = int(live["scroll_passes"])
        if "max_scroll_seconds" in live:
            kw["max_seconds"] = int(live["max_scroll_seconds"])
        if "captcha_timeout" in live:
            kw["captcha_timeout"] = int(live["captcha_timeout"])
        if "video" in live:
            kw["video_mode"] = live["video"]
        if "page_timeout" in live:
            kw["timeout_ms"] = int(live["page_timeout"]) * 1000
        self.page_kwargs.clear()
        self.page_kwargs.update(kw)
        if self.throttle is not None:
            from . import config

            min_delay = float(live.get("min_domain_delay", self.base_min_delay))
            if hasattr(self.throttle, "set_min_delay") and min_delay != self.throttle.min_delay:
                self.throttle.set_min_delay(min_delay)
            self.throttle.human_gap = config.human_page_gap(min_delay, fast=bool(fast))

    def timed_out(self) -> bool:
        return self.deadline is not None and self.clock() >= self.deadline

    @property
    def max_images(self) -> int:
        return int(self.effective.get("max_images") or 0)

    @property
    def depth(self) -> int:
        return int(self.effective.get("depth") or 0)


# --- координатор вкладок -------------------------------------------------------------------------


class CoordinatorTuner:
    """Координатор: ``tabs`` → максимум мест пула и подбора; ``auto_tabs`` — подбор вкл/выкл (выкл —
    разрешено = максимум); ``time_limit`` → срок, после которого вкладки не поднимаются.

    ``step()`` → True, если разрешённое число вкладок поменялось (координатор перепишет ``.tabs.json``:
    лишние вкладки доделают страницу и уступят место)."""

    def __init__(self, reader: Optional[LiveReader], *, pool: Any, controller: Any, workers: int, auto: bool,
                 deadline: Optional[float], started: float, log: Callable[[str], None] = print):
        self.reader = reader
        self.pool = pool
        self.controller = controller
        self.base_max = max(1, int(workers))
        self.base_auto = bool(auto)
        self.auto = bool(auto)
        self.base_deadline = deadline
        self.started = started
        self.log = log
        self.live: dict[str, Any] = {}

    def step(self) -> bool:
        if self.reader is None:
            return False
        try:
            live = self.reader.values()
        except Exception:  # noqa: BLE001
            return False
        if live == self.live:
            return False
        before = self.live
        self.live = live
        ctl = self.controller
        was = (ctl.allowed, ctl.maximum)
        maximum = int(live.get("tabs", self.base_max))
        auto = bool(live.get("auto_tabs", self.base_auto))
        if maximum != ctl.maximum:
            ctl.maximum = maximum
            self.pool.maximum = maximum
            if ctl.allowed > maximum:
                ctl.allowed = maximum
            ctl.note = f"максимум вкладок изменён на ходу: {maximum}"
        if auto != self.auto:
            self.auto = auto
            if auto:
                ctl.window = []
                ctl.changed_at = ctl.clock()
                ctl.note = "подбор по скорости включён на ходу"
            else:
                ctl.note = "подбор выключен на ходу: работают все вкладки"
        if not self.auto:
            ctl.allowed = ctl.maximum
        if "time_limit" in live:
            limit = int(live["time_limit"])
            self.pool.deadline = None if limit <= 0 else self.started + limit
        else:
            self.pool.deadline = self.base_deadline
        changes = [c for c in describe_changes(before, live)
                   if c.split(":")[0] in (SPEC_BY_KEY["tabs"].label, SPEC_BY_KEY["auto_tabs"].label,
                                          SPEC_BY_KEY["time_limit"].label)]
        if changes:
            self.log(f"[*] Параметры на ходу: {'; '.join(changes)} — вкладок разрешено {ctl.allowed} "
                     f"из {ctl.maximum}")
        return (ctl.allowed, ctl.maximum) != was or bool(changes)


__all__ = ["LIVE_SUFFIX", "SPECS", "LiveReader", "RunTuner", "CoordinatorTuner", "Request", "parse_pairs",
           "parse_value", "parse_domains", "write_values", "read_values", "clear", "live_path",
           "running_collects", "select", "pause_domains", "resume_domains", "paused_domains", "describe"]
