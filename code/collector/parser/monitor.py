"""Бесконечный парсинг сайтов (D-080): головные страницы опрашиваются по расписанию.

Владелец: «список головных страниц сайтов, код периодически (по умолчанию раз в 15 минут, для
каждого сайта — своё) их опрашивает. Отдельный браузер (сверх лимита в 8), в нём столько вкладок,
сколько сайтов; вкладку случайно закрыли — открыть снова, открыли лишние — закрыть, сайт убрали из
списка — закрыть. Новые ссылки этого домена — пройти (весь сайт, всегда), другие домены — в
очередь. Раз в 60 минут посещать и старые ссылки домена: фото, которые уже есть, повторно не
качать, новые — скачать (лучшее качество выбирает склейка дублей D-076), искать на них новые ссылки».

Как устроено:

* Список — ``<data>/database/monitor.json`` (правится в «Управлении» или ``scraper monitor set``);
  процесс перечитывает его на каждом круге, поэтому изменения применяются на ходу.
* Свой замок ``monitor.lock`` — работает одновременно с обычным сбором (воркерами): общая очередь
  ``links`` и аренды не дают двоим открыть одну ссылку.
* Один браузер, вкладка на сайт. Круг (раз в ``TICK_SECONDS``): сверить вкладки со списком, затем
  сайт, у которого подошло время, — опрос: головная страница разбирается заново, дальше по
  неразобранным ссылкам этого домена (весь сайт), не больше ``PAGES_PER_TICK`` страниц за круг,
  чтобы сайты шли по очереди. Чужие домены — только в очередь.
* Старые ссылки: раз в ``revisit_min`` начинается проход по уже разобранным страницам домена —
  пачками по ``REVISIT_BATCH`` за круг (курсор по номеру ссылки), пока не пройдёт все; затем
  ждёт следующего часа. Повторная загрузка тех же фото не происходит (загрузчик пропускает
  известные адреса, одинаковые байты склеиваются).
* Остановка: SIGTERM/SIGINT (кнопка «Остановить» в «Управлении»), Ctrl+C — после текущей страницы;
  браузер закрывается. Общая просьба ``scraper stop`` (для обычного сбора) монитор не останавливает.
"""

from __future__ import annotations

import json
import os
import re
import signal
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from . import config

CONFIG_FILENAME = "monitor.json"
STATE_FILENAME = "monitor_state.json"
LOCK_FILENAME = "monitor.lock"
DEFAULT_INTERVAL_MIN = 15.0
DEFAULT_REVISIT_MIN = 60.0
TICK_SECONDS = 5.0  # как часто сверять вкладки и расписание
# страниц одного сайта за круг (дальше — следующий сайт, потом снова); env — для тестов
PAGES_PER_TICK = int(os.environ.get("PHOTO_PARSER_MONITOR_PAGES") or 30)
REVISIT_BATCH = 20  # старых страниц домена за круг повторного обхода
MIN_INTERVAL_MIN = 1.0


@dataclass
class Site:
    url: str
    interval_min: float = DEFAULT_INTERVAL_MIN
    revisit_min: float = DEFAULT_REVISIT_MIN
    category: Optional[int] = None  # метка категории сайта (D-099): «адрес 15 60 #3»

    @property
    def domain(self) -> str:
        from .crawl import page_domain

        return page_domain(self.url)


@dataclass
class SiteState:
    last_poll: float = 0.0
    revisit_started: float = 0.0
    revisit_cursor: int = 0  # link_id, после которого продолжить проход по старым
    revisit_active: bool = False
    polls: int = 0
    last_error: str = ""
    head_at: float = 0.0  # когда головная страница последний раз ставилась на разбор заново
    extra: dict[str, Any] = field(default_factory=dict)


def config_path() -> str:
    return os.path.join(config.database_dir(), CONFIG_FILENAME)


def state_path() -> str:
    return os.path.join(config.database_dir(), STATE_FILENAME)


def lock_path() -> str:
    return os.path.join(config.run_dir(), LOCK_FILENAME)


# --- список сайтов ----------------------------------------------------------------------------

_LINE = re.compile(r"^\s*(\S+)(?:\s+(\d+(?:[.,]\d+)?))?(?:\s+(\d+(?:[.,]\d+)?))?\s*$")


def parse_lines(text: str) -> tuple[list[Site], list[str]]:
    """Строки «адрес [минут] [старые_минут] [#категория]» → сайты и непонятые строки. Пустые и ``#`` — пропуск.

    Домен без схемы — https. Один сайт (домен) — одна строка: повтор заменяет прежнюю.
    """
    from .urls import stored_http_url

    sites: dict[str, Site] = {}
    bad: list[str] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        from .site_categories import split_label

        line, category = split_label(line)
        m = _LINE.match(line)
        if not m:
            bad.append(line)
            continue
        url = m.group(1)
        if "://" not in url:
            url = "https://" + url
        try:
            url = stored_http_url(url)
        except Exception:  # noqa: BLE001
            bad.append(line)
            continue
        interval = float(m.group(2).replace(",", ".")) if m.group(2) else DEFAULT_INTERVAL_MIN
        revisit = float(m.group(3).replace(",", ".")) if m.group(3) else DEFAULT_REVISIT_MIN
        site = Site(url, max(MIN_INTERVAL_MIN, interval), max(MIN_INTERVAL_MIN, revisit), category)
        if not site.domain:
            bad.append(line)
            continue
        sites[site.domain] = site
    return list(sites.values()), bad


def format_lines(sites: list[Site]) -> str:
    return "\n".join(f"{s.url} {s.interval_min:g} {s.revisit_min:g}" + (f" #{s.category}" if s.category else "")
                     for s in sites)


def load_sites(path: Optional[str] = None) -> list[Site]:
    try:
        with open(path or config_path(), encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return []
    out = []
    for item in doc.get("sites") or []:
        try:
            out.append(Site(str(item["url"]), float(item.get("interval_min") or DEFAULT_INTERVAL_MIN),
                            float(item.get("revisit_min") or DEFAULT_REVISIT_MIN),
                            int(item["category"]) if item.get("category") else None))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def record_categories(sites: list[Site]) -> int:
    """Метки сайтов списка (``#3``) — в базу сбора как метки ссылок (D-099)."""
    labelled = [(s.url, s.category) for s in sites if s.category]
    if not labelled:
        return 0
    from .db import initialize_database
    from .site_categories import record_labels

    db = initialize_database(verbose=False)
    try:
        return record_labels(db, labelled)
    finally:
        db.close()


def save_sites(sites: list[Site], path: Optional[str] = None) -> str:
    path = path or config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"sites": [asdict(s) for s in sites]}, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


def load_state() -> dict[str, SiteState]:
    try:
        with open(state_path(), encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return {}
    out = {}
    for dom, raw in (doc or {}).items():
        try:
            out[dom] = SiteState(**{k: v for k, v in raw.items() if k in SiteState.__dataclass_fields__})
        except TypeError:
            continue
    return out


def save_state(state: dict[str, SiteState]) -> None:
    tmp = state_path() + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({d: asdict(s) for d, s in state.items()}, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, state_path())
    except OSError:
        pass


# --- расписание --------------------------------------------------------------------------------


def due(site: Site, st: SiteState, now: float) -> bool:
    """Пора опросить: интервал прошёл, или идёт повторный проход по старым ссылкам."""
    return st.revisit_active or now - st.last_poll >= site.interval_min * 60.0


def pick_next(sites: list[Site], state: dict[str, SiteState], now: float) -> Optional[Site]:
    """Сайт, который дольше всех ждёт своего опроса (среди тех, кому пора)."""
    ready = [s for s in sites if due(s, state.setdefault(s.domain, SiteState()), now)]
    if not ready:
        return None
    return min(ready, key=lambda s: state[s.domain].last_poll)


def head_due(site: Site, st: SiteState, now: float) -> bool:
    """Головную разобрать заново — не чаще раза в ``interval_min``: во время повторного обхода старых
    ссылок опрос идёт каждый круг, но головная от этого не перечитывается каждые несколько секунд."""
    return now - st.head_at >= site.interval_min * 60.0


def start_revisit_if_due(site: Site, st: SiteState, now: float) -> bool:
    if st.revisit_active or now - st.revisit_started < site.revisit_min * 60.0:
        return False
    st.revisit_active, st.revisit_started, st.revisit_cursor = True, now, 0
    return True


def requeue_old_batch(links: Any, domain: str, st: SiteState, batch: int = REVISIT_BATCH) -> int:
    """Следующая пачка уже разобранных страниц домена — снова в очередь (повторный обход).

    Курсор — номер ссылки: каждая страница за проход ровно один раз. Конец — проход завершён.
    """
    rows = links.db.query_all(
        "SELECT link_id, url FROM links WHERE domain = ? AND status = 'parsed' AND link_id > ? "
        "ORDER BY link_id LIMIT ?", (domain, int(st.revisit_cursor), int(batch)))
    if not rows:
        st.revisit_active = False
        return 0
    for r in rows:
        links.reset_links(url=str(r["url"]))
    st.revisit_cursor = int(rows[-1]["link_id"])
    return len(rows)


# --- вкладки -----------------------------------------------------------------------------------


def _alive(page: Any) -> bool:
    try:
        return page is not None and not page.is_closed()
    except Exception:  # noqa: BLE001
        return False


def reconcile_tabs(context: Any, tabs: dict[str, Any], sites: list[Site], *,
                   new_page: Callable[[Any], Any], log: Callable[[str], None] = print) -> dict[str, int]:
    """Вкладки = сайты списка: закрытую — открыть снова, лишнюю — закрыть, убранный сайт — закрыть.

    ``tabs``: домен → вкладка (меняется на месте). Новая вкладка открывается на головной странице;
    разбор её — при опросе. Вернуть счётчики.
    """
    out = {"opened": 0, "closed": 0}
    wanted = {s.domain: s for s in sites}
    for dom in [d for d in tabs if d not in wanted]:
        page = tabs.pop(dom)
        if _alive(page):
            try:
                page.close()
            except Exception:  # noqa: BLE001
                pass
            out["closed"] += 1
            log(f"[*] монитор: {dom} убран из списка — вкладка закрыта")
    for dom, site in wanted.items():
        if _alive(tabs.get(dom)):
            continue
        page = new_page(context)
        tabs[dom] = page
        out["opened"] += 1
        try:
            page.goto(site.url, wait_until="domcontentloaded", timeout=45000)
        except Exception as exc:  # noqa: BLE001 — откроется при опросе
            log(f"[!] монитор: {site.url} не открылась: {type(exc).__name__}")
        log(f"[*] монитор: вкладка {dom} открыта")
    ours = {id(p) for p in tabs.values()}
    try:
        pages = list(context.pages)
    except Exception:  # noqa: BLE001
        pages = []
    for page in pages:
        if id(page) in ours or not _alive(page):
            continue
        try:
            page.close()
            out["closed"] += 1
            log("[*] монитор: лишняя вкладка закрыта")
        except Exception:  # noqa: BLE001
            pass
    return out


class SharedTab:
    """Вкладка сайта как «браузер» одного опроса для ``main._run_capture_locked``.

    open/close не трогают браузер: вкладка живёт между опросами. Переход на другую страницу
    может заменить вкладку (новая открывается, старая закрывается) — ``page`` обновляется.
    Падение браузера опрос не чинит: ``restart`` → False, монитор перезапустит браузер сам.
    """

    def __init__(self, page: Any, on_open: Optional[Callable[[Any], None]] = None):
        self.page = page
        self.on_open = on_open
        self.restarts = 0
        self.max_restarts = 0

    def open(self):
        if self.on_open is not None:
            self.on_open(self.page)
        return self.page

    def close(self) -> None:  # вкладка остаётся
        return None

    def restart(self, reason: BaseException) -> bool:  # noqa: ARG002
        return False


# --- главный цикл ------------------------------------------------------------------------------


class _Stop(Exception):
    pass


def _say(text: str) -> None:
    """Строка журнала сразу (журнал задачи «Управления» — файл: без буфера)."""
    print(text, flush=True)


def run(ns: Any, *, log: Callable[[str], None] = _say) -> int:
    """``scraper monitor``: до остановки опрашивать сайты списка."""
    import main as collector_main

    from .browser import browser_session
    from .cli import _bootstrap, _open_db, build_run_args
    from .db import ImageRepository, LinkRepository, RunRepository
    from .locks import LockBusy, ProcessLock
    from .activity import log as activity_log
    from .settings import UNLIMITED_DEPTH
    from .tabs import owned_new_page

    _bootstrap()
    try:
        lock = ProcessLock(lock_path(), purpose="monitor").acquire()
    except LockBusy as busy:
        log(f"[!] Бесконечный парсинг уже идёт: pid={busy.holder.get('pid')}")
        return collector_main.EXIT_BUSY
    stop = {"flag": False}

    def on_signal(signum, frame):  # noqa: ARG001
        stop["flag"] = True

    previous = {}
    for name in ("SIGTERM", "SIGHUP", "SIGINT"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                previous[sig] = signal.signal(sig, on_signal)
            except (ValueError, OSError):
                pass
    db = _open_db(getattr(ns, "db", None))
    images, runs, links = ImageRepository(db), RunRepository(db), LinkRepository(db)
    state = load_state()
    activity_log("monitor_start", "monitor", f"sites={len(load_sites())}", level="ok")
    log(f"[*] Бесконечный парсинг: список — {config_path()}; остановка — кнопкой или Ctrl+C")
    exit_code = 0
    try:
        while not stop["flag"]:
            base = build_run_args(_ns_for(ns), db)
            try:
                with browser_session(headed=base.headed, slow_mo=base.slow_mo,
                                     device_scale_factor=base.device_scale_factor, channel="chromium",
                                     user_data_dir="", profile_directory=base.profile_directory,
                                     cdp_url="") as first:
                    context = first.context
                    tabs: dict[str, Any] = {}
                    adopted = False
                    while not stop["flag"]:
                        sites = load_sites()
                        if not adopted and sites:  # первая вкладка браузера — первому сайту
                            tabs[sites[0].domain] = first
                            adopted = True
                        reconcile_tabs(context, tabs, sites, new_page=owned_new_page, log=log)
                        now = time.time()
                        site = pick_next(sites, state, now)
                        if site is None:
                            # между опросами — повторы загрузок, срок которых настал (до 10 за ~сутки)
                            from .downloader import drain_due

                            drain_due(db, seconds=60.0, log=log, should_stop=lambda: stop["flag"])
                            _sleep(TICK_SECONDS, stop)
                            continue
                        st = state[site.domain]
                        if start_revisit_if_due(site, st, now) and st.polls:
                            log(f"[*] монитор: {site.domain} — повторный обход старых страниц")
                        old = requeue_old_batch(links, site.domain, st) if st.revisit_active else 0
                        tabs[site.domain] = _poll(site, tabs[site.domain], base, images, runs, links,
                                                  stop=stop, old=old, log=log,
                                                  unlimited_depth=UNLIMITED_DEPTH, state=st)
                        st.last_poll, st.polls = time.time(), st.polls + 1
                        save_state(state)
            except _Stop:
                break
            except Exception as exc:  # noqa: BLE001 — браузер упал: открыть заново
                if stop["flag"]:
                    break
                log(f"[!] монитор: браузер упал ({type(exc).__name__}: {exc}) — перезапуск через 10 с")
                activity_log("monitor_browser", "monitor", f"{type(exc).__name__}: {exc}"[:300], level="warn")
                _sleep(10.0, stop)
    finally:
        save_state(state)
        activity_log("monitor_stop", "monitor", "", level="ok")
        for sig, old in previous.items():
            try:
                signal.signal(sig, old)
            except (ValueError, OSError):
                pass
        db.close()
        lock.release()
    log("[+] Бесконечный парсинг остановлен")
    return exit_code


def _sleep(seconds: float, stop: dict[str, bool]) -> None:
    end = time.monotonic() + seconds
    while not stop["flag"] and time.monotonic() < end:
        time.sleep(min(0.5, end - time.monotonic()))


def _ns_for(ns: Any) -> Any:
    """Флаги сбора для опроса — как у ``run`` без ссылок, плюс «весь сайт» всегда."""
    import argparse

    return argparse.Namespace(
        urls=["monitor"], depth=None, max_pages=None, whole_site=True,
        time_limit=None, max_attempts=None, per_site=None,
        headed=getattr(ns, "headed", None), no_profile=True, fast=bool(getattr(ns, "fast", False)),
        captcha_timeout=None, video_mode=None, analysis_mode=getattr(ns, "analysis_mode", None),
        pause_after_load=False, slot=None,
    )


def _poll(site: Site, page: Any, base: Any, images: Any, runs: Any, links: Any, *,
          stop: dict[str, bool], old: int, log: Callable[[str], None], unlimited_depth: int,
          state: SiteState) -> Any:
    """Один опрос сайта во его вкладке: головная заново + новые/возвращённые страницы домена."""
    import copy

    import main as collector_main

    from .activity import log as activity_log

    now = time.time()
    refresh_head = head_due(site, state, now)
    if refresh_head:
        links.reset_links(url=site.url)  # головная — разобрать заново (новые ссылки на ней)
        state.head_at = now
    args = copy.copy(base)
    args.url = site.url
    args.crawl_whole_site = True
    args.same_domain_only = True
    args.crawl_depth = unlimited_depth
    args.max_pages = PAGES_PER_TICK
    args.resume = False
    args.queue_only = False
    args.download_drain_seconds = 20
    # головная не сброшена (круг повторного обхода) — она уже разобрана: без вопроса «парсить
    # повторно?» обход сразу идёт по очереди домена
    args.unattended = not refresh_head
    tab = SharedTab(page)
    args.shared_tab = tab

    def stop_check() -> None:
        if stop["flag"]:
            from .outcomes import StopRequested

            raise StopRequested("монитор остановлен")

    args.stop_override = stop_check
    log(f"[*] монитор: опрос {site.url}" + (f" (+{old} старых страниц на повторный обход)" if old else ""))
    try:
        collector_main._run_capture_locked(args, images, runs, links)
        state.last_error = ""
    except KeyboardInterrupt:
        stop["flag"] = True
    except Exception as exc:  # noqa: BLE001 — ошибка опроса не останавливает монитор
        if "BrowserCrashed" in type(exc).__name__ or "Target" in str(exc):
            raise
        state.last_error = f"{type(exc).__name__}: {exc}"[:300]
        log(f"[!] монитор: {site.domain}: {state.last_error}")
        activity_log("monitor_poll", site.url, state.last_error, level="warn")
    return tab.page
