"""Исходы страницы и причины остановки обхода.

Два семейства исключений:

* ``PageOutcome`` — страница не удалась по внешней причине (HTTP 404/429/5xx,
  капча, robots.txt). Это не баг парсера: ссылка получает свой статус
  (``gone`` / ``failed`` с повтором / ``captcha`` / ``robots``), обход идёт дальше.
* ``CrawlInterrupted`` — остановить обход сейчас (диск полон, лимит времени,
  умер браузер). Ссылка возвращается в очередь без вердикта; падение браузера
  можно пережить перезапуском сессии.

``StopRequested`` — SIGTERM/SIGHUP: наследник KeyboardInterrupt, поэтому все
существующие ветки «Ctrl+C» (закрыть браузер, записать прогон) срабатывают сами.
"""

from __future__ import annotations

import signal
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

# HTTP-коды документа, после которых страницы нет (повторять бессмысленно)
GONE_STATUSES = frozenset({404, 410})
# временные отказы: повтор с бэкоффом и пауза домена
THROTTLE_STATUSES = frozenset({429, 503})


class PageOutcome(Exception):
    """Страница получила вердикт без собранного контента."""

    link_status = "failed"

    def __init__(
        self,
        detail: str,
        *,
        http_status: Optional[int] = None,
        retry_after: Optional[float] = None,
        final_url: Optional[str] = None,
    ):
        super().__init__(detail)
        self.detail = detail
        self.http_status = http_status
        self.retry_after = retry_after
        self.final_url = final_url


class HttpErrorPage(PageOutcome):
    """Документ ответил 4xx/5xx."""

    def __init__(self, status: int, *, retry_after: Optional[float] = None,
                 final_url: Optional[str] = None):
        super().__init__(
            f"HTTP {status}", http_status=status, retry_after=retry_after, final_url=final_url
        )
        if status in GONE_STATUSES:
            self.link_status = "gone"
        else:
            self.link_status = "failed"

    @property
    def throttled(self) -> bool:
        return self.http_status in THROTTLE_STATUSES


class CaptchaBlocked(PageOutcome):
    """Капча/антибот закрывает страницу. Не обходим: откладываем домен.

    ``strong`` — страница-заглушка антибота (Cloudflare и т.п.): это про весь
    домен, пауза длинная. Слабый случай — виджет на почти пустой странице
    (форма входа): пауза домена короткая и растёт, только если это повторяется.
    """

    link_status = "captcha"

    def __init__(self, detail: str, *, strong: bool = True, **kwargs):
        super().__init__(detail, **kwargs)
        self.strong = strong


class BlockedRedirect(PageOutcome):
    """Адрес не в запретах, но перевёл на запрещённый домен (owner 05.12.2026: ссылка на YouTube через
    свой сокращатель): страницу не собираем, ссылка — ``blocked`` с пометкой (запреты её не откроют)."""

    link_status = "blocked"
    NOTE_PREFIX = "переход на запрещённый адрес: "

    def __init__(self, target: str, reason: str = ""):
        super().__init__(f"{self.NOTE_PREFIX}{target}" + (f" ({reason})" if reason else ""), final_url=target)
        self.target = target


class AccessRestricted(PageOutcome):
    """Сайт не пускает с IP сервера (451, GDPR, «Access Restricted», «Access denied» без капчи).

    Не капча и не ошибка страницы: домен получает метку ``sites.status='ip_blocked'`` и паузу
    ``ACCESS_RETRY_SECONDS``; его ссылки остаются в базе и ждут, попытка не засчитывается
    (сервер, 05.12.2026: такие сайты висели в карантине капчи по кругу)."""

    link_status = "failed"
    NOTE_PREFIX = "запрещено подключение с IP сервера: "

    def __init__(self, reason: str, *, http_status: Optional[int] = None, final_url: Optional[str] = None):
        super().__init__(f"{self.NOTE_PREFIX}{reason}", http_status=http_status, final_url=final_url)
        self.reason = reason


# пауза домена, который не пускает с IP сервера: неделя, потом одна пробная страница
ACCESS_RETRY_SECONDS = 7 * 24 * 3600


class CrawlInterrupted(RuntimeError):
    """Остановить обход; текущую ссылку вернуть в очередь."""

    # засчитывать ли попытку странице (падение браузера — да: она могла его уронить)
    keep_attempt = False
    stop_reason = "interrupted"


class TimeLimitReached(CrawlInterrupted):
    stop_reason = "time_limit"


class BrowserCrashed(CrawlInterrupted):
    """Chromium/вкладка умерли или зависли (watchdog). Лечится перезапуском сессии."""

    keep_attempt = True
    stop_reason = "browser_crashed"


class DiskLow(CrawlInterrupted):
    stop_reason = "disk_low"


class DomainPaused(Exception):
    """Пока страница ждала своей очереди к домену, сосед-воркер поставил домен на паузу
    (429/503/капча): страницу не открываем, она без попытки возвращается в очередь."""

    def __init__(self, domain: str, seconds: float):
        super().__init__(f"домен {domain} на паузе ещё {int(seconds)} с")
        self.domain = domain
        self.seconds = seconds


class StopRequested(KeyboardInterrupt):
    """SIGTERM/SIGHUP — мягкая остановка, как Ctrl+C."""


def parse_retry_after(value: Optional[str]) -> Optional[float]:
    """``Retry-After``: секунды или HTTP-дата. None — не понять/нет."""
    text = (value or "").strip()
    if not text:
        return None
    try:
        return max(0.0, float(int(text)))
    except ValueError:
        pass
    try:
        from datetime import datetime, timezone
        from email.utils import parsedate_to_datetime

        when = parsedate_to_datetime(text)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, IndexError):
        return None


# Остановка по сигналу (D-079, мягкая остановка D-NEW). Первый SIGTERM/SIGHUP (и Ctrl+C) только ставит
# отметку и флаг ``stopflag``: прокрутка, ожидание капчи и докачка выходят по флагу, собранное сохраняется,
# сбор останавливается между страницами (``stop_pending``), браузер закрывается штатно. Исключение посреди
# вызова Playwright ломает его сессию: закрытие браузера потом висит навсегда, окно Chrome остаётся.
# Жёсткий срок ``STOP_FALLBACK_SECONDS`` отсчитывается от выхода из обхода (``crawl_finished``), а не от
# сигнала: страница с долгой прокруткой успевает дособраться. Не уложились — последнее средство: сохранить
# прогон (``last_resort``), вернуть терминал, добить свой браузер и драйвер, ``os._exit`` (код 4).
# Второй сигнал — сразу, но не раньше ``SECOND_SIGNAL_GAP_SECONDS``: systemd шлёт SIGTERM всем процессам
# службы, а координатор пересылает его вкладкам ещё раз — это один и тот же «стоп», а не два.
STOP: dict[str, Any] = {"since": None, "crawl_done": False}
STOP_FALLBACK_SECONDS = 60.0
# обход так и не вышел (зависание вне сторожа страницы): от сигнала — с запасом над сторожем
STOP_SAFETY_SECONDS = 45 * 60.0
SECOND_SIGNAL_GAP_SECONDS = 3.0
STOP_EXIT_CODE = 4
# вкладки (воркеры) и дочерние сборы: сигналы им пересылает родитель; свои SIGINT/SIGHUP от терминала —
# не в счёт (иначе один Ctrl+C приходит дважды и прерывает вызов Playwright)
SIGNALS_FROM_PARENT_ENV = "PHOTO_PARSER_SIGNALS_FROM_PARENT"
# сколько ждать каждое сохранение перед os._exit (база может быть занята)
LAST_RESORT_SAVE_SECONDS = 15.0

_timer: dict[str, Any] = {"t": None}
_depth = [0]
_savers: list[Callable[[], None]] = []


def stop_pending() -> bool:
    return STOP["since"] is not None


def crawl_started() -> None:
    """Обход начался: жёсткий срок по сигналу — пока только страховочный (``STOP_SAFETY_SECONDS``)."""
    STOP["crawl_done"] = False


def crawl_finished() -> None:
    """Обход вышел (страницы разобраны или остановка): с этого момента — ``STOP_FALLBACK_SECONDS``.
    Повторный вызов срок не продлевает."""
    if STOP["crawl_done"]:
        return
    STOP["crawl_done"] = True
    if stop_pending():
        _arm(STOP_FALLBACK_SECONDS)


def add_saver(save: Callable[[], None]) -> None:
    """``save()`` вызовется перед аварийным ``os._exit`` (статистика прогона и т. п.)."""
    _savers.append(save)


def remove_saver(save: Callable[[], None]) -> None:
    try:
        _savers.remove(save)
    except ValueError:
        pass


@contextmanager
def last_resort(save: Callable[[], None]) -> Iterator[None]:
    """Пока внутри: ``save()`` вызовется перед аварийным ``os._exit``."""
    add_saver(save)
    try:
        yield
    finally:
        remove_saver(save)


def _arm(seconds: float) -> None:
    import threading

    _cancel()
    timer = threading.Timer(seconds, _fallback_exit, kwargs={"seconds": seconds})
    timer.daemon = True
    _timer["t"] = timer
    timer.start()


def _cancel() -> None:
    timer, _timer["t"] = _timer["t"], None
    if timer is not None:
        timer.cancel()


def _run_savers() -> None:
    import threading

    for save in list(_savers):
        worker = threading.Thread(target=_quiet, args=(save,), name="last-resort-save", daemon=True)
        worker.start()
        worker.join(LAST_RESORT_SAVE_SECONDS)


def _quiet(fn: Callable[[], None]) -> None:
    try:
        fn()
    except Exception:  # noqa: BLE001 — последнее средство: что смогли, то сохранили
        pass


def restore_terminal() -> None:
    """Вернуть терминалу эхо (режим «два пробела» мог оставить cbreak)."""
    try:
        from . import stopkey

        if stopkey._active is not None:
            stopkey._active._restore()
    except Exception:  # noqa: BLE001
        pass


def _fallback_exit(seconds: float = STOP_FALLBACK_SECONDS) -> None:
    import os

    try:
        _run_savers()
        restore_terminal()
        from .watchdog import kill_browser_processes, kill_own_driver

        kill_browser_processes()
        kill_own_driver()
    except Exception:  # noqa: BLE001
        pass
    finally:
        try:
            print(f"[!] Не остановился за {seconds:.0f} с — прогон сохранён, браузер закрыт, выход",
                  flush=True)
        except Exception:  # noqa: BLE001
            pass
        os._exit(STOP_EXIT_CODE)


def _signals_from_parent() -> bool:
    import os

    return os.environ.get(SIGNALS_FROM_PARENT_ENV) == "1"


@contextmanager
def graceful_signals(*, safety_seconds: Optional[float] = None) -> Iterator[None]:
    """SIGTERM/SIGHUP/SIGINT: первый — отметка и ``stopflag`` (остановка без долгой прокрутки, между
    страницами), второй (не раньше чем через ``SECOND_SIGNAL_GAP_SECONDS``; Ctrl+C — сразу) —
    ``StopRequested``. Вложенный вызов (автосбор → прогон) делит состояние с внешним; сбрасывает его
    только внешний при выходе."""
    import threading
    import time

    from . import stopflag

    previous: dict[int, object] = {}
    _depth[0] += 1
    outer = _depth[0] == 1
    if outer:
        STOP["since"] = None
        STOP["crawl_done"] = False
        stopflag.reset()
    safety = float(safety_seconds or STOP_SAFETY_SECONDS)
    sigint = getattr(signal, "SIGINT", None)

    def handler(signum, frame):  # noqa: ARG001
        now = time.time()
        since = STOP["since"]
        if since is not None:
            if signum != sigint and now - float(since) < SECOND_SIGNAL_GAP_SECONDS:
                return  # тот же «стоп» второй раз (systemd всем процессам + пересылка координатора)
            raise StopRequested(f"signal {signum}")
        STOP["since"] = now
        stopflag.request()
        again = "Ctrl+C ещё раз" if signum == sigint else "второй сигнал"
        print(f"\n[*] Сигнал {signum}: останавливаюсь — страница дособирается без долгой прокрутки, "
              f"собранное сохраняется ({again} — сразу)", flush=True)
        _arm(STOP_FALLBACK_SECONDS if STOP["crawl_done"] else safety)

    from_parent = _signals_from_parent()
    in_main = threading.current_thread() is threading.main_thread()
    for name in ("SIGTERM", "SIGHUP", "SIGINT"):
        sig = getattr(signal, name, None)
        if sig is None or not in_main:
            continue
        action: Any = handler
        if from_parent and name in ("SIGHUP", "SIGINT"):
            action = signal.SIG_IGN  # терминал шлёт их всей группе; родитель перешлёт SIGTERM сам
        try:
            previous[sig] = signal.signal(sig, action)
        except (ValueError, OSError):  # не главный поток — оставляем как есть
            continue
    try:
        yield
    finally:
        for sig, old in previous.items():
            try:
                signal.signal(sig, old)  # type: ignore[arg-type]
            except (ValueError, OSError):
                pass
        _depth[0] -= 1
        if _depth[0] == 0:
            # сессия закончилась штатно: страховочный таймер не должен убить меню / следующий прогон
            _cancel()
            STOP["since"] = None
            STOP["crawl_done"] = False
            stopflag.reset()
