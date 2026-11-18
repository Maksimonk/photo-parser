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
from typing import Iterator, Optional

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


class RobotsDisallowed(PageOutcome):
    """robots.txt запрещает эту страницу."""

    link_status = "robots"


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


# Остановка по сигналу (D-079): первый SIGTERM/SIGHUP только ставит отметку — сбор останавливается
# между страницами (``stop_pending``), браузер закрывается штатно. Исключение посреди вызова
# Playwright ломает его сессию: закрытие браузера потом висит навсегда, окно Chrome остаётся.
# Второй сигнал — сразу; не остановились за ``STOP_FALLBACK_SECONDS`` — свой браузер и драйвер
# добиваются, процесс выходит (код 4 — «остановлено, можно продолжить»).
STOP: dict[str, Optional[float]] = {"since": None}
STOP_FALLBACK_SECONDS = 60.0
STOP_EXIT_CODE = 4


def stop_pending() -> bool:
    return STOP["since"] is not None


def _fallback_exit() -> None:
    import os

    try:
        from .watchdog import kill_browser_processes, kill_own_driver

        kill_browser_processes()
        kill_own_driver()
        from .analysis_background import stop_background_analysis

        stop_background_analysis(reason="сбор не остановился вовремя")
    finally:
        print(f"[!] Не остановился за {STOP_FALLBACK_SECONDS:.0f} с после сигнала — браузер закрыт, выход",
              flush=True)
        os._exit(STOP_EXIT_CODE)


@contextmanager
def graceful_signals() -> Iterator[None]:
    """SIGTERM/SIGHUP: первый — отметка (остановка между страницами), второй — ``StopRequested`` сразу."""
    import threading
    import time

    previous: dict[int, object] = {}

    def handler(signum, frame):  # noqa: ARG001
        if STOP["since"] is not None:
            raise StopRequested(f"signal {signum}")
        STOP["since"] = time.time()
        print(f"\n[*] Сигнал {signum}: остановка после текущей страницы", flush=True)
        timer = threading.Timer(STOP_FALLBACK_SECONDS, _fallback_exit)
        timer.daemon = True
        timer.start()

    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            previous[sig] = signal.signal(sig, handler)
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
