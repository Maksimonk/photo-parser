"""Сторож сети: обрыв интернета — пауза, а не неудача страниц.

Без него пропавший интернет выглядел как «страница не открылась»: попытка
засчитывалась (после трёх — ``dead``), обход за минуты проходил всю очередь,
фоновые загрузки помечались ``failed``, домены — «не отвечают», а недоступный
robots.txt по RFC 9309 навсегда запрещал найденные ссылки.

Теперь при сетевой ошибке (``is_network_error``) сторож проверяет, есть ли связь
вообще (``online``): короткое TCP-соединение (без данных) с самим сайтом, прокси
из окружения и публичными узлами 1.1.1.1 / 8.8.8.8 / 9.9.9.9 — хватает одного.
Сайт отвечает или есть связь — это проблема сайта, работает обычная логика
(повтор с паузой). Связи нет — ``NetworkDown``: страница/загрузка возвращается в
очередь **без** засчитанной попытки, сбор и загрузчик ждут (``wait_until_online``:
проверка каждые 5→60 с, сообщение в терминал и журнал), затем продолжают с того же
места. Ctrl+C во время ожидания — обычная остановка.

``PHOTO_PARSER_NETGUARD=0`` — выключить (тесты, особые сети).
"""

from __future__ import annotations

import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Optional
from urllib.parse import urlparse

from .activity import log as activity_log
from .outcomes import CrawlInterrupted

PUBLIC_PROBES = (("1.1.1.1", 443), ("8.8.8.8", 443), ("9.9.9.9", 443))
PROBE_TIMEOUT = 3.0
CACHE_SECONDS = 10.0
WAIT_STEPS = (5, 10, 20, 30, 60)  # секунд между проверками, дальше — по 60
REMIND_EVERY = 300.0

# признаки «не достучались» (а не «сервер ответил ошибкой»): Chromium, httpx, ОС
_MARKERS = (
    "err_internet_disconnected", "err_name_not_resolved", "err_network_changed",
    "err_network_io_suspended", "err_connection_reset", "err_connection_refused",
    "err_connection_timed_out", "err_connection_closed", "err_connection_aborted",
    "err_address_unreachable", "err_timed_out", "err_proxy_connection_failed",
    "err_socket_not_connected", "err_name_resolution_failed", "err_network_access_denied",
    "connecterror", "connecttimeout", "readerror", "readtimeout", "remoteprotocolerror",
    "nodename nor servname", "name or service not known", "temporary failure in name resolution",
    "network is unreachable", "no route to host", "connection reset by peer",
    "timeout", "timed out",
)


_failures = 0
_failures_lock = threading.Lock()


def note_network_failure() -> None:
    """Браузер не достучался до ресурса (requestfailed с сетевой ошибкой)."""
    global _failures
    with _failures_lock:
        _failures += 1


def network_failures() -> int:
    with _failures_lock:
        return _failures


class NetworkDown(CrawlInterrupted):
    """Связи нет: текущую страницу — обратно в очередь без попытки, ждать сеть."""

    keep_attempt = False
    stop_reason = "network_down"


def enabled() -> bool:
    return os.environ.get("PHOTO_PARSER_NETGUARD", "1") != "0"


def is_network_error(exc: object) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower() if isinstance(exc, BaseException) else str(exc).lower()
    return any(marker in text for marker in _MARKERS)


def _host_port(target: str) -> Optional[tuple[str, int]]:
    if "://" not in target:
        target = f"https://{target}"
    try:
        parsed = urlparse(target)
        port = parsed.port or (80 if parsed.scheme == "http" else 443)
    except ValueError:
        return None
    return (parsed.hostname, port) if parsed.hostname else None


def _proxy_probes() -> list[tuple[str, int]]:
    out = []
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        value = os.environ.get(var)
        hp = _host_port(value) if value else None
        if hp:
            out.append(hp)
    return out


def _tcp(host_port: tuple[str, int]) -> bool:
    try:
        with socket.create_connection(host_port, timeout=PROBE_TIMEOUT):
            return True
    except OSError:
        return False


class Guard:
    """Один на процесс: общий вердикт и ожидание для потоков сбора и загрузчика."""

    def __init__(self, probe: Callable[[tuple[str, int]], bool] = _tcp,
                 sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print):
        self.probe = probe
        self.sleep = sleep
        self.log = log
        self._lock = threading.Lock()
        self._checked_at = 0.0
        self._online = True
        self._back = threading.Event()
        self._back.set()
        self._waiting = False

    def online(self, targets: Iterable[str] = (), *, force: bool = False) -> bool:
        """Есть ли связь: сам сайт, прокси или публичный узел отвечают на TCP."""
        now = time.monotonic()
        with self._lock:
            if not force and now - self._checked_at < CACHE_SECONDS:
                return self._online
        probes = [hp for hp in (_host_port(t) for t in targets) if hp] + _proxy_probes() + list(PUBLIC_PROBES)
        with ThreadPoolExecutor(max_workers=len(probes)) as pool:
            result = any(pool.map(self.probe, probes))
        with self._lock:
            self._online, self._checked_at = result, time.monotonic()
        return result

    @property
    def down(self) -> bool:
        return not self._back.is_set()

    def wait_until_online(self, targets: Iterable[str] = (), *,
                          should_stop: Optional[Callable[[], bool]] = None) -> Optional[float]:
        """Ждать связь. Вернуть, сколько ждали (с), или None — попросили остановиться."""
        targets = list(targets)
        with self._lock:
            leader = not self._waiting
            if leader:
                self._waiting = True
                self._back.clear()
        if not leader:  # уже ждёт другой поток — просто ждём вместе
            while not self._back.wait(1.0):
                if should_stop and should_stop():
                    return None
            return 0.0
        started = time.monotonic()
        self.log("[!] Нет интернета — сбор на паузе, попытки не тратятся. Жду связь "
                 "(Ctrl+C — остановить)…")
        activity_log("network_down", ",".join(targets) or "-", "нет связи: пауза", level="warn")
        reminded = started
        step = 0
        try:
            while True:
                if should_stop and should_stop():
                    return None
                self.sleep(WAIT_STEPS[min(step, len(WAIT_STEPS) - 1)])
                step += 1
                if self.online(targets, force=True):
                    waited = time.monotonic() - started
                    self.log(f"[+] Связь вернулась через {waited / 60:.1f} мин — продолжаю с того же места")
                    activity_log("network_up", ",".join(targets) or "-", f"пауза {waited:.0f} с", level="ok")
                    return waited
                if time.monotonic() - reminded >= REMIND_EVERY:
                    reminded = time.monotonic()
                    self.log(f"[!] Связи нет уже {(reminded - started) / 60:.0f} мин — продолжаю ждать")
        finally:
            with self._lock:
                self._waiting = False
                self._back.set()

    def offline_now(self, exc: object, targets: Iterable[str] = ()) -> bool:
        """Сетевая ошибка и связи нет вообще (не только у этого сайта)."""
        return enabled() and is_network_error(exc) and not self.online(targets, force=True)


_GUARD: Optional[Guard] = None
_GUARD_LOCK = threading.Lock()


def guard() -> Guard:
    global _GUARD
    with _GUARD_LOCK:
        if _GUARD is None:
            _GUARD = Guard()
        return _GUARD


def set_guard(value: Optional[Guard]) -> None:
    """Подменить сторожа (тесты)."""
    global _GUARD
    with _GUARD_LOCK:
        _GUARD = value
