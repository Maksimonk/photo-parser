"""Автосбор и мягкая остановка: ``python -m scraper watch`` / ``python -m scraper stop``.

``watch`` держит блокировку сбора всю сессию (второй сбор не стартует, фоновый анализ
``analyze --follow`` видит, что сбор идёт, и продолжает досчитывать новые фото) и
по кругу:

1. ``queue.txt`` изменился (время изменения файла) — новые строки в очередь;
2. ``--recrawl-days N`` — стартовые страницы (глубина 0) и ленты (``feed_pages``, D-097),
   разобранные больше N дней назад, снова в очередь;
3. в очереди есть что разобрать сейчас — обычный прогон сбора (тот же, что
   ``scraper run`` без URL: те же настройки и глубина);
4. нечего — сон до ``--interval`` секунд; изменение ``queue.txt`` будит сразу.

Остановка: Ctrl+C, SIGTERM или ``python -m scraper stop`` из другого окна. ``stop``
кладёт файл-просьбу рядом с блокировкой: сбор проверяет его между страницами — текущая
страница дособирается, потом выход (``stop --now`` — SIGTERM: страница вернётся в
очередь и откроется в следующий раз). ``--until ЧЧ:ММ`` — закончить к этому времени.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from . import config
from .outcomes import CrawlInterrupted

STOP_SUFFIX = ".stop"
IDLE_STEP_SECONDS = 1.0


class StopFileRequested(CrawlInterrupted):
    """``scraper stop``: закончить после текущей страницы."""

    stop_reason = "stop_requested"


# --- просьба остановиться ------------------------------------------------------------


def stop_file_path() -> str:
    return config.collector_lock_path() + STOP_SUFFIX


def request_stop(*, now: bool = False) -> str:
    """Положить просьбу остановиться (атомарно). Вернуть путь файла."""
    path = stop_file_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"requested_at": time.time(), "pid": os.getpid(), "now": now}, fh)
    os.replace(tmp, path)
    return path


def stop_requested(since: float) -> bool:
    """Есть просьба остановиться, оставленная после ``since`` (старые — не в счёт)."""
    try:
        with open(stop_file_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return float(data.get("requested_at") or 0) >= since
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def clear_stop() -> None:
    try:
        os.remove(stop_file_path())
    except OSError:
        pass


def stop_check(since: float) -> Callable[[], None]:
    """Для обхода: между страницами — ``StopFileRequested``, если попросили."""

    def check() -> None:
        if stop_requested(since):
            raise StopFileRequested("остановка по просьбе (python -m scraper stop)")

    return check


# --- время --------------------------------------------------------------------------


def parse_until(text: str, *, now: Optional[datetime] = None) -> float:
    """``ЧЧ:ММ`` (местное время) → ближайший такой момент, epoch-секунды."""
    raw = (text or "").strip()
    try:
        hours, minutes = (int(part) for part in raw.split(":", 1))
        if not (0 <= hours < 24 and 0 <= minutes < 60):
            raise ValueError
    except ValueError:
        raise ValueError(f"--until: нужно время ЧЧ:ММ, получено {text!r}") from None
    current = now or datetime.now()
    target = current.replace(hour=hours, minute=minutes, second=0, microsecond=0)
    if target <= current:
        target += timedelta(days=1)
    return target.timestamp()


# --- повторный обход ------------------------------------------------------------------


def requeue_stale_seeds(links: Any, days: float, *, now: Optional[float] = None) -> int:
    """Стартовые страницы (глубина 0) и ленты (D-097: на том же адресе появляются новые посты),
    разобранные больше ``days`` дней назад, — в очередь."""
    from .clock import parse

    limit = (now if now is not None else time.time()) - days * 86400
    stale = []
    try:
        feeds = {r["url_key"] for r in links.db.query_all("SELECT url_key FROM feed_pages")}
    except Exception:  # noqa: BLE001 — схема до 007
        feeds = set()
    rows = links.db.query_all("SELECT url, url_key, depth, parsed_at FROM links WHERE status = 'parsed'"
                              if feeds else
                              "SELECT url, url_key, depth, parsed_at FROM links WHERE depth = 0 AND status = 'parsed'")
    for row in rows:
        if row["depth"] != 0 and row["url_key"] not in feeds:
            continue
        parsed = parse(row["parsed_at"])
        if parsed is not None and parsed.timestamp() < limit:
            stale.append(row["url"])
    for url in stale:
        links.reset_links(url=url)
    return len(stale)


# --- цикл -----------------------------------------------------------------------------


def file_mtime(path: str) -> Optional[float]:
    try:
        return os.stat(path).st_mtime_ns / 1e9
    except OSError:
        return None


def watch_loop(
    *,
    due: Callable[[], int],
    run_once: Callable[[], int],
    import_queue: Callable[[], None],
    started: float,
    interval: float = 60.0,
    until: Optional[float] = None,
    recrawl: Optional[Callable[[], int]] = None,
    housekeeping: Optional[Callable[[], None]] = None,
    queue_path: Optional[str] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
    log: Callable[[str], None] = print,
    max_cycles: Optional[int] = None,
    time_limit: Optional[Callable[[], Optional[float]]] = None,
) -> int:
    """Сессия автосбора. Блокировку держит вызывающий; код выхода — 0 (остановлено штатно).

    ``time_limit`` — лимит сессии на ходу (``tune time_limit=…``, секунды от ``started``; 0/None — без
    лимита): истёк — автосбор заканчивается, в том числе пока ждёт новых ссылок.
    """
    from .outcomes import stop_pending

    queue_path = queue_path or config.queue_file_path()
    seen_mtime: Optional[float] = None
    cycles = 0
    idle_announced = False

    def limit_passed() -> bool:
        if time_limit is None:
            return False
        try:
            limit = time_limit()
        except Exception:  # noqa: BLE001 — файл на ходу не роняет автосбор
            return False
        return bool(limit) and float(limit) > 0 and clock() >= started + float(limit)

    def should_end() -> bool:
        return (stop_requested(started) or stop_pending()
                or (until is not None and clock() >= until) or limit_passed())

    while True:
        if stop_requested(started):
            log("[*] Автосбор: остановка по просьбе (scraper stop)")
            return 0
        if stop_pending():
            log("[*] Автосбор: остановка по сигналу")
            return 0
        if until is not None and clock() >= until:
            log("[*] Автосбор: наступило время окончания (--until)")
            return 0
        if limit_passed():
            log("[*] Автосбор: истёк лимит времени (tune time_limit)")
            return 0
        if max_cycles is not None and cycles >= max_cycles:
            return 0
        cycles += 1
        if file_mtime(queue_path) != seen_mtime:
            import_queue()
            seen_mtime = file_mtime(queue_path)  # импорт сам комментирует разобранное
        if housekeeping is not None:
            try:
                housekeeping()  # ежедневная копия баз и т. п.; сбой не останавливает автосбор
            except Exception as exc:  # noqa: BLE001
                log(f"[!] Автосбор: обслуживание не удалось: {type(exc).__name__}: {exc}")
        if recrawl is not None:
            again = recrawl()
            if again:
                log(f"[*] Автосбор: снова в очереди стартовых страниц (старше срока): {again}")
        before = due()
        if before:
            idle_announced = False
            log(f"[*] Автосбор: можно разобрать сейчас — {before}")
            code = run_once()
            # во время прогона в queue.txt могли дописать строки: перечитать в любом случае
            seen_mtime = None
            if should_end():
                continue  # наверху цикла — штатный выход
            after = due()
            if code == 0 and after < before:
                continue  # движение есть — сразу дальше
            if code not in (0, 4):
                log(f"[!] Автосбор: прогон завершился с кодом {code} — пауза {int(interval)} с")
        # нечего делать (или без движения) — сон, пока не изменится queue.txt
        if not idle_announced:
            idle_announced = True
            log(f"[*] Автосбор: жду новых ссылок (проверка раз в {int(interval)} с; "
                "Ctrl+C или python -m scraper stop — выход)")
        waited = 0.0
        while waited < interval:
            step = min(IDLE_STEP_SECONDS, interval - waited)
            sleep(step)
            waited += step
            if should_end():
                break
            if file_mtime(queue_path) != seen_mtime:
                log("[*] Автосбор: queue.txt изменился")
                break
