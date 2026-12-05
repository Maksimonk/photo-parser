"""Вкладку или браузер сбора закрыли руками (D-121, решение владельца 05.12.2026).

Сбор открывает вкладку / браузер заново (это и раньше делал перезапуск после «падения»), но ручное
закрытие — не сбой страницы: оно не тратит лимит перезапусков (иначе после 5 закрытий вкладка
выходила насовсем). Больше ``THRESHOLD`` закрытий одного вида (вкладка / браузер) за
``WINDOW_SECONDS`` — домены, открытые в эти моменты, со всеми их ссылками (и текущей), уходят в конец
очереди на ``DEMOTE_SECONDS``; счёт начинается заново — и так сколько угодно раз.

Счёт общий для всех процессов сбора (вкладки — отдельные процессы): файл ``run/manual_closes.json``
под ``flock``.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Iterable, Optional

from . import config

WINDOW_SECONDS = 10 * 60
THRESHOLD = 3  # «более 3 раз за 10 минут»
DEMOTE_SECONDS = 24 * 3600
# закрытие самим сбором (сторож зависшей страницы) — не ручное
OWN_CLOSE_GRACE_SECONDS = 60.0
FILENAME = "manual_closes.json"
TAB, BROWSER = "tab", "browser"
# браузер общий для вкладок-процессов: одно закрытие видят все вкладки — их записи за эти секунды — одно событие
SAME_CLOSE_SECONDS = 20.0
KIND_TITLE = {TAB: "вкладку", BROWSER: "браузер"}

_own_close: dict[str, float] = {"at": 0.0}


def note_own_close() -> None:
    """Сбор сам закрывает вкладку / гасит браузер (сторож): ближайший обрыв — не ручной."""
    _own_close["at"] = time.time()


def classify(page: Any, reason: BaseException) -> Optional[str]:
    """``"tab"`` — закрыта вкладка, браузер жив; ``"browser"`` — браузер закрыт; None — сбой, а не закрытие
    (упала страница, сторож, вкладка жива)."""
    text = f"{type(reason).__name__}: {reason}".lower()
    if "crash" in text or "out of memory" in text:
        return None
    if time.time() - _own_close["at"] < OWN_CLOSE_GRACE_SECONDS:
        return None
    if page is None:
        return None
    # только явные признаки; не смогли спросить браузер — это сбой, а не закрытие
    try:
        closed = bool(page.is_closed())
        context = page.context
        browser = context.browser
        if browser is not None:
            alive = bool(browser.is_connected())
        else:  # постоянный профиль: браузер жив, пока у контекста есть открытые вкладки
            alive = any(not p.is_closed() for p in context.pages)
    except Exception:  # noqa: BLE001
        return None
    if not alive:
        return BROWSER
    if closed:
        return TAB
    return None


def _path() -> str:
    return os.path.join(config.run_dir(), FILENAME)


def record(kind: str, domains: Iterable[str], *, now: Optional[float] = None) -> list[str]:
    """Записать ручное закрытие. → домены в конец очереди (порог превышен; счёт этого вида — с нуля) или []."""
    import fcntl

    now = time.time() if now is None else now
    names = [d for d in dict.fromkeys(domains) if d]
    path = _path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".lock", "a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with open(path, encoding="utf-8") as fh:
                events = json.load(fh).get("events") or []
        except (OSError, ValueError, AttributeError):
            events = []
        events = [e for e in events if isinstance(e, dict) and now - float(e.get("t") or 0) < WINDOW_SECONDS]
        last = next((e for e in reversed(events) if e.get("kind") == kind), None)
        if kind == BROWSER and last is not None and now - float(last.get("t") or 0) < SAME_CLOSE_SECONDS:
            last["domains"] = list(dict.fromkeys([*(last.get("domains") or []), *names]))
        else:
            events.append({"t": now, "kind": kind, "domains": names})
        same = [e for e in events if e.get("kind") == kind]
        demote: list[str] = []
        if len(same) > THRESHOLD:
            demote = list(dict.fromkeys(d for e in same for d in (e.get("domains") or []) if d))
            events = [e for e in events if e.get("kind") != kind]
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"events": events}, fh, ensure_ascii=False)
        os.replace(tmp, path)
    return demote
