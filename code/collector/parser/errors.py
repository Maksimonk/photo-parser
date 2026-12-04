"""Журнал ошибок: терминал + ``data/database/errors.log``.

Строка: время, код, место, суть. Без общих фраз.
"""

from __future__ import annotations

import os
import threading
from typing import Optional

from . import clock, config

_HEADER = "# at\tcode\twhere\terror\n"
# журнал растёт годами на сервере: больше 8 МБ — остаётся последние 2 МБ (как activity.log)
MAX_BYTES = 8 * 1024 * 1024
KEEP_BYTES = 2 * 1024 * 1024
_LOCK = threading.Lock()
_COUNT_CACHE: dict[str, tuple[tuple[int, int], int]] = {}


def trim_log(path: str, *, max_bytes: int, keep_bytes: int, header: str = "") -> bool:
    """Журнал больше ``max_bytes`` — оставить последние ``keep_bytes`` (с начала строки).

    Обрезка на месте (тот же файл, не rename): процессы, которые держат журнал открытым на дозапись
    (O_APPEND — фоновый анализ, задачи дашборда), продолжают писать в него же, а не в удалённый файл.
    True — обрезан. Ошибки ввода-вывода не поднимаются (журнал — вспомогательный).
    """
    try:
        size = os.path.getsize(path)
        if size <= max_bytes:
            return False
        with open(path, "r+b") as fh:
            fh.seek(max(0, size - keep_bytes))
            tail = fh.read()
            if b"\n" in tail:
                tail = tail.split(b"\n", 1)[1]
            data = header.encode("utf-8") + tail
            fh.seek(0)
            fh.write(data)
            fh.truncate(len(data))
        return True
    except OSError:
        return False


def report(code: str, where: str, error: str, *, quiet: bool = False) -> None:
    """Записать ошибку в файл и (по умолчанию) напечатать в терминал.

    Нет места, прав или файл занят каталогом — запись пропускается: сообщение об ошибке не должно
    само ронять код, который о ней сообщает (загрузчик, конвейер анализа)."""
    line = f"{clock.stamp()}\t{code}\t{where}\t{error}\n"
    path = config.errors_log_path()
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with _LOCK:
            trim_log(path, max_bytes=MAX_BYTES, keep_bytes=KEEP_BYTES, header=_HEADER)
            write_header = not os.path.isfile(path) or os.path.getsize(path) == 0
            with open(path, "a", encoding="utf-8") as fh:
                if write_header:
                    fh.write(_HEADER)
                fh.write(line)
    except OSError:
        pass
    try:
        from .activity import log as activity_log

        activity_log(code, where, error, level="error")
    except Exception:  # noqa: BLE001 — вспомогательный журнал
        pass
    if not quiet:
        try:
            print(f"[!] {code}: {where}: {error}")
        except (OSError, ValueError):  # терминал закрыт (обрыв SSH)
            pass


def report_exc(code: str, where: str, exc: BaseException) -> None:
    report(code, where, f"{type(exc).__name__}: {exc}")


def read_entries(*, limit: Optional[int] = 200) -> list[dict[str, str]]:
    """Прочитать ошибки из файла. ``limit=None`` — все строки."""
    path = config.errors_log_path()
    if not os.path.isfile(path):
        return []
    entries: list[dict[str, str]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 3)
            if len(parts) < 4:
                continue
            entries.append(
                {
                    "at": parts[0],
                    "code": parts[1],
                    "where": parts[2],
                    "error": parts[3],
                }
            )
    if limit is None:
        return entries
    return entries[-max(1, min(int(limit), 5000)) :]


def count_entries() -> int:
    """Число ошибок в журнале; файл не менялся (размер и время те же) — из памяти, без чтения."""
    path = config.errors_log_path()
    try:
        st = os.stat(path)
    except OSError:
        return 0
    key = (st.st_size, st.st_mtime_ns)
    cached = _COUNT_CACHE.get(path)
    if cached and cached[0] == key:
        return cached[1]
    total = len(read_entries(limit=None))
    _COUNT_CACHE[path] = (key, total)
    return total


def count_since(seconds: float, *, now: Optional[float] = None) -> int:
    """Сколько ошибок записано за последние ``seconds`` секунд (по хвосту журнала)."""
    import time

    now = time.time() if now is None else now
    total = 0
    for item in reversed(read_entries(limit=5000)):
        moment = clock.parse(item["at"])
        if moment is None:
            continue
        if now - moment.timestamp() > seconds:
            break
        total += 1
    return total


def dump_to_terminal() -> int:
    """Напечатать журнал ошибок в терминал. 0 — даже если ошибок нет."""
    path = config.errors_log_path()
    entries = read_entries(limit=None)
    if not entries:
        print(f"[*] ошибок нет ({path})")
        return 0
    print(f"[*] ошибки: {path} ({len(entries)})")
    for item in entries:
        print(f"[!] {item['code']}: {item['where']}: {item['error']}")
    return 0
