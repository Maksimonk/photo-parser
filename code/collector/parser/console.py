"""Копия stdout/stderr в ``data/database/console.log`` — дашборд читает тот же текст.

Пишут сразу несколько процессов (вкладки сбора, координатор, анализ): дозапись и обрезка файла —
под межпроцессным замком ``run/<файл>.lock`` (``flock``), временный файл обрезки — со своим pid. Сбой
записи журнала (нет места, гонка) не роняет ``print`` — раньше страница из-за него считалась упавшей.
У вкладки сбора каждая строка начинается с её метки (``PHOTO_PARSER_LINE_PREFIX``, «[вкл 3] »).
"""

from __future__ import annotations

import html
import os
import re
import sys
import threading

from . import config

_ANSI_RE = re.compile(r"\x1b\[([0-9;]*)m")
_ANSI_FG = {
    30: "black",
    31: "red",
    32: "green",
    33: "yellow",
    34: "blue",
    35: "magenta",
    36: "cyan",
    37: "gray",
    90: "gray",
    91: "red",
    92: "green",
    93: "yellow",
    94: "blue",
    95: "magenta",
    96: "cyan",
    97: "black",
}

try:  # межпроцессный замок журнала; на Windows — только замок внутри процесса
    import fcntl

    _HAVE_FCNTL = True
except ImportError:  # pragma: no cover
    _HAVE_FCNTL = False

_LOCK = threading.Lock()
_installed = False
_MAX_BYTES = 4 * 1024 * 1024
_KEEP_BYTES = 1 * 1024 * 1024
# метка строк процесса (вкладка сбора: «[вкл 3] ») — задаёт координатор в окружении воркера
LINE_PREFIX_ENV = "PHOTO_PARSER_LINE_PREFIX"
_lock_fds: dict[str, int] = {}


class _Tee:
    def __init__(self, stream, prefix: str = ""):
        self._stream = stream
        self._prefix = prefix
        self._at_line_start = True

    def write(self, data: str) -> int:
        text = self._with_prefix(data) if self._prefix and data else data
        try:
            self._stream.write(text)
        except (OSError, ValueError):
            pass  # терминал пропал (обрыв SSH, закрытое окно) — журнал всё равно пишем
        if text:
            append(text)
        return len(data)

    def _with_prefix(self, data: str) -> str:
        """Метка в начале каждой непустой строки (строка может прийти несколькими write)."""
        out = []
        for piece in data.splitlines(keepends=True):
            if self._at_line_start and piece not in ("\n", "\r\n"):
                out.append(self._prefix)
            out.append(piece)
            self._at_line_start = piece.endswith("\n")
        return "".join(out)

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._stream, "isatty", lambda: False)())

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def install() -> None:
    """Дублировать терминал в console.log. Повторный вызов ничего не делает."""
    global _installed
    if _installed:
        return
    prefix = os.environ.get(LINE_PREFIX_ENV, "")
    sys.stdout = _Tee(sys.stdout, prefix)
    sys.stderr = _Tee(sys.stderr, prefix)
    _installed = True


def append(text: str) -> None:
    """Дописать текст в console.log (как есть, включая переводы строк). Ошибки записи — молча."""
    if not text:
        return
    try:
        shared_append(config.console_log_path(), text.encode("utf-8", errors="replace"),
                      max_bytes=_MAX_BYTES, keep_bytes=_KEEP_BYTES)
    except OSError:
        pass  # журнал вспомогательный: print не должен падать из-за него


def shared_append(path: str, data: bytes, *, max_bytes: int, keep_bytes: int, header: bytes = b"") -> None:
    """Дозапись в журнал, который пишут несколько процессов: обрезка до хвоста ``keep_bytes`` при
    размере больше ``max_bytes`` и сама запись — под ``flock`` файла ``run/<имя>.lock`` рядом; ``header`` —
    первой строкой нового или обрезанного файла. Ошибки ввода-вывода — наружу (``OSError``)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with _LOCK:
        fd = _lock_fd(path)
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            _rotate_if_needed(path, max_bytes=max_bytes, keep_bytes=keep_bytes, header=header)
            with open(path, "ab") as fh:
                if header and fh.tell() == 0:
                    fh.write(header)
                fh.write(data)
        finally:
            if fd is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)


def _lock_fd(path: str) -> int | None:
    if not _HAVE_FCNTL:
        return None
    # замок — в ``run/`` рядом с журналом (там все замки процессов), а не рядом с базой и данными
    from .config import run_dir_beside

    folder = run_dir_beside(path)
    lock_path = os.path.join(folder, f"{os.path.basename(path)}.lock")
    fd = _lock_fds.get(lock_path)
    if fd is None:
        try:
            os.makedirs(folder, exist_ok=True)
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return None  # каталог только для чтения — без межпроцессного замка
        _lock_fds[lock_path] = fd
    return fd


def read_tail(limit: int = 400) -> list[str]:
    """Последние строки console.log. Файла нет — пустой список."""
    path = config.console_log_path()
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return []
    limit = max(1, min(int(limit), 2000))
    chunk = 256_000
    with _LOCK:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - chunk), os.SEEK_SET)
            data = fh.read().decode("utf-8", errors="replace")
    lines = data.splitlines()
    if size > chunk and lines:
        lines = lines[1:]
    return lines[-limit:]


def strip_ansi(text: str) -> str:
    """Убрать CSI-последовательности (``\\x1b[32m`` и т.п.)."""
    return _ANSI_RE.sub("", text or "")


def ansi_to_html(text: str) -> str:
    """Тот же текст для дашборда: ANSI → ``<span class="ansi-green">``."""
    text = text or ""
    parts: list[str] = []
    color: str | None = None
    pos = 0
    for match in _ANSI_RE.finditer(text):
        chunk = html.escape(text[pos : match.start()])
        if chunk:
            parts.append(_wrap_ansi(chunk, color))
        pos = match.end()
        codes = [int(code) for code in match.group(1).split(";") if code.isdigit()]
        if not codes or 0 in codes:
            color = None
            continue
        for code in codes:
            if code in _ANSI_FG:
                color = _ANSI_FG[code]
    tail = html.escape(text[pos:])
    if tail:
        parts.append(_wrap_ansi(tail, color))
    return "".join(parts)


def _wrap_ansi(chunk: str, color: str | None) -> str:
    if not color:
        return chunk
    return f'<span class="ansi-{color}">{chunk}</span>'


def line_kind(text: str) -> str:
    stripped = strip_ansi(text).lstrip()
    if stripped.startswith("[!]"):
        return "error"
    if stripped.startswith("[+]"):
        return "ok"
    if stripped.startswith("[*]"):
        return "info"
    return "plain"


def count_lines() -> int:
    path = config.console_log_path()
    if not os.path.isfile(path):
        return 0
    total = 0
    with open(path, "rb") as fh:
        for _ in fh:
            total += 1
    return total


def _rotate_if_needed(path: str, *, max_bytes: int = _MAX_BYTES, keep_bytes: int = _KEEP_BYTES,
                      header: bytes = b"") -> None:
    try:
        size = os.path.getsize(path)
    except OSError:
        return
    if size <= max_bytes:
        return
    with open(path, "rb") as fh:
        fh.seek(max(0, size - keep_bytes), os.SEEK_SET)
        tail = fh.read()
    if b"\n" in tail:
        tail = tail.split(b"\n", 1)[1]
    tmp = f"{path}.tmp{os.getpid()}"  # свой у каждого процесса: два не перетрут один файл
    try:
        with open(tmp, "wb") as fh:
            fh.write(header)
            fh.write(tail)
        os.replace(tmp, path)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
