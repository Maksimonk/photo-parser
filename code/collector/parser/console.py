"""Копия stdout/stderr в ``data/database/console.log`` — дашборд читает тот же текст."""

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

_LOCK = threading.Lock()
_installed = False
_MAX_BYTES = 4 * 1024 * 1024
_KEEP_BYTES = 1 * 1024 * 1024


class _Tee:
    def __init__(self, stream):
        self._stream = stream

    def write(self, data: str) -> int:
        written = self._stream.write(data)
        if data:
            append(data)
        return written if written is not None else 0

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
    sys.stdout = _Tee(sys.stdout)
    sys.stderr = _Tee(sys.stderr)
    _installed = True


def append(text: str) -> None:
    """Дописать текст в console.log (как есть, включая переводы строк)."""
    if not text:
        return
    path = config.console_log_path()
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    encoded = text.encode("utf-8", errors="replace")
    with _LOCK:
        _rotate_if_needed(path)
        with open(path, "ab") as fh:
            fh.write(encoded)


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


def _rotate_if_needed(path: str) -> None:
    if not os.path.isfile(path):
        return
    size = os.path.getsize(path)
    if size <= _MAX_BYTES:
        return
    with open(path, "rb") as fh:
        fh.seek(max(0, size - _KEEP_BYTES), os.SEEK_SET)
        tail = fh.read()
    if b"\n" in tail:
        tail = tail.split(b"\n", 1)[1]
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(tail)
    os.replace(tmp, path)
