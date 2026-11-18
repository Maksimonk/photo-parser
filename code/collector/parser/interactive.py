"""Можно ли задавать вопросы в терминале.

Автономный режим (ночной прогон, ``--unattended``, ``python -m scraper run``)
не должен останавливаться на ``input()``: все вопросы получают безопасный
ответ по умолчанию («нет» / «стоп»), капча не ждёт человека, а откладывается.
"""

from __future__ import annotations

import os
import sys

UNATTENDED_ENV = "PHOTO_PARSER_UNATTENDED"


def unattended() -> bool:
    return (os.environ.get(UNATTENDED_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def set_unattended(value: bool = True) -> None:
    if value:
        os.environ[UNATTENDED_ENV] = "1"
    else:
        os.environ.pop(UNATTENDED_ENV, None)


def pipe_input() -> bool:
    """Задача «Управления»: stdin — труба от терминала страницы (D-083). Только для опроса без
    ожидания (Enter при капче): блокирующих вопросов через неё не задаём — задача не повиснет."""
    return os.environ.get("PHOTO_PARSER_STDIN_PIPE") == "1" and not unattended()


def can_ask() -> bool:
    """Есть живой терминал и не включён автономный режим."""
    if unattended():
        return False
    stdin = sys.stdin
    try:
        return bool(stdin) and stdin.isatty()
    except (AttributeError, ValueError):
        return False
