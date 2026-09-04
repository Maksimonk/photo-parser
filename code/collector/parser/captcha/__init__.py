"""Детектор капчи и ручное прохождение в окне Chrome.

Headless нельзя «включить GUI» на том же процессе — при капче открывается
отдельное окно, cookies копируются туда и обратно.
"""

from .assist import bind_session, handle_if_captcha, unbind_session
from .detect import captcha_reason, page_captcha_reason

__all__ = [
    "bind_session",
    "captcha_reason",
    "handle_if_captcha",
    "page_captcha_reason",
    "unbind_session",
]
