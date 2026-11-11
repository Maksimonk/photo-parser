"""Что умеет эта машина для браузера: экран, песочница Chromium, установленный Google Chrome.

На сервере Linux без экрана окно браузера открыть негде: Chromium с ``headless=False``
падает («Missing X server or $DISPLAY»). По умолчанию сбор идёт с окном (человек может
пройти капчу/вход), поэтому без ``DISPLAY`` / ``WAYLAND_DISPLAY`` он сам переходит в
headless и говорит об этом (D-068). macOS и Windows — экран есть всегда.

Песочница Chromium на Linux требует непривилегированных user namespaces: в Ubuntu 24.04+
их закрывает AppArmor (``kernel.apparmor_restrict_unprivileged_userns=1``) для программ без
своего профиля — Chromium Playwright такого профиля не имеет; от root песочница не
запускается вовсе. Тогда ``chromium_sandbox`` выключается (как у Playwright по умолчанию),
иначе браузер не стартует («No usable sandbox»). У Google Chrome из .deb есть свой
setuid-помощник — ему песочница доступна и под AppArmor.
"""

from __future__ import annotations

import os
import sys

_said: set[str] = set()


def _say_once(key: str, text: str) -> None:
    if key not in _said:
        _said.add(key)
        print(text, flush=True)


def is_linux() -> bool:
    return sys.platform.startswith("linux")


def has_display() -> bool:
    """Можно ли открыть окно: на Linux — есть X11 или Wayland."""
    if not is_linux():
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def effective_headed(headed: bool) -> bool:
    """С окном, если просили и есть где; без экрана — headless с объяснением (один раз)."""
    if headed and not has_display():
        _say_once("headless", "[*] Экрана нет (DISPLAY / WAYLAND_DISPLAY не заданы) — браузер без окна "
                              "(headless). Капчу тогда пройти негде: такие страницы отложатся. Окно на "
                              "сервере: xvfb-run -a python -m scraper run …")
        return False
    return headed


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def chromium_sandbox_ok(channel: str = "chromium") -> bool:
    """Запустится ли Chromium с песочницей (``chromium_sandbox=True``)."""
    if not is_linux():
        return True
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return False  # от root Chromium без --no-sandbox не стартует
    if channel and channel != "chromium" and os.path.isfile(_chrome_sandbox_helper(channel)):
        return True  # Google Chrome / Edge из .deb: setuid-помощник песочницы
    if _read("/proc/sys/kernel/apparmor_restrict_unprivileged_userns") == "1":
        return False
    if _read("/proc/sys/kernel/unprivileged_userns_clone") == "0":
        return False
    return True


def _chrome_sandbox_helper(channel: str) -> str:
    if channel.startswith("msedge"):
        return "/opt/microsoft/msedge/msedge-sandbox"
    return "/opt/google/chrome/chrome-sandbox"


def sandbox_for(channel: str) -> bool:
    """Значение ``chromium_sandbox`` для запуска; выключили — сказать один раз почему."""
    ok = chromium_sandbox_ok(channel)
    if not ok:
        _say_once("sandbox", "[*] Песочница Chromium здесь недоступна (root или AppArmor закрыл user "
                             "namespaces) — запускаю без неё, как Playwright по умолчанию")
    return ok


# пути, где Playwright ищет канал «chrome» (без них launch(channel="chrome") падает)
_CHROME_PATHS = {
    "darwin": ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",),
    "linux": ("/opt/google/chrome/chrome",),
}


def google_chrome_installed() -> bool:
    if sys.platform.startswith("win"):
        return True  # проверку не делаем: на Windows Chrome почти всегда есть
    key = "linux" if is_linux() else sys.platform
    return any(os.path.isfile(p) for p in _CHROME_PATHS.get(key, ()))
