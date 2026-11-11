"""Chromium для Playwright: один путь и одна установка — для ``--upgrade``, doctor, CI и человека.

Playwright ищет браузеры в ``PLAYWRIGHT_BROWSERS_PATH``, а без неё — в кэше пользователя:
macOS ``~/Library/Caches/ms-playwright``, Linux ``$XDG_CACHE_HOME/ms-playwright``
(по умолчанию ``~/.cache/ms-playwright``). Анализ лиц направляет ``XDG_CACHE_HOME`` в
``./.cache`` проекта (кэши HuggingFace и torch — ``analysis/config.apply_cache_env``), и на
Linux Playwright после этого искал Chromium в ``./.cache/ms-playwright``, куда его никто не
ставил («Executable doesn't exist»). Поэтому путь закрепляется явно (``pin``) до любой
подмены: при старте ``main.py`` и ``python -m scraper`` и в ``apply_cache_env``; дочерние
процессы наследуют переменную. Установка (``install``) ставит туда же.

Команда: ``python -m scraper browser install [--with-deps] [--only-shell]`` и
``python -m scraper browser path``. ``--with-deps`` (только по явной просьбе) ставит
системные библиотеки Chromium: ``sudo python -m playwright install-deps chromium``.

Модуль только на стандартной библиотеке: им пользуется обновление до установки зависимостей.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Callable, Optional, Sequence

ENV = "PLAYWRIGHT_BROWSERS_PATH"
ATTEMPTS = 3
DOWNLOAD_TIMEOUT_MS = 600_000  # у Playwright по умолчанию 30 с на соединение — мало для медленной сети


def default_path() -> str:
    """Каталог Playwright по умолчанию — от *пользовательского* XDG_CACHE_HOME, не от нашего."""
    home = os.path.expanduser("~")
    if sys.platform == "darwin":
        return os.path.join(home, "Library", "Caches", "ms-playwright")
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
        return os.path.join(base, "ms-playwright")
    xdg = os.environ.get("XDG_CACHE_HOME") or ""
    if not xdg or _is_project_cache(xdg):
        xdg = os.path.join(home, ".cache")
    return os.path.join(xdg, "ms-playwright")


def _is_project_cache(path: str) -> bool:
    """XDG_CACHE_HOME, подменённый нашим же apply_cache_env (``<проект>/.cache``)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ours = {os.path.join(root, ".cache"), os.environ.get("PHOTO_PARSER_CACHE_DIR") or ""}
    try:
        return os.path.realpath(path) in {os.path.realpath(p) for p in ours if p}
    except OSError:
        return False


def browsers_path() -> str:
    """Где лежат (или будут лежать) браузеры. ``0`` — внутри пакета playwright (так решил человек)."""
    return os.environ.get(ENV) or default_path()


def pin() -> str:
    """Закрепить путь в окружении процесса (уже заданный человеком — не трогается)."""
    value = browsers_path()
    os.environ.setdefault(ENV, value)
    return os.environ[ENV]


def has_playwright() -> bool:
    return importlib.util.find_spec("playwright") is not None


def _env() -> dict:
    env = dict(os.environ)
    env[ENV] = browsers_path()
    env.setdefault("PLAYWRIGHT_DOWNLOAD_CONNECTION_TIMEOUT", str(DOWNLOAD_TIMEOUT_MS))
    return env


def install_command(*, only_shell: bool = False, force: bool = False) -> list[str]:
    cmd = [sys.executable, "-m", "playwright", "install"]
    if only_shell:
        cmd.append("--only-shell")  # без окна хватает headless shell (CI, сервер)
    if force:
        cmd.append("--force")
    return cmd + ["chromium"]


def deps_command(python: Optional[str] = None) -> list[str]:
    """Системные библиотеки Chromium: apt-get от root (sudo, если мы не root)."""
    cmd = [python or sys.executable, "-m", "playwright", "install-deps", "chromium"]
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        cmd = ["sudo", *cmd]
    return cmd


def deps_hint() -> str:
    """Готовая команда для человека: от имени окружения проекта, с относительным путём, если можно."""
    py = sys.executable
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    if py.startswith(root + os.sep):
        py = os.path.relpath(py, root)
    sudo = "" if hasattr(os, "geteuid") and os.geteuid() == 0 else "sudo "
    return f"{sudo}{py} -m playwright install-deps chromium"


_APT_LIST = re.compile(r"--no-install-recommends\s+([^\"'&;|]+)")


def playwright_packages() -> Optional[list[str]]:
    """Список apt-пакетов, который поставил бы ``playwright install-deps chromium`` (без sudo)."""
    if not has_playwright():
        return None
    try:
        proc = subprocess.run([sys.executable, "-m", "playwright", "install-deps", "--dry-run", "chromium"],
                              capture_output=True, text=True, timeout=120, env=_env())
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = _APT_LIST.search((proc.stdout or "") + (proc.stderr or ""))
    if proc.returncode != 0 or not match:
        return None
    return [p for p in match.group(1).split() if re.match(r"^[a-z0-9][a-z0-9+.\-]*$", p)]


def missing_system_packages() -> list[str]:
    """Каких системных библиотек Chromium не хватает (Debian/Ubuntu; иначе — пустой список)."""
    from . import sysdeps

    if not sysdeps.is_apt_system():
        return []
    pkgs = playwright_packages() or sysdeps.chromium_packages()
    return sysdeps.missing(pkgs)


def _run(cmd: Sequence[str], *, log: Callable[[str], None], capture: bool, timeout: float) -> int:
    if not capture:
        return subprocess.call(list(cmd), env=_env(), timeout=timeout)
    proc = subprocess.run(list(cmd), env=_env(), capture_output=True, text=True, timeout=timeout)
    noise = ("    at ", "|")
    for text in ((proc.stdout or "") + (proc.stderr or "")).splitlines()[-30:]:
        if text.strip() and not text.lstrip().startswith(noise):
            log(f"     {text}")
    return proc.returncode


def install_deps(*, log: Callable[[str], None] = print, attempts: int = ATTEMPTS,
                 pause: float = 15.0) -> tuple[bool, str]:
    """``sudo playwright install-deps chromium`` с повторами (зеркала apt иногда не отвечают)."""
    from . import sysdeps

    if not sysdeps.is_apt_system():
        return True, "не Debian/Ubuntu — системные пакеты ставьте средствами своей системы"
    if not has_playwright():
        return False, "нет пакета playwright: сначала python main.py --upgrade"
    cmd = deps_command()
    if cmd[0] == "sudo" and shutil.which("sudo") is None:
        return False, f"нет sudo: выполните от root — {deps_hint()}"
    for attempt in range(1, attempts + 1):
        log(f"   $ {' '.join(cmd)}" + (f"   (попытка {attempt}/{attempts})" if attempt > 1 else ""))
        try:
            code = _run(cmd, log=log, capture=False, timeout=3600)
        except subprocess.TimeoutExpired:
            code = -1
        if code == 0:
            return True, "системные библиотеки Chromium на месте"
        if attempt < attempts:
            time.sleep(pause * attempt)
    return False, f"apt-get не поставил библиотеки Chromium (сеть / зеркало?) — повторите: {deps_hint()}"


def install(*, with_deps: bool = False, only_shell: bool = False, force: bool = False,
            log: Callable[[str], None] = print, capture: bool = True, attempts: int = ATTEMPTS,
            pause: float = 10.0) -> tuple[str, str]:
    """Chromium под текущую версию Playwright в ``browsers_path()``. Вернуть (статус, текст).

    Обрыв/таймаут — повтор. ``with_deps`` — сначала системные библиотеки (sudo, только по явной
    просьбе). Без него на Linux недостающие библиотеки — предупреждение с готовой командой.
    """
    if not has_playwright():
        return "fail", "нет пакета playwright"
    pin()
    log(f"   Браузеры Playwright: {browsers_path()}")
    deps_note = ""
    if with_deps:
        ok, text = install_deps(log=log)
        if not ok:
            return "fail", text
        deps_note = "; " + text
    cmd = install_command(only_shell=only_shell, force=force)
    for attempt in range(1, attempts + 1):
        log(f"   $ {' '.join(cmd)}" + (f"   (попытка {attempt}/{attempts})" if attempt > 1 else ""))
        try:
            code = _run(cmd, log=log, capture=capture, timeout=3600)
        except subprocess.TimeoutExpired:
            code = -1
        if code == 0:
            break
        if attempt < attempts:
            time.sleep(pause * attempt)
    else:
        return "fail", ("Chromium не скачался (сеть/CDN Playwright не ответил). Сбор без него не запустится: "
                        "повторите позже python main.py --upgrade (уже сделанное не повторится) или "
                        "python -m scraper browser install")
    if not with_deps:
        lack = missing_system_packages()
        if lack:
            return "warn", (f"Chromium скачан, но не хватает системных библиотек ({', '.join(lack[:6])}"
                            f"{' …' if len(lack) > 6 else ''}): {deps_hint()}  (или ./setup.sh --system-deps)")
    return "ok", "Chromium для текущей версии Playwright на месте" + deps_note


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m scraper browser install|path|deps``."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m scraper browser",
                                 description="Chromium для Playwright: куда ставится и как поставить")
    ap.add_argument("action", choices=("install", "path", "deps"),
                    help="install — скачать Chromium (повторы при обрыве); path — где он лежит; "
                         "deps — каких системных библиотек не хватает (Linux)")
    ap.add_argument("--with-deps", action="store_true",
                    help="и системные библиотеки Chromium: sudo python -m playwright install-deps chromium")
    ap.add_argument("--only-shell", action="store_true",
                    help="только headless shell (без окна: сервер, CI) — меньше качать")
    ap.add_argument("--force", action="store_true", help="перекачать, даже если уже есть")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.action == "path":
        print(browsers_path())
        return 0
    if args.action == "deps":
        lack = missing_system_packages()
        if not lack:
            print("[+] системных библиотек Chromium хватает")
            return 0
        print(f"[!] не хватает: {' '.join(lack)}\n    поставить: {deps_hint()}")
        return 1
    status, text = install(with_deps=args.with_deps, only_shell=args.only_shell, force=args.force,
                           capture=False)
    mark = {"ok": "[+]", "warn": "[!]", "fail": "[✗]"}.get(status, "[*]")
    print(f"{mark} {text}")
    return {"ok": 0, "warn": 3, "fail": 1}.get(status, 1)
