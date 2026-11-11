"""Системные пакеты Linux (Ubuntu / Debian), без которых проект не встанет или Chromium не запустится.

Сам ничего не ставит: правило проекта — глобально ничего без явной просьбы человека.
``./setup.sh`` спрашивает этот модуль, чего не хватает, и печатает одну готовую команду
``sudo apt-get install …`` (или выполняет её сам с ``--system-deps``).

Запускается и как отдельный скрипт системным ``python3`` — ещё до того, как появилось
окружение проекта (только стандартная библиотека, без импорта пакета ``parser``)::

    python3 code/collector/parser/sysdeps.py missing [--python /usr/bin/python3.12]
    python3 code/collector/parser/sysdeps.py command [--python …]

Список библиотек Chromium — тот же, что ставит ``playwright install-deps chromium`` для
Ubuntu 24.04 (имена пакетов с суффиксом ``t64``) и Ubuntu 22.04 / Debian 12 (без него);
точный список версии Playwright берётся у неё самой (``browsers.missing_system_packages``),
этот — запасной, пока Playwright ещё не установлен.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence

# Chromium (Playwright, Ubuntu 24.04+ / Debian 13+): переход на 64-битное время — имена с t64
CHROMIUM_T64 = (
    "libasound2t64", "libatk-bridge2.0-0t64", "libatk1.0-0t64", "libatspi2.0-0t64", "libcairo2",
    "libcups2t64", "libdbus-1-3", "libdrm2", "libgbm1", "libglib2.0-0t64", "libnspr4", "libnss3",
    "libpango-1.0-0", "libx11-6", "libxcb1", "libxcomposite1", "libxdamage1", "libxext6", "libxfixes3",
    "libxkbcommon0", "libxrandr2",
)
# то же для Ubuntu 22.04 / Debian 12
CHROMIUM_CLASSIC = (
    "libasound2", "libatk-bridge2.0-0", "libatk1.0-0", "libatspi2.0-0", "libcairo2", "libcups2",
    "libdbus-1-3", "libdrm2", "libgbm1", "libglib2.0-0", "libnspr4", "libnss3", "libpango-1.0-0",
    "libx11-6", "libxcb1", "libxcomposite1", "libxdamage1", "libxext6", "libxfixes3", "libxkbcommon0",
    "libxrandr2",
)
# шрифты: без них страницы верстаются иначе (ширина текста), эмодзи — квадратами
FONTS = ("fonts-liberation", "fonts-noto-color-emoji", "libfontconfig1", "libfreetype6")
# OpenCV из insightface (opencv-python, не headless) грузит libGL.so.1 даже без экрана
ANALYSIS = ("libgl1",)


def os_release(path: str = "/etc/os-release") -> Dict[str, str]:
    data: Dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                key, sep, value = line.strip().partition("=")
                if sep:
                    data[key] = value.strip().strip('"')
    except OSError:
        pass
    return data


def _version(text: str) -> tuple:
    out = []
    for part in (text or "").split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def uses_t64(release: Optional[Dict[str, str]] = None) -> bool:
    """Имена пакетов с t64: Ubuntu ≥ 24.04, Debian ≥ 13 (и всё неизвестное новое)."""
    info = release if release is not None else os_release()
    ident = (info.get("ID") or "").lower()
    like = (info.get("ID_LIKE") or "").lower().split()
    version = _version(info.get("VERSION_ID") or "")
    if ident == "ubuntu" or "ubuntu" in like:
        return not version or version >= (24, 4)
    if ident == "debian":
        return not version or version >= (13,)
    return True


def is_apt_system() -> bool:
    return sys.platform.startswith("linux") and shutil.which("dpkg-query") is not None \
        and shutil.which("apt-get") is not None


def chromium_packages(release: Optional[Dict[str, str]] = None) -> List[str]:
    base = CHROMIUM_T64 if uses_t64(release) else CHROMIUM_CLASSIC
    return list(base) + list(FONTS)


def python_packages(python: Optional[str]) -> List[str]:
    """Python и venv: без ``ensurepip`` (пакет python3.X-venv) окружение не создаётся."""
    if not python:
        return ["python3", "python3-venv"]
    try:
        proc = subprocess.run(
            [python, "-c", "import sys, ensurepip, venv; print('%d.%d' % sys.version_info[:2])"],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ["python3", "python3-venv"]
    if proc.returncode == 0:
        return []
    try:
        ver = subprocess.run([python, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        ver = ""
    return [f"python{ver}-venv"] if ver else ["python3-venv"]


def wanted(python: Optional[str] = None, *, release: Optional[Dict[str, str]] = None,
           include_python: bool = True) -> List[str]:
    """Все пакеты, которые нужны проекту на этой системе (по порядку, без повторов)."""
    pkgs: List[str] = []
    if include_python:
        pkgs += python_packages(python)
    if shutil.which("git") is None:
        pkgs.append("git")
    pkgs += chromium_packages(release) + list(ANALYSIS)
    seen: set = set()
    return [p for p in pkgs if not (p in seen or seen.add(p))]


def installed(packages: Sequence[str]) -> Dict[str, bool]:
    """Установлен ли каждый пакет (dpkg). Неизвестный dpkg пакет — не установлен."""
    result = {p: False for p in packages}
    if not packages or shutil.which("dpkg-query") is None:
        return result
    try:
        proc = subprocess.run(["dpkg-query", "-W", "-f=${Package} ${db:Status-Abbrev}\n", *packages],
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return result
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            name = parts[0].split(":", 1)[0]  # libfoo:amd64 → libfoo
            if name in result and parts[1].startswith("ii"):
                result[name] = True
    return result


def missing(packages: Sequence[str]) -> List[str]:
    have = installed(packages)
    return [p for p in packages if not have.get(p)]


def apt_command(packages: Sequence[str]) -> str:
    """Одна готовая команда для человека (с sudo, если запущено не от root)."""
    sudo = "" if hasattr(os, "geteuid") and os.geteuid() == 0 else "sudo "
    return (f"{sudo}apt-get update && {sudo}apt-get install -y --no-install-recommends "
            + " ".join(packages))


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="sysdeps.py", description="Чего не хватает из системных пакетов")
    ap.add_argument("action", choices=("missing", "command", "wanted"))
    ap.add_argument("--python", default=None, help="интерпретатор для окружения проекта")
    ap.add_argument("--no-python", action="store_true", help="окружение уже есть — Python не проверять")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if not is_apt_system():
        return 0  # не Debian/Ubuntu: подсказать нечего
    pkgs = wanted(args.python, include_python=not args.no_python)
    if args.action == "wanted":
        print(" ".join(pkgs))
        return 0
    lack = missing(pkgs)
    if args.action == "missing":
        print(" ".join(lack))
    elif lack:
        print(apt_command(lack))
    return 0


if __name__ == "__main__":
    sys.exit(main())
