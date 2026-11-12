"""Проверка зависимостей до запуска: понятная подсказка вместо ModuleNotFoundError.

Самая частая причина — запуск системным ``python3`` без активированного
виртуального окружения проекта. Модуль сам ничего тяжёлого не импортирует.
"""

from __future__ import annotations

import importlib.util
import os
import sys

# модуль → пакет в requirements.txt
REQUIRED = {"playwright": "playwright", "PIL": "Pillow", "httpx": "httpx"}
VENV_NAMES = ("photo_parser", ".venv", "venv")


def missing_modules() -> list[str]:
    return [pkg for module, pkg in REQUIRED.items() if importlib.util.find_spec(module) is None]


def _in_venv() -> bool:
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def _has_packages(venv: str) -> bool:
    """В окружении стоят все нужные библиотеки (по каталогам site-packages)."""
    import glob

    for site in glob.glob(os.path.join(venv, "lib", "python*", "site-packages")):
        if all(os.path.isdir(os.path.join(site, module)) for module in REQUIRED):
            return True
    return False


def _project_venvs(root: str) -> list[str]:
    """Окружения проекта; сначала те, где всё установлено (неполное — последним)."""
    found = [n for n in VENV_NAMES if os.path.isfile(os.path.join(root, n, "bin", "activate"))]
    return sorted(found, key=lambda n: not _has_packages(os.path.join(root, n)))


def hint(missing: list[str], root: str) -> str:
    lines = [f"[!] Не хватает библиотек: {', '.join(missing)} (Python: {sys.executable})"]
    venvs = _project_venvs(root)
    if not _in_venv() and venvs:
        lines.append("    Виртуальное окружение проекта не активировано. Выполните:")
        lines.append(f"      source {venvs[0]}/bin/activate")
        lines.append("    и запустите команду снова.")
    elif not _in_venv():
        lines.append("    Установите одной командой (создаст окружение .venv и поставит всё):")
        lines.append("      ./setup.sh")
        lines.append("    затем запускайте через него: .venv/bin/python main.py")
    else:
        lines.append("    В этом окружении они не установлены:")
        lines.append("      pip install -r requirements.txt   (или всё сразу: ./setup.sh)")
    if not _in_venv() and venvs:
        lines.append("    Или просто: ./setup.sh — найдёт окружение и доставит недостающее.")
    return "\n".join(lines)


def ensure_dependencies(root: str) -> None:
    """Нет нужных библиотек — подсказка и выход с кодом 1."""
    missing = missing_modules()
    if missing:
        print(hint(missing, root), file=sys.stderr)
        _start_background_sync()
        raise SystemExit(1)


def _start_background_sync() -> None:
    """В окружении проекта — сразу запустить докачку в фоне (D-077): следующий запуск уже сработает."""
    if not _in_venv():
        return
    try:
        from parser.envfile import load_dotenv
        from parser.upkeep import ensure_environment

        load_dotenv()
        ensure_environment(log=lambda text: print(text, file=sys.stderr))
    except Exception:  # noqa: BLE001 — подсказка выше уже напечатана
        pass
