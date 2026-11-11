"""``python main.py`` — меню; флаги сбора — ``--help``. Команды: ``python -m scraper --help``.

Код: ``code/collector/``. Установка и обновление: ``./setup.sh`` (= ``--upgrade``).
"""

from __future__ import annotations

import os
import sys

_COLLECTOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code", "collector")
if _COLLECTOR not in sys.path:
    sys.path.insert(0, _COLLECTOR)

from parser.browsers import pin as _pin_browsers  # noqa: E402

# путь Chromium — до всего остального (анализ подменяет XDG_CACHE_HOME), D-068
_pin_browsers()

if __name__ == "__main__" and ({"--upgrade", "--upgrade-finish"} & set(sys.argv[1:])):
    # обновление — до проверки зависимостей: оно их и ставит (модуль только на stdlib)
    from parser.upgrade import main as _upgrade  # noqa: E402

    sys.exit(_upgrade(sys.argv[1:]))
if __name__ == "__main__" and "--doctor" in sys.argv[1:]:
    # самопроверка — тоже до проверки зависимостей: она и объясняет, чего не хватает
    from parser.doctor import main as _doctor  # noqa: E402

    sys.exit(_doctor([a for a in sys.argv[1:] if a != "--doctor"]))

from depcheck import ensure_dependencies  # noqa: E402

# не тот python (venv не активирован) — подсказка вместо ModuleNotFoundError посреди прогона
ensure_dependencies(os.path.dirname(os.path.abspath(__file__)))

from importlib.util import module_from_spec, spec_from_file_location  # noqa: E402

_spec = spec_from_file_location(
    "collector_main", os.path.join(_COLLECTOR, "main.py")
)
if _spec is None or _spec.loader is None:
    raise ImportError("не удалось загрузить code/collector/main.py")
_mod = module_from_spec(_spec)
_spec.loader.exec_module(_mod)
main = _mod.main

if __name__ == "__main__":
    sys.exit(main())
