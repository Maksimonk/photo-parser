"""Запуск сборщика. Код: ``code/collector/``."""

from __future__ import annotations

import os
import sys

_COLLECTOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code", "collector")
if _COLLECTOR not in sys.path:
    sys.path.insert(0, _COLLECTOR)

from depcheck import ensure_dependencies  # noqa: E402

# не тот python (venv не активирован) — подсказка вместо ModuleNotFoundError посреди прогона
ensure_dependencies(os.path.dirname(os.path.abspath(__file__)))

from importlib.util import module_from_spec, spec_from_file_location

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
