"""Ручной запуск этапа анализа без основного CLI.

Из корня проекта (пути data/ и models/ считаются от текущего каталога)::

    PYTHONPATH=code/collector python -m parser.analysis analyze
    python code/collector/parser/analysis/__main__.py models list

Во втором варианте пакета ``parser`` ещё нет в sys.path — кладём туда
``code/collector`` сами.
"""

from __future__ import annotations

import os
import sys

if not __package__:
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _COLLECTOR = os.path.dirname(os.path.dirname(_HERE))
    # каталог скрипта Python кладёт в sys.path[0]: config.py/models.py отсюда
    # не должны притворяться модулями верхнего уровня
    if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == _HERE:
        sys.path.pop(0)
    if _COLLECTOR not in sys.path:
        sys.path.insert(0, _COLLECTOR)
    from parser.analysis.cli import main
else:
    from .cli import main

if __name__ == "__main__":
    sys.exit(main())
