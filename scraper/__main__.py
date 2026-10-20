"""Точка входа ``python -m scraper <команда>`` — список команд: ``python -m scraper --help``.

``upgrade`` и ``doctor`` запускаются до проверки зависимостей: первая их ставит,
вторая объясняет, чего не хватает.
"""

from __future__ import annotations

import os
import sys

import scraper  # noqa: F401 — кладёт code/collector в sys.path

if __name__ == "__main__" and sys.argv[1:2] == ["upgrade"]:
    # python -m scraper upgrade — то же, что python main.py --upgrade (до проверки зависимостей)
    from parser.upgrade import main as _upgrade  # noqa: E402

    sys.exit(_upgrade(["--upgrade", *sys.argv[2:]]))
if __name__ == "__main__" and sys.argv[1:2] == ["doctor"]:
    from parser.doctor import main as _doctor  # noqa: E402

    sys.exit(_doctor(sys.argv[2:]))
from depcheck import ensure_dependencies  # noqa: E402

ensure_dependencies(os.path.dirname(os.path.dirname(os.path.abspath(scraper.__file__))))

from parser.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
