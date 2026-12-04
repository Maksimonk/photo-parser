"""Точка входа ``python -m scraper <команда>`` — список команд: ``python -m scraper --help``.

``upgrade``, ``doctor``, ``health``, ``browser``, ``service`` и ``env`` запускаются до проверки зависимостей:
первая их ставит, вторая объясняет, чего не хватает, ``browser`` ставит Chromium (CI,
сервер), ``service`` управляет службой systemd, ``env`` докачивает нужное коду (D-077) — всё
только на стандартной библиотеке.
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
if __name__ == "__main__" and sys.argv[1:2] == ["health"]:
    # для cron: код выхода 0/1/2 (в порядке / предупреждения / сбой); только stdlib
    from parser.health import main as _health  # noqa: E402

    sys.exit(_health(sys.argv[2:]))
if __name__ == "__main__" and sys.argv[1:2] == ["browser"]:
    # Chromium ставится и до библиотек (CI, ./setup.sh): модуль только на stdlib
    from parser.browsers import main as _browser  # noqa: E402

    sys.exit(_browser(sys.argv[2:]))
if __name__ == "__main__" and sys.argv[1:2] == ["service"]:
    from parser.service import main as _service  # noqa: E402

    sys.exit(_service(sys.argv[2:]))
if __name__ == "__main__" and sys.argv[1:2] == ["env"]:
    # окружение под код (D-077): ставит библиотеки — значит, до проверки зависимостей
    from parser.envsync import main as _env  # noqa: E402

    sys.exit(_env(sys.argv[2:]))
from depcheck import ensure_dependencies  # noqa: E402

ensure_dependencies(os.path.dirname(os.path.dirname(os.path.abspath(scraper.__file__))))

from parser.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
