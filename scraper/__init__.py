"""``python -m scraper`` из корня проекта: код лежит в ``code/collector/parser``."""

from __future__ import annotations

import os
import sys

_COLLECTOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code", "collector")
if _COLLECTOR not in sys.path:
    sys.path.insert(0, _COLLECTOR)

from parser.browsers import pin as _pin_browsers  # noqa: E402

# путь Chromium закрепляется до всего остального (анализ подменяет XDG_CACHE_HOME), D-068
_pin_browsers()
