"""Точка входа: ``python -m scraper run|resume|status|retry-failed|verify|sweep|migrate|analyze``."""

from __future__ import annotations

import sys

import os

import scraper  # noqa: F401 — кладёт code/collector в sys.path
from depcheck import ensure_dependencies  # noqa: E402

ensure_dependencies(os.path.dirname(os.path.dirname(os.path.abspath(scraper.__file__))))

from parser.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
