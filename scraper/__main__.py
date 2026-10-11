"""Точка входа: ``python -m scraper run|resume|status|retry-failed|verify|sweep|migrate|analyze``."""

from __future__ import annotations

import sys

import scraper  # noqa: F401 — кладёт code/collector в sys.path

from parser.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
