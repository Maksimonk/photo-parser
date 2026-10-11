"""Этап анализа лиц: отдельный от сбора, возобновляемый, запускается сам по себе.

Вход — база коллектора (только чтение), выход — ``analysis.sqlite``.
Этапы: prefilter → detect → quality → embed → cluster → best, плюс export.
Подробности, метрики и пороги — ``ANALYSIS.md`` в корне проекта.

Пакет импортируется без OpenCV/numpy: тяжёлые зависимости подтягиваются
только при запуске самих этапов (``run_analysis`` / ``export_best``).
"""

from __future__ import annotations

from typing import Any

from .config import AnalysisConfig, load_config

__all__ = ["AnalysisConfig", "load_config", "run_analysis", "export_best", "register"]


def run_analysis(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Ленивая обёртка над ``pipeline.run_analysis`` (см. её описание)."""
    from .pipeline import run_analysis as _run

    return _run(*args, **kwargs)


def export_best(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Ленивая обёртка над ``export.export_best``."""
    from .export import export_best as _export

    return _export(*args, **kwargs)


def register(subparsers: Any) -> None:
    """Подкоманды analyze / export / models для argparse (см. ``cli.register``)."""
    from .cli import register as _register

    _register(subparsers)
