"""CLI этапа анализа: подкоманды ``analyze`` / ``export`` / ``models``.

Встраивание в общий CLI::

    sub = parser.add_subparsers(dest="command")
    from parser.analysis.cli import register
    register(sub)
    args = parser.parse_args()
    return args.func(args)

Самостоятельный запуск — ``python -m parser.analysis …`` (см. ``__main__.py``).
Модуль импортируется без OpenCV/numpy: тяжёлое подтягивается внутри команд,
чтобы отсутствие requirements-analysis.txt не ломало основной CLI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, Optional, Sequence

from .. import config as base_config
from .jobs import JOB_STAGES

STAGE_CHOICES = ("all", *JOB_STAGES, "best")
DETECTOR_CHOICES = ("auto", "yunet", "haar")

_MISSING_DEPS = (
    "[!] для анализа нужны OpenCV и numpy: pip install -r requirements-analysis.txt"
)


def register(subparsers: Any) -> None:
    """Добавить подкоманды в ``argparse`` (результат ``add_subparsers``)."""
    analyze = subparsers.add_parser(
        "analyze",
        help="анализ лиц: prefilter → detect → quality → embed → cluster → best",
        description=(
            "Возобновляемый анализ лиц по базе коллектора (только чтение) в analysis.sqlite. "
            "Можно прервать в любой момент и запустить той же командой."
        ),
    )
    analyze.add_argument(
        "--stage", choices=STAGE_CHOICES, default="all", help="какой этап (по умолчанию все)"
    )
    analyze.add_argument(
        "--limit", type=int, default=None, metavar="N", help="не больше N заданий на этап"
    )
    analyze.add_argument(
        "--recluster",
        action="store_true",
        help="пересобрать персоны с нуля (средняя связь) и пересчитать лучшие кадры",
    )
    analyze.add_argument(
        "--download-models",
        action="store_true",
        help="скачать недостающие веса (YuNet, SFace) перед анализом",
    )
    analyze.add_argument(
        "--detector", choices=DETECTOR_CHOICES, default="auto", help="детектор лиц"
    )
    analyze.add_argument(
        "--batch", type=int, default=None, metavar="N", help="сколько заданий брать за раз"
    )
    analyze.add_argument(
        "--max-attempts", type=int, default=None, metavar="N", help="попыток на задание"
    )
    analyze.add_argument(
        "--json", action="store_true", help="сводку — JSON в stdout (журнал — в stderr)"
    )
    analyze.add_argument("--profile", choices=("fast", "balanced", "max"), default=None,
                         help="набор моделей (по умолчанию из настроек: balanced)")
    analyze.set_defaults(func=cmd_analyze, reanalyze=False, model=None)

    reanalyze = subparsers.add_parser(
        "reanalyze",
        help="пересчитать этап заново (attributes | quality), ручные метки не трогаются",
        description=(
            "Вернуть задания этапа в очередь и пересчитать. --model — пересчитать ответы "
            "только этой модели (даже если они уже есть). Ручные метки, решения по дублям "
            "и ограничения по людям не меняются никогда."
        ),
    )
    reanalyze.add_argument("--stage", choices=("attributes", "quality"), required=True)
    reanalyze.add_argument("--model", action="append", default=None, help="имя модели (можно несколько)")
    reanalyze.add_argument("--profile", choices=("fast", "balanced", "max"), default=None)
    reanalyze.add_argument("--limit", type=int, default=None)
    reanalyze.add_argument("--json", action="store_true")
    reanalyze.set_defaults(func=cmd_analyze, reanalyze=True, recluster=False, download_models=False,
                           detector="auto", batch=None, max_attempts=None)

    export = subparsers.add_parser(
        "export",
        help="выгрузить лучшие кадры персон + manifest.csv/json",
        description="Лучшие кадры персон → <out>/best/ (по умолчанию PHOTO_PARSER_EXPORT_DIR или ./export).",
    )
    export.add_argument("--out", default=None, metavar="DIR", help="каталог выгрузки")
    export.set_defaults(func=cmd_export)

    compare = subparsers.add_parser(
        "compare-models",
        help="согласие моделей по атрибутам и точность против ручных меток → MODEL_COMPARISON.md",
    )
    compare.add_argument("--out", default=None, metavar="FILE",
                         help="куда записать отчёт (по умолчанию MODEL_COMPARISON.md в корне проекта)")
    compare.set_defaults(func=cmd_compare)

    calib = subparsers.add_parser(
        "calibrate",
        help="веса моделей и пороги по ручным меткам (≥ 50 на атрибут); ручные метки не меняются",
    )
    calib.add_argument("--min-labels", type=int, default=50, metavar="N")
    calib.set_defaults(func=cmd_calibrate)

    models = subparsers.add_parser(
        "models",
        help="веса моделей: list | download [name]",
        description="Реестр весов (models_dir: PHOTO_PARSER_MODELS_DIR или ./models).",
    )
    models.add_argument("action", choices=("list", "download"))
    models.add_argument("name", nargs="?", default=None, help="yunet | sface (по умолчанию все)")
    models.set_defaults(func=cmd_models)


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def db_paths(args: argparse.Namespace) -> tuple[Optional[str], Optional[str]]:
    """(база коллектора, analysis.sqlite) из глобального ``--db`` общего CLI.

    ``python -m scraper --db X analyze``: коллектор — X, analysis.sqlite по
    умолчанию рядом с X (как в ``data/database/``), если путь не задан явно
    ``PHOTO_PARSER_ANALYSIS_DB``. Без флага — (None, None): пути из окружения.
    """
    collector = getattr(args, "db", None) or None
    if not collector:
        return None, None
    analysis = os.environ.get("PHOTO_PARSER_ANALYSIS_DB") or os.path.join(
        os.path.dirname(os.path.abspath(collector)), base_config.ANALYSIS_DB_FILENAME
    )
    return collector, analysis


def _to_stderr(message: str) -> None:
    print(message, file=sys.stderr)


def cmd_analyze(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    as_json = bool(getattr(args, "json", False))
    # --json: stdout — только сводка; ход работы, предупреждения и ошибки — в stderr
    human = _to_stderr if as_json else out
    try:
        from .lock import AnalysisLockedError
        from .models import ModelError
        from .pipeline import DataDirMissing, run_analysis
    except ImportError as exc:
        human(f"{_MISSING_DEPS} ({exc})")
        return 1
    collector_db, analysis_db = db_paths(args)
    try:
        summary = run_analysis(
            stages=(args.stage,),
            limit=args.limit,
            reanalyze=bool(getattr(args, "reanalyze", False)),
            force_models=getattr(args, "model", None),
            profile=getattr(args, "profile", None),
            detector_choice=args.detector,
            recluster=args.recluster,
            download_models=args.download_models,
            batch=args.batch,
            max_attempts=args.max_attempts,
            collector_db=collector_db,
            analysis_db=analysis_db,
            log=human,
        )
    except AnalysisLockedError as exc:
        human(f"[!] {exc}")
        return 2
    except (ModelError, DataDirMissing) as exc:
        human(f"[!] {exc}")
        return 1
    if as_json:
        _print_json(summary)
    else:
        out(f"[+] персон: {summary.get('persons', 0)}; задания: {summary.get('jobs', {})}")
    return 0


def cmd_export(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    try:
        from .export import export_best
    except ImportError as exc:
        out(f"{_MISSING_DEPS} ({exc})")
        return 1
    from .lock import AnalysisLockedError

    collector_db, analysis_db = db_paths(args)
    try:
        result = export_best(
            out_dir=args.out, analysis_db=analysis_db, collector_db=collector_db, log=out
        )
    except AnalysisLockedError:
        out("[!] export: другая выгрузка в этот каталог ещё идёт — повторите позже")
        return 2
    if result.get("error"):
        out(f"[!] export: {result['error']}")
        return 1
    return 0


def _analysis_db_for(args: argparse.Namespace):
    from ..analysis_db import initialize_analysis_database

    _, analysis = db_paths(args)
    return initialize_analysis_database(analysis)


def cmd_compare(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from .calibration import compare_models, render_markdown
    from .config import project_root

    db = _analysis_db_for(args)
    try:
        report = compare_models(db)
    finally:
        db.close()
    path = args.out or os.path.join(project_root(), "MODEL_COMPARISON.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(report))
    out(f"[+] сравнение моделей: {path} (атрибутов {len(report['attributes'])}, "
        f"ручных меток {report['labels']})")
    return 0


def cmd_calibrate(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from .calibration import calibrate

    db = _analysis_db_for(args)
    try:
        result = calibrate(db, min_labels=args.min_labels)
    finally:
        db.close()
    for attr, info in result.get("calibrated", {}).items():
        out(f"[+] {attr}: меток {info['labels']}, веса {info['weights']}, порог {info['threshold']}")
    for attr, why in result.get("skipped", {}).items():
        out(f"[*] {attr}: {why}")
    out(f"[*] {result.get('message') or 'правила: ' + result['rule_version']}")
    return 0


def cmd_models(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from . import models

    if args.action == "list":
        out(f"[*] каталог моделей: {models.models_dir()}")
        for row in models.list_models():
            mark = "есть" if row["present"] else "нет "
            out(f"  [{mark}] {row['name']:<6} {row['filename']}  — {row['description']}")
        return 0
    names = [args.name] if args.name else sorted(models.REGISTRY)
    code = 0
    for name in names:
        try:
            models.download_model(name, log=out)
        except models.ModelError as exc:
            out(f"[!] {exc}")
            code = 1
    return code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m parser.analysis",
        description="Анализ лиц по собранным фото (отдельно от сбора).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    register(sub)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    from ..envfile import load_dotenv

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    load_dotenv()
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
