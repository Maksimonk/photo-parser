"""CLI этапа анализа: подкоманды ``analyze`` / ``export`` / ``models`` / ``train`` ….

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
import dataclasses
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
                         help="набор моделей (по умолчанию из настроек: max)")
    analyze.add_argument("--only", default=None, metavar="F1,F2",
                         help="только эти функции: dedup, detect, pose, attributes, quality, embed, cluster, best "
                              "(в порядке анализа; например --only pose,quality)")
    analyze.add_argument("--skip", default=None, metavar="F1,F2",
                         help="все функции, кроме этих (например --skip dedup — без поиска почти-дублей)")
    analyze.add_argument("--pose-backend", default=None, metavar="ИМЯ",
                         help="поза: auto (выбор pose select), ensemble, имя оценщика (ddfa, mediapipe, "
                              "sixdrepnet360_lp…) или all (все рядом — для сравнения)")
    analyze.add_argument("--follow", action="store_true",
                         help="следить за сбором: проходить по новым фото, пока он идёт, затем "
                              "последний проход и выход (так сбор запускает фоновый анализ); "
                              "--only/--skip — только для первого прохода")
    analyze.add_argument("--redetect", action="store_true",
                         help="искать лица заново текущими детекторами там, где снимок разобран другим их набором, "
                              "и на снимках «лиц нет»: рамки сопоставляются со старыми (IoU ≥ 0.5), ручные лица и "
                              "метки остаются, лица, которых детекторы больше не видят, — «не лицо» (не удаляются)")
    analyze.add_argument("--idle", action="store_true",
                         help="с --follow: режим idle — проходы только пока сбор не идёт; начался сбор — пауза "
                              "после текущего снимка, кончился — продолжить (так запускает настройка "
                              "analysis_mode = idle)")
    analyze.add_argument("--retry-failed-hours", type=float, default=None, metavar="Ч",
                         help="задания, у которых кончились попытки, — ещё одна попытка, если последняя "
                              "была раньше стольких часов назад (так запускает проверка полноты)")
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
    _register_dups_and_zip(subparsers, export)
    _register_dedup(subparsers)
    from .pose.commands import register as register_pose

    register_pose(subparsers)
    samples = subparsers.add_parser(
        "samples", help="прогнать фото из test_samples/input (весь анализ или выбранные функции) без базы",
        description="Фото из папки (по умолчанию test_samples/input/<подпапки>) → test_samples/output/<время>/: "
                    "та же раскладка, что у настоящего разбора (faces/accepted|uncertain|rejected/<причина>), "
                    "report.csv, report.html, отладочные картинки с осями позы каждого оценщика.")
    samples.add_argument("--input", default=None, metavar="DIR", help="папка с фото (по умолчанию test_samples/input)")
    samples.add_argument("--out", default=None, metavar="DIR", help="куда (по умолчанию test_samples/output/<время>)")
    samples.add_argument("--only", default=None, metavar="F1,F2",
                         help="только эти функции: dedup, detect, pose, quality, attributes (зависимости — сами)")
    samples.add_argument("--skip", default=None, metavar="F1,F2", help="все, кроме этих")
    samples.add_argument("--pose-backend", default=None, metavar="ИМЯ",
                         help="auto | ensemble | all (все оценщики рядом) | имя оценщика")
    samples.add_argument("--detect-backend", default=None, metavar="ИМЯ",
                         help="consensus (по умолчанию: все детекторы профиля) или один: yunet, scrfd, mp_detector_full")
    samples.add_argument("--attribute-models", default=None, metavar="M1,M2", help="модели признаков (по умолчанию профиль)")
    samples.add_argument("--profile", choices=("fast", "balanced", "max"), default=None)
    samples.set_defaults(func=cmd_samples)

    bg_report = subparsers.add_parser(
        "bg-report",
        help="PDF «фон как на паспорт»: до / после на годных лицах (D-091, D-093) → export/background-report-….pdf",
        description=("Годные лица (по очереди с разных сайтов, ¾ — с изначально неподходящим фоном): исходный "
                     "кроп, белый фон, маска выреза, маска поверх снимка с линией лица; человек бит в бит, линия "
                     "лица, проверка выреза. Исходники и базы не меняются."),
    )
    bg_report.add_argument("--limit", type=int, default=40, help="сколько лиц (по умолчанию 40)")
    bg_report.add_argument("--domain", default=None, help="только с этого сайта")
    bg_report.add_argument("--out", default=None, metavar="FILE.pdf", help="куда (по умолчанию export/)")
    bg_report.set_defaults(func=cmd_bg_report)

    photos = subparsers.add_parser(
        "photos",
        help="папки для человека: все фото, каждое лицо отдельно, фото с рамками → data/photos",
        description=(
            "raw/ — все скачанные фото с понятными именами; faces/ — каждое лицо отдельным "
            "снимком (кроп как на документы: общая рамка детекторов + --expand, не дальше --max-margin "
            "от лица, 3:4, выпрямлено к 0°, другие лица в кадре размыты); "
            "annotated/ — фото с рамками лиц и уверенностью в процентах. Досчитывается только "
            "новое; при смене параметров кропа лица пересобираются. Исходники не меняются."
        ),
    )
    photos.add_argument("--out", default=None, metavar="DIR", help="куда (по умолчанию data/photos)")
    photos.add_argument("--rebuild", action="store_true", help="переписать все свои файлы заново")
    photos.add_argument("--mode", choices=("id", "tight"), default=None,
                        help="id — как фото на документы (по умолчанию), tight — только лицо с полем")
    photos.add_argument("--expand", type=float, default=None, metavar="0.4",
                        help="id: на сколько увеличить общую рамку детекторов (0.4 = +40 %%: голова целиком, "
                             "как на паспорт; 0.15 — только лицо)")
    photos.add_argument("--max-margin", type=float, default=None, metavar="0.3",
                        help="id: край кадра (до 3:4) — не дальше этой доли размера лица от самого лица, "
                             "даже если один детектор обвёл его намного шире (0.3 = 30 %%; 0 — без предела)")
    photos.add_argument("--others", choices=("trim", "cover", "blur", "off"), default=None,
                        help="другие лица, попавшие в кадр: trim — подрезать кадр со стороны соседа и закрыть "
                             "(по умолчанию), cover — закрыть серым, blur — сильно размыть, off — не трогать")
    # прежний параметр: --no-blur-others = --others off
    photos.add_argument("--blur-others", action=argparse.BooleanOptionalAction, default=None,
                        help=argparse.SUPPRESS)
    photos.add_argument("--face-height", type=float, default=None, help=argparse.SUPPRESS)  # прежний параметр
    photos.add_argument("--aspect", type=float, default=None, metavar="0.75",
                        help="id: ширина/высота кадра (0.75 = 3:4, 1 = квадрат)")
    photos.add_argument("--margin", type=float, default=None, metavar="0.25", help="tight: поле вокруг головы (доля её размера)")
    photos.add_argument("--save", action="store_true",
                        help="запомнить параметры кропа в analysis_settings.json (и для фонового анализа)")
    photos.set_defaults(func=cmd_photos)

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

    train = subparsers.add_parser(
        "train",
        help="дообучить модели на ручной разметке (линейные зонды поверх CLIP лица)",
        description=(
            "По каждому атрибуту с достаточной ручной разметкой обучается линейная модель поверх "
            "эмбеддинга CLIP лица и честно проверяется (кросс-проверка) против ансамбля моделей. "
            "Лучше ансамбля с запасом — внедряется: её ответы идут в ансамбль как ещё одна модель. "
            "Ручные метки не меняются. В фоне запускается само, когда накопятся новые метки."
        ),
    )
    train.add_argument("--attribute", action="append", default=None, metavar="A",
                       help="только этот атрибут (можно несколько)")
    train.add_argument("--force", action="store_true",
                       help="переобучить, даже если меток не прибавилось")
    train.add_argument("--dry-run", action="store_true",
                       help="только показать, что будет обучено (ничего не считать и не записывать)")
    train.add_argument("--min-new", type=int, default=0, metavar="N",
                       help="обучать, только если с прошлого обучения прибавилось ≥ N меток")
    train.set_defaults(func=cmd_train)

    models = subparsers.add_parser(
        "models",
        help="веса моделей: list | download [name]",
        description="Реестр весов (models_dir: PHOTO_PARSER_MODELS_DIR или ./models).",
    )
    models.add_argument("action", choices=("list", "download"))
    models.add_argument("name", nargs="?", default=None, help="yunet | sface (по умолчанию все)")
    models.set_defaults(func=cmd_models)

    datasets = subparsers.add_parser(
        "datasets",
        help="открытые размеченные наборы для выбора моделей: list | download [имя…]",
        description="AFLW2000-3D и BIWI (поза), LFW (тот же человек), FairFace (возраст), CelebA (признаки) — "
                    "вместо ручной разметки. Кладутся в .cache (в git не попадают); sha256 сверяется.",
    )
    datasets.add_argument("action", choices=("list", "download"))
    datasets.add_argument("names", nargs="*", help="aflw2000 | biwi | lfw | fairface | celeba | utkface | cacd (по умолчанию все)")
    datasets.add_argument("--force", action="store_true", help="скачать заново, даже если набор на месте")
    datasets.set_defaults(func=cmd_datasets)

    ident = subparsers.add_parser(
        "identity",
        help="порог «тот же человек» у эмбеддеров по парам LFW: select | show",
        description="Протокол LFW (6000 пар, 10 частей): порог с наибольшей точностью, точность — "
                    "перекрёстной проверкой; итог — configs/identity_thresholds.yaml (его читают анализ и дубли).",
    )
    ident.add_argument("action", choices=("select", "show"))
    ident.add_argument("--models", default=None, help="эмбеддеры через запятую (по умолчанию — профиля)")
    ident.set_defaults(func=cmd_identity)

    attrs = subparsers.add_parser(
        "attributes",
        help="веса моделей признаков по CelebA и FairFace (вместо ручных меток): select | show",
        description="Модели признаков на размеченных лицах CelebA и FairFace: точность каждой → вес в ансамбле "
                    "(configs/attribute_weights.yaml); проверка — на отдельной части, «как было» против «стало». "
                    "Ручная калибровка (calibrate) сильнее этих весов.",
    )
    attrs.add_argument("action", choices=("select", "show"))
    attrs.add_argument("--limit", type=int, default=1500, metavar="N", help="лиц на часть набора (по умолчанию 1500)")
    attrs.set_defaults(func=cmd_attributes)

    agegen = subparsers.add_parser(
        "agegender",
        help="возраст и пол: модели и их сведение по UTKFace, FairFace, CACD, CelebA: select | show | report",
        description="Кандидаты (genderage, FairFace, CLIP, MiVOLO; каждый — прямо и в отражении) на размеченных "
                    "лицах: выбор моделей, поправок и правила сведения — на части UTKFace, проверка — на отложенной "
                    "части и других наборах (configs/age_gender_selected.yaml). Лица не отбраковываются.",
    )
    agegen.add_argument("action", choices=("select", "show", "report"),
                        help="select — замер и выбор; show — коротко; report — таблицы было/стало по наборам и полосам")
    agegen.set_defaults(func=cmd_agegender)

    demo = subparsers.add_parser(
        "demographics",
        help="этническая группа и тон кожи по внешности (для баланса датасета): select | show",
        description="Этническая группа: сеть FairFace и головы по эмбеддингам ArcFace/CLIP (обучены на обучающей "
                    "части FairFace), выбор состава — на половине валидации FairFace, проверка — на другой половине "
                    "и UTKFace. Тон кожи: способ измерения ITA° — по устойчивости на LFW (один человек — разные "
                    "фото) и искусственных порчах света; границы «светлая / средняя / тёмная». Итог — "
                    "configs/demographics_selected.yaml. Это оценки по внешности, а не факты о людях.",
    )
    demo.add_argument("action", choices=("select", "show"))
    demo.set_defaults(func=cmd_demographics)

    qual = subparsers.add_parser(
        "quality",
        help="порог «непригодно» по оценке качества лица — на синтетических порчах LFW и FairFace: select | show",
        description="Чистые лица в анфас портятся (размытие, JPEG, шум, маска, тёмные очки, ладонь); порог — "
                    "наибольший, при котором чистых отсекается не больше 3 %; проверка — на отдельной части. "
                    "Итог — configs/quality_thresholds.yaml (этап качества: ниже порога — low_quality).",
    )
    qual.add_argument("action", choices=("select", "show"))
    qual.add_argument("--limit", type=int, default=600, metavar="N", help="лиц на часть набора (по умолчанию 600)")
    qual.set_defaults(func=cmd_quality)

    check = subparsers.add_parser(
        "analysis",
        help="полнота расчёта: у каждого фото посчитаны все параметры текущей версией (check)",
        description="Проверка полноты расчёта (D-069): по каждому этапу и параметру — сколько фото/лиц "
                    "не посчитаны или посчитаны прежней версией кода, модели или настроек. Только чтение "
                    "базы; код выхода 0 — всё посчитано, 1 — есть недосчитанное. --start — как "
                    "регламентная проверка дашборда: недосчитанное — фоновым проходом анализа.",
    )
    check.add_argument("action", choices=("check", "stop"),
                       help="check — полнота расчёта; stop — остановить фоновый анализ (сделанное сохранено)")
    check.add_argument("--json", action="store_true", help="итог — JSON в stdout")
    check.add_argument("--start", action="store_true",
                       help="недосчитанное — запустить фоновый проход (если анализ и сбор не идут; "
                            "в режиме manual — только с --force)")
    check.add_argument("--force", action="store_true",
                       help="с --start: запустить и в режиме manual, и по отложенным пунктам")
    check.set_defaults(func=cmd_check)


def cmd_check(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    """``python -m scraper analysis check``: таблица полноты; 0 — всё посчитано, 1 — нет.

    ``analysis stop`` — остановить фоновый анализ (сделанное сохранено)."""
    if getattr(args, "action", "check") == "stop":
        from ..analysis_background import stop_background_analysis

        if stop_background_analysis(only_if_idle=False, reason="по команде", log=out) is None:
            out("[*] фоновый анализ сейчас не идёт")
        return 0
    try:
        from . import completeness as cm
        from .completeness_schedule import check as scheduled_check
    except ImportError as exc:
        out(f"{_MISSING_DEPS} ({exc})")
        return 1
    from .config import load_config, photos_dir

    collector_db, analysis_db = db_paths(args)
    if args.start:
        if collector_db:
            out("[!] --start работает с базами по умолчанию (без --db)")
            return 2
        state = scheduled_check(launch=True, force=bool(args.force), log=lambda m: print(m, file=sys.stderr))
        report = cm.Report.from_dict(state["report"]) if state.get("report") else None
        action = state.get("action")
    else:
        db = cm.open_readonly(analysis_db or base_config.analysis_db_path())
        if db is None:
            out("[!] базы анализа ещё нет — проверять нечего")
            return 1
        try:
            report = cm.audit(db, load_config(warn=lambda m: print(m, file=sys.stderr)),
                              collector_path=collector_db or base_config.db_path(), photos_dir=photos_dir())
        finally:
            db.close()
        action = None
    if report is None:
        out(f"[!] {action}")
        return 1
    if args.json:
        _print_json({**report.as_dict(), "action": action})
    else:
        cm.render(report, out=out)
        if action:
            out(f"Действие: {action}")
    return 0 if report.complete else 1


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
        stages, cfg_override = analysis_stages(args)
    except ValueError as exc:
        human(f"[!] {exc}")
        return 2
    if getattr(args, "follow", False):
        return _follow(args, run_analysis, AnalysisLockedError, collector_db, analysis_db, human,
                       first=(stages, cfg_override))
    try:
        summary = run_analysis(
            cfg=cfg_override,
            stages=stages,
            pose_backend=getattr(args, "pose_backend", None),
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
            retry_failed_hours=getattr(args, "retry_failed_hours", None),
            redetect=bool(getattr(args, "redetect", False)),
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


# функции анализа (--only/--skip) → этапы очереди; dedup — проверка почти-дублей этапа prefilter
FEATURE_STAGES = {"dedup": ("prefilter",), "detect": ("video", "prefilter", "detect"), "pose": ("pose",),
                  "attributes": ("attributes",), "quality": ("quality",), "embed": ("embed",),
                  "cluster": ("cluster",), "best": ("best",)}


def analysis_stages(args: argparse.Namespace) -> tuple[tuple[str, ...], Optional[Any]]:
    """--stage / --only / --skip → (этапы, изменённые настройки или None).

    ``--skip dedup`` оставляет этап prefilter (он регистрирует картинки), но выключает поиск
    почти-дублей; ``--only`` без ``detect`` идёт по уже найденным лицам.
    """
    only = [x.strip() for x in (getattr(args, "only", None) or "").split(",") if x.strip()]
    skip = [x.strip() for x in (getattr(args, "skip", None) or "").split(",") if x.strip()]
    for name in (*only, *skip):
        if name not in FEATURE_STAGES:
            raise ValueError(f"нет функции {name!r}; есть: {', '.join(FEATURE_STAGES)}")
    if not only and not skip:
        return (args.stage,), None
    if only and getattr(args, "stage", "all") not in (None, "all"):
        raise ValueError("--stage и --only вместе не нужны: укажите что-то одно")
    wanted = set(only or FEATURE_STAGES) - set(skip)
    stages: list[str] = []
    for name in FEATURE_STAGES:
        if name in wanted:
            stages += [st for st in FEATURE_STAGES[name] if st not in stages]
    cfg = None
    if "dedup" in skip or (only and "dedup" not in only and "prefilter" in stages):
        import dataclasses as _dc

        from .config import load_config

        cfg = _dc.replace(load_config(warn=lambda _m: None), phash_threshold=-1)
    if not stages:
        raise ValueError("после --skip не осталось ни одной функции")
    return tuple(stages), cfg


def _background_priority() -> None:
    """Фоновый анализ уступает сбору: nice и половина ядер под вычисления."""
    try:
        os.nice(10)
    except (AttributeError, OSError):
        pass
    half = str(max(1, (os.cpu_count() or 2) // 2))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, half)
    # ONNX Runtime этих переменных не читает: потоки и «без spinning» — models.ort_options (ревью 4.12 п. 9)
    os.environ.setdefault("PHOTO_PARSER_ORT_THREADS", half)
    os.environ["PHOTO_PARSER_ORT_BACKGROUND"] = "1"
    try:
        import cv2

        cv2.setNumThreads(int(half))
    except Exception:  # noqa: BLE001 — без OpenCV анализ всё равно не пойдёт; сообщит сам
        pass


def _follow(args: argparse.Namespace, run_analysis: Callable[..., dict], locked_error: type,
            collector_db: Optional[str], analysis_db: Optional[str], out: Callable[[str], None],
            first: Optional[tuple[tuple[str, ...], Any]] = None) -> int:
    """Проходы по новым фото, пока идёт сбор; после его конца — последний проход.

    ``first`` — этапы и настройки первого прохода (``--only``/``--skip``: проверка полноты
    досчитывает только недосчитанное); следующие проходы (сбор начался) — всегда все этапы.

    Режим idle (``--idle`` или настройка ``analysis_mode = idle``): наоборот — проходы, только пока сбор
    НЕ идёт. Идёт сбор — ждать его конца; начался посреди прохода — пауза после текущего снимка
    (``gate``: ожидание вне транзакций, замок записи базы не держится). Проход прошёл без сбора — выход.
    """
    import time

    from ..analysis_background import (FOLLOW_INTERVAL, IDLE_POLL_SECONDS, collection_running, configured_mode,
                                       follow_lock_path, yield_requested)
    from ..locks import LockBusy, ProcessLock

    try:
        lock = ProcessLock(follow_lock_path(), purpose="analysis follow").acquire()
    except LockBusy as busy:
        out(f"[*] фоновый анализ уже идёт (pid {busy.holder.get('pid')})")
        return 0
    _background_priority()
    stamp = lambda: time.strftime("%Y-%m-%d %H:%M:%S")  # noqa: E731
    idle = bool(getattr(args, "idle", False)) or configured_mode() == "idle"
    pauses = [0]

    def gate() -> None:
        # не idle — уступить, только если идущий сбор об этом просит (--analysis idle / manual, D-130)
        asked = None if idle else yield_requested()
        if not idle and not asked:
            return
        why = collection_running()
        if not why:
            return
        pauses[0] += 1
        head = "режим idle" if idle else f"сбор просит не мешать (--analysis {asked})"
        out(f"[*] {stamp()} {head}: {why} — анализ на паузе до его конца")
        while collection_running():
            time.sleep(IDLE_POLL_SECONDS)
        out(f"[*] {stamp()} {head}: сбор закончился — продолжаю")

    try:
        out(f"[*] {stamp()} фоновый анализ: старт (pid {os.getpid()})" + (" — режим idle" if idle else ""))
        stages, cfg_override = first or (("all",), None)
        retry_hours = getattr(args, "retry_failed_hours", None)
        if stages != ("all",):
            out(f"[*] {stamp()} первый проход — этапы {', '.join(stages)}")
        waiting = False  # «идёт ручной analyze» — в журнал один раз, а не каждые 20 с
        while True:
            gate()  # idle — ждать конца сбора; иначе — только если сбор просит уступить (D-130)
            collector_running = False if idle else _collecting_any()
            paused_before = pauses[0]
            try:
                summary = run_analysis(cfg=cfg_override, stages=stages, profile=getattr(args, "profile", None),
                                       collector_db=collector_db, analysis_db=analysis_db,
                                       reuse_models=True, log=out, retry_failed_hours=retry_hours,
                                       gate=gate)
                stages, cfg_override, retry_hours = ("all",), None, None
                waiting = False
                out(f"[+] {stamp()} проход: персон {summary.get('persons', 0)}, задания {summary.get('jobs', {})}")
                if idle:
                    gate()
                _probes_when_idle(summary, analysis_db, out)
            except locked_error:
                if not waiting:
                    out(f"[*] {stamp()} идёт ручной analyze — подожду")
                    waiting = True
                # без паузы цикл ниже сразу выходит (сбора нет) и журнал растёт тысячами строк в секунду
                time.sleep(FOLLOW_INTERVAL)
                continue
            if idle:
                if pauses[0] != paused_before or collection_running():
                    continue  # во время прохода шёл сбор — его новые фото: ещё проход
                break
            if not collector_running:
                break
            deadline = time.monotonic() + FOLLOW_INTERVAL
            while time.monotonic() < deadline and _collecting_any():
                time.sleep(1.0)
        out(f"[+] {stamp()} фоновый анализ: " + ("новые фото разобраны, сбор не идёт — выход" if idle
                                                   else "сбор закончен, новые фото разобраны — выход"))
        return 0
    finally:
        lock.release()


def cmd_export(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    if getattr(args, "zip", False):
        return cmd_export_zip(args, out=out)
    try:
        from .export import export_best
    except ImportError as exc:
        out(f"{_MISSING_DEPS} ({exc})")
        return 1
    from .lock import AnalysisLockedError

    collector_db, analysis_db = db_paths(args)
    try:
        result = export_best(
            out_dir=args.out, analysis_db=analysis_db, collector_db=collector_db,
            accepted_only=bool(getattr(args, "accepted_only", False)), log=out
        )
    except AnalysisLockedError:
        out("[!] export: другая выгрузка в этот каталог ещё идёт — повторите позже")
        return 2
    if result.get("error"):
        out(f"[!] export: {result['error']}")
        return 1
    return 0


def cmd_bg_report(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    """PDF «фон как на паспорт» (D-091)."""
    import time

    from .. import config as base_config
    from .background_report import build
    from .config import export_dir, load_config

    cfg = load_config(warn=out)
    collector_db, analysis_db = db_paths(args)
    target = args.out or os.path.join(export_dir(), f"background-report-{time.strftime('%Y%m%d-%H%M%S')}.pdf")
    try:
        res = build(cfg, analysis_path=analysis_db or base_config.analysis_db_path(),
                    collector_path=collector_db or base_config.db_path(), data_dir=base_config.data_dir(),
                    out_path=target, limit=max(1, int(args.limit)), domain=args.domain, log=out)
    except RuntimeError as exc:
        out(f"[!] отчёт по фону: {exc}")
        return 1
    out(f"[+] отчёт по фону: {res['path']} — лиц {res['faces']}, страниц {res['pages']}; линия лица: "
        f"среднее {res['face_line_mean']}, минимум {res['face_line_min']}")
    return 0


def cmd_photos(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    try:
        from . import folders
    except ImportError as exc:
        out(f"{_MISSING_DEPS} ({exc})")
        return 1
    from .config import load_config, save_settings

    overrides = {k: v for k, v in {
        "face_crop_mode": args.mode, "face_crop_expand": args.expand, "face_crop_max_margin": args.max_margin,
        "face_crop_aspect": args.aspect, "face_crop_tight_margin": args.margin,
        "face_crop_blur_others": args.blur_others,
        "face_crop_others": getattr(args, "others", None)}.items() if v is not None}
    if args.face_height is not None:
        out("[*] --face-height больше не используется: кадр — общая рамка детекторов + --expand (0.4 = +40 %)")
    if args.expand is not None and not 0.0 <= args.expand <= 3.0:
        out("[!] --expand: доля от 0 до 3 (0.4 = +40 %)")
        return 2
    if args.max_margin is not None and not 0.0 <= args.max_margin <= 3.0:
        out("[!] --max-margin: доля от 0 до 3 (0.3 = 30 % размера лица; 0 — без предела)")
        return 2
    cfg = dataclasses.replace(load_config(warn=out), **overrides)
    if args.save and overrides:
        out(f"[*] параметры кропа сохранены: {save_settings(overrides)}")
    collector_db, analysis_db = db_paths(args)
    from .. import config as base_config
    from .config import lock_path
    from .lock import AnalysisLockedError, analysis_lock

    try:
        # под замком анализа: фоновый проход пишет те же папки и их .manifest.json (ревью 4.12)
        with analysis_lock(lock_path(analysis_db or base_config.analysis_db_path())):
            result = folders.run(cfg, rebuild=args.rebuild, analysis_path=analysis_db, collector_path=collector_db,
                                 out_dir=args.out, log=out)
    except AnalysisLockedError as exc:
        out(f"[!] папки фото: {exc}")
        return 2
    from .config import photos_dir

    out(f"[+] {args.out or photos_dir()}: новых исходников {result['raw']}, лиц {result['faces']}, "
        f"фото с рамками {result['annotated']}; убрано устаревших {result['removed']}"
        + (f"; ошибок {result['errors']}" if result["errors"] else ""))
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


def cmd_samples(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    try:
        from . import samples
        from .features import parse_list
    except ImportError as exc:
        out(f"{_MISSING_DEPS} ({exc})")
        return 1
    folder = args.input or os.path.join(samples.samples_root(), "input")
    if not os.path.isdir(folder):
        out(f"[!] нет папки {folder}: положите фото в test_samples/input/<подпапка>/")
        return 1
    try:
        samples.run(folder, args.out or samples.default_output(), only=parse_list(args.only),
                    skip=parse_list(args.skip), pose_backend=args.pose_backend, detect_backend=args.detect_backend,
                    attribute_models=parse_list(args.attribute_models) or None, profile=args.profile, log=out)
    except ValueError as exc:
        out(f"[!] {exc}")
        return 2
    return 0


def cmd_train(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    try:
        from . import probes
    except ImportError as exc:
        out(f"{_MISSING_DEPS} ({exc})")
        return 1
    from ..analysis_db import initialize_analysis_database

    _, analysis = db_paths(args)
    path = analysis or base_config.analysis_db_path()
    if not os.path.isfile(path):
        out(f"[!] нет базы анализа {path}: сначала python -m scraper analyze")
        return 1
    db = initialize_analysis_database(path)
    lock = None
    try:
        if not args.dry_run:
            lock = probes.acquire_lock(path)
            if lock is None:
                out("[!] обучение уже идёт (в фоне или другой командой) — повторите позже")
                return 2
        report = probes.train(db, attributes=args.attribute, force=args.force, dry_run=args.dry_run,
                              min_new=max(0, int(args.min_new or 0)), log=out)
    except ImportError as exc:
        out(f"[!] для обучения нужны scikit-learn и open_clip (requirements-analysis*.txt): {exc}")
        return 1
    finally:
        if lock is not None:
            lock.release()
        db.close()
    out(f"[*] ручных меток после прошлого обучения: {report.new_labels}")
    if report.status == "skipped":
        out(f"[*] {report.message}")
        return 0
    out(probes.render_table(report))
    if report.status == "dry-run":
        out("[*] --dry-run: ничего не обучено и не записано")
    else:
        out(f"[+] {probes.render_summary(report)}")
    return 0


def _probes_when_idle(summary: dict, analysis_db: Optional[str], out: Callable[[str], None]) -> None:
    """Фон: проход без новой работы — дообучить зонды, если пора, и догнать их ответы."""
    if any((stage or {}).get("done") for stage in (summary.get("stages") or {}).values()):
        return
    try:
        from ..analysis_db import initialize_analysis_database
        from . import probes
        from .config import load_config

        path = analysis_db or base_config.analysis_db_path()
        db = initialize_analysis_database(path)
        try:
            probes.auto_train_if_due(db, load_config(warn=lambda _m: None), analysis_path=path, log=out)
        finally:
            db.close()
    except Exception as exc:  # noqa: BLE001 — дообучение не роняет фоновый анализ
        out(f"[!] дообучение на ручной разметке: {type(exc).__name__}: {exc}")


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


def cmd_datasets(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from . import datasets

    if args.action == "list":
        for row in datasets.list_datasets():
            mark = "есть" if row["ready"] else "нет "
            out(f"  [{mark}] {row['name']:<9} {row['size'] / 1e6:>6.0f} МБ  {row['title']} — {row['purpose']}")
            out(f"         {row['license']}; {row['path']}")
        return 0
    code = 0
    for name in args.names or list(datasets.REGISTRY):
        try:
            datasets.download_dataset(name, force=args.force, log=out)
        except datasets.DatasetError as exc:
            out(f"[!] {exc}")
            code = 1
    return code


def cmd_identity(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from . import datasets, identity

    if args.action == "show":
        out(f"[*] пороги «тот же человек» ({identity.selection_path()}):")
        for name, value in sorted(identity.thresholds().items()):
            out(f"  {name:<8} {value:.3f}" + ("" if value != identity.DEFAULT_THRESHOLDS.get(name) else " (прежний)"))
        return 0
    if not datasets.is_ready("lfw"):
        out("[!] нет набора LFW: python -m scraper datasets download lfw")
        return 1
    names = [n.strip() for n in args.models.split(",")] if args.models else None
    doc = identity.run(datasets.dataset_dir("lfw"), names=names, log=out)
    if not doc["models"]:
        out("[!] ни одна модель не дала эмбеддингов на LFW")
        return 1
    out(f"[+] записано: {identity.write_selection(doc)}")
    return 0


def cmd_attributes(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from . import attr_bench
    from .taxonomy import public_weights

    if args.action == "show":
        tag, weights = public_weights()
        if not weights:
            out(f"[*] весов по открытым наборам нет ({attr_bench.selection_path()}): python -m scraper attributes select")
            return 0
        out(f"[*] веса по открытым наборам ({tag}):")
        for attr, row in sorted(weights.items()):
            out(f"  {attr}: " + ", ".join(f"{m} {w:g}" for m, w in sorted(row.items(), key=lambda kv: -kv[1])))
        return 0
    try:
        doc = attr_bench.run(limit=args.limit, log=out)
    except RuntimeError as exc:
        out(f"[!] {exc}")
        return 1
    out(f"[+] записано: {attr_bench.write_selection(doc)}")
    return 0


def cmd_agegender(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from . import agegender, agegender_bench

    if args.action == "report":
        from . import agegender_report

        out(agegender_report.text(agegender.selection()))
        return 0
    if args.action == "show":
        doc = agegender.selection()
        if not doc:
            out(f"[*] правила возраста и пола нет ({agegender.selection_path()}): python -m scraper agegender select")
            return 0
        a, g = doc["age"], doc["gender"]
        out(f"[*] возраст: {' + '.join(a['members'])} ({a['mode']}); пол: {' + '.join(g['members'])}; "
            f"в отражении: {', '.join(doc.get('flip') or []) or 'нет'}")
        for source, res in (doc.get("test") or {}).items():
            for name in ("сейчас", "выбрано"):
                age, gen = (res.get(name) or {}).get("age") or {}, (res.get(name) or {}).get("gender") or {}
                out(f"  {source}, {name}: " + "; ".join(x for x in (
                    f"возраст MAE {age['mae']}" if "mae" in age else f"в интервале {age['inside']}" if "inside" in age else "",
                    f"пол {gen['balanced_accuracy']}" if gen.get("balanced_accuracy") else "") if x))
        return 0
    try:
        doc = agegender_bench.run(log=out)
    except RuntimeError as exc:
        out(f"[!] {exc}")
        return 1
    out(f"[+] записано: {agegender_bench.write_selection(doc)}")
    return 0


def cmd_demographics(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from . import demographics, demographics_bench, skintone_bench

    if args.action == "show":
        doc = demographics.selection()
        if not doc:
            out(f"[*] правила нет ({demographics.selection_path()}): python -m scraper demographics select")
            return 0
        eth, skin = doc["ethnicity"], doc.get("skin") or {}
        out(f"[*] этническая группа: {' + '.join(eth['members'])}; тон кожи: {skin.get('method', 'прежний')}, "
            f"светлая > {skin.get('light_above')}°, тёмная < {skin.get('dark_below')}°")
        for source, res in (doc.get("test") or {}).items():
            for name in ("сейчас (FairFace)", "выбрано"):
                m = res.get(name) or {}
                out(f"  {source}, {name}: крупные группы {m.get('acc')} (сбаланс. {m.get('bal')})")
        return 0
    try:
        doc, heads = demographics_bench.run(log=out)
        from ..config import data_root

        data = data_root() if os.path.isfile(os.path.join(data_root(), "database", "analysis.sqlite")) else None
        doc["skin"] = skintone_bench.select(data_dir=data, log=out)
    except RuntimeError as exc:
        out(f"[!] {exc}")
        return 1
    out(f"[+] записано: {demographics_bench.write_selection(doc, heads)}")
    return 0


def cmd_quality(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from . import quality_bench
    from .config import load_config

    if args.action == "show":
        current = quality_bench.threshold(load_config(warn=lambda _m: None))
        out(f"[*] порог качества лица: {current:g} из 100 (ниже — low_quality)" if current is not None
            else f"[*] порога качества нет ({quality_bench.selection_path()}): python -m scraper quality select")
        return 0
    try:
        doc = quality_bench.run(limit=args.limit, log=out)
    except RuntimeError as exc:
        out(f"[!] {exc}")
        return 1
    out(f"[+] записано: {quality_bench.write_selection(doc)}")
    return 0


# --- этап 6: дубли по всей базе и выгрузка в zip -----------------------------------------


def _register_dedup(subparsers: Any) -> None:
    dedup = subparsers.add_parser(
        "dedup",
        help="полные дубли фото: склеить копии одного снимка, лучшая остаётся (D-076)",
        description=(
            "Тот же снимок в другом размере/формате/сжатии (и подрезка, размытая заглушка) — по пикселям, "
            "не только по хэшу. Лучшая копия (больше пикселей, резче, больше файл) остаётся, файлы остальных — "
            "в карантин collector/deleted/<время>/ со списком manifest.json; страницы, где встречались копии, "
            "переходят к лучшей; ручные метки — на её лица. Идёт сбор — отказ (код 2). Анализ делает это сам "
            "после каждого прохода; команда — чтобы запустить сейчас или посмотреть план (--dry-run)."
        ),
    )
    dedup.add_argument("what", choices=("photos",), help="photos — полные дубли фото")
    dedup.add_argument("--dry-run", action="store_true", help="только найти и показать, ничего не менять")
    dedup.add_argument("--json", action="store_true", help="сводку — JSON в stdout")
    dedup.set_defaults(func=cmd_dedup)

    restore = subparsers.add_parser(
        "restore-deleted",
        help="вернуть фото «лиц нет» из карантина collector/deleted/<время>/ (D-078)",
        description=(
            "Фото без лиц (удалённые кнопкой в «Базе фото» или автоматически после анализа) лежат в "
            "карантине data/collector/deleted/<время>/ со списком manifest.json. Команда переносит файлы на "
            "место, строки сбора снова «скачано» и помечает их: автоудаление их больше не трогает. Анализ "
            "разберёт их при следующем проходе. Идёт сбор — отказ (код 2)."
        ),
    )
    restore.add_argument("folder", help="папка карантина (data/collector/deleted/<время>)")
    restore.set_defaults(func=cmd_restore_deleted)


def cmd_restore_deleted(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from ..activity import log as activity_log
    from . import photo_base

    collector_db, _analysis_db = db_paths(args)
    folder = os.path.abspath(args.folder)
    if not os.path.isfile(os.path.join(folder, "manifest.json")):
        out(f"[!] restore-deleted: в {folder} нет manifest.json")
        return 1
    try:
        res = photo_base.restore_deleted(folder, collector_db or base_config.db_path(), data_dir=base_config.data_dir())
    except RuntimeError as exc:
        out(f"[!] restore-deleted: {exc}")
        return 2
    except ValueError as exc:
        out(f"[!] restore-deleted: {exc}")
        return 1
    activity_log("photos_restored", folder, json.dumps(res, ensure_ascii=False), level="ok")
    out(f"[+] возвращено файлов {res['files']}, строк сбора {res['rows']}"
        + (f"; нет в карантине {res['missing']}" if res["missing"] else "")
        + (f"; на месте уже другой файл (не тронут) {res['occupied']}" if res["occupied"] else "")
        + ". Анализ разберёт их при следующем проходе.")
    return 0


def cmd_dedup(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    as_json = bool(getattr(args, "json", False))
    human = _to_stderr if as_json else out
    try:
        from . import photo_dups
        from .cluster import update_best_shots
        from .config import load_config, lock_path
        from .face_groups import rebuild as rebuild_groups
        from .lock import AnalysisLockedError, analysis_lock
    except ImportError as exc:
        human(f"{_MISSING_DEPS} ({exc})")
        return 1
    import time

    from ..analysis_db import initialize_analysis_database

    collector_db, analysis_db = db_paths(args)
    collector_path = collector_db or base_config.db_path()
    analysis_path = analysis_db or base_config.analysis_db_path()
    if not os.path.isfile(analysis_path):
        human(f"[!] dedup: нет базы анализа {analysis_path} — сначала analyze")
        return 1
    from ..locks import any_collecting

    if not args.dry_run and any_collecting():
        human("[!] dedup: идёт сбор — склеивать можно, когда он закончится (или --dry-run)")
        return 2
    cfg = load_config(warn=human)
    try:
        with analysis_lock(lock_path(analysis_path)):
            db = initialize_analysis_database(analysis_path)
            try:
                revived = photo_dups.recheck_links(db, data_dir=base_config.data_dir(), now=time.time,
                                                   dry_run=args.dry_run, log=human)
                res = photo_dups.run(db, collector_path, data_dir=base_config.data_dir(), dry_run=args.dry_run,
                                     now=time.time, log=human)
                res.revived = revived
                if not args.dry_run and res.merged:
                    update_best_shots(db, time.time())
                    rebuild_groups(db, now=time.time(), auto_remove=cfg.face_dup_auto_remove,
                                   one_per_person=cfg.person_one_face)
            finally:
                db.close()
    except AnalysisLockedError as exc:
        human(f"[!] {exc}")
        return 2
    summary = res.as_dict()
    if args.dry_run:
        summary["plan"] = res.plan
    if as_json:
        _print_json(summary)
        return 0
    verb = "будет склеено" if args.dry_run else "склеено"
    human(f"[+] дубли фото: пар-кандидатов {res.candidates}, проверено по пикселям {res.checked}; "
          f"{verb} копий {res.merged} в {res.groups} снимках"
          + (f", файлов в карантин {res.files} → {res.quarantine}" if res.quarantine else "")
          + (f"; ждут анализа лучшей копии {res.waiting}" if res.waiting else "")
          + (f"; не склеено (ручное не перенести) {len(res.skipped)}" if res.skipped else "")
          + (f"; разные снимки, бывшие «почти-дублями», возвращены в анализ {revived}" if revived else ""))
    for item in res.skipped[:20]:
        human(f"    не склеено {item['loser'][:12]} → {item['keeper'][:12]}: {item['reason']}")
    return 0


def _register_dups_and_zip(subparsers: Any, export: argparse.ArgumentParser) -> None:
    dups = subparsers.add_parser(
        "dups",
        help="дубли по всей базе: одинаковые снимки (sha256, dHash, CLIP), затем лица",
        description=(
            "Сначала одинаковые снимки — кластерами (точные копии, пересжатие, подрезка), с пометкой "
            "«на разных сайтах»; потом лица: новые против всех. Возобновляемо: прервали — запустите "
            "ещё раз, продолжит с места; повторный запуск берёт только новое. Файлы не удаляются."
        ),
    )
    dups.add_argument("--scope", choices=("new", "all"), default="new",
                      help="new — только новое (по умолчанию); all — пройти всю базу заново")
    dups.add_argument("--rebuild", action="store_true",
                      help="забыть сохранённый ход и кластеры снимков, посчитать с нуля")
    dups.add_argument("--chunk", type=int, default=None, metavar="N",
                      help="строк в одной порции (транзакции), по умолчанию 10000")
    dups.add_argument("--json", action="store_true", help="сводку — JSON в stdout")
    dups.set_defaults(func=cmd_dups)

    export.add_argument("--zip", action="store_true",
                        help="архив: кропы лиц + таблицы (лица, атрибуты, история меток, источники, дубли) + манифест")
    export.add_argument("--verified-only", action="store_true", help="zip: только лица с ручной разметкой")
    export.add_argument("--accepted-only", action="store_true",
                        help="только годные (по «Критериям годных», если включены; не убраны дублем); "
                             "и для zip, и для лучших кадров best/")
    export.add_argument("--no-open-flags", action="store_true", help="zip: без открытых флагов «Нужна проверка»")
    export.add_argument("--domain", action="append", default=[], metavar="D", help="zip: только с сайта (можно несколько)")
    export.add_argument("--person", action="append", type=int, default=[], metavar="N", help="zip: только персона N")
    export.add_argument("--attribute", action="append", default=[], metavar="k=v",
                        help="zip: действующее значение атрибута, например gender=female")
    export.add_argument("--min-quality", type=float, default=None, metavar="Q", help="zip: качество лица ≥ Q (0–1)")
    export.add_argument("--max-cone", type=float, default=None, metavar="ГРАД",
                        help="zip: годные с поворотом головы не больше стольких градусов (12 — строже 15°; "
                             "18 — ещё и «почти анфас», отклонённые только поворотом)")
    export.add_argument("--include-originals", action="store_true", help="zip: положить и исходные фото")
    export.add_argument("--include-sensitive", action="store_true",
                        help="zip: выгрузить и чувствительные признаки (тон кожи, цвет глаз, этничность)")
    export.add_argument("--xlsx", action="store_true", help="zip: ещё faces.xlsx (до 200 тыс. строк)")
    export.add_argument("--cutouts", choices=("include", "exclude", "only"), default="include",
                        help="zip: снимки с удалённым фоном (прозрачные): include — со всеми (по умолчанию), "
                             "exclude — без них, only — только они")
    export.add_argument("--keep-alpha", action="store_true",
                        help="zip: кропы прозрачных снимков — PNG с прозрачностью (иначе JPEG на сером фоне)")
    export.add_argument("--split", default=None, metavar="TRAIN/VAL/TEST",
                        help="zip: доли столбца split (по умолчанию 80/10/10); один человек — целиком в одной части")
    export.add_argument("--split-seed", type=int, default=None, metavar="N", help="zip: seed разбиения (по умолчанию 0)")


def cmd_dups(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    as_json = bool(getattr(args, "json", False))
    human = _to_stderr if as_json else out
    try:
        from . import dups_all
        from .config import load_config
        from .lock import AnalysisLockedError, analysis_lock
        from .config import lock_path
    except ImportError as exc:
        human(f"{_MISSING_DEPS} ({exc})")
        return 1
    from ..analysis_db import initialize_analysis_database

    collector_db, analysis_db = db_paths(args)
    analysis_path = analysis_db or base_config.analysis_db_path()
    if not os.path.isfile(analysis_path):
        human(f"[!] dups: нет базы анализа {analysis_path} — сначала analyze")
        return 1
    if args.chunk is not None and args.chunk < 1:
        human("[!] --chunk: целое больше нуля")
        return 2
    settings = dups_all.DupSettings.from_config(load_config(warn=human), chunk=args.chunk)
    try:
        with analysis_lock(lock_path(analysis_path)):
            db = initialize_analysis_database(analysis_path)
            try:
                summary = dups_all.run(db, settings, scope=args.scope, rebuild=args.rebuild,
                                       collector_path=collector_db or base_config.db_path(), log=human)
            finally:
                db.close()
    except AnalysisLockedError as exc:
        human(f"[!] {exc}")
        return 2
    except KeyboardInterrupt:
        human("[*] dups: прервано — сделанные порции сохранены, запустите ещё раз, продолжит с места")
        return 130
    if as_json:
        _print_json(summary)
    return 0


def cmd_export_zip(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    try:
        from .export_zip import ExportFilters, export_zip, parse_attribute_filters
    except ImportError as exc:
        out(f"{_MISSING_DEPS} ({exc})")
        return 1
    from .lock import AnalysisLockedError

    from .split import SplitSettings

    try:
        attrs = parse_attribute_filters(args.attribute)
        split = SplitSettings.parse(getattr(args, "split", None), getattr(args, "split_seed", None))
    except ValueError as exc:
        out(f"[!] {exc}")
        return 2
    filters = ExportFilters(verified_only=args.verified_only, accepted_only=args.accepted_only,
                            no_open_flags=args.no_open_flags, domains=list(args.domain),
                            persons=list(args.person), attributes=attrs, min_quality=args.min_quality,
                            include_sensitive=args.include_sensitive, cutouts=args.cutouts,
                            max_cone=getattr(args, "max_cone", None))
    collector_db, analysis_db = db_paths(args)
    try:
        result = export_zip(filters=filters, out_dir=args.out, analysis_db=analysis_db,
                            collector_db=collector_db, include_originals=args.include_originals,
                            xlsx=args.xlsx, keep_alpha=args.keep_alpha, split=split, log=out)
    except AnalysisLockedError:
        out("[!] export: другая выгрузка в этот каталог ещё идёт — повторите позже")
        return 2
    if result.get("error"):
        out(f"[!] export --zip: {result['error']}")
        return 1
    return 0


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


def _collecting_any() -> bool:
    from ..locks import any_collecting

    return any_collecting()  # фоновый анализ живёт, пока идёт любой из сборов (D-082)
