"""``python main.py``: меню (без аргументов) и флаги сбора ``--url URL [--depth N] …``.

Те же действия командами — ``python -m scraper run|add|watch|stop|status|doctor|…``
(``parser/cli.py``). Имена флагов общие: ``--depth``, ``--time-limit``, ``--whole-site``,
``--no-profile``, ``--port``; прежние (``--crawl-depth``, ``--time-limit-seconds``,
``--crawl-whole-site``, ``--no-user-data-dir``, ``--dashboard-port``) работают как синонимы.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Optional

from parser import config, live_tune, stopflag, tabs_pace
from parser.block import load_policy, notify_blocked
from parser.browser import (
    _run_capture_on_page,
    browser_session,
    collect_site_links,
    resolve_launch_profile,
)
from parser.stopkey import PageStop
from parser.tabs import set_popup_recorder
from parser.crawl import HrefList, crawl_site, page_domain
from parser.db.repository import MAX_PER_SITE
from parser.db import (
    DEFAULT_MAX_ATTEMPTS,
    BlockedAttemptRepository,
    DownloadRepository,
    ImageRepository,
    LinkRepository,
    RunRepository,
    SiteRepository,
    initialize_database,
)
from parser.locks import LockBusy, ProcessLock, owner_id
from parser.outcomes import (
    ACCESS_RETRY_SECONDS,
    STOP_FALLBACK_SECONDS,
    AccessRestricted,
    CaptchaBlocked,
    CrawlInterrupted,
    DiskLow,
    DomainPaused,
    StopRequested,
    TimeLimitReached,
    add_saver,
    crawl_finished,
    crawl_started,
    graceful_signals,
    remove_saver,
)
from parser.watchdog import PageWatchdog, browser_rss_mb, kill_browser_processes
from parser.outcomes import PageOutcome
from parser.robots import RobotsPolicy
from parser.throttle import DomainThrottle
from parser.downloader import HttpDownloader
from parser.envfile import load_dotenv
from parser.enrich import enrich_phash, fill_page_titles, link_phash_duplicates
from parser.menu import run_clean_all, run_menu, run_set_clean_password
from parser.network_capture import NetworkImageCapture
from parser.settings import UNLIMITED_DEPTH, default_min_image_size, load_settings
from parser.activity import log as activity_log
from parser.queuefile import QueueFileFollower, begin_queue_run, import_queue, print_import_result
from parser.console import install as install_console
from parser.dashboard import launch_dashboard, wait_until_interrupt
from parser.errors import dump_to_terminal, report, report_exc
from parser.storage import ImageStore, next_run_number


def print_db_stats(images: ImageRepository, links: Optional[LinkRepository] = None) -> None:
    stats = images.stats()
    print(f"[+] Картинок в БД: {stats['total']} (дубликаты: {stats['duplicates']})")
    print(f"    статусы скачивания: {stats['by_download_status']}")
    if stats["top_domains"]:
        top = ", ".join(f"{domain}={n}" for domain, n in stats["top_domains"][:5])
        print(f"    топ доменов: {top}")
    print(f"    ждут phash: {stats['need_phash']}")
    if links is not None:
        link_stats = links.stats()
        print(
            f"[+] Ссылки: всего {link_stats['total']} "
            f"(parsed={link_stats['parsed']}, pending={link_stats['pending']}, "
            f"failed={link_stats['failed']}, parsing={link_stats['parsing']}, "
            f"blocked={link_stats['blocked']}, popup_closed={link_stats['popup_closed']})"
        )
    blocked = BlockedAttemptRepository(images.db).stats()
    if blocked["total"]:
        print(
            f"[+] Запреты: попыток {blocked['total']} "
            f"(пропущено: {blocked['skipped']}, спарсено несмотря на список: {blocked['parsed_anyway']}; "
            f"домен={blocked['by_domain']}, url={blocked['by_url']}, шаблон={blocked['by_pattern']})"
        )


def _capture_args_from(base, **overrides):
    """Копия argparse-аргументов с подменой полей для пункта меню «собрать URL»."""
    args = SimpleNamespace(**vars(base))
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class OldFlagName(argparse.Action):
    """Прежнее имя флага: работает как новое, в stderr — подсказка о новом имени."""

    def __init__(self, option_strings, dest, *, new_name: str, store_true: bool = False, **kwargs):
        self.new_name = new_name
        self.store_true = store_true
        if store_true:
            kwargs["nargs"] = 0
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        print(f"[*] {option_string} — прежнее имя, теперь {self.new_name} (работает и так)",
              file=sys.stderr)
        setattr(namespace, self.dest, True if self.store_true else values)


def add_old_name(ap: argparse.ArgumentParser, old: str, new: str, dest: str, *,
                 store_true: bool = False, type=None) -> None:  # noqa: A002 — как у argparse
    """Скрытый синоним: в справке не показывается, значение — в тот же ``dest``."""
    kwargs: dict = {"help": argparse.SUPPRESS, "new_name": new, "store_true": store_true,
                    "default": argparse.SUPPRESS}
    if type is not None:
        kwargs["type"] = type
    ap.add_argument(old, dest=dest, action=OldFlagName, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    """Парсер флагов сбора; новый CLI (python -m scraper) берёт из него умолчания."""
    ap = argparse.ArgumentParser(
        description="Без аргументов — меню. Собрать картинки страницы (--url); с --depth — "
                    "рекурсивно по ссылкам сайта. Команды: python -m scraper --help"
    )
    ap.add_argument("--url", help="URL страницы")
    ap.add_argument(
        "--db",
        default="",
        help=f"Файл SQLite (по умолчанию {config.db_path()}, "
             f"либо переменная окружения PHOTO_PARSER_DB)",
    )
    ap.add_argument(
        "--no-db",
        action="store_true",
        help="Не писать метаданные в SQLite (только файлы в raw_all)",
    )
    ap.add_argument(
        "--db-stats",
        action="store_true",
        help="Показать сводку по базе и выйти",
    )
    ap.add_argument(
        "--errors",
        action="store_true",
        help="Показать журнал ошибок (errors.log) и выйти",
    )
    ap.add_argument(
        "--menu",
        action="store_true",
        help="Интерактивное меню (также запускается, если нет других действий)",
    )
    ap.add_argument(
        "--set-clean-password",
        action="store_true",
        help="Задать/сменить пароль для --clean-all (хеш в .env)",
    )
    ap.add_argument(
        "--upgrade",
        action="store_true",
        help="Полное обновление одной командой: копия баз → git pull → библиотеки → браузер → "
             "миграции → модели → самопроверка (python main.py --upgrade --help — параметры). "
             "На новом компьютере — ./setup.sh",
    )
    ap.add_argument(
        "--doctor",
        action="store_true",
        help="Самопроверка: версии, Chromium, базы, модели, пробное фото "
             "(= python -m scraper doctor; --doctor --help — параметры)",
    )
    ap.add_argument(
        "--clean-all",
        action="store_true",
        help="Удалить обе SQLite, журналы и raw_all после ввода пароля из .env",
    )
    ap.add_argument(
        "--enrich-phash",
        action="store_true",
        help="Досчитать phash у скачанных картинок, где он ещё NULL, и выйти",
    )
    ap.add_argument(
        "--enrich-page-title",
        action="store_true",
        help="Дописать page_title пустым строкам с той же page_url и выйти",
    )
    ap.add_argument(
        "--link-duplicates",
        action="store_true",
        help="Связать картинки с одинаковым phash через duplicate_of и выйти",
    )
    ap.add_argument(
        "--db-batch-size",
        type=int,
        default=1,
        help="Сколько строк копить перед записью в БД (1 = сразу, устойчивее к обрыву)",
    )
    headed = ap.add_mutually_exclusive_group()
    headed.add_argument(
        "--headed",
        dest="headed",
        action="store_true",
        default=True,
        help="Показать окно браузера (по умолчанию)",
    )
    headed.add_argument(
        "--headless",
        dest="headed",
        action="store_false",
        help="Без GUI",
    )
    ap.add_argument(
        "--channel",
        default="chromium",
        help="chromium / chrome / chrome-beta / msedge",
    )
    ap.add_argument(
        "--user-data-dir",
        nargs="?",
        const="",
        default="",
        help="Профиль браузера (без значения = ~/.photo-parser/chrome-profile)",
    )
    ap.add_argument(
        "--no-profile",
        dest="no_user_data_dir",
        action="store_true",
        help="Одноразовый браузер: не сохранять логины и cookies",
    )
    add_old_name(ap, "--no-user-data-dir", "--no-profile", "no_user_data_dir", store_true=True)
    ap.add_argument(
        "--system-profile",
        action="store_true",
        help="Профиль повседневного Google Chrome (браузер должен быть закрыт)",
    )
    ap.add_argument(
        "--profile-directory",
        default="Default",
        help="Имя профиля внутри user-data-dir",
    )
    ap.add_argument("--cdp", default="", help="Подключиться к Chrome по CDP URL")
    ap.add_argument(
        "--pause-after-load",
        action="store_true",
        help="После загрузки первой страницы ждать Enter",
    )
    ap.add_argument(
        "--no-captcha-assist",
        dest="captcha_assist",
        action="store_false",
        help="Не ждать капчу и не открывать окно",
    )
    ap.add_argument(
        "--captcha-timeout",
        type=int,
        default=300,
        help="Секунд на ручную капчу (0 = без лимита)",
    )
    ap.add_argument(
        "--no-humanize",
        dest="humanize",
        action="store_false",
        help="Ровный скролл и мгновенные клики",
    )
    ap.add_argument("--no-scroll", action="store_true", help="Не скроллить страницу")
    ap.add_argument(
        "--no-reveal-tabs",
        action="store_true",
        help="Не кликать вкладки и слайдеры",
    )
    ap.add_argument("--settle-ms", type=int, default=5000)
    ap.add_argument("--scroll-passes", type=int, default=2)
    ap.add_argument("--idle-rounds", type=int, default=3)
    ap.add_argument("--max-scrolls", type=int, default=300)
    ap.add_argument("--max-scroll-seconds", dest="max_scroll_seconds", type=int, default=600)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument(
        "--log-known-links",
        dest="log_known_links",
        action="store_true",
        help="Печатать «ссылка уже в базе» (по умолчанию выключено)",
    )
    ap.add_argument("--quiet-ms", type=int, default=2500)
    # без постоянной паузы: ждём только по событиям (тишина сети, settle_ms — верхняя граница);
    # явный --wait-ms N — нижняя граница того же ожидания
    ap.add_argument("--wait-ms", type=int, default=0)
    ap.add_argument("--device-scale-factor", type=float, default=2.0)
    ap.add_argument("--slow-mo", type=int, default=0)
    ap.add_argument("--depth", dest="crawl_depth", type=int, default=None, metavar="N",
                    help="Глубина обхода по найденным ссылкам (0 — только сама страница; "
                         "ссылки, поставленные в очередь вами, разбираются всегда)")
    add_old_name(ap, "--crawl-depth", "--depth", "crawl_depth", type=int)
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--whole-site", dest="crawl_whole_site", action="store_true",
                    help="Весь сайт: без предела глубины, не уходить на чужие домены")
    add_old_name(ap, "--crawl-whole-site", "--whole-site", "crawl_whole_site", store_true=True)
    ap.add_argument(
        "--reset-domain",
        metavar="HOST",
        help="Сбросить очередь ссылок домена (status → NULL) и выйти, если нет --url",
    )
    ap.add_argument(
        "--reset-url",
        metavar="URL",
        help="Сбросить одну ссылку в очередь (status → NULL) и выйти, если нет --url",
    )
    ap.add_argument(
        "--parse-queue",
        action="store_true",
        help="Разобрать очередь (= python -m scraper run без URL): queue.txt подхватывается, "
             "ваши ссылки — всегда, найденные обходом — в пределах --depth. "
             "Настройки — из settings.json, как у обычного сбора",
    )
    ap.add_argument(
        "--import-queue",
        nargs="?",
        const="",
        default=None,
        metavar="FILE",
        help="Только добавить ссылки из txt в очередь (по умолчанию data/database/queue.txt). "
             "Один URL на строку, как block/urls.txt",
    )
    ap.add_argument(
        "--time-limit",
        type=int,
        default=None,
        metavar="SEC",
        dest="time_limit_seconds",
        help="Лимит секунд на весь прогон (по умолчанию без лимита)",
    )
    add_old_name(ap, "--time-limit-seconds", "--time-limit", "time_limit_seconds", type=int)
    ap.add_argument(
        "--dashboard",
        action="store_true",
        help="Только веб-дашборд (Ctrl+C — выход); с --url просто включает его явно",
    )
    ap.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Не поднимать веб-дашборд",
    )
    ap.add_argument(
        "--port",
        dest="dashboard_port",
        type=int,
        default=None,
        metavar="PORT",
        help=f"Порт дашборда (по умолчанию {config.DEFAULT_DASHBOARD_PORT} "
             "или PHOTO_PARSER_DASHBOARD_PORT)",
    )
    add_old_name(ap, "--dashboard-port", "--port", "dashboard_port", type=int)
    ap.add_argument(
        "--unattended",
        action="store_true",
        help="Автономный режим: никаких вопросов в терминале, капча откладывается",
    )
    ap.add_argument(
        "--max-attempts",
        type=int,
        default=DEFAULT_MAX_ATTEMPTS,
        help="После стольких падений страницы подряд она получает статус dead (3)",
    )
    ap.add_argument(
        "--min-image-side",
        type=int,
        default=32,
        help="Меньшая сторона картинки меньше этого (px) — иконка, не сохраняем (32)",
    )
    min_w, min_h = default_min_image_size()
    ap.add_argument(
        "--min-image-width",
        type=int,
        default=min_w,
        help=f"Фото уже стольких px не собираем и не храним; 0 — не проверять ({min_w})",
    )
    ap.add_argument(
        "--min-image-height",
        type=int,
        default=min_h,
        help=f"Фото ниже стольких px не собираем и не храним; 0 — не проверять ({min_h})",
    )
    ap.add_argument(
        "--max-image-mb",
        type=int,
        default=50,
        help="Тело картинки больше стольких МБ не сохраняем (50)",
    )
    ap.add_argument(
        "--min-free-disk-mb",
        type=int,
        default=500,
        help="Мягкая остановка, если на диске меньше стольких МБ (500; 0 = не проверять)",
    )
    ap.add_argument(
        "--page-deadline-seconds",
        type=int,
        default=None,
        help="Сторож: столько секунд на одну страницу, потом перезапуск браузера "
             "(по умолчанию — с запасом над лимитами скролла)",
    )
    ap.add_argument(
        "--ignore-robots",
        dest="respect_robots",
        action="store_false",
        help="Не учитывать robots.txt (по умолчанию найденные ссылки ему подчиняются)",
    )
    ap.add_argument(
        "--min-domain-delay",
        type=float,
        default=config.min_domain_delay_default(),
        help="Минимум секунд между запросами к одному домену (1.0; больше — если Crawl-delay)",
    )
    ap.add_argument(
        "--download-workers",
        type=int,
        default=8,
        help="Фоновых потоков загрузки картинок (8; 0 — без фона, всё через браузер)",
    )
    ap.add_argument(
        "--download-drain-seconds",
        type=int,
        default=0,
        help="Потолок ожидания докачки в конце прогона (0 — нет: ждём, пока есть движение; "
             "на фото и так до 30 с, 90 с без единой загрузки — выход)",
    )
    ap.add_argument(
        "--analysis",
        dest="analysis_mode",
        choices=("background", "manual", "idle"),
        default="background",
        help="Анализ лиц: background (по умолчанию) — отдельный фоновый процесс параллельно со "
             "сбором; manual — только командой analyze; idle — когда сбор не идёт (анализ сам ждёт конца сбора)",
    )
    ap.add_argument(
        "--video",
        dest="video_mode",
        choices=("ignore", "frames"),
        default="ignore",
        help="Видео: ignore (по умолчанию) — пропускать; frames — качать прямые файлы, "
             "анализ вынет кадры с лицами (дальше как обычные фото)",
    )
    ap.set_defaults(captcha_assist=True, humanize=True, log_known_links=False, respect_robots=True)
    return ap


def main() -> int:
    from parser.db import SchemaHistoryMismatch, SchemaTooNew

    if {"--upgrade", "--upgrade-finish"} & set(sys.argv[1:]):
        from parser.upgrade import main as upgrade_main

        return upgrade_main(sys.argv[1:])
    if "--doctor" in sys.argv[1:]:
        from parser.doctor import main as doctor_main

        return doctor_main([a for a in sys.argv[1:] if a != "--doctor"])
    try:
        return _main()
    except SchemaTooNew as exc:
        print(f"[!] {exc}\n    Код старее базы — обновите программу: python main.py --upgrade")
        return 1
    except SchemaHistoryMismatch as exc:
        print(f"[!] {exc}")
        return 1


def explicit_dests(ap: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    """Какие флаги заданы в командной строке явно (а не взяты по умолчанию): им settings.json не указ."""
    saved = {id(action): action.default for action in ap._actions}
    saved_defaults = dict(ap._defaults)
    try:
        for action in ap._actions:
            action.default = argparse.SUPPRESS
        ap._defaults.clear()
        given, _extra = ap.parse_known_args(argv)
    except SystemExit:
        return set()
    finally:
        for action in ap._actions:
            action.default = saved[id(action)]
        ap._defaults.update(saved_defaults)
    return set(vars(given))


def _stdin_is_terminal() -> bool:
    try:
        return bool(sys.stdin) and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.url and "://" not in args.url:
        args.url = "https://" + args.url.strip().lstrip("/")  # «iphones.ru» → https://iphones.ru
    load_dotenv()
    install_console()
    config.ensure_data_layout()
    activity_log("cli_start", "main", " ".join(sys.argv[1:]) or "меню")

    def want_dashboard() -> bool:
        if args.no_dashboard:
            return False
        if args.dashboard:
            return True
        return config.dashboard_enabled()

    def start_live_dashboard():
        if want_dashboard():
            return launch_dashboard(db_path=args.db or None, port=args.dashboard_port)
        return None

    has_action = bool(
        args.url
        or args.parse_queue
        or args.import_queue is not None
        or args.reset_domain
        or args.reset_url
        or args.db_stats
        or args.errors
        or args.set_clean_password
        or args.clean_all
        or args.enrich_phash
        or args.enrich_page_title
        or args.link_duplicates
        or args.menu
        or args.dashboard
    )
    dashboard_only = bool(
        args.dashboard
        and not args.url
        and not args.parse_queue
        and args.import_queue is None
        and not args.menu
        and not args.reset_domain
        and not args.reset_url
        and not args.db_stats
        and not args.errors
        and not args.set_clean_password
        and not args.clean_all
        and not args.enrich_phash
        and not args.enrich_page_title
        and not args.link_duplicates
    )
    from parser import upkeep

    if dashboard_only:
        handle = start_live_dashboard()
        # окружение под код; новый код — перезапуск, когда сбор и анализ не идут (D-077)
        if handle is not None:
            from parser.dashboard.server import current_handle, restart_in_place

            upkeep.start(restart=lambda reason: restart_in_place(current_handle() or handle, reason))
        else:
            upkeep.ensure_environment()
        wait_until_interrupt()
        return 0
    if args.menu or not has_action:
        if not _stdin_is_terminal():
            # служба, cron, nohup: меню ждало бы ввода, которого не будет (D-068)
            print("[!] Меню нужно терминалу, а его нет (stdin не TTY). Без терминала:\n"
                  "    python -m scraper run URL | watch   — сбор\n"
                  "    python -m scraper serve             — дашборд (и задачи кнопками в /control)\n"
                  "    python -m scraper service install   — служба systemd (Linux)", file=sys.stderr)
            return 2
        start_live_dashboard()
        # меню держит в процессе и сбор: на новый код — только сообщение в меню (D-077)
        upkeep.start(restart=None, notify=lambda _text: None, label="меню")
        return run_menu(
            db_path=args.db or None,
            print_db_stats=print_db_stats,
            run_capture=run_capture_awake,
            make_capture_args=lambda **kw: _capture_args_from(args, **kw),
        )

    if args.url or args.parse_queue:
        upkeep.ensure_environment()  # отстало от кода — докачка в фоне, сбор не ждёт (D-077)
    if args.set_clean_password:
        return 0 if run_set_clean_password() else 1
    if args.clean_all:
        return 0 if run_clean_all() else 1
    if args.errors:
        return dump_to_terminal()

    db = None
    images = None
    runs = None
    links = None
    if not args.no_db:
        db = initialize_database(args.db or None, verbose=True)
        images = ImageRepository(db)
        runs = RunRepository(db)
        links = LinkRepository(db)
        print(f"[*] БД: {db.path}")

    try:
        if args.db_stats:
            if images is None:
                ap.error("--db-stats несовместим с --no-db")
            print_db_stats(images, links)
            return 0
        if args.enrich_phash or args.enrich_page_title or args.link_duplicates:
            if images is None:
                ap.error("обогащение требует БД")
            if args.enrich_phash:
                enrich_phash(images)
            if args.enrich_page_title:
                fill_page_titles(images)
            if args.link_duplicates:
                link_phash_duplicates(images)
            return 0

        if args.reset_domain or args.reset_url:
            if links is None:
                ap.error("сброс очереди требует БД")
            if args.reset_domain:
                n = links.reset_links(domain=args.reset_domain)
                print(f"[+] Сброшено в очередь по домену {args.reset_domain}: {n}")
            if args.reset_url:
                n = links.reset_links(url=args.reset_url)
                print(f"[+] Сброшено в очередь: {args.reset_url} ({n})")
            if not args.url and not args.parse_queue and args.import_queue is None:
                return 0

        if args.import_queue is not None:
            if links is None:
                ap.error("--import-queue требует БД")
            print_import_result(
                import_queue(links, path=args.import_queue or None)
            )
            if not args.parse_queue and not args.url:
                return 0

        if args.parse_queue:
            if links is None:
                ap.error("--parse-queue требует БД")
            # то же, что python -m scraper run без URL (parser.queuefile.begin_queue_run)
            explicit = {"depth": args.crawl_depth, "time": args.time_limit_seconds,
                        "whole": args.crawl_whole_site}
            settings = load_settings()
            # явные флаги (--max-pages, --max-images, --headless, …) важнее settings.json
            given = explicit_dests(ap, sys.argv[1:]) - {"crawl_depth", "crawl_whole_site", "url"}
            kept = {dest: getattr(args, dest) for dest in given if hasattr(args, dest)}
            settings.apply_to_args(args)
            for dest, value in kept.items():
                setattr(args, dest, value)
            if "crawl_depth" in explicit_dests(ap, sys.argv[1:]) and not explicit["whole"]:
                args.crawl_whole_site = False  # явная глубина важнее «весь сайт» из настроек
            if explicit["time"] is not None:
                args.time_limit_seconds = explicit["time"]
            if explicit["whole"]:
                args.crawl_whole_site = args.same_domain_only = True
            if args.url:
                links.add_discovered([args.url], source_url=args.url, depth=0)
            begin_queue_run(args, links, explicit_depth=explicit["depth"], settings=settings)
            if not args.url:
                args.url = "очередь"
            if not args.no_db:
                start_live_dashboard()
            return run_capture_awake(args, images, runs, links)

        if not args.url:
            ap.error("нужен --url")
        # как у python -m scraper run URL: settings.json (пороги, robots, профиль, объём), явные флаги — важнее
        given = explicit_dests(ap, sys.argv[1:]) - {"url"}
        kept = {dest: getattr(args, dest) for dest in given if hasattr(args, dest)}
        load_settings().apply_to_args(args)
        for dest, value in kept.items():
            setattr(args, dest, value)
        if "crawl_depth" in given and "crawl_whole_site" not in given:
            args.crawl_whole_site = False  # явная глубина важнее «весь сайт» из настроек
        if getattr(args, "crawl_whole_site", False):
            args.same_domain_only = True
        if args.crawl_depth is None:
            args.crawl_depth = 0

        if args.crawl_depth > 0 and args.no_db:
            ap.error("--crawl-depth требует БД: таблица links хранит parsed/NULL")

        if not args.no_db:
            start_live_dashboard()
        return run_capture_awake(args, images, runs, links)
    finally:
        if db is not None:
            db.close()


# коды выхода сборщика (для скриптов и ночных прогонов)
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_BUSY = 3          # другой процесс уже собирает этот датасет
EXIT_INTERRUPTED = 4   # остановлено (Ctrl+C, SIGTERM, лимит времени, диск) — можно продолжить
EXIT_CRASHED = 5       # воркер: вкладка/браузер падали чаще лимита — координатор поднимет заново
EXIT_YIELDED = 6       # воркер: координатор сбавил число вкладок — эта уступила место (D-101)
EXIT_LIMIT = 7         # воркер: дошёл до --max-pages / --max-images — место не поднимать заново
# столько 5xx подряд на домене — уже признак перегрузки сайта, а не одной страницы
SERVER_ERROR_STREAK = 3


class _BrowserHolder:
    """Браузер прогона, который можно перезапустить после падения.

    ``browser_session`` — контекст-менеджер; держим его в ExitStack, чтобы закрыть
    мёртвую сессию и открыть новую посреди обхода.
    """

    # лимит перезапусков — за окно, а не на всю жизнь процесса: вкладка ночного сбора переживает
    # десятки зависших страниц и перезапусков общего браузера; раньше после 5-го за ночь она
    # выходила навсегда, и вкладок становилось меньше (D-101)
    RESTART_WINDOW_SECONDS = 15 * 60

    def __init__(self, factory, on_open=None, max_restarts: int = 5, before_close=None):
        self.factory = factory
        self.on_open = on_open
        # перед закрытием (выход, перезапуск): дописать cookies контекста в базу
        self.before_close = before_close
        self.max_restarts = max_restarts
        self.restarts = 0
        self._recent: list[float] = []
        self.page = None
        self._stack: Optional[ExitStack] = None
        # D-121: адрес страницы, которая сейчас открыта (домен ручного закрытия), и что делать с доменами,
        # ушедшими в конец очереди (main ставит SiteRepository.demote)
        self.current_url: Optional[str] = None
        self.on_demote = None
        self.manual_closes = 0
        self.last_manual: Optional[str] = None  # последний перезапуск — после ручного закрытия (вид) или None
        self._manual_recent: list[float] = []

    def open(self):
        stack = ExitStack()
        try:
            self.page = stack.enter_context(self.factory())
        except BaseException:
            stack.close()
            raise
        self._stack = stack
        if self.on_open is not None:
            self.on_open(self.page)
        return self.page

    def close(self) -> None:
        if self.page is not None and self.before_close is not None:
            try:
                self.before_close(self.page)
            except Exception as exc:  # noqa: BLE001 — упавший браузер: записать нечего
                report_exc("browser_before_close", "session", exc)
        stack, self._stack = self._stack, None
        self.page = None
        if stack is None:
            return
        try:
            stack.close()
        except Exception as exc:  # noqa: BLE001 — мёртвый браузер закрывается с ошибкой
            report_exc("browser_close", "session", exc)

    # ручные закрытия лимит перезапусков не тратят (вкладка открывается снова сколько угодно), но не чаще
    # этого за окно — защита от петли, если «закрытие» на деле сбой браузера
    MANUAL_REOPEN_LIMIT = 60

    def _manual_close(self, reason: BaseException) -> Optional[str]:
        """Вкладку / браузер закрыли руками (D-121): учесть; порог превышен — домены в конец очереди."""
        from parser import manual_close

        kind = manual_close.classify(self.page, reason)
        if kind is None:
            return None
        now = time.monotonic()
        self._manual_recent = [t for t in self._manual_recent if now - t < self.RESTART_WINDOW_SECONDS]
        if len(self._manual_recent) >= self.MANUAL_REOPEN_LIMIT:
            return None  # подозрительно часто — считаем сбоем, общий лимит
        self._manual_recent.append(now)
        self.manual_closes += 1
        domain = page_domain(self.current_url) if self.current_url else ""
        try:
            demote = manual_close.record(kind, [domain] if domain else [])
        except OSError as exc:
            report_exc("manual_close", domain or "session", exc)
            demote = []
        what = manual_close.KIND_TITLE[kind]
        print(f"[!] {what.capitalize()} сбора закрыли вручную — открываю заново"
              + (f" (страница {self.current_url})" if self.current_url else ""))
        activity_log("manual_close", domain or "session", f"kind={kind}", level="warn")
        if demote and self.on_demote is not None:
            try:
                self.on_demote(demote, kind)
            except Exception as exc:  # noqa: BLE001 — перенос в очереди не роняет сбор
                report_exc("manual_close_demote", ", ".join(demote)[:200], exc)
        return kind

    def restart(self, reason: BaseException) -> bool:
        """Закрыть упавшую сессию, добить остатки Chromium, открыть новую."""
        now = time.monotonic()
        self._recent = [t for t in self._recent if now - t < self.RESTART_WINDOW_SECONDS]
        self.last_manual = self._manual_close(reason)
        if self.last_manual is not None:
            self.close()
            kill_browser_processes()
            try:
                self.open()
            except Exception as exc:  # noqa: BLE001
                report_exc("browser_restart", "session", exc)
                return False
            return True
        if len(self._recent) >= self.max_restarts:
            report("browser_restart_limit", "session",
                   f"перезапусков за {self.RESTART_WINDOW_SECONDS // 60} мин: {len(self._recent)}, "
                   f"последний сбой: {reason}")
            return False
        self._recent.append(now)
        self.restarts += 1
        print(f"[!] Браузер упал ({reason}) — перезапуск {len(self._recent)}/{self.max_restarts} "
              f"за {self.RESTART_WINDOW_SECONDS // 60} мин")
        activity_log("browser_restart", "session", f"n={self.restarts} reason={reason}",
                     level="warn")
        self.close()
        kill_browser_processes()
        try:
            self.open()
        except Exception as exc:  # noqa: BLE001
            report_exc("browser_restart", "session", exc)
            return False
        return True


class CoordinatorGone(CrawlInterrupted):
    """Воркер остался без координатора (его убили): страница дособрана, выход."""

    stop_reason = "coordinator_gone"


def _tab_watchdog_fire(label: str) -> None:
    """Сторож страницы во вкладке общего браузера: закрыть свою зависшую вкладку.

    Браузер общий (не наш потомок) — убивать его нельзя, соседние вкладки работают. Вкладка
    закрывается через HTTP отладочного порта; висящий вызов Playwright падает «Target closed»,
    обход переподключается и повторяет страницу. Не вышло — гасим свой драйвер Playwright
    (тот же эффект для этого процесса, браузер цел).
    """
    from parser.manual_close import note_own_close
    from parser.shared_browser import close_current_tab_http

    note_own_close()  # вкладку закрывает сам сбор — не ручное закрытие (D-121)
    if close_current_tab_http():
        how = "закрыл зависшую вкладку"
    else:
        from parser.watchdog import kill_own_driver

        how = f"остановил свой драйвер Playwright ({kill_own_driver()})"
    print(f"\n[!] Сторож: страница не уложилась в дедлайн — {how} ({label})")
    activity_log("watchdog_fire", label, how, level="error")


def _site_backoff_seconds(outcome, consecutive: int, captcha_hits: int,
                          quarantine_minutes: Optional[float] = None) -> float:
    """Пауза домена: Retry-After, иначе экспонента (капча — карантин, D-086)."""
    if outcome.retry_after:
        return float(outcome.retry_after)
    if isinstance(outcome, CaptchaBlocked):
        if not getattr(outcome, "strong", True):
            # виджет капчи на одной странице, а не заглушка на весь сайт — коротко
            return min(24 * 3600.0, 60.0 * (2 ** max(0, captcha_hits)))
        # заглушка антибота — про весь домен: карантин captcha_quarantine_minutes (по умолчанию час);
        # снова капча без единой удачной страницы между ними — вдвое дольше, до суток
        from parser.captcha.quarantine import quarantine_seconds

        return quarantine_seconds(quarantine_minutes, consecutive)
    return min(6 * 3600.0, 300.0 * (2 ** max(0, consecutive)))


def _page_deadline(args) -> float:
    """Дедлайн сторожа на страницу: с запасом над всеми лимитами скролла."""
    explicit = getattr(args, "page_deadline_seconds", None)
    if explicit:
        return float(explicit)
    scroll = max(0, int(getattr(args, "max_scroll_seconds", 600) or 600))
    passes = max(1, int(getattr(args, "scroll_passes", 2) or 1))
    return float(min(4 * 3600, 600 + passes * (scroll + 120)))


# перегрузка сети (tabs_pace.congestion): переход и load до 180 с, networkidle до 30 с — сторож страницы
# ждёт на столько же дольше (×3 → +300 с), иначе снимет страницу, которую браузер ещё честно грузит
CONGESTION_EXTRA_SECONDS_PER_FACTOR = 150.0


def _congestion_extra_seconds() -> float:
    try:
        factor = float(tabs_pace.congestion().get("timeout_factor") or 1.0)
    except Exception:  # noqa: BLE001 — файл темпа занят/битый: без запаса
        return 0.0
    factor = max(1.0, min(tabs_pace.MAX_TIMEOUT_FACTOR, factor))
    return (factor - 1.0) * CONGESTION_EXTRA_SECONDS_PER_FACTOR


# строка running, чей pid жив, но не держит замка сбора и давно не отмечалась, — оборвана (pid занят
# другим процессом после SIGKILL/перезагрузки); свежие не трогаем: сбор мог только что начаться
REUSED_PID_QUIET_SECONDS = 30 * 60


def _reused_run_pids(runs) -> set[int]:
    """Pid строк ``running`` этого компьютера: процесс жив, но замков сбора не держит и heartbeat старый."""
    import socket

    from parser.locks import live_lock_pids

    try:
        rows = runs.db.query_all("SELECT pid, host, heartbeat_at FROM runs WHERE status = 'running'")
        holders = live_lock_pids()
    except Exception:  # noqa: BLE001 — сверка — не повод не начинать сбор
        return set()
    host, now = socket.gethostname(), time.time()
    out: set[int] = set()
    for row in rows:
        pid, beat = row["pid"], row["heartbeat_at"]
        if not pid or int(pid) == os.getpid() or int(pid) in holders or beat is None:
            continue
        if row["host"] and row["host"] != host:
            continue
        if now - float(beat) >= REUSED_PID_QUIET_SECONDS:
            out.add(int(pid))
    return out


def run_capture_awake(args, images, runs, links) -> int:
    """``python main.py --url/--parse-queue`` и меню: на время сбора компьютер не засыпает (D-087), как у
    ``python -m scraper run`` (там запрет ставит scraper.cli)."""
    from parser.keepawake import keep_awake

    with keep_awake():
        return run_capture(args, images, runs, links)


def run_capture(args, images, runs, links) -> int:
    """Прогон сбора. Повторный запуск на той же БД продолжает очередь.

    Отказоустойчивость: один сборщик на датасет (flock), сверка прогонов и аренд
    после kill -9, SIGTERM = мягкая остановка, перезапуск упавшего браузера,
    сторож страницы, проверка места на диске.
    """
    from parser.interactive import set_unattended, unattended

    was_unattended = unattended()
    if getattr(args, "unattended", False):
        set_unattended(True)
    try:
        if unattended():
            # ночной режим: никаких input() — капча откладывается, а не ждёт человека
            args.pause_after_load = False
        return _run_capture_with_lock(args, images, runs, links)
    finally:
        # меню вызывает сбор в том же процессе: после прогона вопросы снова можно задавать
        set_unattended(was_unattended)


def _run_capture_with_lock(args, images, runs, links) -> int:
    slot = getattr(args, "worker_slot", None)
    # воркер N держит свой слот; главный lock держит родитель (python -m scraper run --workers)
    lock_path = config.collector_lock_path() if slot is None else (
        f"{config.collector_lock_path()}.w{int(slot)}"
    )
    # страховочный срок после сигнала, если обход так и не вышел, — с запасом над сторожем страницы
    # запас — с учётом перегрузки сети (×3 → +300 с): страница, которую ещё грузят, успеет сохраниться
    safety = (_page_deadline(args) + STOP_FALLBACK_SECONDS
              + (tabs_pace.MAX_TIMEOUT_FACTOR - 1.0) * CONGESTION_EXTRA_SECONDS_PER_FACTOR)
    if getattr(args, "lock_held", False):
        # автосбор (scraper watch) держит блокировку всю сессию и сам запустил фоновый анализ
        with graceful_signals(safety_seconds=safety):
            return _run_capture_locked(args, images, runs, links)
    try:
        if slot is None:
            from parser.locks import acquire_collector

            # другой сбор уже идёт — этот параллельно, со своим замком и браузером (D-082)
            lock = acquire_collector("collector")
        else:
            lock = ProcessLock(lock_path, purpose=f"worker {slot}").acquire()
    except LockBusy as busy:
        holder = busy.holder
        print(
            f"[!] Сбор этого датасета уже идёт: pid={holder.get('pid')} "
            f"({holder.get('host', '?')}). Второй экземпляр не запускаю."
        )
        activity_log("collector_busy", config.collector_lock_path(), str(holder), level="warn")
        return EXIT_BUSY
    if slot is None:
        # анализ — своим процессом: сбор его не ждёт; idle — сам ждёт конца сбора; manual — не запускаем
        from parser.cli import start_collect_analysis

        start_collect_analysis(getattr(args, "analysis_mode", "background"))
    forced = False
    try:
        with graceful_signals(safety_seconds=safety):
            return _run_capture_locked(args, images, runs, links)
    except KeyboardInterrupt:
        forced = True  # Ctrl+C / второй сигнал — принудительная остановка
        raise
    finally:
        lock.release()
        if forced and slot is None:
            # принудительно остановили сбор — и фоновый анализ, если другие сборы его не кормят
            from parser.analysis_background import stop_background_analysis

            stop_background_analysis(reason="сбор остановлен принудительно")
        else:
            _say_background_analysis()


def _say_background_analysis() -> None:
    """Конец сбора: анализ новых фото идёт сам (отдельный процесс) — сказать, где смотреть."""
    try:
        from parser.analysis_background import analysis_log_path, follow_lock_path
        from parser.locks import locked_holder_pid

        pid = locked_holder_pid(follow_lock_path())
    except Exception:  # noqa: BLE001 — подсказка не роняет сбор
        return
    if pid:
        print(f"[*] Анализ новых фото идёт сам, отдельным процессом (pid {pid}): последний проход — и он "
              f"закончит; лица — в «Разметке» (Лица, База фото), журнал: {analysis_log_path()}. "
              "Остановить сейчас: python -m scraper analysis stop")


def _run_capture_locked(args, images, runs, links) -> int:
    policy = load_policy()
    if (
        policy.blocklist.domains
        or policy.blocklist.urls
        or policy.blocklist.patterns
    ):
        print(
            f"[*] Запреты: доменов {len(policy.blocklist.domains)}, "
            f"ссылок {len(policy.blocklist.urls)}, "
            f"шаблонов {len(policy.blocklist.patterns)}; "
            f"allow_blocked_domains={policy.allow_blocked_domains}, "
            f"allow_blocked_urls={policy.allow_blocked_urls}, "
            f"allow_blocked_patterns={policy.allow_blocked_patterns}"
        )

    channel = args.channel
    user_data_dir, channel = resolve_launch_profile(
        user_data_dir=getattr(args, "user_data_dir", ""),
        system_profile=bool(getattr(args, "system_profile", False)),
        no_user_data_dir=bool(getattr(args, "no_user_data_dir", False)),
        channel=channel,
    )

    from parser.watch import stop_check, stop_requested

    run_started_at = float(getattr(args, "stop_since", None) or time.time())
    # бесконечный парсинг (parser/monitor.py) останавливается своей кнопкой, а не общим scraper stop
    _stop_file = getattr(args, "stop_override", None) or stop_check(run_started_at)

    def check_stop_request() -> None:
        from parser.outcomes import stop_pending
        from parser.watch import StopFileRequested

        if stop_pending():  # SIGTERM/SIGHUP: между страницами, браузер свободен (D-079)
            raise StopFileRequested("остановка по сигналу")
        _stop_file()
    crawl_depth = int(getattr(args, "crawl_depth", 0) or 0)
    max_pages = getattr(args, "max_pages", 200)
    time_limit = getattr(args, "time_limit_seconds", None)
    queue_only = bool(getattr(args, "queue_only", False))
    same_domain_only = bool(
        getattr(args, "crawl_whole_site", False) or getattr(args, "same_domain_only", False)
    )
    if getattr(args, "crawl_whole_site", False) and crawl_depth == 0:
        crawl_depth = UNLIMITED_DEPTH
    max_attempts = int(getattr(args, "max_attempts", None) or DEFAULT_MAX_ATTEMPTS)
    min_free_mb = int(getattr(args, "min_free_disk_mb", None) or 0)
    owner = owner_id()

    worker_mode = getattr(args, "worker_slot", None) is not None
    # --only-given: только ссылки этой пачки (ваши и найденные от них), прежний хвост очереди ждёт
    batch_id = getattr(args, "batch_id", None)
    # страниц одного сайта одновременно (воркеры); после 429/капчи с начала прогона — 1
    per_site = max(1, min(MAX_PER_SITE, int(getattr(args, "per_site", None) or 1)))
    # --- сверка после прошлого обрыва (kill -9, сбой питания) -----------------
    if runs is not None:
        stale = runs.reconcile_stale(reused_pids=_reused_run_pids(runs))
        if stale:
            print(f"[*] Прогоны без владельца помечены interrupted: {stale}")
    if links is not None:
        reclaimed = links.reclaim_stale(owner)
        if reclaimed:
            print(f"[*] Вернул в очередь брошенные страницы (parsing после обрыва): {reclaimed}")
            activity_log("queue_reclaim", "links", f"count={reclaimed}", level="ok")
        # алгоритм разбора новее, чем у разобранных страниц (обновление кода): ещё раз теми же ссылками
        from parser.algo_version import requeue_after_algo_change

        again = requeue_after_algo_change(links.db)
        if again:
            print(f"[*] Алгоритм разбора обновился — разобранные страницы ещё раз в очереди: {again} "
                  "(уже скачанные фото второй раз не пишутся)")

    if queue_only and links is not None and not links.iter_queue():
        print("[*] очередь пуста: нет неспарсенных ссылок")
        activity_log("parse_queue", "links", "empty")
        return EXIT_OK
    if getattr(args, "resume", False) and not worker_mode and links is not None:
        # разбор очереди: нечего делать сейчас — без прогона и без браузера
        from parser.queuefile import due_count

        allowed = links.seed_domains(batch_id) if same_domain_only else None
        if not due_count(links, crawl_depth, allowed_domains=allowed, batch_id=batch_id):
            print("[*] очередь пуста: разбирать сейчас нечего")
            activity_log("resume", "links", "empty")
            return EXIT_OK

    # номер прогона — атомарно: воркеры стартуют одновременно
    run_no = runs.allocate() if runs is not None else next_run_number(runs=runs)
    # окна сбора не всплывают поверх других программ (D-087); при капче — только с настройкой
    from parser.captcha.assist import set_raise_window

    set_raise_window(bool(getattr(args, "captcha_bring_to_front", False)))
    store = ImageStore(
        run_no=run_no,
        images=images,
        batch_size=args.db_batch_size,
        min_side=int(getattr(args, "min_image_side", None) or 2),
        max_bytes=int(getattr(args, "max_image_mb", None) or 50) * 1024 * 1024,
        min_width=_min_image(args, "min_image_width", 0),
        min_height=_min_image(args, "min_image_height", 1),
    )
    if runs is not None:
        runs.start(
            run_no,
            url=args.url,
            all_dir=store.all_dir,
            parser_version=config.PARSER_VERSION,
            started_at=store.started_at,
            config_json=_config_snapshot(args),
        )
    capture = NetworkImageCapture(store, page_url=args.url)
    activity_log(
        "capture_start",
        args.url,
        f"run_id={run_no} depth={crawl_depth} pages={max_pages} "
        f"same_domain={same_domain_only} queue_only={queue_only}",
    )
    started = time.monotonic()
    blocked_attempts = (
        BlockedAttemptRepository(images.db) if images is not None else None
    )
    sites = SiteRepository(images.db) if images is not None else None
    respect_robots = getattr(args, "respect_robots", True) is not False
    robots = RobotsPolicy(sites, enabled=respect_robots)
    page_min_delay = float(
        getattr(args, "min_domain_delay", None)
        if getattr(args, "min_domain_delay", None) is not None
        else config.min_domain_delay_default()
    )
    throttle = DomainThrottle(
        min_delay=page_min_delay,
        # человеческий темп: после страницы сайта случайные 6…15 с «чтения» до следующей его страницы (D-083);
        # от конца прошлой страницы — при чередовании сайтов обычно уже прошли
        human_gap=config.human_page_gap(page_min_delay,
                                        fast=getattr(args, "humanize", True) is False),
        sites=sites,
        crawl_delay=robots.crawl_delay if respect_robots else None,
        # начала загрузок страниц домена — общие на всех воркеров (sites.last_page_at)
        shared_pace=True,
        log=print,
    )
    downloader = None
    if images is not None and int(getattr(args, "download_workers", 8) or 0) > 0:
        download_repo = DownloadRepository(images.db)
        released = download_repo.release_stale(owner)
        if released:
            print(f"[*] Вернул в очередь недокачанные загрузки: {released}")
        from parser.network_capture import requeue_lost_bodies

        # фото, чьё тело прежний перехват не прочитал (failed навсегда), — фоновому загрузчику (разово)
        requeued = requeue_lost_bodies(download_repo)
        if requeued:
            print(f"[*] Фото с непрочитанным телом из прошлых прогонов — в очередь загрузок: {requeued}")
        downloader = HttpDownloader(
            store,
            download_repo,
            # картинки — обычно CDN: смелее, чем к страницам; 429/503/таймауты всё
            # равно вдвое режут параллелизм и удваивают паузу (AIMD)
            DomainThrottle(
                min_delay=float(getattr(args, "download_min_delay", None) or 0.1),
                start_concurrency=4,
                max_concurrency=16,
                grow_every=10,
                sites=None,
                crawl_delay=robots.crawl_delay if respect_robots else None,
            ),
            owner=owner,
            workers=int(getattr(args, "download_workers", 8) or 8),
            # попытки загрузок — свои (DOWNLOAD_MAX_ATTEMPTS = 10 за ~сутки), не страничные max_attempts
        )
    page_kwargs = dict(
        scroll=not args.no_scroll,
        scroll_passes=args.scroll_passes,
        settle_ms=args.settle_ms,
        wait_ms=args.wait_ms,
        quiet_ms=args.quiet_ms,
        timeout_ms=45000,
        idle_rounds=args.idle_rounds,
        max_scrolls=args.max_scrolls,
        max_seconds=args.max_scroll_seconds,
        max_images=args.max_images,
        reveal_tabs=not args.no_reveal_tabs,
        captcha_assist=getattr(args, "captcha_assist", True) is not False,
        captcha_timeout=getattr(args, "captcha_timeout", 300),
        headed=args.headed,
        humanize=getattr(args, "humanize", True) is not False,
        downloader=downloader,
        video_mode=getattr(args, "video_mode", None) or "ignore",
        # докачка в браузере: бюджет на страницу (остаток — фоновому загрузчику), 0 — без лимита
        in_page_budget_s=(30 if getattr(args, "in_page_budget_s", None) is None
                          else int(args.in_page_budget_s) or None),
    )

    def install_popups(page) -> None:
        ctx = getattr(page, "context", None)
        if links is None or ctx is None:
            return

        def record_popup(url: str, source_url: str) -> None:
            if links.mark_popup_closed(url, source_url=source_url or url):
                print(f"[*] popup в links: {url}")

        set_popup_recorder(ctx, record_popup)

    # бесконечный парсинг: вкладка сайта живёт между опросами (parser/monitor.py: SharedTab)
    holder = getattr(args, "shared_tab", None) or _BrowserHolder(
        lambda: browser_session(
            headed=args.headed,
            slow_mo=args.slow_mo,
            device_scale_factor=args.device_scale_factor,
            channel=channel,
            user_data_dir=user_data_dir,
            profile_directory=args.profile_directory,
            cdp_url=args.cdp,
            cdp_file=getattr(args, "cdp_file", "") or "",
        ),
        on_open=install_popups,
    )
    if getattr(args, "shared_tab", None) is not None:
        holder.on_open = install_popups
    shared_tabs = bool(getattr(args, "cdp_file", ""))
    # cookies сайтов — в базе, как у настоящего Chrome (parser.cookie_jar): свой браузер грузит их на
    # старте и пишет раз в минуту и при выходе; вкладки общего браузера — нет (это делает его хозяин)
    cookies = None
    if (images is not None and not shared_tabs and not getattr(args, "cdp", None)
            and getattr(args, "shared_tab", None) is None):
        from parser.cookie_jar import open_jar

        cookies = open_jar(images.db.path, log=print)

        def open_with_cookies(page) -> None:
            install_popups(page)
            if getattr(page, "context", None) is not None:
                cookies.load(page.context)

        def save_cookies(page) -> None:
            if getattr(page, "context", None) is not None:
                cookies.save(page.context)

        holder.on_open = open_with_cookies
        holder.before_close = save_cookies
    # вкладка общего браузера (D-079): браузер не наш потомок — сторож закрывает только свою вкладку
    watchdog = PageWatchdog(_page_deadline(args), on_fire=_tab_watchdog_fire if shared_tabs else None)
    # воркер: координатор умер (kill -9) — дособрать страницу и выйти, а не работать без хозяина
    coordinator_pid = os.getppid() if worker_mode else None

    def coordinator_gone() -> bool:
        return coordinator_pid is not None and os.getppid() != coordinator_pid

    def stop_or_orphan() -> None:
        check_stop_request()  # scraper stop: StopFileRequested
        if coordinator_gone():
            raise CoordinatorGone("координатор воркеров завершился — дособрал страницу и выхожу")

    # вкладка/окно координатора: скорость загрузки — в журнал сбора, ссылки — только в свою очередь
    # из разрешённого числа вкладок (D-101); без файла разрешения (подбор выключен) — как раньше
    pace_slot = int(args.worker_slot) if worker_mode else None

    def yield_turn() -> bool:
        allowed = tabs_pace.over_limit(pace_slot)
        if allowed is None:
            return False
        if tabs_pace.moving(pace_slot):  # D-126: в её браузере слишком много вкладок — координатор поднимет в другом
            print(f"[*] Вкладка {pace_slot + 1}: переезжаю в другой браузер (в этом стало тесно)", flush=True)
            return True
        print(f"[*] Вкладка {pace_slot + 1}: сейчас работают {allowed} вкладок (подбор по скорости загрузки) "
              "— уступаю место; при разгоне координатор поднимет её снова", flush=True)
        return True

    # параметры на ходу (D-103): файл ``<замок>.live.json`` своего сбора — перед каждой страницей;
    # бесконечный парсинг (stop_override) — отдельная история, общий файл сбора его не трогает
    defaults = build_parser()
    tuner = live_tune.RunTuner(
        None if getattr(args, "stop_override", None) else live_tune.LiveReader(),
        page_kwargs=page_kwargs, throttle=throttle, per_site=per_site, max_pages=max_pages,
        max_images=int(args.max_images or 0), depth=crawl_depth, whole_site=same_domain_only,
        time_limit=time_limit, run_started_at=run_started_at, started=started,
        page_defaults={"settle_ms": defaults.get_default("settle_ms"), "wait_ms": defaults.get_default("wait_ms"),
                       "quiet_ms": defaults.get_default("quiet_ms"),
                       "scroll_passes": defaults.get_default("scroll_passes")},
        log=lambda line: print(line, flush=True),
    )
    page_seconds: list[float] = []
    browser_memory_mb: list[float] = []
    crawl_stats = None
    # своя статистика страниц: обход, прерванный исключением, свою не возвращает (было pages=0)
    pages_done = [0]
    verdicts: Counter = Counter()
    status = "finished"
    stop_reason: Optional[str] = None
    exit_code = EXIT_OK
    pending_exc: Optional[BaseException] = None

    def current_deadline() -> float:
        """Сторож и аренда — по нынешним лимитам прокрутки (их меняют на ходу, D-103) и с запасом на
        перегрузку сети (тайм-ауты загрузки × ``timeout_factor``)."""
        return _page_deadline(SimpleNamespace(
            page_deadline_seconds=getattr(args, "page_deadline_seconds", None),
            max_scroll_seconds=page_kwargs.get("max_seconds"),
            scroll_passes=page_kwargs.get("scroll_passes"))) + _congestion_extra_seconds()

    run_saved = [False]

    def last_resort_save() -> None:
        """Аварийный выход по сигналу (обход не вышел вовремя): строка прогона не остаётся running."""
        if runs is None or run_saved[0]:
            return
        try:
            store.flush()
        except Exception:  # noqa: BLE001
            pass
        stats = crawl_stats or _fallback_crawl_stats(pages_done[0], verdicts)
        runs.finish(run_no, saved=len(store.saved), skipped_duplicates=store.skipped_duplicates,
                    skipped_empty=store.skipped_empty, capture_errors=capture.errors, status="interrupted",
                    stop_reason="stop_timeout",
                    stats_json=_run_stats_json(store, stats, holder, time.monotonic() - started,
                                               downloader=downloader, throttle=throttle,
                                               page_seconds=page_seconds, browser_memory_mb=browser_memory_mb))
        run_saved[0] = True

    add_saver(last_resort_save)
    crawl_started()
    try:
        holder.open()
        watchdog.start()
        if downloader is not None:
            downloader.start()

        def check_disk() -> None:
            if not min_free_mb:
                return
            try:
                free = shutil.disk_usage(store.all_dir).free // (1024 * 1024)
            except OSError:
                return
            if free < min_free_mb:
                raise DiskLow(f"свободно {free} МБ < {min_free_mb} МБ на {store.all_dir}")

        def visit(url: str, depth: int, is_first: bool, record_hrefs=None):
            if tuner.timed_out():
                raise TimeLimitReached("лимит времени прогона исчерпан")
            check_disk()
            capture.page_url = url
            holder.current_url = url  # D-121: домен страницы, если вкладку закроют руками
            # глубина обхода: «1/3» — ссылка первого уровня из трёх; «весь сайт» — без предела глубины
            # (внутри это 1 000 000 — UNLIMITED_DEPTH, человеку число ни к чему)
            level = (f"глубина {depth}, весь сайт" if tuner.depth >= UNLIMITED_DEPTH
                     else f"глубина {depth}/{tuner.depth}")
            print(f"[*] Страница ({level}): {url}")

            def remember(next_page) -> None:
                holder.page = next_page

            domain = throttle.acquire(url)
            paused = sites.paused_for(domain) if sites is not None else 0.0
            if paused > 0:
                # пока ждали очереди к домену, сосед поймал 429/капчу: не открываем
                throttle.release(domain, ok=False, opened=False)
                raise DomainPaused(domain, paused)
            if links is not None:
                # учёт доменов для коллег (Excel/domains.xlsx): домен страницы в работе — в файл сразу
                from parser import domains_file

                try:
                    domains_file.sync(links.db, log=print)
                except Exception as exc:  # noqa: BLE001 — учёт не останавливает сбор
                    print(f"[!] domains.xlsx: сверка не удалась: {type(exc).__name__}: {exc}")
            page_started = time.monotonic()
            saved_before = len(store.saved)
            # D-128: уже сохранённые адреса (тело не читали) и похожие фото сайта — для итога страницы
            known_before = int(getattr(store, "skipped_known_urls", 0) or 0)
            near_before = int(getattr(store, "skipped_near_duplicates", 0) or 0)
            succeeded = False
            throttled = False
            verdict_page = False
            tabs_pace.current = tabs_pace.PageTiming()  # не записать прошлую страницу второй раз
            # прокрутку могли поменять на ходу (D-103): сторож — с запасом над нынешними лимитами
            watchdog.arm(url, current_deadline())
            try:
                page = _run_capture_on_page(
                    holder.page,
                    url,
                    store,
                    capture,
                    pause_after_load=bool(is_first and args.pause_after_load),
                    attach=True,
                    new_tab=not is_first or holder.restarts > 0,
                    on_page=remember,
                    on_hrefs=record_hrefs,
                    **page_kwargs,
                )
                succeeded = True
            except PageOutcome as outcome:
                throttled = isinstance(outcome, CaptchaBlocked) or bool(
                    getattr(outcome, "throttled", False)
                )
                verdict_page = True  # 4xx/5xx/капча — ответ сайта, а не скорость загрузки
                verdicts[outcome.link_status] += 1
                raise
            finally:
                watchdog.disarm()
                throttle.release(domain, ok=succeeded, throttled=throttled)
                page_seconds.append(time.monotonic() - page_started)
                if pace_slot is not None and not verdict_page:
                    tabs_pace.record_page(pace_slot, domain)
                # одна итоговая строка на страницу: этапы, новые фото, что делает фон (F16)
                _page_summary(url, page_seconds[-1], len(store.saved) - saved_before, downloader,
                              ok=succeeded,
                              known=int(getattr(store, "skipped_known_urls", 0) or 0) - known_before,
                              near=int(getattr(store, "skipped_near_duplicates", 0) or 0) - near_before)
                if len(page_seconds) % 10 == 1:
                    rss = browser_rss_mb()
                    if rss:
                        browser_memory_mb.append(rss)
            holder.page = page
            # сбор ссылок из DOM тоже под сторожем: зависшая вкладка не держит воркер вечно
            watchdog.arm(url, current_deadline())
            try:
                hrefs = HrefList(collect_site_links(page))
            finally:
                watchdog.disarm()
            try:
                final = page.url
            except Exception:  # noqa: BLE001
                final = None
            if final and final.startswith(("http://", "https://")):
                hrefs.final_url = final
            print(f"[*] Ссылок в DOM: {len(hrefs)}")
            if sites is not None:
                sites.record_ok(page_domain(url))
            if runs is not None:
                runs.heartbeat(run_no)
            pages_done[0] += 1  # для статистики прерванного прогона (обход не вернул свою)
            if cookies is not None and getattr(holder.page, "context", None) is not None:
                cookies.maybe_save(holder.page.context)  # раз в минуту
            return hrefs

        def on_demote(domains: list[str], kind: str) -> None:
            """D-121: больше 3 ручных закрытий за 10 минут — домены со всеми ссылками в конец очереди."""
            from parser import manual_close

            if sites is None:
                return
            done = sites.demote(domains, manual_close.DEMOTE_SECONDS,
                                reason=f"закрывали {manual_close.KIND_TITLE.get(kind, kind)} вручную "
                                       f"больше {manual_close.THRESHOLD} раз за {manual_close.WINDOW_SECONDS // 60} мин")
            if done:
                print(f"[*] В конец очереди (закрывали {manual_close.KIND_TITLE.get(kind, kind)} вручную): "
                      f"{', '.join(done[:10])}{' …' if len(done) > 10 else ''} — сначала другие сайты")

        if hasattr(holder, "on_demote"):
            holder.on_demote = on_demote

        def on_outcome(url: str, outcome) -> None:
            """Пауза домена: 429/503 и капча — сразу; прочие 5xx — только серией.

            Одиночный 500 на одной странице — проблема страницы (она сама повторится
            позже), а не перегрузка сайта: из-за него весь домен не ждёт.
            """
            if sites is None:
                return
            domain = page_domain(url)
            if isinstance(outcome, AccessRestricted):
                # не пускает с IP сервера (D-120): метка домена и пауза на неделю, остальные сайты — дальше
                sites.mark_ip_blocked(domain, ACCESS_RETRY_SECONDS, reason=outcome.detail)
                print(f"[*] Домен {domain}: {outcome.detail}. Его ссылки сохранены и ждут; попробую снова через "
                      f"{ACCESS_RETRY_SECONDS // 86400} дн. (раньше — «Управление → Карантин → Попробовать снова»)")
                return
            throttled = isinstance(outcome, CaptchaBlocked) or getattr(outcome, "throttled", False)
            if not throttled:
                if (outcome.http_status or 0) < 500:
                    return
                if sites.record_error(domain) < SERVER_ERROR_STREAK:
                    return
            consecutive, captchas = sites.counters(domain)
            seconds = _site_backoff_seconds(outcome, consecutive, captchas,
                                            getattr(args, "captcha_quarantine_minutes", None))
            sites.backoff(domain, seconds, reason=outcome.detail,
                          captcha=isinstance(outcome, CaptchaBlocked))
            if isinstance(outcome, CaptchaBlocked) and getattr(outcome, "strong", True):
                print(f"[*] Домен {domain} — в карантин на {int(seconds) // 60} мин после капчи; остальные "
                      f"сайты собираются дальше. Продолжить раньше — «Управление → Карантин»")
            else:
                print(f"[*] Домен {domain} на паузе {int(seconds)} с ({outcome.detail})")
            if throttled:
                # сайт просит помедленнее: до конца прогона — одна страница за раз (все воркеры)
                sites.mark_solo(domain)
                if per_site > 1:
                    print(f"[*] Домен {domain}: до конца прогона одна страница за раз")

        if links is None:
            if queue_only:
                print("[!] --parse-queue требует БД")
                return EXIT_FAILED
            hit = policy.evaluate(args.url)
            notify_blocked(
                args.url, hit, attempts=blocked_attempts, run_id=run_no
            )
            if hit.skip:
                print("[*] Стартовый URL в запрете — страница не открывалась")
            else:
                visit(args.url, 0, True)
        else:
            # разбор очереди без пачки: queue.txt, дописанный во время сбора, — в этот же сбор (D-102)
            follow_queue = (QueueFileFollower(links) if getattr(args, "resume", False) and batch_id is None
                            and not queue_only else None)
            stopper = PageStop()
            with stopper:
                crawl_stats = crawl_site(
                    args.url,
                    visit=visit,
                    links=links,
                    crawl_depth=crawl_depth,
                    max_pages=max_pages,
                    same_domain_only=same_domain_only,
                    time_limit_seconds=time_limit,
                    block_policy=policy,
                    blocked_attempts=blocked_attempts,
                    run_id=run_no,
                    queue_only=queue_only,
                    abort_requested=lambda: stopper.requested,
                    confirm_abort=stopper.ask,
                    log_known_links=(
                        True if getattr(args, "log_known_links", False) else None
                    ),
                    stop=lambda: bool(
                        stop_or_orphan()
                        or (tuner.max_images and len(store.saved) >= tuner.max_images)
                        or tuner.timed_out()
                    ),
                    owner=owner,
                    # аренда — по нынешним лимитам прокрутки: изменили на ходу — страница не «бесхозная»
                    lease_seconds=lambda: current_deadline() + 300,
                    max_attempts=max_attempts,
                    on_browser_crash=holder.restart,
                    on_outcome=on_outcome,
                    resume=bool(getattr(args, "resume", False)),
                    robots=robots.disallow_reason if respect_robots else None,
                    worker_mode=worker_mode,
                    per_site=per_site,
                    solo_since=run_started_at,
                    batch_id=batch_id,
                    yield_turn=yield_turn if worker_mode else None,
                    follow_queue=follow_queue,
                    tune=tuner.refresh,
                )
        # обход вышел: жёсткий срок после сигнала отсчитывается отсюда, а не от сигнала
        crawl_finished()
        # страницы разобраны: браузер больше не нужен (загрузки идут по HTTP) — окно / вкладка
        # закрываются сейчас, а не после докачки
        watchdog.stop()
        holder.close()
        yielded = bool(worker_mode and crawl_stats is not None and crawl_stats.yielded)
        if downloader is not None and yielded:
            # уступившая вкладка не докачивает общую очередь (она общая для всех вкладок и сборов,
            # иначе место висит минутами): незаконченное докачают остальные
            downloader.stop()
        elif downloader is not None:
            cap = float(getattr(args, "download_drain_seconds", None) or 0) or None
            left = downloader.repo.remaining(retry_within=60.0,
                                             exclude_domains=sorted(downloader.dead_domains))
            if left:
                print(f"[*] Страницы разобраны, докачиваю фоновую очередь: {left} "
                      f"(до {int(downloader.per_item_seconds)} с на фото, "
                      f"{downloader.workers} потоков; ждём, пока есть движение)")
            # докачка тоже слушает сигнал (stopflag) и «стоп»: остаток ждёт в очереди загрузок
            if downloader.drain(timeout=cap, progress=True,
                                should_stop=lambda: stopflag.requested() or stop_requested(run_started_at)
                                or coordinator_gone()):
                if left:
                    print("[+] Фоновая очередь загрузок докачана")
        store.flush()
        if yielded:
            exit_code = EXIT_YIELDED
        elif worker_mode and crawl_stats is not None and (
            crawl_stats.limit_reached
            or (tuner.max_images and len(store.saved) >= tuner.max_images)
        ):
            exit_code = EXIT_LIMIT  # свой лимит исчерпан: координатор это место не поднимает
    except (CrawlInterrupted, KeyboardInterrupt) as exc:
        crawl_finished()
        # мягкая остановка: всё собранное уже в БД, ссылка вернулась в очередь
        status = "interrupted"
        stop_reason = getattr(exc, "stop_reason", None) or (
            "signal" if isinstance(exc, StopRequested) else "keyboard_interrupt"
        )
        exit_code = EXIT_INTERRUPTED
        if worker_mode and stop_reason == "browser_crashed":
            exit_code = EXIT_CRASHED  # вкладку координатор поднимет заново (D-101)
        pending_exc = exc
        print(f"\n[!] Прогон остановлен ({stop_reason}): {exc}")
    except BaseException as exc:
        crawl_finished()
        status = "failed"
        stop_reason = f"{type(exc).__name__}: {exc}"[:300]
        pending_exc = exc
    finally:
        if downloader is not None:
            downloader.stop()
        watchdog.stop()
        holder.close()

    try:
        capture.close()  # поток записи пойманных тел: дописать до закрытия store
    except Exception:  # noqa: BLE001
        pass
    try:
        store.close()
    except Exception as flush_error:  # noqa: BLE001
        report_exc("db_flush", f"run_id={run_no}", flush_error)
        if status == "finished":
            status, stop_reason, exit_code = "failed", "db_flush", EXIT_FAILED
    if crawl_stats is None:
        crawl_stats = _fallback_crawl_stats(pages_done[0], verdicts)
    remove_saver(last_resort_save)
    if runs is not None and not run_saved[0]:
        try:
            runs.finish(
                run_no,
                saved=len(store.saved),
                skipped_duplicates=store.skipped_duplicates,
                skipped_empty=store.skipped_empty,
                capture_errors=capture.errors,
                status=status,
                stop_reason=stop_reason,
                stats_json=_run_stats_json(store, crawl_stats, holder, time.monotonic() - started,
                                           downloader=downloader, throttle=throttle,
                                           page_seconds=page_seconds,
                                           browser_memory_mb=browser_memory_mb),
            )
        except Exception as finish_error:  # noqa: BLE001
            report_exc("db_finish_run", f"run_id={run_no}", finish_error)
    if links is not None:
        # разобранные ссылки из queue.txt — в комментарий (строки не удаляются);
        # и после обрыва: что успело стать parsed, то разобрано
        try:
            from parser.queuefile import comment_parsed

            commented = comment_parsed(links)
            if commented:
                print(f"[*] queue.txt: закомментировано разобранных ссылок: {commented}")
        except Exception as queue_error:  # noqa: BLE001 — файл очереди не роняет прогон
            report_exc("queue_comment", "queue.txt", queue_error)
    if status == "failed":
        report("run_failed", f"run_id={run_no}", f"прогон прерван, status=failed: {stop_reason}")
        assert pending_exc is not None
        raise pending_exc
    if status == "interrupted":
        report("run_interrupted", f"run_id={run_no}", f"status=interrupted: {stop_reason}",
               quiet=True)
        if isinstance(pending_exc, KeyboardInterrupt) and not isinstance(pending_exc, StopRequested):
            raise pending_exc

    print(
        f"[+] Сохранено картинок: {len(store.saved)} "
        f"(дубликаты: {store.skipped_duplicates}, пустые: {store.skipped_empty}, "
        f"трекеры: {store.skipped_trackers}, svg: {store.skipped_svg}, "
        f"мелкие: {store.skipped_small}, не картинки/битые: {store.skipped_invalid}, "
        f"ошибки capture: {capture.errors})"
    )
    print(f"[+] Каталог: {store.all_dir}")
    activity_log(
        "capture_finish",
        args.url,
        f"run_id={run_no} status={status} saved={len(store.saved)} "
        f"dups={store.skipped_duplicates} empty={store.skipped_empty} "
        f"trackers={store.skipped_trackers} svg={store.skipped_svg} "
        f"errors={capture.errors}",
        level="ok" if status == "finished" else "warn",
    )
    if crawl_stats is not None:
        print(
            f"[+] Страниц обойдено: {crawl_stats.pages} "
            f"(ошибок страниц: {crawl_stats.visit_errors}, "
            f"новых ссылок: {crawl_stats.links_stored})"
        )
        if crawl_stats.outcomes:
            print(f"[+] Вердикты без контента: {dict(crawl_stats.outcomes)}")
        if crawl_stats.browser_restarts:
            print(f"[+] Перезапусков браузера: {crawl_stats.browser_restarts}")
        if crawl_stats.aborted:
            print(
                f"[+] Прогон остановлен после страницы, "
                f"откатил новых неспарсенных: {crawl_stats.rolled_back}"
            )
        if crawl_stats.blocked_skipped or crawl_stats.blocked_warned:
            print(
                f"[+] Запрещённые URL: пропущено {crawl_stats.blocked_skipped}, "
                f"спарсено с предупреждением {crawl_stats.blocked_warned}"
            )
    return exit_code


def _fallback_crawl_stats(pages: int, verdicts: Counter):
    """Статистика обхода, который вышел исключением (stop, лимит времени, сигнал): что успели."""
    from parser.crawl import CrawlStats

    return CrawlStats(pages=int(pages), outcomes=Counter(verdicts))


def _fmt_seconds(value: float) -> str:
    return f"{value:.1f}" if value < 10 else f"{value:.0f}"


def _page_summary(url: str, seconds: float, new_photos: int, downloader, *, ok: bool, known: int = 0,
                  near: int = 0) -> None:
    """Итог страницы одной строкой (F16): время этапов, новые фото, фоновые загрузки; то же — в журнал.

    ``known`` — адресов уже в базе (тело не читали, D-128), ``near`` — то же фото сайта другим размером."""
    stages = tabs_pace.stage_seconds(total=seconds)
    labels = (("load", "загрузка"), ("scroll", "прокрутка"), ("candidates", "кандидаты"), ("drain", "докачка"))
    parts = [f"{label} {_fmt_seconds(stages[key])} с" for key, label in labels if stages.get(key) is not None]
    text = f"[+] Страница за {_fmt_seconds(seconds)} с" if ok else f"[*] Страница без итога за {_fmt_seconds(seconds)} с"
    if parts:
        text += f" ({', '.join(parts)})"
    text += f" · фото +{new_photos}"
    if known > 0:
        text += f" · уже в базе {known} (не перекачивал)"
    if near > 0:
        text += f" · похожих на сохранённые {near} (второй копии нет)"
    if downloader is not None:
        st = downloader.stats
        try:
            queued = downloader.repo.remaining(exclude_domains=sorted(downloader.dead_domains))
        except Exception:  # noqa: BLE001 — база занята: без числа очереди
            queued = None
        text += (f" · фон: скачано {st['done']}, в очереди {'?' if queued is None else queued}, "
                 f"ошибки {st['failed'] + st['dead']}")
    print(text, flush=True)
    detail = " ".join(f"{key}={stages[key]}" for key in ("total", "load", "scroll", "candidates", "drain")
                      if stages.get(key) is not None)
    activity_log("page_summary", url, f"{detail} photos=+{new_photos} ok={int(ok)}"
                 + (f" known={known}" if known > 0 else "") + (f" near={near}" if near > 0 else ""),
                 level="ok" if ok else "warn")


def _min_image(args, name: str, index: int) -> int:
    """Порог размера фото: из аргументов / настроек, не задан — по умолчанию (300 или из окружения)."""
    value = getattr(args, name, None)
    return int(value) if value is not None else default_min_image_size()[index]


def _config_snapshot(args) -> str:
    """Настройки прогона в runs.config_json (без секретов: только параметры сбора)."""
    keys = (
        "url", "crawl_depth", "max_pages", "max_images", "time_limit_seconds", "headed",
        "channel", "scroll_passes", "settle_ms", "wait_ms", "quiet_ms", "idle_rounds",
        "max_scrolls", "max_scroll_seconds", "humanize", "captcha_assist", "max_attempts",
        "min_image_side", "min_image_width", "min_image_height", "max_image_mb", "unattended", "queue_only",
        # пачка --only-given: досбор другого сбора не забирает ссылки идущей пачки (D-102)
        "batch_id",
        # «весь сайт»: без него «Разобрать очередь» и счётчик очереди продолжали бы на глубине 0
        "crawl_whole_site", "same_domain_only",
    )
    data = {k: getattr(args, k, None) for k in keys}
    # замок своего сбора (collector.lock / .runN) — по нему дашборд сопоставляет прогон и сбор
    data["collect_lock"] = os.path.basename(config.collector_lock_path())
    return json.dumps(data, ensure_ascii=False, default=str)


def _percentile(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return round(ordered[index], 2)


def _run_stats_json(store, crawl_stats, holder, elapsed: float, *, downloader=None,
                    throttle=None, page_seconds=(), browser_memory_mb=()) -> str:
    pages = crawl_stats.pages if crawl_stats is not None else 0
    minutes = max(elapsed / 60.0, 1e-9)
    data = {
        "elapsed_s": round(elapsed, 1),
        "pages": pages,
        "images": len(store.saved),
        "bytes": store.bytes_saved,
        "pages_per_min": round(pages / minutes, 2),
        "images_per_min": round(len(store.saved) / minutes, 2),
        "bytes_per_s": round(store.bytes_saved / max(elapsed, 1e-9), 1),
        "browser_restarts": holder.restarts,
        "page_seconds_p50": _percentile(list(page_seconds), 0.5),
        "page_seconds_p95": _percentile(list(page_seconds), 0.95),
        "browser_memory_mb_max": max(browser_memory_mb) if browser_memory_mb else None,
        "outcomes": dict(crawl_stats.outcomes) if crawl_stats is not None else {},
        "visit_errors": crawl_stats.visit_errors if crawl_stats is not None else 0,
        "downloads": dict(downloader.stats) if downloader is not None else {},
        "domains": throttle.snapshot() if throttle is not None else {},
        "skipped": {
            "duplicates": store.skipped_duplicates,
            "empty": store.skipped_empty,
            "trackers": store.skipped_trackers,
            "svg": store.skipped_svg,
            "small": store.skipped_small,
            "invalid": store.skipped_invalid,
        },
    }
    return json.dumps(data, ensure_ascii=False)


if __name__ == "__main__":
    sys.exit(main())
