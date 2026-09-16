"""CLI: python main.py --url URL [--headed/--headless] [--channel chrome] …"""

from __future__ import annotations

import argparse
import sys
import time
from types import SimpleNamespace
from typing import Optional

from parser import config
from parser.block import load_policy, notify_blocked
from parser.browser import (
    _run_capture_on_page,
    browser_session,
    collect_site_links,
    resolve_launch_profile,
)
from parser.stopkey import PageStop
from parser.tabs import set_popup_recorder
from parser.crawl import crawl_site
from parser.db import (
    BlockedAttemptRepository,
    ImageRepository,
    LinkRepository,
    RunRepository,
    initialize_database,
)
from parser.envfile import load_dotenv
from parser.enrich import enrich_phash, fill_page_titles, link_phash_duplicates
from parser.menu import run_clean_all, run_menu, run_set_clean_password
from parser.network_capture import NetworkImageCapture
from parser.settings import UNLIMITED_DEPTH, load_settings
from parser.activity import log as activity_log
from parser.queuefile import import_queue, print_import_result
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


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Собрать image-ресурсы страницы; с --crawl-depth — рекурсивно по ссылкам сайта"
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
        "--no-user-data-dir",
        action="store_true",
        help="Одноразовый браузер: не сохранять логины и cookies",
    )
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
    ap.add_argument("--wait-ms", type=int, default=3000)
    ap.add_argument("--device-scale-factor", type=float, default=2.0)
    ap.add_argument("--slow-mo", type=int, default=0)
    ap.add_argument("--crawl-depth", type=int, default=0)
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--crawl-whole-site", dest="crawl_whole_site", action="store_true")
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
        help="Разобрать уже собранные ссылки в очереди "
             "(не parsed, не blocked, не popup_closed). "
             "Настройки — из settings.json, как у обычного сбора",
    )
    ap.add_argument(
        "--import-queue",
        nargs="?",
        const="",
        default=None,
        metavar="FILE",
        help="Добавить ссылки из txt в очередь (по умолчанию data/database/queue.txt). "
             "Один URL на строку, как block/urls.txt",
    )
    ap.add_argument(
        "--time-limit-seconds",
        type=int,
        default=None,
        metavar="SEC",
        dest="time_limit_seconds",
        help="Лимит секунд на весь прогон (по умолчанию без лимита)",
    )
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
        "--dashboard-port",
        type=int,
        default=None,
        metavar="PORT",
        help=f"Порт дашборда (по умолчанию {config.DEFAULT_DASHBOARD_PORT} "
             "или PHOTO_PARSER_DASHBOARD_PORT)",
    )
    ap.set_defaults(captcha_assist=True, humanize=True, log_known_links=False)
    args = ap.parse_args()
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

    def start_live_dashboard() -> None:
        if want_dashboard():
            launch_dashboard(db_path=args.db or None, port=args.dashboard_port)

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
    if dashboard_only:
        start_live_dashboard()
        wait_until_interrupt()
        return 0
    if args.menu or not has_action:
        start_live_dashboard()
        return run_menu(
            db_path=args.db or None,
            print_db_stats=print_db_stats,
            run_capture=run_capture,
            make_capture_args=lambda **kw: _capture_args_from(args, **kw),
        )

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
            load_settings().apply_to_args(args)
            args.queue_only = True
            if not args.url:
                args.url = "очередь"
            if not args.no_db:
                start_live_dashboard()
            return run_capture(args, images, runs, links)

        if not args.url:
            ap.error("нужен --url")

        if args.crawl_depth > 0 and args.no_db:
            ap.error("--crawl-depth требует БД: таблица links хранит parsed/NULL")

        if not args.no_db:
            start_live_dashboard()
        return run_capture(args, images, runs, links)
    finally:
        if db is not None:
            db.close()


def run_capture(args, images, runs, links) -> int:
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

    crawl_depth = getattr(args, "crawl_depth", 0)
    max_pages = getattr(args, "max_pages", 200)
    same_domain_only = bool(
        getattr(args, "crawl_whole_site", False) or getattr(args, "same_domain_only", False)
    )
    time_limit = getattr(args, "time_limit_seconds", None)
    queue_only = bool(getattr(args, "queue_only", False))
    if getattr(args, "crawl_whole_site", False):
        same_domain_only = True
        if crawl_depth == 0:
            crawl_depth = UNLIMITED_DEPTH
    if queue_only and links is not None and not links.iter_queue():
        print("[*] очередь пуста: нет неспарсенных ссылок")
        activity_log("parse_queue", "links", "empty")
        return 0

    run_no = next_run_number(runs=runs)
    store = ImageStore(run_no=run_no, images=images, batch_size=args.db_batch_size)
    if runs is not None:
        runs.start(
            run_no,
            url=args.url,
            all_dir=store.all_dir,
            parser_version=config.PARSER_VERSION,
            started_at=store.started_at,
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
    )
    crawl_stats = None
    try:
        with browser_session(
            headed=args.headed,
            slow_mo=args.slow_mo,
            device_scale_factor=args.device_scale_factor,
            channel=channel,
            user_data_dir=user_data_dir,
            profile_directory=args.profile_directory,
            cdp_url=args.cdp,
        ) as page:
            ctx = getattr(page, "context", None)
            if links is not None and ctx is not None:
                def record_popup(url: str, source_url: str) -> None:
                    if links.mark_popup_closed(url, source_url=source_url or url):
                        print(f"[*] popup в links: {url}")

                set_popup_recorder(ctx, record_popup)

            def visit(url: str, depth: int, is_first: bool, record_hrefs=None):
                nonlocal page
                if time_limit is not None and time.monotonic() - started >= time_limit:
                    print("[*] Лимит времени прогона исчерпан")
                    return []
                capture.page_url = url
                print(f"[*] Страница {depth}/{crawl_depth}: {url}")

                def remember(next_page) -> None:
                    nonlocal page
                    page = next_page

                page = _run_capture_on_page(
                    page,
                    url,
                    store,
                    capture,
                    pause_after_load=bool(is_first and args.pause_after_load),
                    attach=True,
                    new_tab=not is_first,
                    on_page=remember,
                    on_hrefs=record_hrefs,
                    **page_kwargs,
                )
                hrefs = collect_site_links(page)
                print(f"[*] Ссылок в DOM: {len(hrefs)}")
                return hrefs

            if links is None:
                if queue_only:
                    print("[!] --parse-queue требует БД")
                    return 1
                hit = policy.evaluate(args.url)
                notify_blocked(
                    args.url, hit, attempts=blocked_attempts, run_id=run_no
                )
                if hit.skip:
                    print("[*] Стартовый URL в запрете — страница не открывалась")
                else:
                    visit(args.url, 0, True)
            else:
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
                            (args.max_images and len(store.saved) >= args.max_images)
                            or (
                                time_limit is not None
                                and time.monotonic() - started >= time_limit
                            )
                        ),
                    )
        store.flush()
    except BaseException:
        try:
            store.close()
        except Exception as flush_error:  # noqa: BLE001
            report_exc("db_flush", f"run_id={run_no}", flush_error)
        if runs is not None:
            try:
                runs.finish(
                    run_no,
                    saved=len(store.saved),
                    skipped_duplicates=store.skipped_duplicates,
                    skipped_empty=store.skipped_empty,
                    capture_errors=capture.errors,
                    status="failed",
                )
            except Exception as finish_error:  # noqa: BLE001
                report_exc("db_finish_run", f"run_id={run_no}", finish_error)
        report("run_failed", f"run_id={run_no}", "прогон прерван, status=failed")
        raise
    store.close()
    if runs is not None:
        runs.finish(
            run_no,
            saved=len(store.saved),
            skipped_duplicates=store.skipped_duplicates,
            skipped_empty=store.skipped_empty,
            capture_errors=capture.errors,
            status="finished",
        )
    print(
        f"[+] Сохранено картинок: {len(store.saved)} "
        f"(дубликаты: {store.skipped_duplicates}, пустые: {store.skipped_empty}, "
        f"трекеры: {store.skipped_trackers}, svg: {store.skipped_svg}, "
        f"ошибки capture: {capture.errors})"
    )
    print(f"[+] Каталог: {store.all_dir}")
    activity_log(
        "capture_finish",
        args.url,
        f"run_id={run_no} saved={len(store.saved)} "
        f"dups={store.skipped_duplicates} empty={store.skipped_empty} "
        f"trackers={store.skipped_trackers} svg={store.skipped_svg} "
        f"errors={capture.errors}",
        level="ok",
    )
    if crawl_stats is not None:
        print(
            f"[+] Страниц обойдено: {crawl_stats.pages} "
            f"(ошибок страниц: {crawl_stats.visit_errors}, "
            f"новых ссылок: {crawl_stats.links_stored})"
        )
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
