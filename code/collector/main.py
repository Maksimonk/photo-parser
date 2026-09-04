"""CLI: python main.py --url URL [--headed/--headless] [--channel chrome] …"""

from __future__ import annotations

import argparse
import os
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
    parser_profile_dir,
    system_chrome_user_data_dir,
)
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
from parser.settings import UNLIMITED_DEPTH
from parser.storage import (
    ImageStore,
    delete_run,
    next_run_number,
    run_dir_name,
)


def print_db_stats(images: ImageRepository, links: Optional[LinkRepository] = None) -> None:
    stats = images.stats()
    print(f"[+] Картинок в БД: {stats['total']} (дубликаты: {stats['duplicates']})")
    print(f"    статусы скачивания: {stats['by_download_status']}")
    print(f"    keep_status: {stats['by_keep_status']}")
    if stats["top_domains"]:
        top = ", ".join(f"{domain}={n}" for domain, n in stats["top_domains"][:5])
        print(f"    топ доменов: {top}")
    print(f"    ждут phash: {stats['need_phash']}, разметки человека: {stats['need_person']}")
    if links is not None:
        link_stats = links.stats()
        print(
            f"[+] Ссылки: всего {link_stats['total']} "
            f"(parsed={link_stats['parsed']}, pending={link_stats['pending']}, "
            f"failed={link_stats['failed']}, parsing={link_stats['parsing']})"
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
        "--delete-run",
        type=int,
        metavar="N",
        help="Удалить прогон N: его папку в data/collector/raw_run и фото из data/collector/raw_all "
             "(записи в БД сохраняются со статусом deleted)",
    )
    ap.add_argument(
        "--out",
        default="",
        help="Каталог результата (по умолчанию data/collector/raw_run/run_<номер>)",
    )
    ap.add_argument(
        "--db",
        default="",
        help=f"Файл SQLite (по умолчанию {config.db_path()}, "
             f"либо переменная окружения PHOTO_PARSER_DB)",
    )
    ap.add_argument(
        "--no-db",
        action="store_true",
        help="Не писать метаданные в SQLite (только файлы и manifest.jsonl)",
    )
    ap.add_argument(
        "--db-stats",
        action="store_true",
        help="Показать сводку по базе и выйти",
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
        help="Удалить БД и папки raw_all/raw_run/sorted_by_categories после ввода пароля из .env",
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
        default=None,
        help="Профиль браузера (без значения = профиль парсера)",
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
    ap.add_argument("--quiet-ms", type=int, default=2500)
    ap.add_argument("--wait-ms", type=int, default=3000)
    ap.add_argument("--device-scale-factor", type=float, default=2.0)
    ap.add_argument("--slow-mo", type=int, default=0)
    ap.add_argument("--crawl-depth", type=int, default=0)
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--crawl-whole-site", dest="crawl_whole_site", action="store_true")
    ap.add_argument("--reparse-domain", action="store_true")
    ap.add_argument("--reparse-all", action="store_true")
    ap.add_argument(
        "--time-limit-seconds",
        type=int,
        default=None,
        metavar="SEC",
        dest="time_limit_seconds",
        help="Лимит секунд на весь прогон (по умолчанию без лимита)",
    )
    ap.set_defaults(captcha_assist=True, humanize=True)
    args = ap.parse_args()
    load_dotenv()
    config.ensure_data_layout()

    has_action = bool(
        args.url
        or args.delete_run is not None
        or args.db_stats
        or args.set_clean_password
        or args.clean_all
        or args.enrich_phash
        or args.enrich_page_title
        or args.link_duplicates
        or args.menu
    )
    if args.menu or not has_action:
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

        if args.delete_run is not None:
            try:
                run_dir, removed = delete_run(args.delete_run, images=images, runs=runs)
            except FileNotFoundError as e:
                print(f"[!] {e}")
                return 1
            print(f"[+] Удалён прогон: {run_dir}")
            print(f"[+] Удалено фото из накопительной папки: {removed}")
            if images is not None:
                print("[+] Записи в БД сохранены со статусом download_status='deleted'")
            return 0

        if not args.url:
            ap.error("нужен --url")

        if args.crawl_depth > 0 and args.no_db:
            ap.error("--crawl-depth требует БД: таблица links хранит parsed/NULL")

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
    user_data_dir = args.user_data_dir
    if args.system_profile:
        user_data_dir = system_chrome_user_data_dir()
        if not channel or channel == "chromium":
            channel = "chrome"
    elif user_data_dir == "":
        user_data_dir = parser_profile_dir()
        if not channel or channel == "chromium":
            channel = "chrome"
    elif user_data_dir is None:
        user_data_dir = ""

    crawl = None
    try:
        from parser.settings import load_settings

        crawl = load_settings().resolve_crawl()
    except Exception:  # noqa: BLE001
        crawl = None
    crawl_depth = getattr(args, "crawl_depth", 0)
    max_pages = getattr(args, "max_pages", 200)
    same_domain_only = bool(
        getattr(args, "crawl_whole_site", False) or getattr(args, "same_domain_only", False)
    )
    reparse_domain = bool(getattr(args, "reparse_domain", False))
    reparse_all = bool(getattr(args, "reparse_all", False))
    time_limit = getattr(args, "time_limit_seconds", None)
    if getattr(args, "crawl_whole_site", False):
        same_domain_only = True
        if crawl_depth == 0:
            crawl_depth = UNLIMITED_DEPTH

    run_no = next_run_number(runs=runs)
    out = args.out or os.path.join(config.runs_dir(), run_dir_name(run_no))
    store = ImageStore(out, run_no=run_no, images=images, batch_size=args.db_batch_size)
    if runs is not None:
        runs.start(
            run_no,
            url=args.url,
            out_dir=out,
            all_dir=store.all_dir,
            parser_version=config.PARSER_VERSION,
            started_at=store.started_at,
        )
    capture = NetworkImageCapture(store, page_url=args.url)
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

            def visit(url: str, depth: int, is_first: bool, record_hrefs=None):
                if time_limit is not None and time.monotonic() - started >= time_limit:
                    print("[*] Лимит времени прогона исчерпан")
                    return []
                capture.page_url = url
                print(f"[*] Страница {depth}/{crawl_depth}: {url}")
                _run_capture_on_page(
                    page,
                    url,
                    store,
                    capture,
                    pause_after_load=bool(is_first and args.pause_after_load),
                    attach=is_first,
                    on_hrefs=record_hrefs,
                    **page_kwargs,
                )
                hrefs = collect_site_links(page)
                print(f"[*] Ссылок в DOM: {len(hrefs)}")
                return hrefs

            if links is None:
                hit = policy.evaluate(args.url)
                notify_blocked(
                    args.url, hit, attempts=blocked_attempts, run_id=run_no
                )
                if hit.skip:
                    print("[*] Стартовый URL в запрете — страница не открывалась")
                else:
                    visit(args.url, 0, True)
            else:
                crawl_stats = crawl_site(
                    args.url,
                    visit=visit,
                    links=links,
                    crawl_depth=crawl_depth,
                    max_pages=max_pages,
                    same_domain_only=same_domain_only,
                    reparse_domain=reparse_domain,
                    reparse_all=reparse_all,
                    time_limit_seconds=time_limit,
                    block_policy=policy,
                    blocked_attempts=blocked_attempts,
                    run_id=run_no,
                    stop=lambda: bool(
                        (args.max_images and len(store.saved) >= args.max_images)
                        or (
                            time_limit is not None
                            and time.monotonic() - started >= time_limit
                        )
                    ),
                )
        manifest = store.write_manifest()
    except BaseException:
        try:
            store.close()
        except Exception as flush_error:  # noqa: BLE001
            print(f"[!] Не удалось сбросить буфер в БД: {flush_error}")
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
                print(f"[!] Не удалось закрыть прогон: {finish_error}")
        print(
            f"[!] Прогон №{run_no} прерван, помечен failed: {out}"
        )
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
    print(f"[+] Манифест: {manifest}")
    print(f"[+] Каталог: {out}")
    if crawl_stats is not None:
        print(
            f"[+] Страниц обойдено: {crawl_stats.pages} "
            f"(ошибок страниц: {crawl_stats.visit_errors}, "
            f"новых ссылок: {crawl_stats.links_stored})"
        )
        if crawl_stats.blocked_skipped or crawl_stats.blocked_warned:
            print(
                f"[+] Запрещённые URL: пропущено {crawl_stats.blocked_skipped}, "
                f"спарсено с предупреждением {crawl_stats.blocked_warned}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
