"""Команды без меню: ``python -m scraper <команда>`` (меню — ``python main.py`` без аргументов).

Сбор::

    run [URL ...]     собрать; без URL — разобрать очередь (queue.txt подхватывается сам);
                      --only-given — только эти ссылки и найденное от них (старая очередь ждёт);
                      --tabs N (= --workers N --mode tabs) — N вкладок одного браузера;
                      --workers N --mode windows — N отдельных браузеров; --per-site M — до M
                      страниц одного сайта сразу
    resume            то же, что run без URL
    add URL [URL …]   поставить ссылки в очередь, ничего не открывая
    watch             автосбор: следить за queue.txt и очередью, разбирать новое, спать без дела
    stop [--now]      мягко остановить идущий сбор / автосбор (после текущей страницы)
    tune k=v …        параметры идущего сбора на ходу (вкладки, лимиты, пауза, сайты); --show — что сейчас
    import [FILE]     добавить ссылки из txt (по умолчанию queue.txt) в очередь
    retry-failed      вернуть failed/dead (и по флагам captcha/gone) в очередь

Состояние и обслуживание::

    status [--all] [--json]   сбор, очередь, прогоны, паузы доменов; --all — и анализ, разметка, модели
    serve [--port N]  дашборд и раздел «Разметка» в браузере (127.0.0.1; с сервера — SSH-туннелем)
    service install|status|restart|logs|uninstall   служба systemd пользователя (Linux)
    browser install [--with-deps]|path|deps          Chromium для Playwright
    env status|check|sync [--force]                  окружение под код (обычно само при запуске, D-077)
    verify [--hash]   согласованность БД и файлов (только чтение)
    sweep [--apply]   сироты: *.tmp, файлы без строк (в карантин), строки без файлов
    quarantine list|purge --older-than 30d [--yes]   карантин удалённых фото: объём; очистка вручную
    migrate           перевести старую БД на новую схему (--dry-run — на копии)
    db backup|backups|restore FILE --yes   копии баз: сделать, список, вернуть из копии
    doctor            самопроверка установки (то же — последний шаг --upgrade)
    health [--deep] [--json]   всё ли живо (для cron: код 0 — в порядке, 1 — предупреждения, 2 — сбой)
    upgrade           обновить всё (= python main.py --upgrade)

Анализ лиц (если установлены зависимости анализа): analyze, reanalyze, export, photos,
compare-models, calibrate, models, dups, train — ``python -m scraper <команда> --help``.

«Очередь» везде значит одно (``parser.queuefile.begin_queue_run``): ссылки, которые
поставил человек (стартовые URL, queue.txt, add), разбираются всегда; найденные
обходом — в пределах глубины ``--depth``. ``run`` автономный: ни одного обязательного
вопроса, капча откладывается, Ctrl+C/SIGTERM — мягкая остановка, повторный ``run``
продолжает с места обрыва.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from typing import Any, Optional, Sequence

from . import config
from .activity import log as activity_log

EXIT_OK = 0
EXIT_PROBLEMS = 1
# режимы анализа лиц: фоном вместе со сбором / только командой / когда сбор не идёт
ANALYSIS_MODES = ("background", "manual", "idle")

# все команды анализа: если пакет анализа не грузится, они всё равно есть и объясняют, что ставить
ANALYSIS_COMMANDS = ("analyze", "reanalyze", "export", "photos", "compare-models", "calibrate",
                     "models", "datasets", "identity", "attributes", "quality", "dups", "train", "pose", "samples",
                     "analysis", "dedup", "bg-report")
# при запуске сверяют окружение с кодом (D-077); долгоживущие serve и watch — потоком upkeep
SHORT_SYNC_COMMANDS = ("run", "resume", "analyze", "reanalyze")


def _bootstrap() -> None:
    """То же окружение, что у main.py: .env, копия терминала, каталоги data/."""
    from .console import install as install_console
    from .envfile import load_dotenv

    load_dotenv()
    install_console()
    config.ensure_data_layout()


def _open_db(path: Optional[str] = None, *, verbose: bool = True):
    from .db import initialize_database

    return initialize_database(path or None, verbose=verbose)


class SchemaNeedsMigrate(Exception):
    """Схема старее кода: команда только для чтения её не мигрирует."""


def _open_db_read_only(path: Optional[str] = None):
    """Для status/verify: mode=ro, без миграций и без analysis.sqlite."""
    from .db import Database
    from .db.migrations import LATEST_VERSION, SchemaHistoryMismatch, check_history, current_version

    db = Database(path or config.db_path(), read_only=True)
    try:
        check_history(db)
    except SchemaHistoryMismatch as exc:
        db.close()
        raise SchemaNeedsMigrate(str(exc)) from exc
    version = current_version(db)
    if version != LATEST_VERSION:
        db.close()
        raise SchemaNeedsMigrate(
            f"схема БД v{version}, код знает v{LATEST_VERSION}. Эта команда только читает "
            "и схему не меняет. Сначала: python -m scraper migrate --dry-run, затем migrate"
        )
    return db


def _last_run_config(db) -> dict[str, Any]:
    from .queuefile import last_run_config

    return last_run_config(db)


def start_collect_analysis(mode: Optional[str]) -> None:
    """Анализ лиц при сборе — своим процессом: ``background`` — сразу следом за сбором; ``idle`` —
    ``analyze --follow --idle`` сам ждёт, пока сбор не кончится (замки ``collector.lock*``, ``monitor.lock``);
    ``manual`` — не запускать."""
    if mode in ("idle", "manual"):
        # уже идущий фоновый анализ (его могла запустить проверка полноты дашборда) — на паузу, пока идёт сбор (D-130)
        from .analysis_background import request_yield

        request_yield(mode)
    if mode not in ("background", "idle"):
        return
    from .analysis_background import start_background_analysis

    try:
        start_background_analysis(mode=mode)
    except TypeError:
        # старая подпись без ``mode``: она знает только «фоновый» режим
        if mode == "background":
            start_background_analysis()


def _has_tty() -> bool:
    try:
        return bool(sys.stdin) and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def build_run_args(ns: argparse.Namespace, db) -> argparse.Namespace:
    """Флаги сбора: умолчания main.py → settings.json → прошлый прогон (для очереди) → CLI."""
    import main as collector_main  # code/collector/main.py

    from .queuefile import resolve_queue_depth
    from .settings import load_settings

    args = collector_main.build_parser().parse_args([])
    settings = load_settings()
    settings.apply_to_args(args)
    if not ns.urls:
        # очередь: глубина — флаг → настройки → прерванный прогон (resolve_queue_depth)
        args.crawl_depth = resolve_queue_depth(args, db, explicit=ns.depth, settings=settings)
        last = _last_run_config(db)
        if settings.max_pages is None and last.get("max_pages"):
            args.max_pages = int(last["max_pages"])
        # «весь сайт» прерванного прогона продолжается, если глубину не задали ни флагом, ни в настройках:
        # иначе «Разобрать очередь» без галки шла на глубину 0 и брала только ваши ссылки
        whole_setting = getattr(settings, "crawl_whole_site", None)
        if (ns.depth is None and getattr(settings, "crawl_depth", None) is None
                and (whole_setting is True or (whole_setting is None and (
                    last.get("crawl_whole_site") or last.get("same_domain_only"))))):
            args.crawl_whole_site = True
            args.same_domain_only = True
    if ns.depth is not None:
        args.crawl_depth = ns.depth
        if not ns.whole_site:
            # явная глубина важнее «весь сайт» из настроек: 0 — только ваши страницы
            args.crawl_whole_site = False
    if ns.max_pages is not None:
        args.max_pages = ns.max_pages
    if ns.whole_site:
        args.crawl_whole_site = True
        args.same_domain_only = True
    if getattr(args, "crawl_whole_site", False) and ns.max_pages is None:
        # «весь сайт» — все страницы: «страниц за прогон» из настроек его не обрезает (D-081;
        # у владельца max_pages=1 в settings.json превращал обход сайта в одну страницу на браузер)
        from .settings import UNLIMITED_PAGES

        args.max_pages = UNLIMITED_PAGES
    if ns.time_limit is not None:
        args.time_limit_seconds = ns.time_limit
    if ns.max_attempts is not None:
        args.max_attempts = ns.max_attempts
    args.per_site = clamp_per_site(getattr(ns, "per_site", None))
    # окно по умолчанию: человек может пройти капчу / cookie / вход, пока сбор ждёт.
    # --headed / --headless сильнее настройки headed в settings.json.
    if getattr(ns, "headed", None) is not None:
        args.headed = bool(ns.headed)
    elif settings.headed is None:
        args.headed = True
    if ns.no_profile:
        args.no_user_data_dir = True
        args.channel = "chromium"
    if ns.fast:
        # без фиксированных пауз: поведение то же, ждём только по факту сети
        args.settle_ms = 0
        args.wait_ms = 0
        args.quiet_ms = min(args.quiet_ms, 800)
        args.scroll_passes = 1
        args.humanize = False
    # Режим один. Вопросы не задаются и капча не ждёт, только когда ответить некому:
    # нет терминала (cron, nohup, тесты) — тогда страница с капчей откладывается.
    # Воркер живёт без stdin, но человек рядом: капчу можно пройти в его окне, воркер
    # ждёт её исчезновения (Enter туда не дойдёт).
    # Сбор, запущенный кнопкой в дашборде (PHOTO_PARSER_ATTENDED=1), — тоже без терминала, но
    # человек у окна браузера: капча ждёт его, как у воркера (раздел «Управление», D-060).
    is_worker = getattr(ns, "slot", None) is not None
    attended = os.environ.get("PHOTO_PARSER_ATTENDED") == "1"
    args.unattended = not is_worker and not attended and not _has_tty()
    args.pause_after_load = bool(getattr(ns, "pause_after_load", False)) and not is_worker
    if getattr(ns, "captcha_timeout", None) is not None:
        args.captcha_timeout = ns.captcha_timeout
    if getattr(ns, "video_mode", None):
        args.video_mode = ns.video_mode
    if getattr(ns, "analysis_mode", None):
        args.analysis_mode = ns.analysis_mode
    args.resume = True
    args.queue_only = False
    args.url = ns.urls[0] if len(ns.urls) == 1 else ("очередь" if not ns.urls else "несколько URL")
    return args


def clamp_per_site(value: Optional[int]) -> int:
    """Страниц одного сайта одновременно: 1 (по умолчанию, вежливо) … 8 (= числу браузеров)."""
    from .db.repository import MAX_PER_SITE

    try:
        number = int(value) if value is not None else 1
    except (TypeError, ValueError):
        number = 1
    return max(1, min(MAX_PER_SITE, number))


def _per_site_type(raw: str) -> int:
    from .db.repository import MAX_PER_SITE

    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("нужно целое число") from None
    if not 1 <= value <= MAX_PER_SITE:
        raise argparse.ArgumentTypeError(f"от 1 до {MAX_PER_SITE}")
    return value


def _tabs_type(raw: str) -> int:
    from .tabs_pace import MAX_TABS

    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("нужно целое число") from None
    if not 1 <= value <= MAX_TABS:
        raise argparse.ArgumentTypeError(f"от 1 до {MAX_TABS}")
    return value


def _read_urls_file(path: str) -> list[str]:
    """Ссылки из txt (по одной на строку, # — комментарий) — для ``run --urls-file``."""
    out: list[str] = []
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            text = line.strip()
            if text and not text.startswith("#"):
                out.append(text)
    return out


# вставленная снова головная с таким статусом — сразу в очередь (robots/gone/blocked — нет: это ответ сайта
# или ваш запрет, а не временная неудача)
REOPEN_ON_PASTE = ("parsed", "failed", "dead", "captcha")


def cmd_run(ns: argparse.Namespace) -> int:
    """``run`` / ``resume`` / ``worker``. Вокруг сбора (D-128): вкладка в своей группе процессов привязывается
    к координатору; сам сбор пишет признак жизни, а перед стартом объясняет молчаливую смерть прошлого."""
    _bootstrap()
    if getattr(ns, "slot", None) is not None:
        from .tab_scopes import bind_to_coordinator, prefer_oom_victim

        if bind_to_coordinator() is False:
            print("[!] Координатор вкладок уже завершился — вкладка не запускается")
            return 4
        prefer_oom_victim()
        return _cmd_run(ns)
    life = _begin_life()
    try:
        return _cmd_run(ns)
    finally:
        if life is not None:
            life.end()


def _begin_life():
    """Признак жизни сбора и разбор прошлых (``collect_life``); сбой — сбор идёт как раньше."""
    try:
        from . import collect_life

        collect_life.check_previous(log=lambda line: print(line, flush=True))
        life = collect_life.begin("run")
    except Exception as exc:  # noqa: BLE001 — разбор прошлых сборов не мешает этому
        print(f"[!] Признак жизни сбора не записан: {type(exc).__name__}: {exc}")
        return None
    if life is not None:
        try:
            from .outcomes import add_saver

            add_saver(life.end)  # «последнее средство» при остановке (os._exit) — тоже чистый выход
        except Exception:  # noqa: BLE001
            pass
    return life


def _cmd_run(ns: argparse.Namespace) -> int:
    db = _open_db(ns.db)
    try:
        import main as collector_main

        from .crawl import is_followable
        from .db import ImageRepository, LinkRepository, RunRepository
        from .urls import stored_http_url

        images = ImageRepository(db)
        runs = RunRepository(db)
        links = LinkRepository(db)
        if getattr(ns, "urls_file", None):
            try:
                ns.urls = [*ns.urls, *_read_urls_file(ns.urls_file)]
            except OSError as exc:
                print(f"[!] не прочитать файл ссылок {ns.urls_file}: {exc}")
                return EXIT_PROBLEMS
        only_given = bool(getattr(ns, "only_given", False))
        if only_given and not ns.urls:
            print("[!] --only-given: нужны ссылки (run URL … --only-given); без ссылок разбирается очередь")
            return EXIT_PROBLEMS
        # пачка «только ваши ссылки»: номер у ссылок и у всего, что обход найдёт от них
        batch_id = links.new_batch_id() if only_given else getattr(ns, "batch", None)
        if ns.urls:  # «адрес #3» — метка категории (D-099): записать, дальше — только адрес
            from .site_categories import split_lines

            ns.urls = split_lines(ns.urls, db)
        shown = 0
        reopened = 0
        given_domains: set[str] = set()
        top_level = getattr(ns, "slot", None) is None  # воркер ссылки не ставит: их поставил родитель
        # без ссылок (воркер, разбор очереди) — не брать запись в базу зря: она занята другими
        with (links.db.transaction() if ns.urls else contextlib.nullcontext()):
            for raw in ns.urls:
                url = stored_http_url(raw if "://" in raw else f"https://{raw}")
                if not is_followable(url):
                    print(f"[!] не страница, пропускаю: {raw}")
                    continue
                before = links.get(url)
                state = before["status"] if before is not None else None
                again = False
                if ns.force:
                    links.reset_links(url=url)
                    again = state is not None
                elif top_level and state in REOPEN_ON_PASTE:
                    # досбор (D-102): головную открыть заново — на ней могли появиться новые ссылки;
                    # уже разобранные внутренние страницы сайта второй раз не открываются. Не удалась
                    # раньше (failed/dead/captcha) — вставили снова: сразу в очередь, попытки с нуля
                    links.reset_links(url=url)
                    again = True
                reopened += again
                added = links.add_discovered([url], source_url=url, depth=0,
                                             batch_id=batch_id if only_given else None)
                row = links.get(url)
                if row is not None and row["domain"]:
                    given_domains.add(row["domain"])
                shown += 1
                if shown <= 50:
                    if added:
                        note = "новая"
                    elif again:
                        note = f"уже была ({state}) — открою заново, на ней могли появиться новые ссылки"
                    else:
                        note = f"уже в базе ({state or 'в очереди'})"
                    print(f"[*] {url}: {note}")
        if shown > 50:
            print(f"[*] … и ещё ссылок: {shown - 50}")
        if reopened:
            print(f"[*] Уже разобранных ваших ссылок открою заново: {reopened} (новые ссылки с них — в "
                  "очередь; уже разобранные внутренние страницы повторно не открываются)")
        if only_given and top_level and ns.urls:
            _adopt_unfinished(links, runs, batch_id, sorted(given_domains))
        args = build_run_args(ns, db)
        args.batch_id = batch_id
        slot = getattr(ns, "slot", None)
        if slot is not None:
            args.worker_slot = int(slot)
            args.url = f"воркер {slot}"
            if getattr(ns, "since", None):
                # начало всего прогона (родителя): «одна страница после 429» и stop — от него
                args.stop_since = float(ns.since)
                if getattr(args, "time_limit_seconds", None):
                    # лимит времени — от начала всего сбора: поднятая заново вкладка не начинает
                    # его отсчёт заново (D-101)
                    left = float(ns.since) + float(args.time_limit_seconds) - time.time()
                    args.time_limit_seconds = max(1, int(left))
        elif not ns.urls:
            from .queuefile import begin_queue_run
            from .settings import load_settings

            begin_queue_run(args, links, explicit_depth=ns.depth, settings=load_settings())
        if getattr(ns, "lock_held", False):
            args.lock_held = True
            args.stop_since = getattr(ns, "stop_since", None)
        if getattr(ns, "until_ts", None):
            left = max(1, int(ns.until_ts - time.time()))
            current = getattr(args, "time_limit_seconds", None)
            args.time_limit_seconds = left if current is None else min(int(current), left)
        if getattr(ns, "cdp_file", None):
            args.cdp_file = ns.cdp_file  # воркер режима «вкладки»: вкладка в общем браузере
        workers = int(getattr(ns, "workers", 1) or 1)
        if getattr(ns, "tabs", None):
            workers = int(ns.tabs)
        browsers = int(getattr(ns, "browsers", None) or 1)
        if slot is None:
            _warn_many(browsers, workers)
        if browsers > 1 and slot is None and parallel_mode(ns) == "tabs":
            db.close()
            db = None
            if os.environ.get(SEPARATE_BROWSERS_ENV, "") == "1":
                return _run_browsers(ns, args, browsers, max(1, workers))  # прежний вид: отдельные сборы
            return _run_browser_tabs(ns, args, browsers, max(1, workers))
        if workers > 1 and slot is None:
            db.close()
            db = None
            return _run_workers(ns, args, workers)
        activity_log("scraper_run", args.url, f"depth={args.crawl_depth} urls={len(ns.urls)}")
        return collector_main.run_capture(args, images, runs, links)
    finally:
        if db is not None:
            db.close()


def _adopt_unfinished(links, runs, batch_id: int, domains: list[str]) -> None:
    """``--only-given`` (D-102): в пачку — недоразобранное ваших сайтов и сайты, до которых не дошли.

    Ссылки пачек, которые сейчас разбирает другой идущий сбор, остаются ему.
    """
    try:
        busy = runs.active_batch_ids()
    except Exception:  # noqa: BLE001 — сбой проверки не мешает сбору: тогда не трогаем ничьи пачки
        busy = None
    if busy is None:
        print("[!] Не проверить идущие сборы — недоразобранное в пачку не добавляю")
        return
    got = links.adopt_into_batch(batch_id, domains, keep_batches=busy)
    print(f"[*] Только ваши ссылки и найденное от них (пачка {batch_id})")
    if got["domain"]:
        print(f"[*] Недоразобранных страниц ваших сайтов — в пачку: {got['domain']} "
              "(обход продолжится с них; разобранные повторно не открываются)")
    if got["unreached"]:
        print(f"[*] Сайты, которые вводили раньше, но до них не дошли: {got['unreached_sites']} "
              f"(стартовых ссылок {got['unreached']}) — тоже в этой пачке, вводить заново не нужно; "
              "сайты идут по очереди, такие — в первую очередь")
    print("[*] Остальная прежняя очередь (страницы других, уже начатых сайтов) не трогается и ждёт"
          + (f"; ссылки идущих сейчас сборов (пачки {', '.join(map(str, sorted(busy)))}) — им" if busy else ""))


MANY_PARALLEL = 8  # больше браузеров — предупреждение (может подвисать)
MANY_TABS = 32  # больше вкладок — подсказка: подбор сам сбавит при нехватке процессора, памяти, сети


def _warn_many(browsers: int, tabs: int) -> None:
    if browsers > MANY_PARALLEL:
        print(f"[!] Браузеров {browsers}: больше {MANY_PARALLEL} может вызвать зависания (память, процессор, "
              "сайты отвечают медленнее)", flush=True)
    if tabs > MANY_TABS:
        print(f"[*] Вкладок до {tabs}: подбор начнёт с малого и добавит, пока хватает процессора, памяти и "
              "скорости сети (--fixed-tabs — сразу все)", flush=True)


def child_process_options(label: Optional[str] = None) -> dict[str, Any]:
    """``Popen``-параметры вкладки (воркера) и дочернего сбора.

    * терминал не наследуют (``stdin=DEVNULL``): «два пробела» и ответы y/n читает только родитель, а
      соседи не переключают терминал в cbreak и не оставляют его без эха; труба задачи дашборда
      (Enter при капче, D-083) — наследуется как была;
    * сигналы — только от родителя: свои SIGINT/SIGHUP от терминала они не замечают
      (``outcomes.SIGNALS_FROM_PARENT_ENV``), SIGTERM родитель пересылает сам;
    * каждая строка вывода — с меткой (``[вкл N]``), чтобы в общем выводе было видно, чья она (F16).
    """
    from .console import LINE_PREFIX_ENV
    from .outcomes import SIGNALS_FROM_PARENT_ENV

    env = dict(os.environ)
    env[SIGNALS_FROM_PARENT_ENV] = "1"
    if label:
        outer = (os.environ.get(LINE_PREFIX_ENV) or "").strip().strip("[]")
        env[LINE_PREFIX_ENV] = f"[{outer} · {label}] " if outer else f"[{label}] "
    options: dict[str, Any] = {"env": env}
    if _has_tty():
        import subprocess

        options["stdin"] = subprocess.DEVNULL
        env.pop("PHOTO_PARSER_STDIN_PIPE", None)
    return options


def _exit_code(code: Optional[int]) -> int:
    """Код дочернего процесса для итога: убит сигналом (отрицательный) — «ошибка» (1), а не 247."""
    if code is None:
        return 1
    return 1 if code < 0 else int(code)


# прежний вид «браузеров × вкладок» (D-082): B отдельных сборов, у каждого свой браузер на T вкладок
SEPARATE_BROWSERS_ENV = "PHOTO_PARSER_SEPARATE_BROWSERS"


def _run_browser_tabs(ns: argparse.Namespace, args: argparse.Namespace, browsers: int, tabs: int) -> int:
    """B браузеров × T вкладок — один сбор до B·T вкладок (D-128).

    Раньше это были B отдельных сборов со своим браузером и подбором каждый: ни один не видел память всей
    машины, и при нехватке systemd-oomd убил их всех разом. Теперь один координатор (D-126): B·T — максимум
    вкладок, начинает по T вкладок на браузер, а сколько браузеров нужно — решает сам по замерам процессора и
    памяти; при нехватке памяти сбавляет вкладки и закрывает самую тяжёлую страницу (``mem_guard``).
    T = 1 — по одной вкладке на браузер (отдельные окна) так и остаётся. Прежний вид —
    ``PHOTO_PARSER_SEPARATE_BROWSERS=1``."""
    from .tabs_pace import MAX_TABS

    total = browsers * tabs
    if total > MAX_TABS:
        print(f"[!] Браузеров {browsers} × вкладок {tabs} = {total}: больше {MAX_TABS} вкладок не бывает — до {MAX_TABS}")
        total = MAX_TABS
    if getattr(ns, "tabs_per_browser", None) is None:
        if tabs == 1:
            ns.tabs_per_browser = 1  # «отдельные окна»: по одной вкладке на браузер, как просили
        else:
            ns.tabs_per_browser_start = tabs
    how = ("по одной вкладке в каждом браузере" if tabs == 1 and getattr(ns, "tabs_per_browser", None) == 1
           else f"начинаю по {tabs} вкладок на браузер, сколько браузеров нужно — решаю по замерам процессора и памяти")
    print(f"[*] Браузеров {browsers} × вкладок {tabs}: один сбор до {total} вкладок; {how}", flush=True)
    activity_log("scraper_browsers", "run", f"browsers={browsers} tabs={tabs} total={total} coordinator=one",
                 level="ok")
    return _run_workers(ns, args, total)


def _run_browsers(ns: argparse.Namespace, args: argparse.Namespace, browsers: int, tabs: int) -> int:
    """B браузеров × T вкладок (D-082): B параллельных сборов, у каждого свой браузер на T вкладок.

    Ссылки уже в общей очереди (поставил этот процесс); дочерние сборы — ``run --tabs T`` без
    ссылок, с теми же лимитами и пачкой (``--batch``), каждый берёт свой замок ``collector.lock.runN``.
    Очередь, аренды, «страниц одного сайта» и crawl-delay — общие на всех. Сигналы — всем.
    """
    import signal
    import subprocess

    from .locks import LockBusy, acquire_collector

    try:
        lock = acquire_collector(f"browsers x{browsers}")
    except LockBusy as busy:
        import main as collector_main

        print(f"[!] Не удалось занять замок сбора: pid={busy.holder.get('pid')}")
        # не 75: этот код юнит systemd понимает как «перезапусти на новый код»
        return collector_main.EXIT_BUSY
    common = worker_flags(ns, args)
    common = [c for c in common if c != "--no-profile"] + ["--no-profile", "--since", repr(time.time())]
    if getattr(ns, "fixed_tabs", False):
        common.append("--fixed-tabs")
    # B браузеров × T вкладок — задано человеком: у каждого дочернего сбора ровно один браузер
    common += ["--tabs-per-browser", str(tabs)]
    db_flag = ["--db", ns.db] if ns.db else []
    procs: list[subprocess.Popen] = []

    def forward(signum, frame):  # noqa: ARG001
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass

    previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    print(f"[*] Запускаю браузеров: {browsers}, вкладок в каждом: {tabs} (всего {browsers * tabs}); "
          "одну ссылку двое не откроют", flush=True)
    activity_log("scraper_browsers", "run", f"browsers={browsers} tabs={tabs}", level="ok")
    try:
        for number in range(browsers):
            cmd = [sys.executable, "-m", "scraper", *db_flag, "run", "--tabs", str(tabs), "--mode", "tabs", *common]
            procs.append(subprocess.Popen(cmd, **child_process_options(f"бр {number + 1}")))
            time.sleep(0.5)  # замки .runN и браузеры — по очереди
        codes = []
        for proc in procs:
            while True:
                try:
                    codes.append(_exit_code(proc.wait()))
                    break
                except KeyboardInterrupt:
                    forward(signal.SIGTERM, None)
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
        lock.release()
    bad = [c for c in codes if c not in (0, 4)]
    return max(bad) if bad else (4 if 4 in codes else 0)


def parallel_mode(ns: argparse.Namespace) -> str:
    """«Вкладки» или «окна»: ``--tabs N`` / ``--mode`` → settings.json (parallel_mode) → вкладки (D-079)."""
    from .shared_browser import normalize_mode

    if getattr(ns, "tabs", None):
        return "tabs"
    if getattr(ns, "mode", None):
        return normalize_mode(ns.mode)
    from .settings import load_settings

    return normalize_mode(load_settings().parallel_mode)


def _run_workers(ns: argparse.Namespace, args: argparse.Namespace, workers: int) -> int:
    """Родитель: держит главный lock сбора и запускает N процессов-воркеров.

    Режим «вкладки» (по умолчанию, D-079): родитель сам открывает *один* браузер, каждый
    воркер ведёт в нём свою вкладку (CDP). Режим «окна»: у каждого воркера свой Chromium.
    Дальше одинаково: свой слот-lock, общая очередь в SQLite через аренды и эксклюзивный
    захват (одну ссылку не откроют двое); на домене — до ``--per-site`` страниц сразу (по
    умолчанию одна), начала загрузок домена — не чаще его паузы / crawl-delay на всех вместе.
    Настройки (глубина, лимиты, пачка --only-given) вычислены здесь один раз и переданы явно.
    N — максимум: число работающих вкладок подбирается по скорости загрузки страниц, упавшие
    вкладки поднимаются заново (D-101, ``worker_pool``, ``tabs_pace``).
    SIGTERM/SIGINT пересылаются воркерам; код выхода — худший из воркеров.
    """
    import signal
    import subprocess

    import main as collector_main

    from .locks import LockBusy

    mode = parallel_mode(ns)

    try:
        from .locks import acquire_collector

        lock = acquire_collector(f"coordinator x{workers}")  # занят — параллельный сбор (D-082)
    except LockBusy as busy:
        print(f"[!] Сбор этого датасета уже идёт: pid={busy.holder.get('pid')}")
        return collector_main.EXIT_BUSY
    analysis_mode = getattr(ns, "analysis_mode", None) or getattr(args, "analysis_mode", None) \
        or "background"
    start_collect_analysis(analysis_mode)  # manual — координатор анализ не запускает
    from . import proc_stats, tab_metrics
    from .tab_shards import BrowserShards, SharedPlaywright

    # браузеры с сотней вкладок упираются в лимит открытых файлов (1024 по умолчанию) — поднять до жёсткого
    raised = proc_stats.raise_open_files_limit()
    if raised:
        print(f"[*] Лимит открытых файлов для браузеров: {raised[0]} → {raised[1]}")
    # D-128: каждая вкладка — в своей группе процессов (cgroup), вкладки одного браузера — в общем срезе:
    # systemd-oomd при нехватке памяти убьёт вкладку или браузер, а не весь сбор
    from .tab_scopes import TabScopes

    scopes = TabScopes()
    if scopes.enabled or sys.platform.startswith("linux"):
        print(scopes.describe(), flush=True)
    host = None
    shards = None
    playwright = None
    if mode == "tabs":
        playwright = SharedPlaywright()
        host = _open_shared_browser(args, workers, playwright=playwright)
        if host is None:
            playwright.close()
            lock.release()
            return collector_main.EXIT_FAILED
        per_browser = getattr(ns, "tabs_per_browser", None) or None
        shards = BrowserShards(lambda index: _shared_host(args, workers, index, playwright),
                               first=host, per_browser=per_browser, log=lambda line: print(line, flush=True),
                               start=getattr(ns, "tabs_per_browser_start", None))
    common = worker_flags(ns, args)
    since = time.time()
    from .shared_browser import last_run_id

    first_run = last_run_id(config.db_path())  # прогоны вкладок этого сбора — с номерами больше
    common += ["--since", repr(since)]
    stopping = {"flag": False}
    previous = {}
    lock_path = config_lock_path()
    auto = workers > 1 and not getattr(ns, "fixed_tabs", False) and getattr(args, "auto_tabs", True) is not False
    from . import live_tune, tabs_pace
    from .worker_pool import WorkerPool

    tabs_pace.remove_files(lock_path)  # журнал прошлого сбора с этим замком
    tab_metrics.remove(lock_path)
    live = live_tune.LiveReader(live_tune.live_path(lock_path))
    work = _work_probe(ns, args, since, live=live.values)
    supply_cache: dict = {"at": -1e18, "value": {}}
    pool_ref: dict = {}

    def supply() -> dict:
        """Вкладки и работа (D-126), раз в SUPPLY_SECONDS: живых, грузят страницу, сайтов можно взять."""
        now = time.monotonic()
        if now - supply_cache["at"] < SUPPLY_SECONDS:
            return supply_cache["value"]
        supply_cache["at"] = now
        pool_now = pool_ref.get("pool")
        alive = pool_now.alive() if pool_now is not None else []
        value: dict = {"alive": len(alive)}
        try:
            value["ready"] = int(work())
            value["busy"] = _busy_tabs(ns, [proc.pid for proc in alive])
        except Exception:  # noqa: BLE001 — база занята: решаем без этого
            pass
        supply_cache["value"] = value
        return value

    # подбор выключен — разрешено сразу все; файл разрешения пишется всегда: число вкладок можно
    # поменять на ходу (D-103), лишние вкладки уступают место по нему (over_limit)
    # подбор смотрит и на машину: процессор и свободная память (до 100 вкладок), и на работу (D-126)
    controller = tabs_pace.TabController(workers, start=None if auto else workers,
                                         resources=tabs_pace.machine_resources, supply=supply)
    if not auto:
        controller.note = "подбор выключен: работают все вкладки"
    # D-128: сторож памяти — каждые 2 с; тесно — не разгоняться, мало — сразу меньше вкладок, на грани — закрыть
    # самую тяжёлую страницу (раньше ядра и systemd-oomd). Подбор выключен — только последнее
    from . import mem_guard

    # подбор можно включить и выключить на ходу (live_tune) — сторож смотрит, включён ли он сейчас
    guard = mem_guard.MemoryGuard(down=lambda why: controller.force_down(why) if tuner.auto else None,
                                  log=lambda line: print(line, flush=True))
    controller.guard = guard

    def alive_slots() -> list[int]:
        pool_now = pool_ref.get("pool")
        if pool_now is None:
            return []
        return [slot for slot, proc in pool_now.procs.items() if proc.poll() is None]

    def write_state() -> None:
        state = controller.state()
        if shards is not None:
            state.update(shards.state(alive_slots()))
        state.update(guard.state())
        tabs_pace.write_allowed(state, tabs_pace.tabs_path(lock_path))

    write_state()
    reader = tabs_pace.PaceReader(tabs_pace.pace_path(lock_path))
    started_mono = time.monotonic()
    deadline = None
    if getattr(args, "time_limit_seconds", None):
        deadline = started_mono + float(args.time_limit_seconds)
    placed: dict[int, str] = {}

    def place(slot: int) -> bool:
        """Перед запуском вкладки: её браузер (самый свободный; нет места — ещё один браузер, D-126)."""
        if shards is None:
            return True
        if stopping["flag"]:
            return False
        path = shards.place(slot, alive_slots())
        if path is None:
            return False  # ни один браузер не открыть — вкладка подождёт
        placed[slot] = path
        write_state()  # место больше не «переезжает» — новая вкладка не уступит сразу
        return True

    def spawn(slot: int):
        db_flag = ["--db", ns.db] if ns.db else []
        cdp = ["--cdp-file", placed[slot]] if shards is not None and slot in placed else []
        cmd = [sys.executable, "-m", "scraper", *db_flag, "worker", "--slot", str(slot), *common, *cdp]
        options = child_process_options(f"вкл {slot + 1}")
        options["env"] = scopes.env(options["env"])
        browser = shards.slot_host.get(slot) if shards is not None else None
        proc = subprocess.Popen(scopes.wrap(cmd, slot=slot, browser=browser), **options)
        scopes.spawned(proc.pid)
        return proc

    pool = WorkerPool(
        workers, spawn,
        allowed=lambda: controller.allowed,
        has_work=work,
        deadline=deadline,
        exit_interrupted=collector_main.EXIT_INTERRUPTED,
        place=place if shards is not None else None,
        on_exit=lambda _slot, proc, code: scopes.exited(proc.pid, code, log=lambda line: print(line, flush=True)),
    )
    pool_ref["pool"] = pool
    sampler = proc_stats.ProcessSampler()
    metrics_file = tab_metrics.metrics_path(lock_path)
    metrics_at = {"t": -1e18}

    def metrics_tick() -> None:
        """Раз в METRICS_SECONDS: замер процессов и строка в журнал метрик; подбор числа вкладок на браузер."""
        now = time.monotonic()
        if now - metrics_at["t"] < tab_metrics.METRICS_SECONDS:
            return
        metrics_at["t"] = now
        slots = alive_slots()
        workers_map = {}
        if pool_ref.get("pool") is not None:
            for slot in slots:
                proc = pool.procs.get(slot)
                if proc is not None:
                    workers_map[proc.pid] = str(shards.slot_host.get(slot, 0)) if shards is not None else "0"
        try:
            sample = sampler.sample(workers_map, shards.profiles() if shards is not None else {})
        except Exception:  # noqa: BLE001 — замер не мешает сбору
            sample = None
        machine = tabs_pace.machine_resources("metrics")
        if shards is not None:
            message = shards.adapt(sample, machine, slots)
            if message:
                print(f"[*] Браузеры вкладок: {message}", flush=True)
            write_state()
        values = supply()
        state = controller.state()
        item = {"t": round(time.time(), 1), "allowed": controller.allowed, "max": controller.maximum,
                "alive": len(slots), "busy": values.get("busy"), "ready": values.get("ready"),
                "starved": controller.starved, "reason": controller.reason, "note": controller.note[:200],
                "paused": bool((live.values() or {}).get("paused")),
                "pages_per_min": (state.get("last") or {}).get("pages_per_min"),
                "timeouts": (state.get("last") or {}).get("timeouts"),
                "cpu": machine.get("cpu"), "mem_available_mb": (None if machine.get("mem_available") is None
                                                                else int(machine["mem_available"] // (1024 * 1024))),
                "psi_cpu": proc_stats.pressure("cpu"), "psi_memory": proc_stats.pressure("memory")}
        try:
            item["load1"] = round(os.getloadavg()[0], 2)
        except (OSError, AttributeError):
            pass
        if shards is not None:
            item.update(browsers=len(shards.open_hosts()), per_browser=shards.per_browser,
                        browsers_reason=shards.reason, browsers_note=shards.note[:200],
                        browsers_changed_recently=time.monotonic() - shards.changed_at < 600,
                        tabs_open=sum(h.worker_tabs() for h in shards.hosts.values()))
        if sample is not None:
            item.update(sample.as_dict())
            item["hosts"] = {str(int(k) + 1): v for k, v in sample.hosts.items()}
        item.update(guard.state())
        item["scopes"] = bool(scopes.enabled)
        item["why"] = tab_metrics.why_not_more(item)
        tab_metrics.append(metrics_file, item)
    tuner = live_tune.CoordinatorTuner(live, pool=pool, controller=controller, workers=workers, auto=auto,
                                       deadline=deadline, started=started_mono,
                                       log=lambda line: print(line, flush=True))

    def forward(signum, frame):  # noqa: ARG001
        stopping["flag"] = True
        pool.stopping = True
        for proc in pool.alive():
            try:
                proc.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass

    def step() -> None:
        """Раз в полсекунды: параметры на ходу; память; скорость загрузки → разрешённые вкладки; упавшие — поднять."""
        if tuner.step():
            write_state()
        before_guard = controller.allowed
        alert = guard.step(len(alive_slots()))
        if alert:
            print(f"[!] {alert}", flush=True)
            if controller.allowed != before_guard:
                print(f"[*] Вкладок в работе: {controller.allowed} из {controller.maximum} — {controller.note}",
                      flush=True)
                activity_log("tabs_pace", f"{before_guard}->{controller.allowed}", controller.note[:200])
            write_state()
        records = reader.read()
        if tuner.auto:
            for record in records:
                controller.feed(record)
            before = controller.allowed
            # лишние после сбавления ещё доделывают страницу — подождать их (без каскада сбавлений)
            settling = any(slot >= controller.allowed for slot in pool.procs)
            if controller.decide(settling=settling) is not None:
                write_state()
                if controller.allowed != before:
                    print(f"[*] Вкладок в работе: {controller.allowed} из {controller.maximum} — {controller.note}",
                          flush=True)
                    activity_log("tabs_pace", f"{before}->{controller.allowed}", controller.note[:200])
        metrics_tick()
        pool.poll()

    # Ctrl+C тоже пересылается (вкладкам — SIGTERM), а не прерывает вызов Playwright у общего браузера
    # и ожидание вкладок; координатор дочернего сбора (--browsers) слушает только родителя
    from .outcomes import SIGNALS_FROM_PARENT_ENV

    from_parent = os.environ.get(SIGNALS_FROM_PARENT_ENV) == "1"
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        terminal = sig in (signal.SIGHUP, signal.SIGINT)
        previous[sig] = signal.signal(sig, signal.SIG_IGN if from_parent and terminal else forward)
    per_site = clamp_per_site(getattr(args, "per_site", None))
    what = ("вкладок (браузеров — сколько нужно, по замерам)" if shards is not None and shards.auto
            else f"вкладок (по {shards.per_browser} в браузере)" if shards is not None
            else "браузеров (окон)")
    pace_note = (f"; начинаю с {controller.allowed} и добавляю, пока страницы грузятся быстро и полностью "
                 "(--fixed-tabs — сразу все)") if auto else ""
    print(f"[*] Запускаю {what}: до {workers} (страниц одного сайта сразу — не больше {per_site}; "
          f"одну ссылку двое не откроют; сайты — по очереди){pace_note}")
    activity_log("scraper_workers", "run", f"workers={workers} mode={mode} per_site={per_site} auto={auto}",
                 level="ok")
    try:
        pool.start()
        if shards is not None:
            _supervise_tabs(pool, shards, stopping, forward, step)
        else:
            while pool.pending():
                try:
                    time.sleep(0.5)
                    step()
                except KeyboardInterrupt:
                    forward(signal.SIGTERM, None)
            for proc in list(pool.procs.values()):
                proc.wait()
            pool.poll()
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
        if shards is not None:
            shards.close_all()
        if playwright is not None:
            playwright.close()
        tab_metrics.archive(lock_path, since)  # что было — в run/metrics/ (последние 10 сборов)
        tab_metrics.remove(lock_path)
        tabs_pace.remove_files(lock_path)
        live_tune.clear(lock_path)
        lock.release()
    _coordinator_summary(pool, first_run, since, host is not None)
    codes = [_exit_code(code) for code in pool.final_codes()]
    if any(code == collector_main.EXIT_INTERRUPTED for code in codes):
        return collector_main.EXIT_INTERRUPTED
    bad = [code for code in codes if code not in (0, collector_main.EXIT_INTERRUPTED)]
    return max(bad) if bad else 0


def _coordinator_summary(pool, first_run: int, since: float, tabs: bool) -> None:
    """Итог параллельного сбора одной строкой в конце (F16): страницы, фото, очередь, вкладки."""
    from .shared_browser import board_stats

    stats = board_stats(config.db_path(), first_run, since)
    what = "вкладок" if tabs else "окон"
    minutes = max(1, int(stats.get("elapsed") or 0) // 60)
    if stats.get("ok"):
        print(f"[+] Итог сбора: страниц разобрано {stats.get('parsed', 0)}, без контента {stats.get('failed', 0)}; "
              f"фото сохранено {stats.get('saved', 0)} (дубликатов {stats.get('dups', 0)}); "
              f"в очереди осталось {stats.get('queue', 0)}; {what} до {pool.maximum}, "
              f"поднято заново {pool.respawned}; {minutes} мин", flush=True)
    elif pool.respawned:
        print(f"[*] Упавших вкладок поднято заново: {pool.respawned}")
    activity_log("collect_summary", "workers",
                 " ".join(f"{k}={stats.get(k)}" for k in ("parsed", "failed", "saved", "dups", "queue", "elapsed"))
                 + f" respawned={pool.respawned}", level="ok")


def config_lock_path() -> str:
    return config.collector_lock_path()


def _work_probe(ns: argparse.Namespace, args: argparse.Namespace, since: float, *, live=None):
    """«Новая вкладка найдёт ссылку прямо сейчас?» — те же условия, что у воркера (без захвата).
    ``live()`` — параметры на ходу (D-103): глубина и «страниц одного сайта», пауза сбора."""
    from .settings import UNLIMITED_DEPTH

    whole = bool(getattr(args, "crawl_whole_site", False) or getattr(args, "same_domain_only", False))
    depth = int(getattr(args, "crawl_depth", 0) or 0)
    if whole and depth == 0:
        depth = UNLIMITED_DEPTH
    batch_id = getattr(args, "batch_id", None)
    per_site = clamp_per_site(getattr(args, "per_site", None))

    def probe() -> int:
        """Сколько вкладок прямо сейчас можно занять страницей (0 — некуда; D-126: раньше — да/нет)."""
        from .db import LinkRepository

        values = live() if live is not None else {}
        if values.get("paused"):
            return 0  # пауза: вкладки не поднимаются, пока её не снимут
        want_depth = depth
        if values.get("depth") is not None:
            want_depth = UNLIMITED_DEPTH if whole and int(values["depth"]) == 0 else int(values["depth"])
        want_site = int(values.get("per_site") or per_site)
        db = _open_db_read_only(ns.db)
        try:
            links = LinkRepository(db)
            allowed = links.seed_domains(batch_id) if whole else None
            # владелец «никто»: все живые аренды считаются чужими
            count = links.ready_page_slots(want_depth, min_depth=0, allowed_domains=allowed,
                                           busy_owner="coordinator:probe", per_site=want_site,
                                           solo_since=since, batch_id=batch_id)
            if count:
                return count
            # ссылки без домена (старые строки) — как раньше, «да/нет»
            return int(links.next_unparsed("", want_depth, min_depth=0, allowed_domains=allowed,
                                           busy_owner="coordinator:probe", per_site=want_site,
                                           solo_since=since, batch_id=batch_id) is not None)
        finally:
            db.close()

    return probe


# сколько вкладок грузят страницу и сколько сайтов можно взять — запросы к базе не чаще (D-126)
SUPPLY_SECONDS = 15.0


def _busy_tabs(ns: argparse.Namespace, pids: list[int]) -> int:
    """Сколько вкладок сбора (pid воркеров) держат живую аренду страницы — грузят, а не ждут работы."""
    import socket

    from .db import LinkRepository

    db = _open_db_read_only(ns.db)
    try:
        leases = LinkRepository(db).leases_by_owner()
    finally:
        db.close()
    host = socket.gethostname()
    return sum(1 for pid in pids if leases.get(f"{host}:{pid}"))


def _host_options(args: argparse.Namespace, workers: int) -> dict[str, Any]:
    from .browser import resolve_launch_profile

    user_data_dir, channel = resolve_launch_profile(
        user_data_dir=getattr(args, "user_data_dir", ""),
        system_profile=bool(getattr(args, "system_profile", False)),
        no_user_data_dir=bool(getattr(args, "no_user_data_dir", False)),
        channel=args.channel,
    )
    return {"headed": bool(args.headed), "channel": channel, "user_data_dir": user_data_dir,
            "profile_directory": getattr(args, "profile_directory", "Default") or "Default",
            "slow_mo": int(getattr(args, "slow_mo", 0) or 0),
            "device_scale_factor": float(getattr(args, "device_scale_factor", 2.0) or 2.0), "tabs": workers}


def _shared_host(args: argparse.Namespace, workers: int, index: int, playwright):
    """Браузер номер ``index`` + 1 сбора вкладками (D-126): одноразовый профиль, cookies — из базы."""
    from .shared_browser import ENDPOINT_SUFFIX, SharedBrowserHost

    options = _host_options(args, workers)
    options["user_data_dir"] = ""  # постоянный профиль — только у первого браузера (один Chromium на профиль)
    return SharedBrowserHost(**options, path=f"{config.collector_lock_path()}.b{index + 1}{ENDPOINT_SUFFIX}",
                             playwright=playwright, primary=False, label=f"браузер {index + 1}")


def _open_shared_browser(args: argparse.Namespace, workers: int, *, playwright=None):
    """Режим «вкладки»: один браузер на все вкладки.

    Профиль — постоянный профиль парсера ``~/.photo-parser/chrome-profile`` (или заданный в настройках):
    браузер помнит сайты, как настоящий. Одноразовый — только с ``--no-profile``; занят другим Chromium
    (второй сбор ``--browsers``) — тоже одноразовый, с предупреждением. Cookies в любом случае — из базы
    (``parser.cookie_jar``): загружаются на старте, сохраняются раз в минуту и при выходе.
    """
    from .shared_browser import SharedBrowserHost

    host = SharedBrowserHost(**_host_options(args, workers), playwright=playwright)
    try:
        try:
            host.open()
        except Exception as exc:  # noqa: BLE001
            if not host.profile_dir:
                raise
            # профиль заняли между проверкой и запуском (соседний сбор --browsers) или он испорчен:
            # одноразовый профиль, cookies — из базы
            print(f"[!] Профиль {host.profile_dir} не открылся ({type(exc).__name__}) — одноразовый профиль, "
                  "cookies сайтов — из базы")
            host.close()
            host.profile_dir = ""
            host.open()
    except Exception as exc:  # noqa: BLE001 — понятное сообщение вместо трассы
        print(f"[!] Общий браузер для вкладок не запустился: {type(exc).__name__}: {exc}")
        print("[!] Можно отдельными окнами: --mode windows (или «Окна» в дашборде)")
        host.close()
        return None
    return host


# столько секунд подряд без вкладок воркеров — браузер больше не нужен (воркеры докачивают)
TABS_IDLE_CLOSE_SECONDS = 5.0


def _supervise_tabs(pool, shards, stopping: dict, forward, step) -> None:
    """Пока воркеры живы (или упавших скоро поднимем): держать браузеры вкладок; упал — поднять заново
    (вкладки переподключатся). ``step`` — подбор числа вкладок и подъём упавших (D-101).

    Браузеров несколько (D-126): каждому — своя доля полусекунды на события. В браузере не осталось вкладок
    воркеров (разобрали страницы и докачивают по HTTP) — он закрывается сразу, не дожидаясь докачки;
    понадобится новой вкладке — откроется снова (``BrowserShards.place``).
    """
    import signal

    from .shared_browser import BOARD_REFRESH_SECONDS, HEADLESS_PROGRESS_SECONDS, board_stats

    seen: dict[int, bool] = {}
    idle_since: dict[int, float] = {}
    board_at = 0.0
    while pool.pending():
        usable = shards.open_hosts()
        if not usable:
            time.sleep(0.5)
            step()
            continue
        share = max(0.05, 0.5 / len(usable))
        broken = False
        for index in usable:
            host = shards.hosts[index]
            if host.pump(share):
                continue
            seen[index] = False
            idle_since.pop(index, None)
            if stopping["flag"]:
                host.release()  # остановка: браузер не поднимаем, воркеры выходят
            elif not host.restart("браузер закрылся"):
                others = [i for i in shards.open_hosts() if i != index]
                if others:
                    # D-128: этот браузер убивали чаще лимита (systemd-oomd / ядро при нехватке памяти) — закрыть его,
                    # вкладки переедут в другие браузеры; весь сбор из-за одного браузера не останавливается
                    from .tab_shards import FAILED_HOST_COOLDOWN

                    print(f"[!] Браузер {index + 1} падает слишком часто — закрываю его на "
                          f"{int(FAILED_HOST_COOLDOWN // 60)} мин; его вкладки переедут в другие браузеры", flush=True)
                    shards.retire(index)
                    continue
                print("[!] Общий браузер не поднять — останавливаю вкладки")
                broken = True
                break
        if broken:
            shards.release_all()
            forward(signal.SIGTERM, None)
            continue
        step()
        usable = shards.open_hosts()
        first = shards.hosts.get(0)
        headed = bool(first is not None and first.headed)
        now = time.monotonic()
        if usable and now - board_at >= (BOARD_REFRESH_SECONDS if headed else HEADLESS_PROGRESS_SECONDS):
            board_at = now
            lead = shards.hosts[usable[0]]
            stats = board_stats(config.db_path(), lead.first_run, lead.started)
            total = sum(shards.hosts[i].worker_tabs() for i in usable)
            pace = _pace_board(pool)
            for number, index in enumerate(usable):
                host = shards.hosts[index]
                host._board_at = 0.0  # noqa: SLF001 — сводка посчитана здесь один раз на все браузеры
                host.primary = number == 0  # строку прогресса без окна — один раз
                host.refresh_board(pace=pace, stats=stats, tabs_open=total)
        for index in usable:
            host = shards.hosts[index]
            host.save_cookies()  # cookies сайтов — в базу раз в минуту (и при выходе)
            if host.worker_tabs() or (pool.respawn_at and index == usable[0]):
                seen[index] = bool(host.worker_tabs()) or seen.get(index, False)
                idle_since.pop(index, None)
            elif seen.get(index):
                idle_since.setdefault(index, time.monotonic())
                if time.monotonic() - idle_since[index] >= TABS_IDLE_CLOSE_SECONDS:
                    what = "общий браузер" if len(shards.hosts) == 1 else f"браузер {index + 1}"
                    print(f"[*] Вкладки разобрали свои страницы — закрываю {what} "
                          "(загрузки докачиваются без него)")
                    host.release()
                    host.idle_closed = True  # понадобится новой вкладке — откроется снова (place)
                    seen[index] = False
                    idle_since.pop(index, None)
    for proc in list(pool.procs.values()):
        proc.wait()
    pool.poll()


def _pace_board(pool) -> dict:
    """Для таблички общего браузера: сколько вкладок работает, сколько разрешено, почему."""
    from . import tabs_pace

    out = {"tabs_running": len(pool.alive()), "tabs_max": pool.maximum,
           "tabs_respawned": pool.respawned}
    allowed = tabs_pace.read_allowed(tabs_pace.tabs_path(config_lock_path()))
    if allowed is not None:
        out["tabs_allowed"] = allowed
        try:
            with open(tabs_pace.tabs_path(config_lock_path()), encoding="utf-8") as fh:
                out["tabs_note"] = str(json.load(fh).get("note") or "")[:200]
        except (OSError, ValueError):
            pass
    return out


def worker_flags(ns: argparse.Namespace, args: argparse.Namespace, *,
                 cdp_file: Optional[str] = None) -> list[str]:
    """Флаги воркера: всё, что родитель уже вычислил (глубина, лимиты, режимы)."""
    common: list[str] = ["--depth", str(args.crawl_depth), "--max-pages", str(args.max_pages)]
    for flag, enabled in (("--fast", ns.fast), ("--whole-site", ns.whole_site)):
        if enabled:
            common.append(flag)
    common.append("--headed" if args.headed else "--headless")
    if ns.time_limit is not None or getattr(args, "time_limit_seconds", None) is not None:
        common += ["--time-limit", str(args.time_limit_seconds)]
    if ns.max_attempts is not None:
        common += ["--max-attempts", str(ns.max_attempts)]
    if ns.captcha_timeout is not None:
        common += ["--captcha-timeout", str(ns.captcha_timeout)]
    common += ["--per-site", str(clamp_per_site(getattr(args, "per_site", None)))]
    if getattr(args, "batch_id", None) is not None:
        common += ["--batch", str(args.batch_id)]
    video = getattr(ns, "video_mode", None) or getattr(args, "video_mode", None)
    if video:
        common += ["--video", video]
    analysis = getattr(ns, "analysis_mode", None) or getattr(args, "analysis_mode", None)
    if analysis:
        common += ["--analysis", analysis]
    # один профиль Chrome нельзя открыть двумя процессами — воркерам одноразовые
    # (в режиме «вкладки» профиль у общего браузера родителя, воркер своего не открывает)
    common.append("--no-profile")
    if cdp_file:
        common += ["--cdp-file", cdp_file]
    return common


def cmd_add(ns: argparse.Namespace) -> int:
    """Поставить ссылки в очередь без обхода."""
    from .db import LinkRepository
    from .queuefile import add_urls

    _bootstrap()
    db = _open_db(ns.db, verbose=False)
    try:
        result = add_urls(LinkRepository(db), list(ns.urls), force=ns.force)
    finally:
        db.close()
    for url in result.added:
        print(f"[+] в очереди: {url}")
    for url, status in result.known:
        label = "ждёт в очереди" if status in (None, "parsing", "failed", "captcha") else status
        hint = " (--force — разобрать заново)" if status == "parsed" else ""
        print(f"[*] уже в базе: {url} — {label}{hint}")
    for raw in result.skipped:
        print(f"[!] не страница, пропускаю: {raw}")
    print(f"[+] новых в очереди: {len(result.added)}"
          + (f", возвращено на повторный разбор: {result.reset}" if result.reset else "")
          + ". Разобрать: python -m scraper run (или автосбор: python -m scraper watch)")
    return EXIT_OK


def cmd_watch(ns: argparse.Namespace) -> int:
    """Автосбор: одна блокировка на всю сессию, прогоны по мере появления работы."""
    import main as collector_main

    from .db import LinkRepository
    from .locks import LockBusy
    from .outcomes import graceful_signals
    from .queuefile import begin_queue_run, due_count, effective_depth, import_queue, print_import_result
    from .settings import load_settings
    from .watch import clear_stop, parse_until, requeue_stale_seeds, watch_loop

    _bootstrap()
    try:
        until = parse_until(ns.until) if ns.until else None
    except ValueError as exc:
        print(f"[!] {exc}")
        return EXIT_PROBLEMS
    try:
        from .locks import acquire_collector

        lock = acquire_collector("watch")
    except LockBusy as busy:
        print(f"[!] Сбор этого датасета уже идёт: pid={busy.holder.get('pid')} "
              f"({busy.holder.get('purpose', '?')}). Остановить: python -m scraper stop")
        return collector_main.EXIT_BUSY
    started = time.time()
    db = _open_db(ns.db, verbose=False)
    links = LinkRepository(db)
    print(f"[*] Автосбор: слежу за {config.queue_file_path()} и очередью; "
          f"интервал {ns.interval} с" + (f", до {ns.until}" if ns.until else ""))
    activity_log("watch_start", config.queue_file_path(), f"interval={ns.interval}", level="ok")
    # окружение под код (фоновая докачка); новая версия кода — только сообщение: автосбор не прерываем (D-077)
    from . import upkeep

    upkeep.start(restart=None, label="автосбор")
    start_collect_analysis(ns.analysis_mode or _configured_analysis_mode())

    def import_file() -> None:
        result = import_queue(links)
        if result.added or result.repaired or result.skipped:
            print_import_result(result)

    def queue_depth() -> tuple[int, Optional[list[str]]]:
        probe = build_run_args(_as_run_ns(ns), db)
        begin_queue_run(probe, links, explicit_depth=ns.depth, settings=load_settings(),
                        import_file=False, log=lambda _m: None)
        same = bool(getattr(probe, "crawl_whole_site", False) or getattr(probe, "same_domain_only", False))
        return effective_depth(probe), (links.seed_domains() if same else None)

    def due() -> int:
        depth, allowed = queue_depth()
        return due_count(links, depth, allowed_domains=allowed)

    def run_once() -> int:
        run_ns = _as_run_ns(ns)
        run_ns.lock_held = True
        run_ns.stop_since = started
        run_ns.until_ts = until
        try:
            return int(cmd_run(run_ns) or 0)
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 — один прогон не роняет автосбор
            from .errors import report_exc

            report_exc("watch_run", "очередь", exc)
            print(f"[!] Автосбор: прогон упал ({type(exc).__name__}: {exc}) — продолжу после паузы")
            return 1

    recrawl = (lambda: requeue_stale_seeds(links, ns.recrawl_days)) if ns.recrawl_days else None
    from . import live_tune

    live = live_tune.LiveReader(live_tune.live_path(config.collector_lock_path()))
    code = EXIT_OK
    try:
        with graceful_signals():
            code = watch_loop(due=due, run_once=run_once, import_queue=import_file, started=started,
                              interval=max(1.0, float(ns.interval)), until=until, recrawl=recrawl,
                              housekeeping=lambda: (_daily_backups(), _drain_due_downloads(db, started)),
                              time_limit=lambda: live.values().get("time_limit"))
    except KeyboardInterrupt:
        print("\n[*] Автосбор остановлен (Ctrl+C / сигнал); недоразобранное — в очереди")
    finally:
        db.close()
        clear_stop()
        lock.release()
        activity_log("watch_stop", config.queue_file_path(), "", level="ok")
    return code


def _drain_due_downloads(db: Any, started: float) -> None:
    """Между прогонами автосбора: повторы загрузок, срок которых настал (до 10 за ~сутки)."""
    from .downloader import drain_due
    from .watch import stop_requested

    drain_due(db, seconds=120.0, should_stop=lambda: stop_requested(started))


def _daily_backups() -> None:
    """Каждый круг автосбора: копия обеих баз раз в сутки (UTC; дёшево, если за сегодня уже есть)
    и сверка Excel/domains.xlsx с базой."""
    from . import domains_file
    from .db_maintenance import backup_daily

    domains_file.sync_collector(config.db_path(), log=print)

    for path in (config.db_path(), config.analysis_db_path()):
        if os.path.isfile(path):
            res = backup_daily(path)
            if res["created"]:
                print(f"[*] Ежедневная копия базы: {res['path']}")


def _configured_analysis_mode() -> str:
    """Режим анализа из настроек: background (по умолчанию) | manual | idle."""
    try:
        from .settings import load_settings

        mode = load_settings().analysis_mode
    except Exception:  # noqa: BLE001 — битые настройки не мешают сбору
        mode = None
    return mode if mode in ANALYSIS_MODES else "background"


def _as_run_ns(ns: argparse.Namespace) -> argparse.Namespace:
    """Флаги watch → флаги run без URL."""
    fields = dict(urls=[], force=False, workers=1, slot=None, db=ns.db, depth=ns.depth,
                  max_pages=ns.max_pages, whole_site=ns.whole_site, time_limit=ns.time_limit,
                  max_attempts=ns.max_attempts, headed=ns.headed, captcha_timeout=ns.captcha_timeout,
                  pause_after_load=False, video_mode=ns.video_mode, analysis_mode=ns.analysis_mode,
                  no_profile=ns.no_profile, fast=ns.fast, per_site=None, only_given=False,
                  urls_file=None)
    return argparse.Namespace(**fields)


def cmd_monitor(ns: argparse.Namespace) -> int:
    """Бесконечный парсинг сайтов (parser/monitor.py, D-080)."""
    from . import monitor

    action = ns.monitor_action
    if action == "run":
        return monitor.run(ns)
    _bootstrap()
    sites = monitor.load_sites()
    if action == "list":
        print(monitor.format_lines(sites) or "(список пуст)")
        return EXIT_OK
    if action == "set":
        if ns.lines is not None:
            text = ns.lines
        elif ns.file:
            with open(ns.file, encoding="utf-8") as fh:
                text = fh.read()
        else:
            text = sys.stdin.read()
        new, bad = monitor.parse_lines(text)
        for line in bad:
            print(f"[!] не понял строку: {line}")
        monitor.save_sites(new)
        monitor.record_categories(new)
        print(f"[+] сайтов в списке: {len(new)} ({monitor.config_path()})")
        return EXIT_OK if not bad else 3
    if not ns.target:
        print("[!] нужен адрес головной страницы")
        return 2
    line = ns.target + (f" {ns.interval:g}" if ns.interval else f" {monitor.DEFAULT_INTERVAL_MIN:g}") + (
        f" {ns.revisit:g}" if ns.revisit else "")
    parsed, bad = monitor.parse_lines(line)
    if bad or not parsed:
        print(f"[!] не понял адрес: {ns.target}")
        return 2
    site = parsed[0]
    rest = [s for s in sites if s.domain != site.domain]
    monitor.save_sites(rest + [site] if action == "add" else rest)
    if action == "add":
        monitor.record_categories([site])
    print(f"[+] {'добавлен' if action == 'add' else 'убран'}: {site.domain}; сайтов в списке: "
          f"{len(rest) + (1 if action == 'add' else 0)}")
    return EXIT_OK


def _any_collecting() -> bool:
    from .locks import any_collecting

    return any_collecting()


def cmd_stop(ns: argparse.Namespace) -> int:
    """Мягко остановить все идущие сборы (run, watch, координаторы, параллельные сборы — D-082).

    Мягко: просьба (файл остановки) и SIGTERM — сбор дособирает текущую страницу и выходит (D-079).
    ``--now``: второй SIGTERM — сразу, текущая страница вернётся в очередь.
    """
    import signal

    from .locks import collecting_holders, is_locked
    from .watch import clear_stop, request_stop

    from .captcha import quarantine

    # остановили сбор — и автопродолжение после карантина капчи не запускает новых, пока не запустят сбор
    # уже на паузе (кнопка в дашборде) — причину оставляем ту, что видна человеку
    if quarantine.auto_held() is None:
        quarantine.hold_auto("python -m scraper stop")
    holders = collecting_holders()
    if not holders:
        print("[*] Сбор не идёт — останавливать нечего")
        clear_stop()
        return EXIT_OK
    from .outcomes import SECOND_SIGNAL_GAP_SECONDS

    request_stop(now=ns.now)
    signalled: list[int] = []
    for holder in holders:
        pid = holder.get("pid")
        what = f"pid {pid or '?'} ({holder.get('purpose', 'сбор')})"
        try:
            # свой процесс сигналом не трогаем (замок держит тот, кто просит остановку, — тест,
            # встроенный вызов): ему хватит файла-просьбы, сигнал убил бы его самого
            if pid and int(pid) != os.getpid():
                os.kill(int(pid), signal.SIGTERM)
                signalled.append(int(pid))
            print(f"[*] {what}: " + ("остановить сразу" if ns.now else "остановиться после текущей страницы"))
        except OSError as exc:
            print(f"[!] {what}: не удалось послать сигнал: {exc}")
        activity_log("stop_request", holder.get("path", ""), what, level="warn")
    if ns.now and signalled:
        # второй сигнал — без ожидания конца страницы; раньше «окна повтора» он считался бы тем же
        # стопом (systemd шлёт SIGTERM всем процессам службы, координатор пересылает ещё раз)
        time.sleep(SECOND_SIGNAL_GAP_SECONDS + 0.5)
        for pid in signalled:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    paths = [h["path"] for h in holders]
    deadline = time.monotonic() + max(0.0, float(ns.wait))
    while time.monotonic() < deadline and any(is_locked(p) for p in paths):
        time.sleep(0.5)
    if not any(is_locked(p) for p in paths):
        clear_stop()
        print("[+] Сбор остановлен. Продолжить: python -m scraper run (или watch)")
        return EXIT_OK
    if ns.wait:
        print(f"[*] За {int(ns.wait)} с ещё не остановился: дособирает страницу (или ждёт капчу). "
              "Сразу: python -m scraper stop --now")
    return EXIT_PROBLEMS if ns.wait else EXIT_OK


def cmd_tune(ns: argparse.Namespace) -> int:
    """Параметры идущего сбора на ходу (D-103): ``tune ключ=значение … [--collect N|all] [--show]``.

    Значения — в ``<замок>.live.json`` каждого выбранного сбора; применяются со следующей страницы.
    ``pause_domains`` / ``resume_domains`` — сразу в базе, для всех сборов.
    """
    from . import live_tune

    _bootstrap()
    try:
        req = live_tune.parse_pairs(list(ns.pairs or []))
    except ValueError as exc:
        print(f"[!] {exc}")
        return 2
    collects = live_tune.running_collects()
    code = EXIT_OK
    changing = bool(req.values) or bool(ns.reset)
    if changing:
        if not collects:
            print("[!] Сбор сейчас не идёт — менять нечего (параметры действуют только на идущий сбор; "
                  "для следующих — настройки сбора)")
            code = EXIT_PROBLEMS
        else:
            try:
                chosen = live_tune.select(collects, ns.collect)
            except ValueError as exc:
                print(f"[!] {exc}")
                return 2
            for item in chosen:
                if str(item.get("purpose") or "").startswith("browsers"):
                    # родитель --browsers файл параметров не читает: работают его дочерние сборы
                    others = [str(c["number"]) for c in collects if c is not item
                              and not str(c.get("purpose") or "").startswith("browsers")]
                    if len(chosen) == 1:
                        print(f"[!] Сбор {item['number']} — родитель --browsers, сам страниц не открывает; "
                              "параметры — его окнам: " + (f"--collect {' / '.join(others)} или --collect all"
                                                            if others else "--collect all"))
                        code = EXIT_PROBLEMS
                    continue
                before = dict(item["values"])
                try:
                    item["values"] = live_tune.write_values(live_tune.live_path(item["path"]), req.values,
                                                            since=item.get("started_at"), reset=bool(ns.reset))
                except OSError as exc:
                    print(f"[!] Сбор {item['number']}: не записать {live_tune.live_path(item['path'])}: {exc}")
                    code = EXIT_PROBLEMS
                    continue
                changes = live_tune.describe_changes(before, item["values"]) or ["без изменений"]
                print(f"[+] Сбор {item['number']} (pid {item.get('pid') or '?'}, {item['purpose']}): "
                      f"{'; '.join(changes)} — со следующей страницы")
                activity_log("live_tune", item["path"], "; ".join(changes)[:300], level="ok")
    if req.pause_domains or req.resume_domains:
        db = _open_db(ns.db, verbose=False)
        try:
            if req.pause_domains:
                live_tune.pause_domains(db, req.pause_domains)
                print(f"[+] Сайты на паузе (для всех сборов, до снятия): {', '.join(req.pause_domains)}; "
                      "открытая сейчас страница доделывается")
            if req.resume_domains:
                resumed = live_tune.resume_domains(db, req.resume_domains)
                rest = [d for d in req.resume_domains if d not in resumed]
                if resumed:
                    print(f"[+] Пауза снята: {', '.join(resumed)}")
                if rest:
                    print(f"[*] Не были на паузе: {', '.join(rest)}")
        finally:
            db.close()
    if ns.show or not (changing or req.pause_domains or req.resume_domains):
        _show_tune(collects, ns.db)
    return code


def _show_tune(collects: list[dict[str, Any]], db_path: Optional[str] = None) -> None:
    from . import live_tune, tabs_pace

    if not collects:
        print("[*] Сбор сейчас не идёт")
    for item in collects:
        since = item.get("started_at")
        when = time.strftime("%d.%m %H:%M", time.localtime(float(since))) if since else "?"
        print(f"[*] Сбор {item['number']}: pid {item.get('pid') or '?'}, {item['purpose']}, с {when}")
        print(f"    на ходу: {live_tune.describe(item['values'])}")
        if tabs_pace.read_allowed(tabs_pace.tabs_path(item["path"])) is not None:
            try:
                with open(tabs_pace.tabs_path(item["path"]), encoding="utf-8") as fh:
                    state = json.load(fh)
                print(f"    вкладок работает: {state.get('allowed', '?')} из {state.get('max', '?')} — "
                      f"{state.get('note', '')}")
            except (OSError, ValueError):
                pass
    try:
        db = _open_db_read_only(db_path)
    except Exception:  # noqa: BLE001 — базы нет / старая схема: паузы сайтов не покажем
        db = None
    if db is not None:
        try:
            paused = live_tune.paused_domains(db)
        except Exception:  # noqa: BLE001
            paused = []
        finally:
            db.close()
        if paused:
            print(f"[*] Сайты на паузе вручную: {', '.join(paused)} (снять: tune resume_domains=…)")
    print("[*] Ключи: " + ", ".join(live_tune.known_keys())
          + "; пустое значение (ключ=) — как при запуске; --reset — всё как при запуске")


_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def cmd_serve(ns: argparse.Namespace) -> int:
    """Дашборд (127.0.0.1) с разделом «Разметка»; работает, пока не нажмут Ctrl+C (или SIGTERM службы)."""
    import signal as _signal
    import time as _time

    from .dashboard.server import start_dashboard

    host = (getattr(ns, "host", "") or "").strip()
    if host and host not in _LOOPBACK:
        if not getattr(ns, "allow_remote", False):
            print(f"[!] --host {host}: дашборд без пароля станет доступен всей сети (просмотр фото, запуск "
                  "задач). Нужен явный флаг --allow-remote. Безопаснее SSH-туннель:\n"
                  "    ssh -N -L 8765:127.0.0.1:8765 user@сервер   → http://127.0.0.1:8765/", file=sys.stderr)
            return 2
        print(f"[!] ВНИМАНИЕ: дашборд слушает {host} — без пароля, для всех, кто видит этот адрес. "
              "Закройте порт брандмауэром для чужих или используйте SSH-туннель.", flush=True)

    def _stop(_signum, _frame):  # systemctl stop: выйти так же чисто, как по Ctrl+C
        raise KeyboardInterrupt

    try:
        _signal.signal(_signal.SIGTERM, _stop)
    except (ValueError, OSError):  # не главный поток (тесты)
        pass
    handle = start_dashboard(db_path=ns.db or None, port=getattr(ns, "port", None), host=host or None,
                             allow_hosts=getattr(ns, "allow_host", None) or ())
    print(f"[+] Дашборд: {handle.url}", flush=True)
    print(f"[+] Разметка: {handle.url.rstrip('/')}/review")
    if not host or host in _LOOPBACK:
        print(f"[*] С другого компьютера — SSH-туннелем: ssh -N -L {handle.port}:127.0.0.1:{handle.port} "
              f"user@этот-сервер, затем http://127.0.0.1:{handle.port}/")
    if getattr(ns, "with_analysis", False):
        # служба: при старте — разобрать то, что ещё не разобрано (сбор потом запускает свой анализ сам)
        from .analysis_background import start_background_analysis

        start_background_analysis(log=lambda text: print(text, flush=True))
    # окружение под код и перезапуск на новый код, когда сбор и анализ не идут (D-077)
    from . import upkeep
    from .dashboard.server import current_handle, restart_in_place, restart_pending

    upkeep.start(restart=lambda reason: restart_in_place(current_handle() or handle, reason),
                 label="службу" if _inside_service() else "дашборд")
    print("[*] Ctrl+C — остановить", flush=True)
    try:
        while handle.alive or restart_pending():
            _time.sleep(1)
            handle = current_handle() or handle
    except KeyboardInterrupt:
        print()
    finally:
        handle.stop()
    return EXIT_OK


def _inside_service() -> bool:
    from .service import inside_service

    return inside_service()


def cmd_service(ns: argparse.Namespace) -> int:
    from .service import main as service_main

    return service_main([ns.service_action, *(getattr(ns, "extra", None) or [])])


def cmd_browser(ns: argparse.Namespace) -> int:
    from .browsers import main as browsers_main

    return browsers_main([ns.browser_action, *(getattr(ns, "extra", None) or [])])


def cmd_env(ns: argparse.Namespace) -> int:
    from .envsync import main as env_main

    return env_main([ns.env_action, *(getattr(ns, "extra", None) or [])])


def cmd_status(ns: argparse.Namespace) -> int:
    from .maintenance import status

    if not os.path.isfile(ns.db or config.db_path()):
        print(f"[*] Базы ещё нет ({ns.db or config.db_path()}): сбор не запускался. "
              "Начать: python -m scraper add URL, затем run (или watch)")
        return EXIT_OK
    try:
        db = _open_db_read_only(ns.db)
    except SchemaNeedsMigrate as exc:
        print(f"[!] {exc}")
        return EXIT_PROBLEMS
    try:
        data = status(db)
        if ns.all:
            from .overview import overview

            data["overview"] = overview(db)
    finally:
        db.close()
    if ns.json:
        print(json.dumps(data, ensure_ascii=False, indent=1, default=str))
        return EXIT_OK

    print(f"БД: {data['db']} (схема v{data['schema']})")
    pid = data.get("collector_running_pid")
    print(f"Сбор сейчас: {'идёт, pid ' + str(pid) if pid else 'не идёт'}")
    print(f"Ссылки: {data['links']}")
    print(f"Картинки (строки по статусам): {data['images']}")
    print(f"Файлов по содержимому (image_files): {data['image_files']}")
    if data["downloads"]:
        print(f"Очередь загрузок: {data['downloads']}")
    for site in data["paused_domains"]:
        left = int(float(site["until"] or 0) - time.time())
        print(f"Пауза домена {site['domain']}: ещё {max(0, left)} с "
              f"(капч {site['captcha_hits']}, ошибок подряд {site['errors']})")
    for run in data["runs"]:
        stats = run.get("stats_json") or ""
        print(f"Прогон {run['run_id']}: {run['status']} {run['started_at']} → "
              f"{run['finished_at'] or '…'}; сохранено {run['saved']}"
              f"{'; ' + run['stop_reason'] if run['stop_reason'] else ''}"
              f"{'; ' + stats if stats and not ns.all else ''}")
    if "disk_free_mb" in data:
        print(f"Свободно на диске: {data['disk_free_mb']} МБ")
    if ns.all:
        from .overview import render

        print()
        print(render(data["overview"]))
    return EXIT_OK


def cmd_retry_failed(ns: argparse.Namespace) -> int:
    from .db import LinkRepository

    statuses = ["failed", "dead"]
    if ns.captcha:
        statuses.append("captcha")
    if ns.gone:
        statuses.append("gone")
    db = _open_db(ns.db)
    try:
        n = LinkRepository(db).retry_failed(statuses=statuses, domain=ns.domain)
        from .db import DownloadRepository

        downloads = DownloadRepository(db).retry_failed(domain=ns.domain)  # --domain — и для загрузок
    finally:
        db.close()
    print(f"[+] Вернул в очередь страниц: {n} ({', '.join(statuses)}), загрузок: {downloads}")
    return EXIT_OK


def cmd_retry_sites(ns: argparse.Namespace) -> int:
    """D-132: ссылки, прошедшие сбор с ошибкой (403, запрет с IP, капча, …), — список в файл, снова в очередь
    отдельной пачкой и сразу собрать только её (``run --batch``). Разобранное не трогается."""
    from . import error_sites, locks
    from .db import LinkRepository, RunRepository, SiteRepository

    try:
        kinds = error_sites.parse_kinds(ns.kinds)
    except ValueError as exc:
        print(f"[!] --kinds: {exc}")
        return EXIT_PROBLEMS
    run_args = list(ns.run_args or [])
    if run_args[:1] == ["--"]:
        run_args = run_args[1:]
    run_ns = None
    if not (ns.list or ns.no_run):
        try:
            run_ns = build_parser().parse_args(["run", "--batch", "0", *run_args])
        except SystemExit:
            print(f"[!] не понял флаги сбора после --: {' '.join(run_args)}")
            return EXIT_PROBLEMS
        if run_ns.urls or getattr(run_ns, "urls_file", None) or run_ns.only_given or run_ns.force:
            print("[!] после -- — только флаги сбора (вкладки, браузеры, лимиты), без ссылок, --only-given, --force")
            return EXIT_PROBLEMS
        if locks.any_collecting():
            # сборы делят одну очередь (D-102): идущий может взять часть этих ссылок — они не пропадут
            print("[*] Уже идёт другой сбор — этот пойдёт рядом и возьмёт только свою пачку")
    db = _open_db(ns.db)
    try:
        found = error_sites.find(db, kinds, domain=ns.domain)
        print(f"[*] Ссылки, прошедшие сбор с ошибкой{' (домен ' + ns.domain + ')' if ns.domain else ''} "
              "(→ — выбранные виды):")
        for line in error_sites.summary_lines(found, kinds):
            print(line)
        if ns.list:
            return EXIT_OK
        if not found.rows:
            print("[*] Выбранных ссылок нет — нечего возвращать")
            return EXIT_OK
        path = error_sites.save_list(found.rows, ns.out or error_sites.default_path(kinds),
                                     note=f"виды: {', '.join(kinds)}")
        print(f"[+] Список ({len(found.rows)} ссылок, сайтов {len(found.domains)}) сохранён: {path}")
        busy = RunRepository(db).active_batch_ids()
        done = error_sites.reopen(LinkRepository(db), SiteRepository(db), found.rows, busy_batches=busy)
    finally:
        db.close()
    print(f"[+] Снова в очереди (пачка {done.batch_id}): ссылок с ошибкой {done.links}, "
          f"ещё не пробованных страниц тех же сайтов {done.pending}")
    if done.sites_resumed:
        print(f"[*] Снята пауза / метка «запрещено с IP» у сайтов: {len(done.sites_resumed)}")
    if done.sites_kept_paused:
        print(f"[!] На паузе вручную — не трогаю ({len(done.sites_kept_paused)}): "
              + ", ".join(done.sites_kept_paused[:10]) + (" …" if len(done.sites_kept_paused) > 10 else ""))
    print("[*] Не пустит снова — ссылки вернутся в карантин («Запрещено подключение с IP сервера»), не пропадут")
    if run_ns is None:
        print(f"[*] Собрать только их: python -m scraper run --batch {done.batch_id} (или любой обычный сбор — "
              "они в общей очереди)")
        return EXIT_OK
    run_ns.batch = done.batch_id
    run_ns.db = ns.db
    print(f"[*] Собираю только эту пачку: python -m scraper run --batch {done.batch_id} {' '.join(run_args)}".rstrip())
    return cmd_run(run_ns)


def cmd_verify(ns: argparse.Namespace) -> int:
    from .maintenance import verify

    try:
        db = _open_db_read_only(ns.db)
    except SchemaNeedsMigrate as exc:
        print(f"[!] {exc}")
        return EXIT_PROBLEMS
    try:
        report = verify(db, hash_files=ns.hash,
                        lock_held_by_other=_any_collecting())
    finally:
        db.close()
    print(report.render())
    return EXIT_OK if report.ok else EXIT_PROBLEMS


def cmd_sweep(ns: argparse.Namespace) -> int:
    from .locks import LockBusy, ProcessLock
    from .maintenance import sweep

    if ns.apply:
        db = _open_db(ns.db, verbose=False)
    else:
        # отчёт без --apply — только чтение: не мигрирует и не трогает байты БД
        try:
            db = _open_db_read_only(ns.db)
        except SchemaNeedsMigrate as exc:
            print(f"[!] {exc}")
            return EXIT_PROBLEMS
    try:
        if ns.apply:
            # уборка только когда сборщик не пишет файлы
            try:
                if _any_collecting():  # параллельный сбор (D-082) пишет файлы
                    raise LockBusy(config.collector_lock_path(), None)
                with ProcessLock(config.collector_lock_path(), purpose="sweep"):
                    report = sweep(db, apply=True)
            except LockBusy as busy:
                print(f"[!] Идёт сбор (pid {busy.holder.get('pid')}) — sweep --apply позже")
                return EXIT_PROBLEMS
        else:
            report = sweep(db, apply=False)
    finally:
        db.close()
    print(report.render())
    return EXIT_OK


def cmd_renumber_files(ns: argparse.Namespace) -> int:
    """Старые сырые файлы (папки ab/cd по sha256) — плоско, по номеру фото (D-096)."""
    from .renumber import Busy, run_renumber

    try:
        report = run_renumber(apply=ns.apply, db_path=ns.db or None)
    except Busy as exc:
        print(f"[!] {exc}")
        return EXIT_PROBLEMS
    print(report.render())
    return EXIT_OK


def cmd_categorize(ns: argparse.Namespace) -> int:
    """Категории сайтов (D-099): прежний список вкладки → база, правила по адресу, затем модель."""
    import signal

    from . import site_categories as sc
    from . import site_classifier as clf

    if ns.list:
        for c in sc.CATEGORIES:
            print(f"  {c.code:>2}  {c.slug:<8} {c.name}")
        return EXIT_OK
    _bootstrap()
    db = _open_db(ns.db, verbose=False)
    stop = {"now": False}

    def _soft(_sig, _frame):
        stop["now"] = True
        print("[*] Остановка: доделываю начатую пачку и выхожу")

    signal.signal(signal.SIGTERM, _soft)
    signal.signal(signal.SIGINT, _soft)
    try:
        moved = sc.import_legacy(db)
        if moved:
            print(f"[+] из прежней вкладки категорий перенесено доменов: {moved}")
        ruled = sc.apply_rules(db)
        print(f"[+] по правилам адреса: {ruled}")
        if ns.no_model:
            return EXIT_OK
        problem = clf.runtime_problem()
        if problem:
            print(f"[!] модель недоступна — только правила ({problem})")
            return EXIT_PROBLEMS
        items = clf.pending_items(db, redo=ns.redo, limit=ns.limit)
        if not items:
            print("[*] размечать моделью нечего: у всех сайтов есть категория")
            return EXIT_OK
        workers = max(1, min(int(ns.workers or 1), 8))
        print(f"[*] модель {clf.MODEL_NAME}: сайтов {len(items)}, процессов {workers} "
              f"(каждый — до {clf.RECYCLE_EVERY} текстов, затем перезапуск: память не копится)")
        # частями: размеченное пишется сразу — остановка не теряет сделанного
        part = max(clf.RECYCLE_EVERY, clf.RECYCLE_EVERY * workers)
        stored, doubt = 0, 0
        for start in range(0, len(items), part):
            verdicts = clf.classify(db, items[start:start + part], workers=workers, should_stop=lambda: stop["now"])
            if verdicts is None:
                break
            with db.transaction():
                stored += sum(bool(clf.store(db, v)) for v in verdicts)
            doubt += sum(1 for v in verdicts if v.confidence < sc.DOUBT_BELOW)
            print(f"[+] записано: {stored} из {len(items)}")
            if stop["now"]:
                break
        if stop["now"]:
            print(f"[*] остановлено — записано сайтов: {stored}")
        print(f"[+] модель разметила сайтов: {stored} (сомнительных, уверенность ниже "
              f"{sc.DOUBT_BELOW:.0%}: {doubt}) — проверьте во вкладке «Категории»")
        from .activity import log as activity_log

        activity_log("categorize", "site_categories", f"rules={ruled} model={stored} workers={workers}",
                     level="ok")
        return EXIT_OK
    finally:
        db.close()


def cmd_migrate(ns: argparse.Namespace) -> int:
    from .maintenance import migrate

    report = migrate(ns.db or None, dry_run=ns.dry_run, hash_files=ns.hash)
    print(report.render())
    return EXIT_OK if report.ok else EXIT_PROBLEMS


def cmd_import(ns: argparse.Namespace) -> int:
    from .db import LinkRepository
    from .queuefile import import_queue, print_import_result

    db = _open_db(ns.db)
    try:
        print_import_result(import_queue(LinkRepository(db), path=ns.file or None))
    finally:
        db.close()
    return EXIT_OK


def cmd_health(ns: argparse.Namespace) -> int:
    from .health import main as health_main

    return health_main((["--json"] if ns.json else []) + (["--deep"] if ns.deep else []))


def cmd_doctor(ns: argparse.Namespace) -> int:
    from .doctor import main as doctor_main

    argv = []
    if ns.json:
        argv.append("--json")
    if ns.deep:
        argv.append("--deep")
    if ns.quick:
        argv.append("--quick")
    return doctor_main(argv)


def cmd_domains(ns: argparse.Namespace) -> int:
    """Excel/domains.xlsx: сверить с базой и привести к ней (``--check`` — только показать)."""
    from . import domains_file
    from .db.connection import Database

    path = config.db_path()
    if not os.path.isfile(path):
        print(f"[!] нет базы сбора: {path}")
        return EXIT_PROBLEMS
    db = Database(path, read_only=True)
    try:
        domains = domains_file.parsed_domains(db)
        target = domains_file.domains_path()
        if ns.check:
            ok = os.path.isfile(target) and domains_file.matches_file(target, domains)
            print(f"[{'+' if ok else '!'}] {target}: доменов в базе {len(domains)}; файл "
                  + ("совпадает с базой" if ok else "отличается от базы (python -m scraper domains — привести)"))
            return EXIT_OK if ok else EXIT_PROBLEMS
        res = domains_file.sync(db, force=True, log=print)
    finally:
        db.close()
    if res.get("error"):
        print(f"[!] {res['path']}: не записать ({res['error']})")
        return EXIT_PROBLEMS
    print(f"[+] {res['path']}: доменов {res['domains']}" + ("" if res["changed"] else " — совпадает с базой"))
    for d in domains:
        print(f"    {d}")
    return EXIT_OK


def cmd_db(ns: argparse.Namespace) -> int:
    """Обслуживание баз: ежедневная копия, архив старых ответов моделей, дубли флагов."""
    from . import db_maintenance as dm

    if ns.db_action == "backup":
        problems = 0
        for path in (config.db_path(), config.analysis_db_path()):
            if not os.path.isfile(path):
                print(f"[-] {path}: базы нет — пропускаю")
                continue
            try:
                res = dm.backup_daily(path, force=ns.force)
            except Exception as exc:  # noqa: BLE001 — показать и идти дальше
                print(f"[!] {path}: копия не удалась: {type(exc).__name__}: {exc}")
                problems += 1
                continue
            state = "сделана, проверка ok" if res["created"] else "за сегодня уже есть"
            print(f"[+] {os.path.basename(path)}: {state} → {res['path']}")
            if res["removed"]:
                print(f"    убраны старые ежедневные копии: {len(res['removed'])}")
        return EXIT_PROBLEMS if problems else EXIT_OK
    if ns.db_action == "backups":
        items = dm.list_backups()
        if not items:
            print(f"[-] копий нет: {config.backups_dir()}")
        for item in items:
            when = time.strftime("%d.%m.%Y %H:%M:%S UTC", time.gmtime(item["mtime"]))
            print(f"    {when}  {item['kind']:<9} {item['bytes'] / 2**20:7.1f} МБ  {item['path']}")
        return EXIT_OK
    if ns.db_action == "restore":
        return _db_restore(ns, dm)
    from .analysis_db import initialize_analysis_database

    adb = initialize_analysis_database()
    try:
        if ns.db_action == "archive-predictions":
            n = dm.archive_superseded_predictions(adb)
            print(f"[+] Перенесено в prediction_archive устаревших ответов моделей: {n}")
        else:
            n = dm.dedupe_open_flags(adb)
            print(f"[+] Закрыто повторов открытых флагов: {n}")
    finally:
        adb.close()
    return EXIT_OK


def _db_restore(ns: argparse.Namespace, dm) -> int:
    """Вернуть базу (или пару баз) из копии ``backups/``: проверка, план, затем (с ``--yes``) замена."""
    if not ns.file:
        print("[!] укажите файл копии: python -m scraper db restore <путь> [<копия второй базы>] "
              "(список — python -m scraper db backups)")
        return EXIT_PROBLEMS
    partner = getattr(ns, "file2", "") or None
    try:
        plan = dm.restore_plan(ns.file, partner)
    except dm.RestoreRefused as exc:
        print(f"[!] {exc}")
        return EXIT_PROBLEMS
    for item in [plan] + ([plan["partner"]] if plan["partner"] else []):
        print(f"[*] копия {item['source']}: {item['kind']}, схема v{item['schema']} (код v{item['latest']}), "
              f"integrity_check {item['check']}, {item['bytes'] / 2**20:.1f} МБ → заменит {item['target']}")
    print("[*] текущие базы сначала копируются в backups/ (*.pre-restore.*.bak)")
    link = plan["link"]
    print(f"[*] связь баз после восстановления (номер + sha256 фото): строк анализа {link['rows']}, "
          f"без фото в базе сбора {link['orphans']}, фото с другим sha256 {link['sha_mismatch']}")
    if plan.get("beyond_copy"):
        print(f"[!] в базе анализа {plan['beyond_copy']} строк с номерами фото новее копии — эти номера "
              "не будут выданы новым фото (заглушка), но их лица останутся без снимков в базе сбора")
    if plan["needs_pair"]:
        print("[!] восстанавливается одна база, а во второй есть данные — базы разойдутся.")
        if plan["suggested_partner"]:
            print(f"    копия второй базы того же времени: {plan['suggested_partner']}")
            print(f"    восстановить пару: python -m scraper db restore {plan['source']} "
                  f"{plan['suggested_partner']} --yes")
        if not ns.force:
            print("[!] ничего не сделано: восстановите пару или добавьте --force (одна база, осознанно)")
            return EXIT_PROBLEMS
    if not ns.yes:
        print("[!] ничего не сделано: добавьте --yes, чтобы восстановить")
        return EXIT_PROBLEMS
    try:
        res = dm.restore_backup(ns.file, partner=partner, force=ns.force)
    except dm.RestoreRefused as exc:
        print(f"[!] {exc}")
        return EXIT_PROBLEMS
    for kind, safety in (res.get("safety_copies") or {}).items():
        if safety:
            print(f"[+] прежняя база ({kind}) сохранена: {safety}")
    if res.get("id_placeholder"):
        print(f"[*] номера фото до {res['id_placeholder']} уже были выданы — новые фото начнутся после него "
              "(строка-заглушка, уберётся сама)")
    print(f"[+] восстановлено: {res['target']}" + (f" и {res['partner']['target']}" if res["partner"] else "")
          + f" (quick_check {res['restored_check']}); схема догонится при следующем открытии. "
          "Открытый дашборд лучше перезапустить.")
    activity_log("db_restore", res["target"], f"from={res['source']} partner="
                 f"{res['partner']['source'] if res['partner'] else ''} safety={res['safety_copies']}", level="warn")
    return EXIT_OK


def cmd_upgrade(ns: argparse.Namespace) -> int:
    from .upgrade import main as upgrade_main

    return upgrade_main(["--upgrade", *(getattr(ns, "extra", None) or [])])


def _register_analysis(sub) -> None:
    """Команды анализа лиц — если пакет анализа и его зависимости на месте."""
    try:
        from .analysis.cli import register
    except Exception as exc:  # noqa: BLE001 — нет OpenCV/numpy или пакета
        reason = f"{type(exc).__name__}: {exc}"

        def unavailable(_ns: argparse.Namespace) -> int:
            print(f"[!] Анализ недоступен ({reason}). Установите: "
                  "./setup.sh (или python main.py --upgrade --with analysis)")
            return EXIT_PROBLEMS

        for name in ANALYSIS_COMMANDS:
            p = sub.add_parser(name, help="анализ лиц (нужен requirements-analysis.txt)")
            p.set_defaults(accepts_extra=True)
            p.set_defaults(func=unavailable)
        return
    register(sub)


def _old_name(p: argparse.ArgumentParser, old: str, new: str, dest: str, **kw) -> None:
    import main as collector_main

    collector_main.add_old_name(p, old, new, dest, **kw)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m scraper",
        description="photo-parser: отказоустойчивый сбор фото и анализ лиц. Меню — python main.py",
        epilog="Подробности команды: python -m scraper <команда> --help",
    )
    ap.add_argument("--db", default="", help="файл SQLite (по умолчанию из PHOTO_PARSER_DB / data/)")
    sub = ap.add_subparsers(dest="command", required=True, metavar="команда")

    def browser_mode(p, *, pause: bool = True) -> None:
        window = p.add_mutually_exclusive_group()
        window.add_argument("--headed", dest="headed", action="store_const", const=True, default=None,
                            help="с окном браузера (по умолчанию; сильнее настройки headed)")
        window.add_argument("--headless", dest="headed", action="store_const", const=False,
                            help="без окна браузера (капчу тогда пройти негде — страница отложится)")
        p.add_argument("--captcha-timeout", type=int, default=None,
                       help="секунд ждать, пока вы пройдёте капчу в окне (0 — без лимита; "
                            "по умолчанию 300)")
        if pause:
            p.add_argument("--pause-after-load", action="store_true",
                           help="после первой страницы ждать Enter: войти, cookie, капча")
        p.add_argument("--video", dest="video_mode", choices=("ignore", "frames"), default=None,
                       help="видео: ignore (по умолчанию) | frames — кадры с лицами в анализ")
        p.add_argument("--analysis", dest="analysis_mode", choices=ANALYSIS_MODES, default=None,
                       help="анализ лиц: background (по умолчанию) — фоновым процессом параллельно "
                            "со сбором | manual — только командой analyze | idle — когда сбор не идёт "
                            "(анализ запускается и сам ждёт конца сбора)")

    def crawl_limits(p) -> None:
        p.add_argument("--depth", type=int, default=None, metavar="N",
                       help="глубина по найденным ссылкам (ваши ссылки — всегда; по умолчанию "
                            "из настроек / прерванного прогона, иначе 0)")
        _old_name(p, "--crawl-depth", "--depth", "depth", type=int)
        p.add_argument("--max-pages", type=int, default=None, metavar="N", help="страниц за прогон")
        p.add_argument("--whole-site", action="store_true",
                       help="весь сайт: без предела глубины, не уходить на чужие домены")
        _old_name(p, "--crawl-whole-site", "--whole-site", "whole_site", store_true=True)
        p.add_argument("--time-limit", type=int, default=None, metavar="SEC", help="секунд на прогон")
        _old_name(p, "--time-limit-seconds", "--time-limit", "time_limit", type=int)
        p.add_argument("--max-attempts", type=int, default=None, metavar="N",
                       help="после стольких падений подряд страница — dead (3)")
        p.add_argument("--no-profile", action="store_true",
                       help="одноразовый Chromium вместо профиля ~/.photo-parser/chrome-profile")
        _old_name(p, "--no-user-data-dir", "--no-profile", "no_profile", store_true=True)
        p.add_argument("--fast", action="store_true", help="без фиксированных пауз (ждём по факту сети)")

    def per_site(p) -> None:
        p.add_argument("--per-site", type=_per_site_type, default=None, metavar="N",
                       help="с --workers: страниц одного сайта одновременно (1 — по умолчанию, вежливо; "
                            "до 8). Больше 1 — быстрее, но нагрузка на сайт выше; crawl-delay из "
                            "robots.txt соблюдается на сайт целиком, после 429/капчи — снова 1")

    run = sub.add_parser("run", help="собрать URL; без URL — разобрать очередь")
    run.add_argument("urls", nargs="*", help="стартовые URL (без них — разобрать очередь)")
    crawl_limits(run)
    browser_mode(run)
    run.add_argument("--force", action="store_true", help="разобрать стартовые URL заново")
    def parallel(p) -> None:
        p.add_argument("--workers", type=_tabs_type, default=1,
                       help="страниц параллельно (до 100): вкладок одного браузера (по умолчанию) или окон, "
                            "см. --mode; это максимум — подбор учитывает скорость, процессор и память")
        p.add_argument("--tabs", type=_tabs_type, default=None, metavar="N",
                       help="то же, что --workers N --mode tabs: до N (≤ 100) вкладок; сколько браузеров нужно, "
                            "сбор решает сам по замерам процессора и памяти (D-126, D-128)")
        p.add_argument("--browsers", type=int, default=None, metavar="B",
                       help="режим «вкладки»: B × --tabs T — один сбор до B·T вкладок, начинает по T вкладок на "
                            "браузер, дальше сам решает, сколько браузеров нужно (D-128); T = 1 — отдельные окна")
        p.add_argument("--fixed-tabs", action="store_true",
                       help="сразу все N вкладок, без подбора по скорости загрузки (auto_tabs в настройках)")
        p.add_argument("--tabs-per-browser", type=_tabs_type, default=None, metavar="K",
                       help="режим «вкладки»: не больше K вкладок в одном браузере (дальше — ещё браузер); по "
                            "умолчанию подбирается по нагрузке браузеров (D-126)")
        p.add_argument("--mode", choices=("tabs", "windows"), default=None,
                       help="tabs — один браузер, вкладки (общие cookies, меньше памяти; по умолчанию); "
                            "windows — у каждого свой браузер в своём окне (parallel_mode в настройках)")

    parallel(run)
    per_site(run)
    run.add_argument("--batch", type=int, default=None, help=argparse.SUPPRESS)
    run.add_argument("--since", type=float, default=None, help=argparse.SUPPRESS)
    run.add_argument("--only-given", action="store_true",
                     help="только эти ссылки и найденное обходом от них в этом прогоне; "
                          "очередь с прошлых раз не трогать (она останется в очереди)")
    run.add_argument("--urls-file", default=None, metavar="FILE",
                     help="ещё ссылки из txt (по одной на строку) — как URL в командной строке")
    run.set_defaults(func=cmd_run)

    worker = sub.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("--slot", type=int, required=True)
    worker.add_argument("--batch", type=int, default=None, help=argparse.SUPPRESS)
    worker.add_argument("--since", type=float, default=None, help=argparse.SUPPRESS)
    worker.add_argument("--cdp-file", default=None, help=argparse.SUPPRESS)
    crawl_limits(worker)
    per_site(worker)
    browser_mode(worker, pause=False)
    worker.set_defaults(func=cmd_run, urls=[], force=False, workers=1)

    resume = sub.add_parser("resume", help="разобрать очередь (= run без URL)")
    crawl_limits(resume)
    browser_mode(resume)
    parallel(resume)
    per_site(resume)
    resume.set_defaults(func=cmd_run, urls=[], force=False)

    add = sub.add_parser("add", help="поставить ссылки в очередь, ничего не открывая")
    add.add_argument("urls", nargs="+", metavar="URL")
    add.add_argument("--force", action="store_true", help="уже разобранные — разобрать заново")
    add.set_defaults(func=cmd_add)

    watch = sub.add_parser(
        "watch", help="автосбор: следить за queue.txt и очередью, разбирать новое",
        description="Держит сбор всю сессию: queue.txt изменился — ссылки в очередь; есть работа — "
                    "прогон; нет — сон. Ctrl+C, SIGTERM или python -m scraper stop — выход.")
    watch.add_argument("--interval", type=float, default=60.0, metavar="SEC",
                       help="как часто проверять очередь без дела (60 с; queue.txt будит сразу)")
    watch.add_argument("--until", default=None, metavar="ЧЧ:ММ", help="закончить к этому времени")
    watch.add_argument("--recrawl-days", type=float, default=None, metavar="N",
                       help="стартовые страницы, разобранные больше N дней назад, — разобрать снова")
    crawl_limits(watch)
    browser_mode(watch, pause=False)
    watch.set_defaults(func=cmd_watch)

    monitor = sub.add_parser("monitor", help="бесконечный парсинг: опрашивать головные страницы сайтов по расписанию")
    monitor.add_argument("monitor_action", nargs="?", default="run", choices=("run", "set", "add", "remove", "list"),
                         help="run — до остановки; set — заменить список (из --file или stdin); add / remove — "
                              "один сайт; list — показать список")
    monitor.add_argument("target", nargs="?", default=None, help="адрес головной страницы (add / remove)")
    monitor.add_argument("--file", default=None, help="set: файл со строками «адрес [минут] [старые_минут]»")
    monitor.add_argument("--lines", default=None, help="set: сами строки списка (из «Управления»)")
    monitor.add_argument("--interval", type=float, default=None, metavar="MIN", help="add: опрос раз в … минут (15)")
    monitor.add_argument("--revisit", type=float, default=None, metavar="MIN",
                         help="add: старые страницы — раз в … минут (60)")
    monitor.add_argument("--headed", dest="headed", action="store_true", default=None, help="с окном (по умолчанию)")
    monitor.add_argument("--headless", dest="headed", action="store_false", help="без окна")
    monitor.add_argument("--fast", action="store_true", help="без фиксированных пауз (ждём по факту сети)")
    monitor.set_defaults(func=cmd_monitor)

    stop = sub.add_parser("stop", help="мягко остановить идущий сбор / автосбор")
    stop.add_argument("--now", action="store_true",
                      help="сразу (SIGTERM): текущая страница вернётся в очередь")
    stop.add_argument("--wait", type=float, default=60.0, metavar="SEC",
                      help="сколько ждать остановки (60; 0 — только попросить)")
    stop.set_defaults(func=cmd_stop)

    tune = sub.add_parser(
        "tune", help="параметры идущего сбора на ходу: tune tabs=4 paused=on … (--show — что сейчас)",
        description="Изменить параметры идущего сбора без перезапуска — со следующей страницы. Ключи: "
                    "tabs, auto_tabs, per_site, time_limit (от начала сбора; 0 — без лимита; 30m, 2h), "
                    "max_pages, max_images, depth, paused, fast, scroll, scroll_passes, max_scroll_seconds, "
                    "captcha_timeout, video (ignore|frames), page_timeout, min_domain_delay; "
                    "pause_domains=a.ru,b.ru / resume_domains=… — пауза сайтов для всех сборов. "
                    "Да/нет — on/off; пустое значение (ключ=) — как при запуске.")
    tune.add_argument("pairs", nargs="*", metavar="ключ=значение")
    tune.add_argument("--collect", default=None, metavar="N|all",
                      help="какой сбор: номер (1 — основной, см. --show) или all (по умолчанию все идущие)")
    tune.add_argument("--show", action="store_true", help="показать идущие сборы и их значения на ходу")
    tune.add_argument("--reset", action="store_true", help="вернуть все значения к тем, с которыми сбор начинался")
    tune.set_defaults(func=cmd_tune)

    serve = sub.add_parser("serve", help="дашборд и раздел «Разметка» в браузере (до Ctrl+C)")
    serve.add_argument("--port", type=int, default=None, help="порт (по умолчанию первый свободный)")
    _old_name(serve, "--dashboard-port", "--port", "port", type=int)
    serve.add_argument("--host", default="", help="адрес (по умолчанию 127.0.0.1; другой — только с --allow-remote)")
    serve.add_argument("--allow-remote", action="store_true",
                       help="разрешить --host не 127.0.0.1: дашборд без пароля для всей сети (лучше SSH-туннель)")
    serve.add_argument("--allow-host", action="append", default=[], metavar="ИМЯ",
                       help="ещё имя/адрес в заголовке Host, по которому откроют дашборд (с --host)")
    serve.add_argument("--with-analysis", action="store_true",
                       help="при старте запустить фоновый анализ неразобранного (так делает служба)")
    serve.set_defaults(func=cmd_serve)

    svc = sub.add_parser("service", help="служба systemd (Linux): install | status | restart | logs | uninstall",
                         add_help=False)
    svc.add_argument("service_action", nargs="?", default="--help", metavar="действие")
    svc.set_defaults(func=cmd_service, accepts_extra=True)

    brw = sub.add_parser("browser", help="Chromium для Playwright: install [--with-deps] | path | deps",
                         add_help=False)
    brw.add_argument("browser_action", nargs="?", default="--help", metavar="действие")
    brw.set_defaults(func=cmd_browser, accepts_extra=True)

    env = sub.add_parser("env", help="окружение под код: status | check | sync [--force] (обычно — само, D-077)",
                         add_help=False)
    env.add_argument("env_action", nargs="?", default="--help", metavar="действие")
    env.set_defaults(func=cmd_env, accepts_extra=True)

    st = sub.add_parser("status", help="очередь, прогоны, паузы доменов; --all — всё сразу")
    st.add_argument("--all", action="store_true",
                    help="и автосбор, queue.txt, фоновый анализ, задания анализа, разметка, модели, диск")
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmd_status)

    rf = sub.add_parser("retry-failed", help="вернуть failed/dead (и по флагам captcha/gone) в очередь")
    rf.add_argument("--domain", default=None)
    rf.add_argument("--captcha", action="store_true", help="и страницы с капчей")
    rf.add_argument("--gone", action="store_true", help="и 404/410")
    rf.set_defaults(func=cmd_retry_failed)

    rs = sub.add_parser("retry-sites", help="D-132: сайты с ошибками (403, запрет с IP, капча, 5xx, сеть…) — "
                        "список в файл, снова в очередь и собрать только их; разобранное не трогается")
    rs.add_argument("--kinds", default="403,ip",
                    help="виды через запятую: 403, ip, captcha, server, network, other, gone; all — все, кроме gone "
                         "(по умолчанию 403,ip)")
    rs.add_argument("--domain", default=None, help="только этот домен (и поддомены)")
    rs.add_argument("--list", action="store_true", help="только показать, сколько каких ошибок; ничего не менять")
    rs.add_argument("--no-run", action="store_true", help="вернуть в очередь, сбор не запускать")
    rs.add_argument("--out", default=None, metavar="FILE",
                    help="куда записать список (по умолчанию database/retry_sites/<время>-<виды>.tsv)")
    rs.add_argument("run_args", nargs=argparse.REMAINDER,
                    help="после -- : флаги сбора, как у run (--browsers 2 --tabs 10 --time-limit …)")
    rs.set_defaults(func=cmd_retry_sites)

    vf = sub.add_parser("verify", help="проверить БД и файлы (только чтение)")
    vf.add_argument("--hash", action="store_true", help="пересчитать sha256 всех файлов")
    vf.set_defaults(func=cmd_verify)

    sw = sub.add_parser("sweep", help="сироты: отчёт; --apply — убрать (файлы в карантин)")
    sw.add_argument("--apply", action="store_true")
    sw.set_defaults(func=cmd_sweep)

    from .quarantine_files import add_cli as _add_quarantine_cli

    _add_quarantine_cli(sub)  # quarantine list | purge --older-than 30d [--yes] (F8)

    rn = sub.add_parser("renumber-files",
                        help="сырые фото и видео — плоско, по номеру: raw_all/<номер>.<ext>; --apply — перенести")
    rn.add_argument("--apply", action="store_true")
    rn.set_defaults(func=cmd_renumber_files)

    cg = sub.add_parser("categorize", help="категории сайтов (D-099): правила по адресу и локальная модель")
    cg.add_argument("--workers", type=int, default=1, help="процессов модели параллельно (каждый ~2,4 ГБ)")
    cg.add_argument("--limit", type=int, default=5000, help="не больше сайтов за раз")
    cg.add_argument("--redo", action="store_true", help="переразметить и то, что уже размечено моделью")
    cg.add_argument("--no-model", action="store_true", help="только правила по адресу")
    cg.add_argument("--list", action="store_true", help="показать категории и их коды")
    cg.set_defaults(func=cmd_categorize)

    mg = sub.add_parser("migrate", help="перевести БД на новую схему с бэкапом и сверкой")
    mg.add_argument("--dry-run", action="store_true", help="на копии, оригинал не трогать")
    mg.add_argument("--hash", action="store_true", help="сверить sha256 файлов")
    mg.set_defaults(func=cmd_migrate)

    im = sub.add_parser("import", help="добавить ссылки из txt (по умолчанию queue.txt) в очередь")
    im.add_argument("file", nargs="?", default="")
    im.set_defaults(func=cmd_import)

    dr = sub.add_parser("doctor", help="самопроверка: версии, Chromium, базы, модели, пробное фото")
    dr.add_argument("--json", action="store_true", help="результат в JSON")
    dr.add_argument("--deep", action="store_true", help="пересчитать sha256 всех весов (без кэша)")
    dr.add_argument("--quick", action="store_true", help="без запуска Chromium и моделей")
    dr.set_defaults(func=cmd_doctor)

    hl = sub.add_parser("health", help="всё ли живо: служба, сбор, монитор, анализ, место, ошибки, копии, обновление",
                        description="Код выхода для cron: 0 — в порядке, 1 — предупреждения, 2 — сбой.")
    hl.add_argument("--deep", action="store_true", help="ещё quick_check баз и связь баз по sha256")
    hl.add_argument("--json", action="store_true", help="результат в JSON")
    hl.set_defaults(func=cmd_health)

    dom = sub.add_parser("domains", help="Excel/domains.xlsx — спарсенные домены для учёта: сверить с базой",
                         description="Один столбец без заголовка: домены, которые спарсены или парсятся сейчас. "
                                     "Источник правды — база; лишнее в файле убирается, из файла в базу ничего не идёт. "
                                     "Сверка идёт и сама: на каждой странице сбора, каждый круг автосбора, "
                                     "раз в 5 минут, пока работает дашборд.")
    dom.add_argument("--check", action="store_true", help="только проверить (код 1 — файл отличается)")
    dom.set_defaults(func=cmd_domains)

    dbp = sub.add_parser("db", help="обслуживание баз: копия за день, архив старых ответов, повторы флагов")
    dbp.add_argument("db_action", choices=("backup", "backups", "restore", "archive-predictions", "dedupe-flags"),
                     help="backup — ежедневная копия обеих баз (7 дневных + 4 недельных); "
                          "backups — список копий; restore <файл> [<файл второй базы>] --yes — вернуть базы из копий "
                          "(проверка integrity, при остановленных сборе и анализе); "
                          "archive-predictions — старые версии ответов моделей в архив; "
                          "dedupe-flags — закрыть повторы открытых флагов")
    dbp.add_argument("file", nargs="?", default="", help="restore: файл копии из backups/")
    dbp.add_argument("file2", nargs="?", default="",
                     help="restore: копия второй базы того же времени (пара сбор + анализ)")
    dbp.add_argument("--force", action="store_true",
                     help="backup: сделать копию, даже если за сегодня есть; restore: одну базу без второй")
    dbp.add_argument("--yes", action="store_true", help="restore: подтвердить замену базы")
    dbp.set_defaults(func=cmd_db)

    up = sub.add_parser("upgrade", help="обновить всё (= python main.py --upgrade)", add_help=False)
    up.set_defaults(accepts_extra=True)
    up.set_defaults(func=cmd_upgrade)

    _register_analysis(sub)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .envfile import load_dotenv

    # .env — до разбора и для всех команд: пути из него (PHOTO_PARSER_DB,
    # PHOTO_PARSER_MODELS_DIR, …) нужны и analyze/export/models, а не только run
    load_dotenv()
    ap = build_parser()
    ns, extra = ap.parse_known_args(list(argv) if argv is not None else None)
    if extra:
        if not getattr(ns, "accepts_extra", False):
            ap.error(f"неизвестные аргументы: {' '.join(extra)}")
        ns.extra = extra  # upgrade и заглушки анализа: флаги передаются дальше как есть
    from .db import SchemaHistoryMismatch, SchemaTooNew

    if getattr(ns, "command", "") in SHORT_SYNC_COMMANDS:
        # окружение отстало от кода — докачка в фоне, команда не ждёт (D-077); serve и watch — свой поток
        from .upkeep import ensure_environment

        ensure_environment()
    awake = None
    if getattr(ns, "command", "") in ("run", "resume", "watch", "monitor") and getattr(ns, "slot", None) is None:
        # сбор идёт — компьютер не засыпает (D-087); воркеры живут под координатором, им не нужно
        from .keepawake import start as keep_awake

        awake = keep_awake()
    try:
        return int(ns.func(ns) or 0)
    except KeyboardInterrupt:
        # Ctrl+C (или второй сигнал): сделанное сохранено, остальное ждёт в очереди — «остановлено» (4)
        print("\n[*] Остановлено (Ctrl+C). Продолжить: python -m scraper run", flush=True)
        return 4
    except SchemaTooNew as exc:
        print(f"[!] {exc}\n    Код старее базы — обновите программу: python main.py --upgrade")
        return EXIT_PROBLEMS
    except SchemaHistoryMismatch as exc:
        print(f"[!] {exc}")
        return EXIT_PROBLEMS
    finally:
        if awake is not None:
            from .keepawake import stop as release_awake

            release_awake(awake)


if __name__ == "__main__":
    sys.exit(main())
