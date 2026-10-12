"""Единая точка входа для автономной работы: ``python -m scraper <команда>``.

Команды::

    run [URL ...]     собрать; без URL (или на существующей БД) — продолжить очередь
    resume            то же, что run без URL
    status [--json]   очередь, прогоны, паузы доменов, место на диске
    retry-failed      вернуть failed/dead/captcha в очередь
    verify [--hash]   согласованность БД и файлов (только чтение)
    sweep [--apply]   сироты: *.tmp, файлы без строк (в карантин), строки без файлов
    migrate           перевести старую БД на новую схему (--dry-run — на копии)
    import FILE       добавить ссылки из txt в очередь
    analyze / export / models — анализ лиц (если установлены зависимости анализа)

``run`` всегда автономный: ни одного вопроса в терминале, капча откладывается,
Ctrl+C/SIGTERM — мягкая остановка, повторный ``run`` продолжает с места обрыва.
Интерактивное меню и все старые флаги остаются в ``python main.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional, Sequence

from . import config
from .activity import log as activity_log

EXIT_OK = 0
EXIT_PROBLEMS = 1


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
    row = db.query_one(
        "SELECT config_json FROM runs WHERE config_json IS NOT NULL ORDER BY run_id DESC LIMIT 1"
    )
    if row is None:
        return {}
    try:
        data = json.loads(row["config_json"] or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _has_tty() -> bool:
    try:
        return bool(sys.stdin) and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def build_run_args(ns: argparse.Namespace, db) -> argparse.Namespace:
    """Флаги сбора: умолчания main.py → settings.json → прошлый прогон (для resume) → CLI."""
    import main as collector_main  # code/collector/main.py

    from .settings import load_settings

    args = collector_main.build_parser().parse_args([])
    settings = load_settings()
    settings.apply_to_args(args)
    if not ns.urls:
        # resume: глубина и «весь сайт» — как у прерванного прогона, если не задано явно
        last = _last_run_config(db)
        if ns.depth is None and settings.crawl_depth is None and last.get("crawl_depth") is not None:
            args.crawl_depth = int(last["crawl_depth"])
        if settings.max_pages is None and last.get("max_pages"):
            args.max_pages = int(last["max_pages"])
    if ns.depth is not None:
        args.crawl_depth = ns.depth
    if ns.max_pages is not None:
        args.max_pages = ns.max_pages
    if ns.whole_site:
        args.crawl_whole_site = True
        args.same_domain_only = True
    if ns.time_limit is not None:
        args.time_limit_seconds = ns.time_limit
    if ns.max_attempts is not None:
        args.max_attempts = ns.max_attempts
    # окно всегда, если не попросили иначе: человек может пройти капчу / cookie / вход,
    # пока сбор ждёт в терминале.
    args.headed = not getattr(ns, "headless", False)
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
    is_worker = getattr(ns, "slot", None) is not None
    args.unattended = not is_worker and not _has_tty()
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


def cmd_run(ns: argparse.Namespace) -> int:
    _bootstrap()
    db = _open_db(ns.db)
    try:
        import main as collector_main

        from .crawl import is_followable
        from .db import ImageRepository, LinkRepository, RunRepository
        from .urls import stored_http_url

        images = ImageRepository(db)
        runs = RunRepository(db)
        links = LinkRepository(db)
        for raw in ns.urls:
            url = stored_http_url(raw if "://" in raw else f"https://{raw}")
            if not is_followable(url):
                print(f"[!] не страница, пропускаю: {raw}")
                continue
            if ns.force:
                links.reset_links(url=url)
            added = links.add_discovered([url], source_url=url, depth=0)
            row = links.get(url)
            state = row["status"] if row is not None else None
            print(f"[*] {url}: {'новая' if added else f'уже в базе ({state or 'в очереди'})'}")
        args = build_run_args(ns, db)
        slot = getattr(ns, "slot", None)
        if slot is not None:
            args.worker_slot = int(slot)
            args.url = f"воркер {slot}"
        workers = int(getattr(ns, "workers", 1) or 1)
        if workers > 1 and slot is None:
            db.close()
            db = None
            return _run_workers(ns, args, workers)
        activity_log("scraper_run", args.url, f"depth={args.crawl_depth} urls={len(ns.urls)}")
        return collector_main.run_capture(args, images, runs, links)
    finally:
        if db is not None:
            db.close()


def _run_workers(ns: argparse.Namespace, args: argparse.Namespace, workers: int) -> int:
    """Родитель: держит главный lock сбора и запускает N процессов-воркеров.

    Каждый воркер — свой Chromium (сторож убивает только своих потомков), свой
    слот-lock, общая очередь в SQLite через аренды; на домене одна страница за раз.
    Настройки (глубина, лимиты) вычислены здесь один раз и переданы явно.
    SIGTERM/SIGINT пересылаются воркерам; код выхода — худший из воркеров.
    """
    import signal
    import subprocess

    import main as collector_main

    from .locks import LockBusy, ProcessLock

    try:
        lock = ProcessLock(config.collector_lock_path(), purpose=f"coordinator x{workers}").acquire()
    except LockBusy as busy:
        print(f"[!] Сбор этого датасета уже идёт: pid={busy.holder.get('pid')}")
        return collector_main.EXIT_BUSY
    if (getattr(ns, "analysis_mode", None) or "background") == "background":
        from .analysis_background import start_background_analysis

        start_background_analysis()
    common: list[str] = ["--depth", str(args.crawl_depth), "--max-pages", str(args.max_pages)]
    if ns.db:
        common = ["--db", ns.db, *common]
    for flag, enabled in (("--fast", ns.fast), ("--headless", ns.headless),
                          ("--whole-site", ns.whole_site)):
        if enabled:
            common.append(flag)
    if ns.time_limit is not None:
        common += ["--time-limit", str(ns.time_limit)]
    if ns.max_attempts is not None:
        common += ["--max-attempts", str(ns.max_attempts)]
    if ns.captcha_timeout is not None:
        common += ["--captcha-timeout", str(ns.captcha_timeout)]
    if getattr(ns, "video_mode", None):
        common += ["--video", ns.video_mode]
    # один профиль Chrome нельзя открыть двумя процессами — воркерам одноразовые
    common.append("--no-profile")
    procs: list[subprocess.Popen] = []
    previous = {}

    def forward(signum, frame):  # noqa: ARG001
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass

    for sig in (signal.SIGTERM, signal.SIGHUP):
        previous[sig] = signal.signal(sig, forward)
    print(f"[*] Запускаю воркеров: {workers} (на домене — одна страница за раз)")
    activity_log("scraper_workers", "run", f"workers={workers}", level="ok")
    try:
        for slot in range(workers):
            db_flag = ["--db", ns.db] if ns.db else []
            rest = [a for a in common if a not in db_flag] if db_flag else common
            cmd = [sys.executable, "-m", "scraper", *db_flag, "worker", "--slot", str(slot), *rest]
            procs.append(subprocess.Popen(cmd))
        codes = []
        for proc in procs:
            while True:
                try:
                    codes.append(proc.wait())
                    break
                except KeyboardInterrupt:
                    forward(signal.SIGTERM, None)
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
        lock.release()
    if any(code == collector_main.EXIT_INTERRUPTED for code in codes):
        return collector_main.EXIT_INTERRUPTED
    bad = [code for code in codes if code not in (0, collector_main.EXIT_INTERRUPTED)]
    return max(bad) if bad else 0


def cmd_serve(ns: argparse.Namespace) -> int:
    """Дашборд (127.0.0.1) с разделом «Разметка»; работает, пока не нажмут Ctrl+C."""
    import time as _time

    from .dashboard.server import start_dashboard

    handle = start_dashboard(db_path=ns.db or None, port=getattr(ns, "port", None))
    print(f"[+] Дашборд: {handle.url}", flush=True)
    print(f"[+] Разметка: {handle.url.rstrip('/')}/review")
    print("[*] Ctrl+C — остановить", flush=True)
    try:
        while handle.alive:
            _time.sleep(1)
    except KeyboardInterrupt:
        print()
    finally:
        handle.stop()
    return EXIT_OK


def cmd_status(ns: argparse.Namespace) -> int:
    from .maintenance import status

    try:
        db = _open_db_read_only(ns.db)
    except SchemaNeedsMigrate as exc:
        print(f"[!] {exc}")
        return EXIT_PROBLEMS
    try:
        data = status(db)
    finally:
        db.close()
    if ns.json:
        print(json.dumps(data, ensure_ascii=False, indent=1, default=str))
        return EXIT_OK
    import time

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
              f"{'; ' + stats if stats else ''}")
    if "disk_free_mb" in data:
        print(f"Свободно на диске: {data['disk_free_mb']} МБ")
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
        downloads = db.execute(
            "UPDATE downloads SET status = 'pending', attempts = 0, next_retry_at = NULL "
            "WHERE status IN ('failed', 'dead')"
        ).rowcount or 0
    finally:
        db.close()
    print(f"[+] Вернул в очередь страниц: {n} ({', '.join(statuses)}), загрузок: {downloads}")
    return EXIT_OK


def cmd_verify(ns: argparse.Namespace) -> int:
    from .locks import is_locked
    from .maintenance import verify

    try:
        db = _open_db_read_only(ns.db)
    except SchemaNeedsMigrate as exc:
        print(f"[!] {exc}")
        return EXIT_PROBLEMS
    try:
        report = verify(db, hash_files=ns.hash,
                        lock_held_by_other=is_locked(config.collector_lock_path()))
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


def _register_analysis(sub) -> None:
    """Команды анализа лиц — если пакет анализа и его зависимости на месте."""
    try:
        from .analysis.cli import register
    except Exception as exc:  # noqa: BLE001 — нет OpenCV/numpy или пакета
        reason = f"{type(exc).__name__}: {exc}"

        def unavailable(_ns: argparse.Namespace) -> int:
            print(f"[!] Анализ недоступен ({reason}). Установите: "
                  "pip install -r requirements-analysis.txt")
            return EXIT_PROBLEMS

        for name in ("analyze", "export", "models", "photos", "reanalyze"):
            p = sub.add_parser(name, help="анализ лиц (нужен requirements-analysis.txt)")
            p.set_defaults(func=unavailable)
        return
    register(sub)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m scraper",
        description="photo-parser: отказоустойчивый сбор фото и анализ лиц",
    )
    ap.add_argument("--db", default="", help="файл SQLite (по умолчанию из PHOTO_PARSER_DB / data/)")
    sub = ap.add_subparsers(dest="command", required=True)

    def browser_mode(p, *, pause: bool = True) -> None:
        p.add_argument("--headless", action="store_true",
                       help="без окна браузера (капчу тогда пройти негде — страница отложится)")
        p.add_argument("--headed", action="store_true", help=argparse.SUPPRESS)  # прежний флаг
        p.add_argument("--captcha-timeout", type=int, default=None,
                       help="секунд ждать, пока вы пройдёте капчу в окне (0 — без лимита; "
                            "по умолчанию 300)")
        if pause:
            p.add_argument("--pause-after-load", action="store_true",
                           help="после первой страницы ждать Enter: войти, cookie, капча")
        p.add_argument("--video", dest="video_mode", choices=("ignore", "frames"), default=None,
                       help="видео: ignore (по умолчанию) | frames — кадры с лицами в анализ")
        p.add_argument("--analysis", dest="analysis_mode", choices=("background", "manual"), default=None,
                       help="анализ лиц: background (по умолчанию) — фоновым процессом параллельно "
                            "со сбором | manual — только командой analyze")

    run = sub.add_parser("run", help="собрать / продолжить очередь")
    run.add_argument("urls", nargs="*", help="стартовые URL (без них — продолжить очередь)")
    run.add_argument("--depth", type=int, default=None, help="глубина обхода от стартовых URL")
    run.add_argument("--max-pages", type=int, default=None)
    run.add_argument("--whole-site", action="store_true", help="не уходить на чужие домены")
    run.add_argument("--time-limit", type=int, default=None, help="секунд на прогон")
    run.add_argument("--max-attempts", type=int, default=None)
    browser_mode(run)
    run.add_argument("--no-profile", action="store_true",
                     help="одноразовый Chromium вместо профиля ~/.photo-parser/chrome-profile")
    run.add_argument("--fast", action="store_true", help="без фиксированных пауз (ждём по факту сети)")
    run.add_argument("--force", action="store_true", help="разобрать стартовые URL заново")
    run.add_argument("--workers", type=int, default=1,
                     help="процессов-браузеров параллельно (на домене всё равно одна страница)")
    run.set_defaults(func=cmd_run)

    worker = sub.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("--slot", type=int, required=True)
    browser_mode(worker, pause=False)
    for flag in ("--no-profile", "--fast", "--whole-site"):
        worker.add_argument(flag, action="store_true")
    worker.add_argument("--depth", type=int, default=None)
    worker.add_argument("--max-pages", type=int, default=None)
    worker.add_argument("--time-limit", type=int, default=None)
    worker.add_argument("--max-attempts", type=int, default=None)
    worker.set_defaults(func=cmd_run, urls=[], force=False, workers=1)

    resume = sub.add_parser("resume", help="продолжить очередь (= run без URL)")
    browser_mode(resume)
    for flag in ("--no-profile", "--fast", "--whole-site"):
        resume.add_argument(flag, action="store_true")
    resume.add_argument("--depth", type=int, default=None)
    resume.add_argument("--max-pages", type=int, default=None)
    resume.add_argument("--time-limit", type=int, default=None)
    resume.add_argument("--max-attempts", type=int, default=None)
    resume.add_argument("--workers", type=int, default=1)
    resume.set_defaults(func=cmd_run, urls=[], force=False)

    serve = sub.add_parser("serve", help="дашборд и раздел «Разметка» в браузере (до Ctrl+C)")
    serve.add_argument("--port", type=int, default=None, help="порт (по умолчанию первый свободный)")
    serve.set_defaults(func=cmd_serve)

    st = sub.add_parser("status", help="очередь, прогоны, паузы доменов")
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmd_status)

    rf = sub.add_parser("retry-failed", help="вернуть failed/dead (и по флагам captcha/gone) в очередь")
    rf.add_argument("--domain", default=None)
    rf.add_argument("--captcha", action="store_true", help="и страницы с капчей")
    rf.add_argument("--gone", action="store_true", help="и 404/410")
    rf.set_defaults(func=cmd_retry_failed)

    vf = sub.add_parser("verify", help="проверить БД и файлы (только чтение)")
    vf.add_argument("--hash", action="store_true", help="пересчитать sha256 всех файлов")
    vf.set_defaults(func=cmd_verify)

    sw = sub.add_parser("sweep", help="сироты: отчёт; --apply — убрать (файлы в карантин)")
    sw.add_argument("--apply", action="store_true")
    sw.set_defaults(func=cmd_sweep)

    mg = sub.add_parser("migrate", help="перевести БД на новую схему с бэкапом и сверкой")
    mg.add_argument("--dry-run", action="store_true", help="на копии, оригинал не трогать")
    mg.add_argument("--hash", action="store_true", help="сверить sha256 файлов")
    mg.set_defaults(func=cmd_migrate)

    im = sub.add_parser("import", help="добавить ссылки из txt в очередь")
    im.add_argument("file", nargs="?", default="")
    im.set_defaults(func=cmd_import)

    _register_analysis(sub)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .envfile import load_dotenv

    # .env — до разбора и для всех команд: пути из него (PHOTO_PARSER_DB,
    # PHOTO_PARSER_MODELS_DIR, …) нужны и analyze/export/models, а не только run
    load_dotenv()
    ap = build_parser()
    ns = ap.parse_args(list(argv) if argv is not None else None)
    from .db import SchemaHistoryMismatch, SchemaTooNew

    try:
        return int(ns.func(ns) or 0)
    except (SchemaHistoryMismatch, SchemaTooNew) as exc:
        print(f"[!] {exc}")
        return EXIT_PROBLEMS


if __name__ == "__main__":
    sys.exit(main())
