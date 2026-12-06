"""Интерактивное меню CLI: одно окно — несколько действий без новых команд."""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Callable, Optional

from . import config
from .activity import log as activity_log
from .block import (
    Blocklist,
    blocklist_path,
    ensure_blocklist_file,
    load_blocklist,
    save_blocklist,
)
from .clean import (
    clean_all_dataset,
    clean_all_leftovers,
    prompt_and_check_password,
    prompt_new_password,
    set_clean_password,
)
from .db import ImageRepository, LinkRepository, RunRepository, initialize_database
from .enrich import enrich_phash, fill_page_titles, link_phash_duplicates
from .errors import dump_to_terminal
from .queuefile import ensure_queue_file, import_queue, print_import_result, queue_file_path
from .settings import (
    LIST_KINDS,
    SPECS_BY_KEY,
    apply_assignment,
    format_settings_table,
    help_text,
    load_settings,
    save_settings,
    settings_path,
    RunSettings,
)


def _assignment_key(line: str) -> str:
    for sep in ("+=", "-=", "="):
        if sep in line:
            return line.split(sep, 1)[0].strip().lower()
    return ""


def run_set_clean_password() -> bool:
    """Задать пароль. True при успехе."""
    try:
        path = set_clean_password(prompt_new_password())
    except (ValueError, EOFError, KeyboardInterrupt) as e:
        print(f"[!] {e or 'отменено'}")
        return False
    print(f"[+] Пароль для clean-all сохранён (хеш) в {path}")
    activity_log("clean_password_set", path, level="ok")
    return True


def run_clean_all(*, close_db: Optional[Callable[[], None]] = None) -> bool:
    """Сброс датасета по паролю. ``close_db`` закрывает БД до удаления файла."""
    try:
        prompt_and_check_password()
    except PermissionError as e:
        print(f"[!] {e}")
        return False
    except (EOFError, KeyboardInterrupt):
        print("[!] отменено")
        return False
    if close_db is not None:
        close_db()
    removed = clean_all_dataset()
    if removed:
        for path in removed:
            print(f"[+] удалено: {path}")
    else:
        print("[*] нечего удалять: датасет уже пуст")
    for path, what, files, size in clean_all_leftovers():
        print(f"[*] не тронуто: {path} — {what}: {files} файлов, {size / 2**20:.1f} МБ")
    print("[+] clean-all готов; следующий обычный запуск создаст пустую БД")
    activity_log(
        "clean_all",
        "dataset",
        f"removed={len(removed)}",
        level="warn",
    )
    return True


class MenuSession:
    """Открытая БД на время меню; после clean-all переоткрывается."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or None
        self.db = None
        self.images: Optional[ImageRepository] = None
        self.runs: Optional[RunRepository] = None
        self.links: Optional[LinkRepository] = None
        self.open_db()

    def open_db(self) -> None:
        self.close_db()
        self.db = initialize_database(self.db_path, verbose=False)
        self.images = ImageRepository(self.db)
        self.runs = RunRepository(self.db)
        self.links = LinkRepository(self.db)

    def close_db(self) -> None:
        if self.db is not None:
            self.db.close()
        self.db = None
        self.images = None
        self.runs = None
        self.links = None


def seed_url(raw: str) -> Optional[str]:
    """Адрес, введённый руками: «iphones.ru» → ``https://iphones.ru``; без меток; не страница — ``None``."""
    from .crawl import is_followable
    from .urls import stored_http_url

    text = (raw or "").strip()
    if not text:
        return None
    if "://" not in text:
        if re.match(r"^[a-z][a-z0-9+.-]*:(?!\d)", text, re.IGNORECASE):
            return None  # mailto:, javascript:, tel: … («host:8080» — порт, не схема)
        text = "https://" + text.lstrip("/")
    url = stored_http_url(text)
    return url if is_followable(url) else None


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value or default


def _pause() -> None:
    try:
        input("\nEnter — вернуться в меню… ")
    except (EOFError, KeyboardInterrupt):
        print()


def _render_settings(settings: RunSettings, blocklist: Blocklist) -> str:
    return format_settings_table(settings, blocklist)


def run_settings_menu() -> None:
    """Пункт настроек: править settings.json и текстовые списки запретов."""
    settings = load_settings()
    ensure_blocklist_file()
    blocklist = load_blocklist()
    print(f"[*] Файл настроек: {settings_path()}")
    print(f"[*] Списки запретов: {blocklist_path()}/{{domains,urls,patterns}}.txt")
    while True:
        print("\nНастройки")
        print(_render_settings(settings, blocklist))
        try:
            choice = input("set> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        low = choice.lower()
        if low in ("",):
            continue
        if low in ("0", "q", "quit", "back", "назад"):
            path = save_settings(settings)
            print(f"[+] Сохранено: {path}")
            print(f"[*] Списки запретов: {blocklist_path()}")
            activity_log("settings_save", path, level="ok")
            break
        if low in ("r", "reset"):
            settings = RunSettings()
            save_settings(settings)
            print("[+] Поля settings.json сброшены в None")
            print("[*] Списки запретов в data/database/block/ не тронуты")
            activity_log("settings_reset", settings_path(), level="warn")
            continue
        if low == "help" or low.startswith("help "):
            key = choice.split(None, 1)[1].strip() if low.startswith("help ") else None
            try:
                print()
                print(help_text(key))
            except ValueError as e:
                print(f"[!] {e}")
            _pause()
            continue
        try:
            apply_assignment(settings, choice, blocklist=blocklist)
            save_settings(settings)
            spec = SPECS_BY_KEY.get(_assignment_key(choice))
            if spec is not None and spec.kind in LIST_KINDS:
                save_blocklist(blocklist)
        except ValueError as e:
            print(f"[!] {e}")
        except (EOFError, KeyboardInterrupt):
            print("\n[!] отменено")


def run_analysis_menu() -> None:
    """Анализ лиц из меню: те же команды, что ``python -m scraper analyze|export|models``."""
    try:
        from .analysis.cli import build_parser
    except Exception as exc:  # noqa: BLE001 — нет OpenCV/numpy
        print(f"[!] Анализ недоступен ({type(exc).__name__}: {exc}).")
        print("    Установите: pip install -r requirements-analysis.txt")
        return
    parser = build_parser()

    def run(*argv: str) -> int:
        ns = parser.parse_args(list(argv))
        return int(ns.func(ns) or 0)

    print(
        "Анализ лиц (по уже собранным фото; база сбора только читается)\n"
        "  1) Всё сразу: модели (если нет) → анализ → выгрузка лучших кадров\n"
        "  2) Анализ в фоне — отдельным процессом (меню свободно; журнал database/analysis.log)\n"
        "  3) Анализ здесь, в этом окне (можно прервать Ctrl+C и продолжить)\n"
        "  4) Выгрузить лучшие кадры в export/best/\n"
        "  5) Пересобрать группы людей с нуля и выгрузить\n"
        "  6) Папки фото: все фото / каждое лицо отдельно / с рамками → data/photos\n"
        "  7) Модели: что скачано\n"
        "  8) Сравнить модели → MODEL_COMPARISON.md\n"
        "  9) Откалибровать ансамбль по моим ручным меткам (≥ 50 на атрибут)\n"
        "  10) Открыть раздел «Разметка» (адрес в браузере)\n"
        "  11) Дообучить модели на ручной разметке (фоновый анализ делает это сам)\n"
        "  12) Найти дубли по всей базе (только новое; полный проход — python -m scraper dups --scope all)\n"
        "  13) Выгрузить размеченные лица в zip (кропы + таблицы) → export/\n"
        "  0) Назад"
    )
    choice = _ask("Пункт", "2")
    if choice == "1":
        if run("analyze", "--download-models") == 0:
            run("export")
    elif choice == "2":
        from .analysis_background import start_background_analysis

        start_background_analysis(mode="background")
    elif choice == "3":
        run("analyze")
    elif choice == "4":
        run("export")
    elif choice == "5":
        if run("analyze", "--recluster") == 0:
            run("export")
    elif choice == "6":
        from .analysis.config import load_config

        cfg = load_config(warn=lambda _m: None)
        mode = _ask("Кроп лица: id — как на документы (3:4, голова целиком), tight — квадрат с небольшим полем", cfg.face_crop_mode).lower()
        argv = ["photos", "--mode", "tight" if mode.startswith("t") else "id"]
        if not mode.startswith("t"):
            grow = _ask("На сколько увеличить общую рамку детекторов (0.4 = +40 %: голова целиком, как на паспорт; "
                        "0.15 — только лицо)", str(cfg.face_crop_expand))
            argv += ["--expand", grow.replace(",", ".")]
        run(*argv, "--save")
    elif choice == "7":
        run("models", "list")
    elif choice == "8":
        run("compare-models")
    elif choice == "9":
        run("calibrate")
    elif choice == "11":
        try:
            run("train")
        except SystemExit:  # команды ещё нет в этой версии анализа
            print("[!] Дообучение недоступно в этой версии: python main.py --upgrade")
    elif choice == "12":
        run("dups", "--scope", "new")
    elif choice == "13":
        argv = ["export", "--zip"]
        if _ask("Только годные лица (не отбракованные и не убранные дублем)? y/n", "y").lower().startswith("y"):
            argv.append("--accepted-only")
        if _ask("Только проверенные вручную? y/n", "n").lower().startswith("y"):
            argv.append("--verified-only")
        cutouts = _ask("Снимки с удалённым фоном (прозрачные): все / без них / только они? a/e/o", "a").lower()
        if cutouts.startswith("e"):
            argv += ["--cutouts", "exclude"]
        elif cutouts.startswith("o"):
            argv += ["--cutouts", "only"]
        run(*argv)
    elif choice == "10":
        from .dashboard import server as dashboard

        handle = getattr(dashboard, "_handle", None)
        url = (handle.url.rstrip("/") + "/review") if handle is not None and handle.alive else None
        print(f"[*] Разметка: {url}" if url else
              "[!] Дашборд не запущен: запустите main.py без --no-dashboard — адрес будет /review")


def run_parse_queue(session: "MenuSession", run_capture: Callable[..., int],
                    make_capture_args: Callable[..., Any]) -> int:
    """«Разобрать очередь» — то же, что ``python -m scraper run`` без URL.

    Ваши ссылки (queue.txt, add, стартовые) — всегда; найденные обходом — в пределах
    глубины. Если за пределом что-то ждёт, меню спросит, на какую глубину идти.
    """
    from .queuefile import begin_queue_run, effective_depth, waiting_count
    from .settings import UNLIMITED_DEPTH

    assert session.links is not None
    settings = load_settings()
    args = make_capture_args(url="очередь")
    settings.apply_to_args(args)
    begin_queue_run(args, session.links, explicit_depth=None, settings=settings)
    depth = effective_depth(args)
    if depth < UNLIMITED_DEPTH and waiting_count(session.links, min_depth=depth + 1):
        answer = _ask("Глубина обхода (больше — разобрать и найденные ссылки)", str(depth))
        try:
            args.crawl_depth = max(0, int(answer))
        except ValueError:
            print("[!] не число — оставляю прежнюю глубину")
    crawl = settings.resolve_crawl()
    print(f"[*] разбор очереди: глубина {args.crawl_depth}, страниц за прогон до {crawl['max_pages']}")
    if crawl["time_limit_seconds"] is not None:
        print(f"[*] таймер: {crawl['time_limit_seconds']} с")
    return run_capture(args, session.images, session.runs, session.links)


def run_command_item(action: str, session: "MenuSession") -> int:
    """Пункты меню, которые просто вызывают команды ``python -m scraper``."""
    from .cli import main as scraper_main

    argv = {"watch": ["watch"], "status_all": ["status", "--all"],
            "retry_failed": ["retry-failed"], "doctor": ["doctor"]}[action]
    if session.db_path:
        argv = ["--db", session.db_path, *argv]
    if action == "watch":
        print("[*] Автосбор: Ctrl+C — остановить и вернуться в меню")
    try:
        return scraper_main(argv)
    except KeyboardInterrupt:
        print("\n[*] остановлено")
        return 0


def run_upgrade_from_menu(session: "MenuSession") -> bool:
    """Обновление отдельным процессом: в этом процессе — старый код. True — выйти из меню."""
    import subprocess

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    session.close_db()  # базу будут мигрировать — меню её отпускает
    code = subprocess.call([sys.executable, os.path.join(root, "main.py"), "--upgrade"], cwd=root)
    if code == 0:
        print("[+] Обновлено. Перезапустите программу (python main.py), чтобы работал новый код.")
        return True
    print("[!] Обновление не завершено — подробности выше и в database/upgrade.log")
    session.open_db()
    return False


def _upkeep_notice() -> None:
    """Новая версия кода или библиотек на диске — сказать над меню (один раз на причину), D-077."""
    from .upkeep import current

    keeper = current()
    text = keeper.notice() if keeper is not None else None
    if text:
        print(text + "\n")


def run_menu(
    *,
    db_path: Optional[str] = None,
    print_db_stats: Callable[..., None],
    run_capture: Callable[[Any], int],
    make_capture_args: Callable[..., Any],
) -> int:
    """Цикл меню, пока пользователь не выйдет. Возвращает код выхода."""
    session = MenuSession(db_path)
    print(f"[*] Интерактивное меню. БД: {session.db.path if session.db else config.db_path()}")
    print("    Флаги CLI по-прежнему работают; сюда — если удобнее выбирать пункты.")
    print("    То же без терминала — дашборд в браузере, раздел «Управление» (/control): задачи кнопками,\n"
          "    журналы, настройки.\n")

    actions = {
        "1": "stats",
        "2": "capture",
        "3": "parse_queue",
        "4": "import_queue",
        "5": "reset_queue",
        "6": "settings",
        "7": "enrich",
        "8": "set_password",
        "9": "clean_all",
        "10": "errors",
        "11": "analysis",
        "12": "upgrade",
        "13": "watch",
        "14": "status_all",
        "15": "retry_failed",
        "16": "doctor",
        "0": "quit",
        "q": "quit",
        "quit": "quit",
        "exit": "quit",
    }

    try:
        while True:
            _upkeep_notice()
            print(
                "photo-parser\n"
                "  1) Статистика БД\n"
                "  2) Собрать картинки с URL…\n"
                "  3) Разобрать очередь (queue.txt подхватывается сам)\n"
                "  4) Добавить ссылки из queue.txt в очередь (не разбирая)\n"
                "  5) Сбросить очередь (domain / url)\n"
                "  6) Настройки\n"
                "  7) Досчитать техническое (phash / title / дубли)\n"
                "  8) Задать / сменить пароль clean-all\n"
                "  9) Clean-all (сброс БД + raw_all)\n"
                "  10) Показать ошибки\n"
                "  11) Анализ лиц и лучшие кадры…\n"
                "  12) Обновить программу (копия баз → git pull → библиотеки → миграции → модели; сбор и анализ\n"
                "      сами остановятся и после запустятся снова — настройка upgrade_pauses_work)\n"
                "  13) Автосбор: следить за очередью и queue.txt (Ctrl+C — назад в меню)\n"
                "  14) Состояние всего: сбор, очередь, анализ, разметка, модели\n"
                "  15) Вернуть упавшие страницы в очередь\n"
                "  16) Самопроверка установки (doctor)\n"
                "  0) Выход"
            )
            try:
                choice = input("> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\n[*] выход")
                return 0

            action = actions.get(choice)
            if action is None:
                print("[!] неизвестный пункт\n")
                continue
            if action == "quit":
                return 0

            try:
                if action == "stats":
                    assert session.images is not None and session.links is not None
                    print_db_stats(session.images, session.links)
                elif action == "errors":
                    dump_to_terminal()
                elif action == "analysis":
                    run_analysis_menu()
                elif action == "upgrade":
                    if run_upgrade_from_menu(session):
                        return 0
                elif action == "set_password":
                    run_set_clean_password()
                elif action == "clean_all":
                    if run_clean_all(close_db=session.close_db):
                        session.open_db()
                        print(f"[*] БД снова открыта: {session.db.path}")
                elif action == "reset_queue":
                    assert session.links is not None
                    kind = _ask("Что сбросить: domain или url", "domain").lower()
                    value = _ask("Значение")
                    if not value:
                        print("[!] пусто")
                    elif kind.startswith("url"):
                        n = session.links.reset_links(url=value)
                        print(f"[+] Сброшено в очередь: {n}")
                    else:
                        n = session.links.reset_links(domain=value)
                        print(f"[+] Сброшено в очередь: {n}")
                elif action == "enrich":
                    assert session.images is not None
                    what = _ask("phash / title / dups / all", "all").lower()
                    if what in ("phash", "all"):
                        enrich_phash(session.images)
                    if what in ("title", "all"):
                        fill_page_titles(session.images)
                    if what in ("dups", "duplicates", "all"):
                        link_phash_duplicates(session.images)
                elif action == "import_queue":
                    assert session.links is not None
                    ensure_queue_file()
                    custom = _ask(f"Файл [{queue_file_path()}]", "")
                    print_import_result(
                        import_queue(session.links, path=custom or None)
                    )
                elif action == "settings":
                    run_settings_menu()
                elif action == "capture":
                    settings = load_settings()
                    raw = _ask("URL")
                    url = seed_url(raw)
                    if not raw:
                        print("[!] URL пустой")
                    elif not url:
                        print(f"[!] Не адрес страницы: {raw} (пример: https://example.com/page)")
                    else:
                        args = make_capture_args(url=url)
                        settings.apply_to_args(args)
                        crawl = settings.resolve_crawl()
                        print(
                            f"[*] объём: depth={crawl['crawl_depth']}, "
                            f"pages={crawl['max_pages']}, images={crawl['max_images'] or '∞'}, "
                            f"весь сайт={crawl['same_domain_only']}"
                        )
                        if crawl["time_limit_seconds"] is not None:
                            print(f"[*] таймер: {crawl['time_limit_seconds']} с")
                        run_capture(args, session.images, session.runs, session.links)
                elif action == "parse_queue":
                    run_parse_queue(session, run_capture, make_capture_args)
                elif action in ("watch", "status_all", "retry_failed", "doctor"):
                    run_command_item(action, session)
            except (EOFError, KeyboardInterrupt):
                print("\n[!] отменено")
            except Exception as e:  # noqa: BLE001 — меню не должно падать целиком
                print(f"[!] {type(e).__name__}: {e}")

            if action != "quit" and action != "settings":
                _pause()
                print()
    finally:
        session.close_db()
