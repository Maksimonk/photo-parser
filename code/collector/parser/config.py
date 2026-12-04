"""Project paths and DB location.

Ничего не зашито жёстко: каждый путь можно переопределить переменной окружения
(или ключом в ``.env``, который ``main.py`` подгружает при старте).

    PHOTO_PARSER_DATA_DIR   корень ``data/`` (по умолчанию ./data)
    PHOTO_PARSER_DB         файл SQLite коллектора (по умолчанию <data>/database/database.sqlite)
    PHOTO_PARSER_ANALYSIS_DB файл SQLite анализа (по умолчанию <data>/database/analysis.sqlite)
    PHOTO_PARSER_RAW_ALL    накопительная папка (по умолчанию <data>/collector/raw_all)
    PHOTO_PARSER_ENV        путь к .env (по умолчанию ./.env)
    PHOTO_PARSER_CLEAN_PASSWORD_HASH  хеш пароля для --clean-all
    PHOTO_PARSER_SETTINGS   JSON настроек меню (по умолчанию <data>/database/settings.json)
    PHOTO_PARSER_BLOCKLIST  каталог списков запретов (по умолчанию <data>/database/block)
    PHOTO_PARSER_CAPTCHA    доп. селекторы капчи (по умолчанию <data>/captcha; папка не создаётся сама)
    PHOTO_PARSER_DASHBOARD  1/0 — поднимать веб-дашборд (по умолчанию 1)
    PHOTO_PARSER_DASHBOARD_PORT  порт дашборда (по умолчанию 8765)
    PHOTO_PARSER_ERRORS     журнал ошибок (по умолчанию <data>/database/errors.log)
    PHOTO_PARSER_CONSOLE    копия вывода терминала (по умолчанию <data>/database/console.log)
    PHOTO_PARSER_ACTIVITY   журнал действий (по умолчанию <data>/database/activity.log)
    PHOTO_PARSER_QUEUE      список ссылок на разбор (по умолчанию <data>/database/queue.txt)

Пути возвращают функции, а не константы: тесты и CLI меняют окружение на ходу.
"""

from __future__ import annotations

import os

PARSER_VERSION = "0.3.0"
# Версия алгоритма разбора страниц (algo_version.py): выросла — уже разобранные страницы один раз
# возвращаются в очередь при следующем сборе (новым алгоритмом могло найтись то, что старый пропустил).
# 2 — D-097: ленты новостных сайтов, «Далее» без адреса, маршрутные #-адреса.
CRAWL_ALGO_VERSION = 2

DEFAULT_DATA_DIR = "data"
COLLECTOR_DIRNAME = "collector"
DATABASE_DIRNAME = "database"
RAW_ALL_DIRNAME = "raw_all"
DB_FILENAME = "database.sqlite"
ANALYSIS_DB_FILENAME = "analysis.sqlite"
SETTINGS_FILENAME = "settings.json"
BLOCK_DIRNAME = "block"
CAPTCHA_DIRNAME = "captcha"
DASHBOARD_LOCK_FILENAME = "dashboard.lock"
ERRORS_FILENAME = "errors.log"
CONSOLE_FILENAME = "console.log"
ACTIVITY_FILENAME = "activity.log"
QUEUE_FILENAME = "queue.txt"
COLLECTOR_LOCK_FILENAME = "collector.lock"
# замки процессов и служебные файлы прогона (pid, адрес общего браузера, «стоп»…) — одной папкой рядом с базой
RUN_DIRNAME = "run"
BACKUPS_DIRNAME = "backups"
ORPHANS_DIRNAME = "orphans"
DEFAULT_DASHBOARD_PORT = 8765


def data_root() -> str:
    """``data/``: collector (фото) и database (sqlite / json / block)."""
    return os.environ.get("PHOTO_PARSER_DATA_DIR") or DEFAULT_DATA_DIR


def collector_dir() -> str:
    return os.path.join(data_root(), COLLECTOR_DIRNAME)


def database_dir() -> str:
    return os.path.join(data_root(), DATABASE_DIRNAME)


def data_dir() -> str:
    """Корень датасета: относительные ``images.path`` считаются от ``data/``.

    В БД пишется ``collector/raw_all/0001.jpg``.
    """
    return data_root()


def raw_all_dir() -> str:
    return os.environ.get("PHOTO_PARSER_RAW_ALL") or os.path.join(
        collector_dir(), RAW_ALL_DIRNAME
    )


def db_path() -> str:
    return os.environ.get("PHOTO_PARSER_DB") or os.path.join(
        database_dir(), DB_FILENAME
    )


def analysis_db_path() -> str:
    return os.environ.get("PHOTO_PARSER_ANALYSIS_DB") or os.path.join(
        database_dir(), ANALYSIS_DB_FILENAME
    )


def settings_file() -> str:
    return os.environ.get("PHOTO_PARSER_SETTINGS") or os.path.join(
        database_dir(), SETTINGS_FILENAME
    )


def blocklist_path() -> str:
    return os.environ.get("PHOTO_PARSER_BLOCKLIST") or os.path.join(
        database_dir(), BLOCK_DIRNAME
    )


def captcha_dir() -> str:
    """Опциональные CSS капчи. Каталог не создаём: встроенных селекторов достаточно."""
    return os.environ.get("PHOTO_PARSER_CAPTCHA") or os.path.join(
        data_root(), CAPTCHA_DIRNAME
    )


def errors_log_path() -> str:
    return os.environ.get("PHOTO_PARSER_ERRORS") or os.path.join(
        database_dir(), ERRORS_FILENAME
    )


def console_log_path() -> str:
    return os.environ.get("PHOTO_PARSER_CONSOLE") or os.path.join(
        database_dir(), CONSOLE_FILENAME
    )


def activity_log_path() -> str:
    return os.environ.get("PHOTO_PARSER_ACTIVITY") or os.path.join(
        database_dir(), ACTIVITY_FILENAME
    )


def queue_file_path() -> str:
    return os.environ.get("PHOTO_PARSER_QUEUE") or os.path.join(
        database_dir(), QUEUE_FILENAME
    )


def run_dir_beside(path: str) -> str:
    """``run/`` рядом с файлом базы: замки и служебные файлы процессов, а не рядом с данными."""
    return os.path.join(os.path.dirname(os.path.abspath(path)), RUN_DIRNAME)


def run_dir() -> str:
    """``<database>/run/``: все замки (сбор, воркеры, анализ, дашборд, служба…) и файлы прогона."""
    return os.path.join(database_dir(), RUN_DIRNAME)


def dashboard_lock_path() -> str:
    return os.environ.get("PHOTO_PARSER_DASHBOARD_LOCK") or os.path.join(run_dir(), DASHBOARD_LOCK_FILENAME)


def collector_lock_path() -> str:
    """flock процесса сбора (см. parser/locks.py)."""
    return os.environ.get("PHOTO_PARSER_COLLECTOR_LOCK") or os.path.join(run_dir(), COLLECTOR_LOCK_FILENAME)


def analysis_lock_path(analysis_db: str | None = None) -> str:
    """Замок прохода анализа — в ``run/`` рядом с analysis.sqlite."""
    return os.path.join(run_dir_beside(analysis_db or analysis_db_path()), "analysis.lock")


def analysis_follow_lock_path(analysis_db: str | None = None) -> str:
    """Замок «следящего» (фонового) анализа — на всё время его жизни."""
    return os.path.join(run_dir_beside(analysis_db or analysis_db_path()), "analysis.follow.lock")


def backups_dir() -> str:
    """Резервные копии SQLite перед миграциями схемы."""
    return os.path.join(database_dir(), BACKUPS_DIRNAME)


def orphans_dir() -> str:
    """Карантин файлов без строк в БД: sweeper переносит, а не удаляет."""
    return os.path.join(collector_dir(), ORPHANS_DIRNAME)


def min_domain_delay_default() -> float:
    """Пауза между запросами к домену по умолчанию (PHOTO_PARSER_MIN_DOMAIN_DELAY, 1 с)."""
    raw = (os.environ.get("PHOTO_PARSER_MIN_DOMAIN_DELAY") or "").strip()
    try:
        return max(0.0, float(raw)) if raw else 1.0
    except ValueError:
        return 1.0


# «человеческая» пауза между страницами одного сайта, с (равномерно случайная): считается от конца
# прошлой страницы этого сайта — при чередовании многих сайтов она обычно уже прошла (ждать 0 с), и
# заметна, только когда готовые ссылки остались у одного сайта
HUMAN_GAP_MIN_SECONDS = 6.0
HUMAN_GAP_MAX_SECONDS = 15.0


def human_page_gap(min_delay: float, *, fast: bool = False) -> "tuple[float, float] | None":
    """Случайная пауза между страницами одного сайта, с (D-083).

    Человек открывает следующую страницу не сразу, а почитав: по умолчанию
    HUMAN_GAP_MIN_SECONDS…HUMAN_GAP_MAX_SECONDS после конца прошлой страницы этого сайта. ``PHOTO_PARSER_HUMAN_GAP="lo,hi"`` меняет окно, ``0`` — выключает.
    Без добавки: ``--fast`` и явная нулевая пауза домена (тесты, осознанный быстрый сбор).
    """
    if fast or min_delay <= 0:
        return None
    raw = (os.environ.get("PHOTO_PARSER_HUMAN_GAP") or "").strip()
    if not raw:
        return (HUMAN_GAP_MIN_SECONDS, HUMAN_GAP_MAX_SECONDS)
    try:
        parts = [max(0.0, float(x)) for x in raw.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        return (HUMAN_GAP_MIN_SECONDS, HUMAN_GAP_MAX_SECONDS)
    if not parts or max(parts) <= 0:
        return None
    return (min(parts), max(parts))


def dashboard_port() -> int:
    raw = (os.environ.get("PHOTO_PARSER_DASHBOARD_PORT") or "").strip()
    if raw:
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    return DEFAULT_DASHBOARD_PORT


def dashboard_enabled() -> bool:
    raw = (os.environ.get("PHOTO_PARSER_DASHBOARD") or "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def ensure_data_layout() -> None:
    """Создать пустые каталоги раскладки ``data/``."""
    for directory in (
        raw_all_dir(),
        database_dir(),
        blocklist_path() if not os.path.isfile(blocklist_path()) else database_dir(),
    ):
        if directory.endswith(".json") or os.path.isfile(directory):
            continue
        os.makedirs(directory, exist_ok=True)
    from .analysis_db import ensure_analysis_database

    ensure_analysis_database()
    queue = queue_file_path()
    if not os.path.isfile(queue):
        os.makedirs(os.path.dirname(os.path.abspath(queue)), exist_ok=True)
        with open(queue, "w", encoding="utf-8") as fh:
            fh.write(
                "# Ссылки на разбор — один URL на строку.\n"
                "# Не путать с data/database/block/urls.txt (это запреты).\n"
                "# python main.py --import-queue\n\n"
            )


def relative_to_dataset(path: str) -> str:
    """Путь для колонки images.path — относительный от корня датасета картинок.

    Абсолютные пути ломают переносимость датасета между машинами, поэтому
    храним `collector/raw_all/<image_id>.jpg` (D-096; у старых — прежний путь),
    а не абсолютный путь.
    """
    try:
        return os.path.relpath(os.path.abspath(path), os.path.abspath(data_dir()))
    except ValueError:  # другой диск на Windows — оставляем как есть
        return path
