"""Раздел «Управление» дашборда (``/control``): задачи кнопками, настройки формой, сводка «что идёт».

Задача — отдельный процесс ``python -m scraper …`` из **белого списка** ``KINDS``: у каждой
задачи — свои поля (числа с пределами, выбор из списка, флажки, ссылки), сервер проверяет
каждое поле и сам собирает список аргументов. Никакой строки из браузера не попадает в shell:
``subprocess`` без ``shell=True``, первый аргумент — ``sys.executable``, рабочий каталог —
корень проекта, пути — только наши (папка задач, каталог выгрузок).

Задачу запускает посредник ``task_runner.py`` (своя сессия процессов): закрыли дашборд —
задача доработает; перезапустили — статус, журнал и код выхода читаются из файлов
``<data>/database/tasks/<id>.{json,log,lock}``. Живость — по ``flock`` посредника.

Конфликты: сбор — один (``collector.lock`` и наши задачи сбора), анализ — один (наши задачи
анализа; разовый ``analyze`` не запускается, пока идёт фоновый или ручной анализ —
``analysis.follow.lock`` / ``analysis.lock``), выборы моделей и загрузки — по одной, обновление —
только когда не идёт ничего и во время него не запускается ничего.

Запись (POST) — как у «Разметки»: JSON + заголовок ``X-Photo-Parser: 1``; сервер слушает
только 127.0.0.1 и сверяет заголовок Host (DNS rebinding) — см. DECISIONS D-060.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from urllib.parse import unquote

from .. import config

WRITE_HEADER = "X-Photo-Parser"
TASK_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))
RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task_runner.py")
KEEP_TASKS = 100  # сколько последних задач хранить (журналы старых удаляются)
KEEP_SETTING_BACKUPS = 20
MAX_URLS_IN_ARGV = 300  # больше — через файл и ``scraper import``
MAX_URLS = 100_000
LOG_CHUNK = 256 * 1024
UPLOAD_LIMIT = 8 * 1024 * 1024
STARTING_GRACE = 15.0  # секунд: посредник ещё не взял замок — задача «запускается»

_start_lock = threading.Lock()
_settings_lock = threading.Lock()
_status_cache: dict[str, Any] = {}


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


# --- белый список задач --------------------------------------------------------------------


@dataclass(frozen=True)
class Param:
    """Поле задачи. ``kind``: flag | int | float | choice | multi | urls | text."""

    name: str
    kind: str
    label: str
    help: str = ""
    flag: str = ""  # флаг CLI; у multi без флага — позиционные аргументы
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: tuple[tuple[str, str], ...] = ()
    choices_from: str = ""  # models | datasets — список из реестра
    default: Any = None
    pattern: str = ""  # text: полное совпадение
    join: str = ""  # multi: склеить через этот разделитель в одно значение флага
    as_flags: bool = False  # choice: значение само — флаг (--headed / --headless)
    placeholder: str = ""
    required: bool = False
    env: str = ""  # flag: не аргумент, а переменная окружения задачи (=1)
    flag_off: str = ""  # flag: флаг CLI, когда галка СНЯТА (галка по умолчанию стоит)
    locked: bool = False  # flag: всегда как default, галка показана некликабельной
    default_from: str = ""  # lines: текущее значение по умолчанию (monitor_sites — список монитора)


@dataclass(frozen=True)
class Kind:
    id: str
    group: str
    title: str
    help: str
    command: tuple[str, ...]  # аргументы после ``python -m scraper``
    params: tuple[Param, ...] = ()
    conflict: str = "free"  # collector | analysis | bench | download | upgrade | free
    stoppable: bool = True
    soft_stop: str = ""  # collector — мягкая остановка просьбой (как scraper stop)
    confirm: str = ""  # слово, которое надо ввести, чтобы запустить
    warn_codes: tuple[int, ...] = ()
    ok_codes: tuple[int, ...] = (0,)
    build: Optional[Callable[[dict[str, Any]], list[list[str]]]] = field(default=None, compare=False)
    long: bool = False  # идёт долго / до остановки


def _crawl_params(*, workers: bool, force: bool, old_queue: bool = False) -> tuple[Param, ...]:
    out = []
    if old_queue:
        # по умолчанию стоит: как раньше — хвост прошлых прогонов (часто — прерванный сбор)
        # дочищается вместе с вашими ссылками; снята — run --only-given
        out.append(Param("old_queue", "flag", "Разобрать и прежнюю очередь",
                         "снимите — разобрать только эти сайты: ваши ссылки, их недоразобранные страницы и "
                         "найденное обходом от них (в пределах глубины / весь сайт), плюс сайты, которые "
                         "вводили раньше, но до них не дошли (вводить заново не нужно, они — в первую "
                         "очередь, сайты всё равно идут по очереди); недоразобранные страницы других, уже "
                         "начатых сайтов ждут", default=True, flag_off="--only-given"))
    out += [
        Param("depth", "int", "Глубина обхода", "0 — только ваши страницы; 1 — и ссылки с них; пусто — как в "
              "настройках сбора (или прерванного прогона)", flag="--depth", minimum=0, maximum=1000),
        Param("max_pages", "int", "Страниц за прогон", "пусто — как в настройках", flag="--max-pages",
              minimum=1, maximum=1_000_000),
        Param("whole_site", "flag", "Весь сайт", "без предела глубины, не уходить на чужие домены",
              flag="--whole-site"),
        Param("time_limit", "int", "Лимит времени, с", "секунд на прогон; пусто — без лимита",
              flag="--time-limit", minimum=10, maximum=7 * 24 * 3600),
        Param("window", "choice", "Окно браузера", "с окном можно пройти капчу и войти на сайт; окно "
              "откроется на компьютере, где запущена программа",
              choices=(("", "как в настройках (с окном)"), ("headed", "с окном"), ("headless", "без окна")),
              as_flags=True),
        Param("wait_captcha", "flag", "Я у этого компьютера — ждать, пока пройду капчу",
              "капча ждёт вас в окне браузера (до «Ждать капчу»); без галочки страница с капчей "
              "откладывается, домен ставится на паузу", default=True, env="PHOTO_PARSER_ATTENDED"),
        Param("captcha_timeout", "int", "Ждать капчу, с", "пусто — 300; 0 — без предела",
              flag="--captcha-timeout", minimum=0, maximum=24 * 3600),
        Param("fast", "flag", "Быстро", "без человеческих пауз (чтение страницы, 6…15 с между страницами одного сайта) — ждать только по факту сети", flag="--fast"),
        Param("analysis", "choice", "Анализ лиц", "background — сам, параллельно со сбором; idle — анализ и поиск "
              "дублей ждут, пока идёт любой сбор, и досчитывают после (сбор быстрее)",
              flag="--analysis", choices=(("", "как в настройках"), ("background", "в фоне, параллельно"),
                                          ("idle", "когда сбор не идёт (быстрее сбор)"),
                                          ("manual", "только вручную"))),
        Param("video", "choice", "Видео", "frames — кадры с лицами из прямых видеофайлов",
              flag="--video", choices=(("", "как в настройках"), ("ignore", "пропускать"),
                                       ("frames", "кадры с лицами"))),
        Param("no_profile", "flag", "Одноразовый браузер", "без профиля ~/.photo-parser/chrome-profile "
              "(входы на сайты не сохранятся)", flag="--no-profile"),
        Param("max_attempts", "int", "Попыток на страницу", "после стольких падений подряд страница — dead; "
              "пусто — 3", flag="--max-attempts", minimum=1, maximum=50, placeholder="3"),
    ]
    if workers:
        out.append(Param("browsers", "int", "Браузеров", "на старте; браузеров × вкладок в каждом — сколько страниц "
                         "разбирается сразу (максимум). Сбор один: сколько браузеров на самом деле нужно, он решает "
                         "сам по замерам процессора и памяти, а при нехватке памяти сбавляет вкладки (D-128). "
                         "Пусто — 1", flag="--browsers", minimum=1, maximum=64, placeholder="1"))
        # выбор «вкладки или окна» убран из формы (владелец, 2026-11-19): браузеров и вкладок задаются
        # числами — «окна» то же, что N браузеров по одной вкладке; форма всегда запускает --mode tabs
        out.append(Param("workers", "int", "Вкладок в каждом браузере (страниц параллельно)",
                         "с какого числа вкладок на браузер начать; вкладки работают в фоне, капча ждёт вас в своей "
                         "вкладке; одну ссылку двое не откроют. Нужны отдельные окна — браузеров N, вкладок 1. "
                         "Всего вкладок — до 100. Это максимум: сколько вкладок работает сразу, подбирается само "
                         "по процессору, памяти и скорости сети",
                         flag="--workers", minimum=1, maximum=100))
        out.append(Param("fixed_tabs", "flag", "Сразу все вкладки",
                         "без подбора числа вкладок по скорости загрузки (как --fixed-tabs)", flag="--fixed-tabs"))
        out.append(Param("per_site", "int", "Страниц одного сайта одновременно",
                         "пусто — 1 (вежливо). Больше 1 — быстрее, но нагрузка на сайт выше; сайты с "
                         "crawl-delay всё равно ограничат скорость; после 429 / капчи на сайте — снова 1 "
                         "до конца прогона", flag="--per-site", minimum=1, maximum=64, placeholder="1"))
        out.append(Param("confirm_many", "flag", "Понимаю: больше 8 браузеров или вкладок может вызвать зависания",
                         "нужно отметить, если браузеров или вкладок больше 8", env="PHOTO_PARSER_CONFIRM_MANY"))
    if force:
        out.append(Param("force", "flag", "Разобрать заново",
                         "ваши ссылки — ещё раз при любом их статусе (и «мёртвые», 404, robots). Уже "
                         "разобранная головная страница открывается заново и без галки (на ней могли "
                         "появиться новые ссылки); разобранные внутренние страницы — нет",
                         flag="--force"))
    return tuple(out)


def _monitor_steps(values: dict[str, Any]) -> list[list[str]]:
    """Бесконечный парсинг: сохранить список сайтов, затем опрашивать до остановки."""
    return [["monitor", "set", "--lines", values.get("sites") or ""], ["monitor", "run"]]


def _collect_steps(values: dict[str, Any]) -> list[list[str]]:
    """«Собрать по ссылкам»: до 300 ссылок — ``run … -- URL…``; больше — файл: ``import`` и ``run``,
    а без прежней очереди — ``run --only-given --urls-file`` (ссылки той же пачки)."""
    links = values.pop("urls")
    values.pop("category", None)  # уже в строках ссылок (start_task): «адрес #N»
    flags = _flag_args(KINDS["collect"], values)
    if len(links) <= MAX_URLS_IN_ARGV:
        return [["run", *flags, "--", *links]]
    path = values["_urls_file"]
    if values.get("old_queue") is False:
        return [["run", *flags, "--urls-file", path]]
    return [["import", path], ["run", *flags]]


def _retry_sites_steps(values: dict[str, Any]) -> list[list[str]]:
    """«Спарсить сайты с ошибками» (D-132): ``retry-sites --kinds … [--domain …] -- <флаги сбора>`` — один процесс:
    список в файл, ссылки в очередь пачкой, сбор только её."""
    kind = KINDS["retry_sites"]
    own = {"kinds", "domain"}
    head = _flag_args(Kind(kind.id, kind.group, kind.title, kind.help, kind.command,
                           params=tuple(p for p in kind.params if p.name in own)), values)
    rest = _flag_args(Kind(kind.id, kind.group, kind.title, kind.help, kind.command,
                           params=tuple(p for p in kind.params if p.name not in own)), values)
    if "--kinds" not in head:
        head = ["--kinds", "403,ip", *head]
    return [["retry-sites", *head, "--", *rest]]


_ERROR_KINDS = (("403", "HTTP 403 (сайт не пускает)"), ("ip", "запрещено с IP (451, Access denied)"),
                ("captcha", "капча / антибот"), ("server", "5xx, 429"), ("network", "тайм-ауты и сеть"),
                ("other", "прочие"), ("gone", "404 / 410"))


_FEATURES = tuple((name, name) for name in ("dedup", "detect", "pose", "attributes", "quality", "embed",
                                             "cluster", "best"))
_FEATURE_LABELS = (("dedup", "почти-дубли"), ("detect", "поиск лиц"), ("pose", "поворот головы"),
                   ("attributes", "признаки"), ("quality", "качество"), ("embed", "эмбеддинги"),
                   ("cluster", "люди"), ("best", "лучшие кадры"))
_PROFILE = Param("profile", "choice", "Профиль моделей", "пусто — как в настройках анализа", flag="--profile",
                 choices=(("", "как в настройках"), ("fast", "fast — быстро"), ("balanced", "balanced"),
                          ("max", "max — все модели")))
def _category_choices() -> tuple[tuple[str, str], ...]:
    from ..site_categories import CATEGORIES

    return (("", "не ставить"), *((str(c.code), f"{c.code}. {c.name}") for c in CATEGORIES))


_CATEGORY_CHOICES = _category_choices()
_DOMAIN_RE = r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)+"
# список доменов через запятую / пробел / с новой строки (пауза сайтов на ходу, D-103)
_DOMAINS_RE = rf"{_DOMAIN_RE}([\s,;]+{_DOMAIN_RE})*"

# --- параметры идущего сбора на ходу (D-103) ---
_ONOFF = (("", "не менять"), ("on", "вкл"), ("off", "выкл"))
_TUNE_COLLECTS = (("", "все идущие сборы"), ("1", "сбор 1 — основной"),
                  *((str(n), f"сбор {n}") for n in range(2, 17)))


def _tune_params() -> tuple[Param, ...]:
    keep = "не менять"
    return (
        Param("collect", "choice", "Какой сбор", "номера — как в python -m scraper tune --show; обычно идёт один",
              choices=_TUNE_COLLECTS),
        Param("tabs", "int", "Вкладок (максимум)", "сколько вкладок может работать сразу (до 100; больше 8 — может "
              "подвисать); сколько работает на деле, подбирается само по процессору, памяти и скорости сети; "
              "уменьшили — лишние доделают страницу и закроются", minimum=1, maximum=100, placeholder=keep),
        Param("auto_tabs", "choice", "Подбор вкладок по скорости", "выкл — сразу все вкладки", choices=_ONOFF),
        Param("per_site", "int", "Страниц одного сайта одновременно", minimum=1, maximum=64, placeholder=keep),
        Param("time_limit", "int", "Лимит времени от начала сбора, с", "0 — без лимита", minimum=0,
              maximum=30 * 24 * 3600, placeholder=keep),
        Param("max_pages", "int", "Страниц за прогон (на вкладку)", minimum=1, maximum=1_000_000, placeholder=keep),
        Param("max_images", "int", "Фото за прогон", "0 — без предела", minimum=0, maximum=100_000_000,
              placeholder=keep),
        Param("depth", "int", "Глубина обхода", minimum=0, maximum=1000, placeholder=keep),
        Param("paused", "choice", "Пауза всего сбора", "пауза — вкладки доделывают страницу и ждут, не закрываясь; "
              "лимит времени идёт; «Остановить сбор» работает", choices=(("", "не менять"), ("on", "поставить на паузу"),
                                                                        ("off", "продолжить"))),
        Param("fast", "choice", "Быстро (без человеческих пауз)", choices=_ONOFF),
        Param("scroll", "choice", "Скроллить страницу", choices=_ONOFF),
        Param("scroll_passes", "int", "Проходов скролла", minimum=1, maximum=20, placeholder=keep),
        Param("max_scroll_seconds", "int", "Секунд скролла на страницу", minimum=0, maximum=4 * 3600,
              placeholder=keep),
        Param("captcha_timeout", "int", "Ждать капчу, с", "0 — без предела", minimum=0, maximum=24 * 3600,
              placeholder=keep),
        Param("video", "choice", "Видео", choices=(("", "не менять"), ("ignore", "пропускать"),
                                                   ("frames", "кадры с лицами"))),
        Param("page_timeout", "int", "Тайм-аут открытия страницы, с", "по умолчанию 45", minimum=5, maximum=600,
              placeholder=keep),
        Param("min_domain_delay", "float", "Пауза между страницами сайта, с", minimum=0, maximum=600,
              placeholder=keep),
        Param("pause_domains", "text", "Поставить сайты на паузу",
              "домены через запятую; сразу для всех сборов, до снятия", pattern=_DOMAINS_RE,
              placeholder="site.ru, other.ru"),
        Param("resume_domains", "text", "Снять паузу с сайтов", "домены через запятую", pattern=_DOMAINS_RE,
              placeholder="site.ru"),
        Param("reset", "flag", "Вернуть всё как при запуске", "забыть изменения на ходу (паузу сайтов не снимает)"),
    )


def _tune_steps(values: dict[str, Any]) -> list[list[str]]:
    """«Параметры идущего сбора»: ``tune ключ=значение … [--collect N] [--reset]``; ничего не выбрано — ``--show``."""
    import re as _re

    pairs = []
    for p in _tune_params():
        if p.name in ("collect", "reset"):
            continue
        value = values.get(p.name)
        if value in (None, "", False):
            continue
        if p.name in ("pause_domains", "resume_domains"):
            value = ",".join(x for x in _re.split(r"[\s,;]+", str(value)) if x)
        elif isinstance(value, float):
            value = f"{value:g}"
        pairs.append(f"{p.name}={value}")
    tail = (["--collect", values["collect"]] if values.get("collect") else []) + (["--reset"] if values.get("reset") else [])
    if not pairs and not values.get("reset"):
        return [["tune", "--show"]]
    return [["tune", *pairs, *tail, "--show"]]

KIND_LIST: tuple[Kind, ...] = (
    # --- сбор ---
    Kind("collect", "collect", "Собрать по ссылкам",
         "Ваши ссылки или домены — в очередь и сразу разобрать (как python -m scraper run URL…). "
         "Досбор: уже разобранную головную страницу сайт открывает заново (на ней могли появиться новые "
         "ссылки), внутренние — только ещё не разобранные. С галкой «Разобрать и прежнюю очередь» — и "
         "всё, что осталось в очереди с прошлых раз; без неё (run --only-given) — эти сайты (их "
         "недоразобранное и найденное от них) и сайты, которые вводили раньше, но до них не дошли: они "
         "идут первыми, сайты по-прежнему чередуются. Несколько браузеров делят одну очередь: первый "
         "открывает стартовую, остальные ждут найденных ссылок и разбирают их в своих окнах.",
         ("run",), params=(Param("urls", "urls", "Ссылки или домены", "по одной на строку; можно загрузить "
                                 ".txt / .csv / .xlsx. Метка категории — через пробел после адреса: "
                                 "«https://ria.ru #3» (номер 1–10 или код: gov, edu, news, social, video, "
                                 "stock, biz, culture, events, other); в .xlsx — столбец категории в той же "
                                 "строке", required=True),
                           Param("category", "choice", "Категория для всех ссылок",
                                 "ссылкам без своей метки «#N»; пусто — не ставить (разметит модель или вы во "
                                 "вкладке «Категории»)", choices=_CATEGORY_CHOICES),
                           *_crawl_params(workers=True, force=True, old_queue=True)),
         conflict="collector", soft_stop="collector", build=_collect_steps, long=True),
    Kind("queue", "collect", "Разобрать очередь",
         "Всё, что ждёт в очереди и в queue.txt (как python -m scraper run без ссылок): ваши ссылки — всегда, "
         "найденные обходом — в пределах глубины. Повторный запуск продолжает с места обрыва. Сайты идут по "
         "очереди (поровну). Можно запускать дополнительно сколько угодно раз, не прерывая идущие: сборы "
         "делят одну очередь, одну ссылку двое не откроют. Ссылки, появившиеся во время разбора (queue.txt, "
         "блок «Добавить ссылки», новые сайты), тоже разбираются.",
         ("run",), params=_crawl_params(workers=True, force=False), conflict="collector",
         soft_stop="collector", long=True),
    Kind("watch", "collect", "Автосбор",
         "Держит сбор, пока не остановите: новые строки queue.txt — в очередь, есть работа — прогон, нет — сон "
         "(python -m scraper watch). Раз в сутки — копия баз.",
         ("watch",), params=(
             Param("interval", "float", "Проверять очередь раз в, с", "без дела; queue.txt будит сразу",
                   flag="--interval", minimum=5, maximum=3600),
             Param("until", "text", "Закончить к (ЧЧ:ММ)", "пусто — пока не остановите", flag="--until",
                   pattern=r"([01]?[0-9]|2[0-3]):[0-5][0-9]", placeholder="07:30"),
             Param("recrawl_days", "float", "Повторять стартовые через, дней",
                   "стартовые страницы старше — разобрать снова", flag="--recrawl-days", minimum=0.1, maximum=365),
             *[p for p in _crawl_params(workers=False, force=False)]),
         conflict="collector", soft_stop="collector", long=True),
    Kind("monitor", "collect", "Бесконечный парсинг сайтов",
         "Головные страницы опрашиваются по расписанию в отдельном браузере (сверх «Браузеров параллельно»), "
         "по вкладке на сайт: закрытую вкладку откроет снова, лишние закроет, убранный из списка сайт — закроет. "
         "Новые страницы этого домена разбираются (весь сайт), ссылки на другие сайты копятся в очереди. "
         "Раз в «старые» минут проходит и по уже разобранным страницам домена: те же фото не качает, новые "
         "скачивает, ищет новые ссылки. Список можно менять на ходу — задача ниже.",
         ("monitor", "run"), params=(
             Param("sites", "lines", "Головные страницы сайтов",
                   "по одной на строку: адрес [раз в … минут опрос, 15] [раз в … минут старые страницы, 60] — "
                   "например «https://site.ru 10 60»; домен берётся из адреса", default_from="monitor_sites",
                   required=True),
             Param("whole_site", "flag", "Парсить весь сайт", "для бесконечного парсинга всегда включено",
                   default=True, locked=True)),
         conflict="monitor", build=_monitor_steps, long=True),
    Kind("monitor_sites", "collect", "Бесконечный парсинг: изменить список сайтов",
         "Сохранить список, не останавливая идущий парсинг: вкладки откроются и закроются сами в течение "
         "нескольких секунд.",
         ("monitor", "set"), params=(
             Param("sites", "lines", "Головные страницы сайтов",
                   "по одной на строку: адрес [минут] [старые_минут]; пусто — список очистится",
                   default_from="monitor_sites"),),
         build=lambda v: [["monitor", "set", "--lines", v.get("sites") or ""]]),
    Kind("tune", "collect", "Параметры идущего сбора",
         "Изменить на ходу, без перезапуска — со следующей страницы (python -m scraper tune): вкладки и подбор, "
         "лимиты прогона, пауза всего сбора или отдельных сайтов, поведение страниц. Пустое поле — не менять. "
         "Лимит времени считается от начала сбора.",
         ("tune",), params=_tune_params(), build=_tune_steps),
    Kind("stop_collector", "collect", "Остановить сбор",
         "Мягко — после текущей страницы (как python -m scraper stop), кто бы его ни запустил: эта страница, "
         "меню или терминал. «Сразу» — текущая страница вернётся в очередь.",
         ("stop",), params=(Param("now", "flag", "Сразу", "не ждать конца страницы", flag="--now"),),
         stoppable=True, ok_codes=(0, 1)),
    Kind("retry_failed", "collect", "Вернуть упавшие страницы",
         "failed / dead — снова в очередь (python -m scraper retry-failed)",
         ("retry-failed",), params=(
             Param("captcha", "flag", "И с капчей", flag="--captcha"),
             Param("gone", "flag", "И 404 / 410", flag="--gone"),
             Param("domain", "text", "Только домен", flag="--domain", pattern=_DOMAIN_RE,
                   placeholder="example.com"))),
    Kind("retry_sites", "collect", "Спарсить сайты с ошибками (403 и др.)",
         "Ссылки, которые уже прошли сбор с ошибкой (HTTP 403, «запрещено подключение с IP сервера», капча, 5xx, "
         "тайм-ауты…), — список в файл (database/retry_sites), снова в очередь отдельной пачкой вместе с ещё не "
         "пробованными страницами тех же сайтов, паузы этих сайтов сняты (кроме поставленных вручную), и сразу "
         "сбор только этой пачки (python -m scraper retry-sites). Разобранные страницы не трогаются; сайт снова "
         "не пустит — ссылки вернутся в карантин, а не пропадут. Повторный запуск подхватит и не пройденные "
         "прошлым.",
         ("retry-sites",), params=(
             Param("kinds", "multi", "Какие ошибки", "пусто — 403 и «запрещено с IP»", flag="--kinds", join=",",
                   choices=_ERROR_KINDS, default=("403", "ip")),
             Param("domain", "text", "Только домен", "пусто — все сайты с такими ошибками", flag="--domain",
                   pattern=_DOMAIN_RE, placeholder="example.com"),
             *_crawl_params(workers=True, force=False)),
         conflict="collector", soft_stop="collector", long=True, build=_retry_sites_steps),
    Kind("domains_sync", "collect", "Сверить Excel/domains.xlsx",
         "Привести учёт доменов к базе (python -m scraper domains); дашборд и так сверяет раз в 5 минут",
         ("domains",)),
    Kind("categorize", "collect", "Разметить категории сайтов",
         "Сайты без категории: правила по адресу, затем локальная модель Qwen3-Embedding-0.6B по заголовкам "
         "страниц (python -m scraper categorize). Ручные метки и метки ссылок не трогаются; сомнительные — "
         "фильтр во вкладке «Категории». Процесс модели перезапускается каждые 300 сайтов — память не копится.",
         ("categorize",), params=(
             Param("workers", "int", "Процессов модели", "каждый ≈ 2,4 ГБ памяти; пусто — 1", flag="--workers",
                   minimum=1, maximum=8, placeholder="1"),
             Param("limit", "int", "Не больше сайтов", "пусто — 5000", flag="--limit", minimum=1,
                   maximum=1_000_000),
             Param("redo", "flag", "Переразметить и размеченное моделью", flag="--redo"),
             Param("no_model", "flag", "Только правила по адресу", "без модели — за секунды", flag="--no-model")),
         long=True),
    # --- анализ ---
    Kind("analyze", "analysis", "Анализ лиц — разово",
         "Пройти по всем ещё не разобранным фото (python -m scraper analyze). Можно остановить и "
         "продолжить: сделанное не теряется.",
         ("analyze",), params=(
             _PROFILE,
             Param("only", "multi", "Только эти функции", "пусто — весь анализ", flag="--only", join=",",
                   choices=_FEATURE_LABELS),
             Param("limit", "int", "Не больше заданий на этап", flag="--limit", minimum=1, maximum=10_000_000),
             Param("recluster", "flag", "Пересобрать людей с нуля", "и пересчитать лучшие кадры",
                   flag="--recluster"),
             Param("download_models", "flag", "Докачать недостающие веса", flag="--download-models")),
         conflict="analysis", long=True),
    Kind("follow", "analysis", "Анализ лиц — следить за новыми",
         "Проходит по новым фото, пока идёт сбор, затем последний проход и выход (python -m scraper analyze "
         "--follow) — так сбор и запускает анализ сам.",
         ("analyze", "--follow"), params=(_PROFILE,), conflict="analysis", long=True),
    Kind("photos", "analysis", "Пересобрать папки фото",
         "data/photos: raw — все фото, faces — каждое лицо (кроп по настройкам анализа), annotated — с рамками. "
         "Досчитывается только новое; кроп поменяли — лица пересоберутся.",
         ("photos",), params=(Param("rebuild", "flag", "Переписать всё заново", flag="--rebuild"),),
         conflict="analysis"),
    Kind("bg_report", "analysis", "Отчёт по фону «как на паспорт» (PDF)",
         "До / после на годных лицах с разных сайтов: исходный кроп, белый фон, маска выреза, маска поверх снимка с "
         "линией лица; проверка выреза. → export/background-report-….pdf (python -m scraper bg-report).",
         ("bg-report",), params=(
             Param("limit", "int", "Сколько лиц", flag="--limit", minimum=1, maximum=500, placeholder="40"),
             Param("domain", "text", "Только с сайта", flag="--domain", pattern=_DOMAIN_RE)),
         conflict="analysis"),
    Kind("dups", "analysis", "Найти дубли по всей базе",
         "Одинаковые снимки и лица (python -m scraper dups); возобновляемо, файлы не удаляются",
         ("dups",), params=(
             Param("scope", "choice", "Что проверять", flag="--scope",
                   choices=(("new", "только новое"), ("all", "всю базу заново")), default="new"),
             Param("rebuild", "flag", "Забыть сохранённый ход", flag="--rebuild")),
         conflict="analysis"),
    Kind("calibrate", "analysis", "Откалибровать ансамбль",
         "Веса моделей и пороги по вашим ручным меткам (нужно ≥ 50 на признак); метки не меняются",
         ("calibrate",), params=(Param("min_labels", "int", "Меток на признак, не меньше", flag="--min-labels",
                                       minimum=10, maximum=100_000),), conflict="analysis"),
    Kind("train", "analysis", "Дообучить зонды",
         "Линейные модели поверх CLIP лица по ручной разметке; внедряются, только если лучше ансамбля",
         ("train",), params=(
             Param("force", "flag", "Переобучить, даже если меток не прибавилось", flag="--force"),
             Param("dry_run", "flag", "Только показать, что будет обучено", flag="--dry-run"),
             Param("min_new", "int", "Обучать, если прибавилось меток ≥", flag="--min-new", minimum=0,
                   maximum=1_000_000)),
         conflict="analysis"),
    Kind("compare_models", "analysis", "Сравнить модели",
         "Согласие моделей и точность против ваших меток → MODEL_COMPARISON.md", ("compare-models",),
         conflict="analysis"),
    # --- выгрузка ---
    Kind("export_zip", "export", "Выгрузить zip по условиям",
         "Кропы лиц + таблицы (лица, признаки, история меток, источники, дубли) → export/faces-export-….zip. "
         "Ровно найденное поиском — кнопкой «Выгрузить найденное» в «Найдено».",
         ("export", "--zip"), params=(
             Param("accepted_only", "flag", "Только годные", "не отбракованные и не убранные дублем",
                   flag="--accepted-only", default=True),
             Param("verified_only", "flag", "Только проверенные вручную", flag="--verified-only"),
             Param("no_open_flags", "flag", "Без открытых вопросов разметки", flag="--no-open-flags"),
             Param("max_cone", "float", "Поворот головы не больше, °", "12 — строже 15°; 18 — и «почти анфас»",
                   flag="--max-cone", minimum=1, maximum=90),
             Param("min_quality", "float", "Качество лица не ниже (0–1)", flag="--min-quality", minimum=0,
                   maximum=1),
             Param("domain", "text", "Только с сайта", flag="--domain", pattern=_DOMAIN_RE,
                   placeholder="example.com"),
             Param("cutouts", "choice", "Снимки без фона", flag="--cutouts",
                   choices=(("include", "со всеми"), ("exclude", "без них"), ("only", "только они")),
                   default="include"),
             Param("include_originals", "flag", "Положить исходные фото", flag="--include-originals"),
             Param("xlsx", "flag", "Ещё faces.xlsx", flag="--xlsx"),
             Param("keep_alpha", "flag", "Прозрачные — PNG с прозрачностью", flag="--keep-alpha"),
             Param("include_sensitive", "flag", "С чувствительными признаками",
                   "тон кожи, цвет глаз, этничность — оценка моделей", flag="--include-sensitive")),
         conflict="analysis"),
    Kind("export_best", "export", "Выгрузить лучшие кадры людей",
         "export/best/ + manifest.csv / json (python -m scraper export); скачать папкой zip — в «Выгрузках»",
         ("export",), conflict="analysis"),
    # --- то, что раньше было только в терминале (F15) ---
    Kind("redetect", "analysis", "Повторный поиск лиц",
         "Заново искать лица на уже разобранных снимках текущими детекторами (python -m scraper analyze "
         "--redetect): рамки сопоставляются с прежними, ручная разметка сохраняется. Только по кнопке.",
         ("analyze", "--redetect"), params=(_PROFILE,), conflict="analysis", long=True),
    Kind("dedup_photos", "analysis", "Склеить полные дубли фото",
         "Тот же снимок в другом размере или сжатии: лучшая копия остаётся, файлы остальных — в карантин "
         "collector/deleted/ (python -m scraper dedup photos). Анализ делает это сам после прохода; идёт сбор — "
         "отказ.", ("dedup", "photos"),
         params=(Param("dry_run", "flag", "Только показать план", "ничего не менять", flag="--dry-run"),),
         conflict="analysis", ok_codes=(0,)),
    Kind("restore_deleted", "analysis", "Вернуть фото из карантина «лиц нет»",
         "Файлы из папки карантина collector/deleted/<время>/ — на место, строки сбора снова «скачано»; "
         "автоудаление их больше не трогает, анализ разберёт их заново (python -m scraper restore-deleted). "
         "Идёт сбор — отказ.", ("restore-deleted",),
         params=(Param("folder", "choice", "Папка карантина", "дата удаления — число фото", choices_from="deleted",
                       required=True),),
         conflict="analysis", build=lambda v: [["restore-deleted", _deleted_folder(v["folder"])]]),
    Kind("quarantine_list", "service", "Карантин файлов: сколько места",
         "Сколько файлов и места в карантине и сколько из них старше 30 дней (python -m scraper quarantine list)",
         ("quarantine", "list")),
    Kind("quarantine_purge", "service", "Очистить карантин файлов",
         "Безвозвратно удалить файлы карантина старше N дней (python -m scraper quarantine purge --yes). Объём — "
         "задачей «Карантин файлов: сколько места» или в «Обзоре»; моложе 30 дней не удаляется.",
         ("quarantine", "purge"),
         params=(Param("days", "int", "Старше, дней", "не меньше 30", minimum=30, maximum=3650, default=30,
                       placeholder="30"),),
         confirm="удалить",
         build=lambda v: [["quarantine", "purge", "--older-than", f"{int(v.get('days') or 30)}d", "--yes"]]),
    # --- выбор моделей на открытых наборах ---
    Kind("pose_select", "bench", "Выбрать оценщик поворота головы",
         "Замер на AFLW2000-3D и выбор → configs/pose_selected.yaml (python -m scraper pose select)",
         ("pose", "select"), params=(
             Param("limit", "int", "Не больше лиц", "для быстрой проверки", flag="--limit", minimum=10,
                   maximum=100_000),
             Param("no_real", "flag", "Не смотреть на ваши фото", flag="--no-real"),
             Param("real_limit", "int", "Ваших лиц для проверки устойчивости", flag="--real-limit", minimum=10,
                   maximum=100_000)),
         conflict="bench", long=True),
    Kind("agegender_select", "bench", "Выбрать модели возраста и пола",
         "UTKFace, FairFace, CACD, CelebA → configs/age_gender_selected.yaml", ("agegender", "select"),
         conflict="bench", long=True),
    Kind("attributes_select", "bench", "Веса моделей признаков",
         "CelebA и FairFace → configs/attribute_weights.yaml", ("attributes", "select"),
         params=(Param("limit", "int", "Лиц на часть набора", flag="--limit", minimum=50, maximum=100_000),),
         conflict="bench", long=True),
    Kind("quality_select", "bench", "Порог качества лица",
         "Синтетические порчи LFW и FairFace → configs/quality_thresholds.yaml", ("quality", "select"),
         params=(Param("limit", "int", "Лиц на часть набора", flag="--limit", minimum=50, maximum=100_000),),
         conflict="bench", long=True),
    Kind("identity_select", "bench", "Порог «тот же человек»",
         "Пары LFW → configs/identity_thresholds.yaml", ("identity", "select"), conflict="bench", long=True),
    Kind("pose_show", "bench", "Показать текущие выборы",
         "Поворот, возраст и пол, признаки, качество, «тот же человек» — что выбрано сейчас",
         ("pose", "show"), build=lambda _v: [["pose", "show"], ["agegender", "show"], ["attributes", "show"],
                                              ["quality", "show"], ["identity", "show"]]),
    # --- модели и наборы ---
    Kind("models_list", "download", "Какие веса скачаны", "python -m scraper models list", ("models", "list")),
    Kind("models_download", "download", "Скачать веса моделей",
         "С проверкой sha256; пусто — все недостающие", ("models", "download"),
         params=(Param("name", "choice", "Модель", choices_from="models"),), conflict="download", long=True,
         build=lambda v: [["models", "download", *([v["name"]] if v.get("name") else [])]]),
    Kind("datasets_list", "download", "Какие наборы скачаны", "python -m scraper datasets list",
         ("datasets", "list")),
    Kind("datasets_download", "download", "Скачать открытые наборы",
         "Для выбора моделей (BIWI, CelebA, LFW…, всего ≈7 ГБ) в .cache; sha256 сверяется",
         ("datasets", "download"), params=(
             Param("names", "multi", "Наборы", "пусто — все", choices_from="datasets"),
             Param("force", "flag", "Скачать заново", flag="--force")),
         conflict="download", long=True),
    # --- обслуживание ---
    Kind("status_all", "service", "Состояние всего",
         "Сбор, очередь, анализ, разметка, модели, диск (python -m scraper status --all)", ("status", "--all")),
    Kind("doctor", "service", "Самопроверка (doctor)",
         "Версии, Chromium, базы, модели, пробное фото", ("doctor",), params=(
             Param("quick", "flag", "Быстро", "без запуска Chromium и моделей", flag="--quick"),
             Param("deep", "flag", "Пересчитать sha256 всех весов", flag="--deep"))),
    Kind("verify", "service", "Проверить базу и файлы", "Только чтение (python -m scraper verify)",
         ("verify",), params=(Param("hash", "flag", "Пересчитать sha256 всех файлов", flag="--hash"),),
         ok_codes=(0, 1)),
    Kind("db_backup", "service", "Копия баз за сегодня",
         "database/backups/ (7 дневных + 4 недельных); автосбор делает её сам", ("db", "backup"),
         params=(Param("force", "flag", "Даже если за сегодня есть", flag="--force"),)),
    Kind("upgrade", "service", "Обновить программу",
         "Копия баз → git pull (только fast-forward) → библиотеки → миграции → модели → самопроверка "
         "(python main.py --upgrade). Только когда ничего не идёт; после — перезапустите программу.",
         ("upgrade",), params=(
             Param("skip_datasets", "flag", "Не качать открытые наборы (≈7 ГБ)", flag="--skip-datasets"),
             Param("latest", "flag", "Обновить библиотеки до последних версий", flag="--latest")),
         conflict="upgrade", stoppable=False, confirm="обновить", warn_codes=(3,), long=True),
)
KINDS: dict[str, Kind] = {k.id: k for k in KIND_LIST}
GROUPS = (("collect", "Сбор"), ("analysis", "Анализ лиц"), ("export", "Выгрузка"),
          ("bench", "Выбор моделей на открытых наборах"), ("download", "Модели и наборы"),
          ("service", "Обслуживание"))


_DELETED_NAME = re.compile(r"^[0-9]{8}-[0-9]{6}(-[a-z0-9-]{1,32})?$")
DELETED_CHOICES = 60  # папок карантина в списке «Вернуть фото» (новые сверху)
_manifest_cache: dict[str, tuple[int, Optional[int]]] = {}


def _deleted_root() -> str:
    return os.path.join(config.collector_dir(), "deleted")


def _deleted_folder(name: str) -> str:
    """Имя папки из списка → абсолютный путь (только папки карантина ``collector/deleted/<время>``)."""
    if not _DELETED_NAME.match(name or ""):
        raise ValueError("папка карантина: выберите из списка")
    return os.path.join(os.path.abspath(_deleted_root()), name)


def deleted_choices() -> tuple[tuple[str, str], ...]:
    """Папки карантина «лиц нет» (``manifest.json`` со списком ``files``), которые можно вернуть."""
    root = _deleted_root()
    try:
        names = sorted((n for n in os.listdir(root) if _DELETED_NAME.match(n)), reverse=True)
    except OSError:
        return ()
    out = []
    for name in names:
        path = os.path.join(root, name, "manifest.json")
        try:
            stamp = os.stat(path).st_mtime_ns
        except OSError:
            continue
        hit = _manifest_cache.get(path)
        if hit is None or hit[0] != stamp:  # списки бывают по мегабайту — разбирать один раз
            try:
                with open(path, encoding="utf-8") as fh:
                    doc = json.load(fh)
            except (OSError, ValueError):
                continue
            files = doc.get("files") if isinstance(doc, dict) else None
            hit = _manifest_cache[path] = (stamp, len(files) if isinstance(files, list) else None)
        photos = hit[1]
        if photos is None:
            continue  # склеенные копии (D-076) так не возвращаются
        when = name[6:8] + "." + name[4:6] + "." + name[:4] + " " + name[9:11] + ":" + name[11:13]
        why = "автоматически" if name.endswith("-no-face") else "вручную"
        out.append((name, f"{when} — {photos} фото ({why})"))
        if len(out) >= DELETED_CHOICES:
            break
    return tuple(out)


def _registry_choices(source: str) -> tuple[tuple[str, str], ...]:
    if source == "deleted":
        return deleted_choices()
    try:
        if source == "models":
            from ..analysis import models

            return (("", "все недостающие"),) + tuple((n, n) for n in sorted(models.REGISTRY))
        if source == "datasets":
            from ..analysis import datasets

            return tuple((n, f"{n} — {spec.title}" if getattr(spec, "title", "") else n)
                         for n, spec in datasets.REGISTRY.items())
    except Exception:  # noqa: BLE001 — анализ не установлен: выбор пуст, задача сама объяснит
        return ()
    return ()


def _choices(param: Param) -> tuple[tuple[str, str], ...]:
    return _registry_choices(param.choices_from) if param.choices_from else param.choices


def _param_default(p: Param) -> Any:
    if p.default_from == "monitor_sites":
        from .. import monitor

        return monitor.format_lines(monitor.load_sites())
    return p.default


def catalog() -> dict[str, Any]:
    """Описание задач для формы на странице (поля, подсказки, пределы)."""
    kinds = []
    for kind in KIND_LIST:
        kinds.append({
            "id": kind.id, "group": kind.group, "title": kind.title, "help": kind.help,
            "command": "python -m scraper " + " ".join(kind.command), "conflict": kind.conflict,
            "stoppable": kind.stoppable, "confirm": kind.confirm, "long": kind.long,
            "soft_stop": bool(kind.soft_stop),
            "params": [{"name": p.name, "kind": p.kind, "label": p.label, "help": p.help,
                        "min": p.minimum, "max": p.maximum, "default": _param_default(p),
                        "placeholder": p.placeholder, "locked": p.locked,
                        "required": p.required, "pattern": p.pattern,
                        "choices": [list(c) for c in _choices(p)]} for p in kind.params],
        })
    return {"groups": [list(g) for g in GROUPS], "kinds": kinds}


# --- проверка полей ------------------------------------------------------------------------


def normalize_links(lines: list[str]) -> tuple[list[str], list[str]]:
    """Строки → (ссылки для сбора, пропущенные). Правила — как у ``scraper add``.

    Метка категории в строке (``адрес #3``, D-099) сохраняется: ссылка уходит в сбор как ``адрес #3``."""
    from ..crawl import _SKIP_SCHEMES, is_followable
    from ..site_categories import split_label, with_label
    from ..urls import page_url_key, stored_http_url

    good: list[str] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for raw in lines:
        text = str(raw or "").strip().strip("\ufeff")
        if not text or text.startswith("#"):
            continue
        text, category = split_label(text)
        if len(text) > 2048 or any(ch.isspace() for ch in text) or text.startswith("-"):
            skipped.append(text[:200])
            continue
        scheme = text.split(":", 1)[0].lower() if "://" in text or text.startswith(("javascript:", "mailto:",
                                                                                      "data:", "tel:")) else ""
        if scheme and scheme not in ("http", "https"):
            skipped.append(text[:200])
            continue
        if not scheme and "." not in text.split("/")[0]:
            skipped.append(text[:200])
            continue
        try:
            url = stored_http_url(text if "://" in text else f"https://{text}")
        except Exception:  # noqa: BLE001 — кривая ссылка
            skipped.append(text[:200])
            continue
        if (not url or not url.lower().startswith(("http://", "https://")) or not is_followable(url)
                or url.split(":", 1)[0].lower() in _SKIP_SCHEMES):
            skipped.append(text[:200])
            continue
        key = page_url_key(url) or url
        if key in seen:
            continue
        seen.add(key)
        good.append(with_label(url, category))
    return good, skipped


def _number(param: Param, value: Any, *, integer: bool) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{param.label}: нужно число")
    if isinstance(value, str):
        value = value.strip().replace(",", ".")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{param.label}: нужно число") from None
    if not math.isfinite(number):
        raise ValueError(f"{param.label}: нужно число")
    if integer:
        if number != int(number):
            raise ValueError(f"{param.label}: нужно целое число")
        number = int(number)
    if param.minimum is not None and number < param.minimum:
        raise ValueError(f"{param.label}: не меньше {param.minimum:g}")
    if param.maximum is not None and number > param.maximum:
        raise ValueError(f"{param.label}: не больше {param.maximum:g}")
    return number


def validate(kind: Kind, raw: Any) -> dict[str, Any]:
    """Поля из браузера → проверенные значения. Неизвестное поле, не тот тип, вне пределов — отказ."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("поля задачи — объект")
    known = {p.name: p for p in kind.params}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ValueError(f"неизвестные поля: {', '.join(unknown)}")
    values: dict[str, Any] = {}
    for p in kind.params:
        value = raw.get(p.name, p.default)
        if p.kind == "flag":
            if value in (None, "") or p.locked:
                value = bool(p.default)
            if not isinstance(value, bool):
                raise ValueError(f"{p.label}: да или нет")
            values[p.name] = value
        elif p.kind == "lines":  # бесконечный парсинг: «адрес [минут] [старые_минут]» по строкам
            from .. import monitor

            value = "" if value is None else value
            if not isinstance(value, str) or len(value) > 50000:
                raise ValueError(f"{p.label}: текст (до 50 000 знаков)")
            sites, bad = monitor.parse_lines(value)
            if bad:
                raise ValueError(f"{p.label}: не понял строку «{bad[0][:80]}» — нужно «адрес [минут] [минут]»")
            values[p.name] = monitor.format_lines(sites)
        elif p.kind in ("int", "float"):
            values[p.name] = _number(p, value, integer=p.kind == "int")
        elif p.kind == "choice":
            allowed = {c[0] for c in _choices(p)}
            value = "" if value is None else value
            if not isinstance(value, str) or value not in allowed | {""}:
                raise ValueError(f"{p.label}: выберите из списка")
            values[p.name] = value or None
        elif p.kind == "multi":
            allowed = {c[0] for c in _choices(p)}
            value = list(value) if isinstance(value, tuple) else (value or [])  # default — кортеж
            if not isinstance(value, list) or not all(isinstance(v, str) and v in allowed for v in value):
                raise ValueError(f"{p.label}: выберите из списка")
            values[p.name] = list(dict.fromkeys(value))
        elif p.kind == "text":
            value = "" if value is None else value
            if not isinstance(value, str):
                raise ValueError(f"{p.label}: текст")
            value = value.strip().lower() if p.pattern in (_DOMAIN_RE, _DOMAINS_RE) else value.strip()
            limit = 5000 if p.pattern == _DOMAINS_RE else 200
            if value and (len(value) > limit or not re.fullmatch(p.pattern, value)):
                raise ValueError(f"{p.label}: не подходит ({p.placeholder or 'формат'})")
            values[p.name] = value or None
        elif p.kind == "urls":
            lines = value.splitlines() if isinstance(value, str) else value
            if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
                raise ValueError(f"{p.label}: список строк")
            if len(lines) > MAX_URLS:
                raise ValueError(f"{p.label}: не больше {MAX_URLS} строк за раз")
            good, skipped = normalize_links(lines)
            if not good:
                raise ValueError(f"{p.label}: ни одной ссылки" + (f" (пропущено: {skipped[0]})" if skipped else ""))
            values[p.name] = good
            values["_skipped"] = skipped
        if p.required and values.get(p.name) in (None, "", []):
            raise ValueError(f"{p.label}: обязательно")
    many = max(int(values.get("browsers") or 1), int(values.get("workers") or 1))
    if "confirm_many" in known and many > 8 and not values.get("confirm_many"):
        raise ValueError("больше 8 браузеров или вкладок может вызвать зависания — отметьте галку "
                         "«Понимаю…» внизу формы и запустите снова")
    return values


def _flag_args(kind: Kind, values: dict[str, Any]) -> list[str]:
    """Проверенные значения → аргументы CLI в порядке полей (без ``env``-полей и ссылок)."""
    out: list[str] = []
    positional: list[str] = []
    for p in kind.params:
        value = values.get(p.name)
        if p.kind == "flag" and p.flag_off and not p.env:
            if value is False:
                out.append(p.flag_off)
            continue
        if p.env or p.kind in ("urls", "lines") or p.locked or value in (None, False, "", []):
            continue
        if p.kind == "flag":
            out.append(p.flag)
        elif p.kind in ("int", "float"):
            out += [p.flag, f"{value:g}" if isinstance(value, float) else str(value)]
        elif p.kind == "choice":
            out += [f"--{value}"] if p.as_flags else [p.flag, value]
        elif p.kind == "multi":
            if p.flag:
                out += [p.flag, p.join.join(value)] if p.join else [x for v in value for x in (p.flag, v)]
            else:
                positional += value
        elif p.kind == "text":
            out += [p.flag, value]
    names = {p.name for p in kind.params}
    if "browsers" in names and (values.get("browsers") or values.get("workers")):
        # «Браузеров» × «Вкладок в каждом» — всегда вкладки, даже если в настройках сбора «окна»
        out += ["--mode", "tabs"]
    return out + positional


def build_steps(kind: Kind, values: dict[str, Any]) -> list[list[str]]:
    """Аргументы после ``python -m scraper`` для каждого шага."""
    if kind.build is not None:
        return kind.build(dict(values))
    return [[*kind.command, *_flag_args(kind, values)]]


def command_steps(kind: Kind, values: dict[str, Any]) -> list[list[str]]:
    """Полные списки аргументов процессов: ``sys.executable -m scraper …`` (без shell)."""
    return [[sys.executable, "-m", "scraper", *args] for args in build_steps(kind, values)]


# --- хранилище задач -----------------------------------------------------------------------


def tasks_dir() -> str:
    return os.path.join(config.database_dir(), "tasks")


def _base(task_id: str) -> str:
    if not TASK_ID.match(task_id or ""):
        raise ApiError(404, "нет такой задачи")
    return os.path.join(tasks_dir(), task_id)


def _read_json(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: str, data: dict[str, Any]) -> None:
    tmp = f"{path}.tmp{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _runner_alive(task_id: str) -> bool:
    from ..locks import is_locked

    return is_locked(_base(task_id) + ".lock")


_PUBLIC = ("id", "kind", "title", "group", "conflict", "display", "status", "started_at", "running_at",
           "finished_at", "exit_code", "seconds", "stoppable", "soft_stop", "stop", "skipped_urls", "urls_count",
           "params", "long", "error", "unit", "auto")


def task_state(task_id: str) -> Optional[dict[str, Any]]:
    """Состояние задачи из файлов; статус живой задачи — по замку посредника."""
    base = _base(task_id)
    state = _read_json(base + ".json")
    if not state:
        return None
    stop = _read_json(base + ".stop") or None
    status = state.get("status") or "starting"
    if not state.get("finished_at"):
        if _runner_alive(task_id):
            status = "stopping" if stop else "running"
        elif time.time() - float(state.get("started_at") or 0) < STARTING_GRACE and status == "starting":
            status = "starting"
        else:
            # посредник умер без итога (kill -9, перезагрузка, «Прервать»): итог — в файл задачи,
            # чтобы в журнале не оставался вечный running
            status = "killed" if stop and stop.get("mode") == "kill" else "interrupted"
            state = _finalize_dead_task(task_id, state, status)
    out = {k: state.get(k) for k in _PUBLIC}
    out["status"] = status
    out["stop"] = stop
    out["running"] = status in ("starting", "running", "stopping")
    # «Повторить» (F14): параметры запуска сохранены (задачи с 04.12.2026)
    out["retryable"] = isinstance(state.get("request"), dict) and state.get("kind") in KINDS
    try:
        out["log_size"] = os.path.getsize(base + ".log")
    except OSError:
        out["log_size"] = 0
    return out


def _finalize_dead_task(task_id: str, state: dict[str, Any], status: str) -> dict[str, Any]:
    """Посредник мёртв, итога нет: записать итог в ``<id>.json`` (один раз)."""
    if _runner_alive(task_id):  # замок снова взят — значит, жив (гонка с запуском)
        return state
    finished = time.time()
    state = dict(state)
    state.update(status=status, finished_at=finished,
                 exit_code=state.get("exit_code") if state.get("exit_code") is not None else -9,
                 seconds=round(finished - float(state.get("running_at") or state.get("started_at") or finished), 1))
    state.pop("child_pid", None)
    try:
        _write_json(_base(task_id) + ".json", state)
    except OSError:
        pass
    return state


def list_tasks(limit: int = 50) -> list[dict[str, Any]]:
    folder = tasks_dir()
    try:
        names = sorted((n[:-5] for n in os.listdir(folder) if n.endswith(".json") and TASK_ID.match(n[:-5])),
                       reverse=True)
    except OSError:
        return []
    out = []
    for task_id in names[:limit]:
        state = task_state(task_id)
        if state:
            out.append(state)
    return out


def running_tasks() -> list[dict[str, Any]]:
    return [t for t in list_tasks(KEEP_TASKS) if t["running"]]


def _prune() -> None:
    folder = tasks_dir()
    try:
        ids = sorted({n.split(".", 1)[0] for n in os.listdir(folder) if TASK_ID.match(n.split(".", 1)[0])},
                     reverse=True)
    except OSError:
        return
    for task_id in ids[KEEP_TASKS:]:
        if _runner_alive(task_id):
            continue
        for suffix in (".json", ".log", ".lock", ".stop", ".urls.txt", ".input", ".env.json"):
            try:
                os.remove(os.path.join(folder, task_id + suffix))
            except OSError:
                pass


# --- конфликты -----------------------------------------------------------------------------


def _lock_holder(path: str) -> Optional[dict[str, Any]]:
    """Кто держит flock-замок (None — свободен)."""
    from ..locks import is_locked, read_holder

    if not is_locked(path):
        return None
    holder = read_holder(path)
    if holder is None:  # analysis.lock: в файле только pid
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read().strip()
            holder = {"pid": int(text)} if text.isdigit() else {}
        except OSError:
            holder = {}
    return holder


def _analysis_lock_path() -> str:
    return config.analysis_lock_path()


def _follow_lock_path() -> str:
    from ..analysis_background import follow_lock_path

    return follow_lock_path()


def conflict_reason(kind: Kind, running: list[dict[str, Any]]) -> Optional[str]:
    """Почему эту задачу нельзя запустить сейчас (None — можно)."""
    for task in running:
        if task.get("conflict") == "upgrade":
            return "идёт обновление программы — дождитесь конца"
        # сборы — сколько угодно одновременно, каждый в своих браузерах (D-082)
        if task.get("kind") == kind.id and kind.conflict != "collector":
            return f"«{kind.title}» уже идёт — журнал справа"
    collector = _collecting_holder()
    follow = _lock_holder(_follow_lock_path())
    manual = _lock_holder(_analysis_lock_path())
    if kind.conflict == "upgrade":
        busy = [t["title"] for t in running]
        if busy:
            return "обновлять можно, только когда ничего не идёт; сейчас: " + ", ".join(busy)
        if collector:
            return f"идёт сбор (pid {collector.get('pid', '?')}) — сначала остановите его"
        if follow or manual:
            return "идёт анализ лиц — дождитесь конца или остановите его"
        return None
    same = [t for t in running if t.get("conflict") == kind.conflict and kind.conflict not in ("free", "collector")]
    if same:
        return f"сначала дождитесь «{same[0]['title']}» — вместе нельзя"
    if kind.id == "stop_collector" and not collector:
        return "сбор сейчас не идёт — останавливать нечего"
    if kind.id == "tune" and not collector:
        return "сбор сейчас не идёт — менять нечего (для следующих сборов — «Настройки сбора»)"
    if kind.id in ("analyze", "follow"):
        if follow:
            return (f"фоновый анализ уже идёт (pid {follow.get('pid', '?')}) и сам досчитает новые фото; "
                    "остановить его — в блоке «Сейчас»")
        if manual:
            return f"анализ уже идёт (pid {manual.get('pid', '?')}) — дождитесь конца"
    return None


# --- запуск и остановка --------------------------------------------------------------------


def _new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


def _child_env(ctx: Any, values: dict[str, Any], kind: Kind) -> dict[str, str]:
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED="1", PHOTO_PARSER_DASHBOARD="0", NO_COLOR="1",
               PHOTO_PARSER_DATA_DIR=os.path.abspath(config.data_root()))
    if getattr(ctx, "db_path", None):
        env["PHOTO_PARSER_DB"] = os.path.abspath(ctx.db_path)
    if getattr(ctx, "analysis_path", None):
        env["PHOTO_PARSER_ANALYSIS_DB"] = os.path.abspath(ctx.analysis_path)
    env.pop("PHOTO_PARSER_ATTENDED", None)
    for p in kind.params:
        if p.env and values.get(p.name):
            env[p.env] = "1"
    return env


# --- сборы отдельным юнитом systemd (F11): рестарт службы дашборда их не гасит ---------------------------

DETACHED_CONFLICTS = frozenset({"collector", "monitor"})  # сборы и бесконечный парсинг
UNIT_PREFIX = "photo-parser-collect-"
_systemd_probe: dict[str, Any] = {}


def unit_name(task_id: str) -> str:
    return UNIT_PREFIX + task_id


def systemd_run_available() -> bool:
    """Linux и сеанс systemd пользователя доступен (``systemctl --user``): сборы — отдельными юнитами.

    ``PHOTO_PARSER_SYSTEMD_RUN=0`` — выключить (как раньше: дочерний процесс дашборда). На Mac и без
    systemd — всегда как раньше. Ответ запоминается на 5 минут.
    """
    if os.environ.get("PHOTO_PARSER_SYSTEMD_RUN", "") == "0" or not sys.platform.startswith("linux"):
        return False
    hit = _systemd_probe.get("ok")
    if hit is not None and time.monotonic() - hit[0] < 300:
        return hit[1]
    ok = False
    if shutil.which("systemd-run") and shutil.which("systemctl"):
        try:
            ok = subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True, text=True,
                                timeout=10, stdin=subprocess.DEVNULL).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
    _systemd_probe["ok"] = (time.monotonic(), ok)
    return ok


def _launch_unit(unit: str, task_id: str, env: dict[str, str], title: str, log: Any) -> bool:
    """Посредник задачи — юнитом ``systemd-run --user`` (свой cgroup: рестарт службы его не трогает).

    Окружение задачи — файлом ``<id>.env.json`` (0600): ``systemd-run`` не передаёт окружение вызвавшего,
    а в аргументах (и в ``systemctl show``) были бы видны ключи из .env. Не вышло — False (запуск как раньше).
    """
    base = os.path.join(tasks_dir(), task_id)
    env_path = base + ".env.json"
    try:
        fd = os.open(env_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(env, fh, ensure_ascii=False)
    except OSError:
        return False
    # юнит стартует в домашней папке, а папка данных по умолчанию — относительная («data»): без своей
    # рабочей папки и абсолютного пути посредник искал ~/data/… и падал за секунду (сервер, 05.12.2026)
    cmd = ["systemd-run", "--user", f"--unit={unit}", "--collect", "--quiet",
           f"--working-directory={PROJECT_ROOT}",
           f"--description=photo-parser: {title}"[:200], "--", sys.executable, RUNNER,
           os.path.abspath(tasks_dir()), task_id]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, env=env, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        proc = None
        why = str(exc)
    if proc is not None and proc.returncode == 0:
        return True
    if proc is not None:
        why = (proc.stderr or proc.stdout or f"код {proc.returncode}").strip()[:300]
    try:
        os.remove(env_path)
    except OSError:
        pass
    try:
        log.write(f"[*] systemd-run не запустил задачу отдельным юнитом ({why}) — запускаю как обычно\n".encode())
        log.flush()
    except (OSError, ValueError):
        pass
    _systemd_probe.pop("ok", None)
    return False


def _kill_unit(unit: str) -> None:
    """«Прервать» задачу-юнит: SIGKILL всему её cgroup (и браузерам в своих группах процессов)."""
    try:
        subprocess.run(["systemctl", "--user", "kill", "--signal=SIGKILL", unit], capture_output=True,
                       timeout=10, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _merge_monitor_sites(params: dict[str, Any]) -> dict[str, Any]:
    """Список бесконечного парсинга из формы — слиянием, а не заменой (п. 5 ревью 04.12).

    ``_merge: true`` — сайты формы добавляются к текущему списку (тот же домен — новые интервалы).
    ``_base`` — список, который форма показала при открытии: убираются только сайты, которые вы убрали
    из этого списка; добавленные с главной за это время (``quick-links``) остаются. Без обоих — как
    раньше: список формы заменяет текущий.
    """
    from .. import monitor

    merge, base = params.pop("_merge", None), params.pop("_base", None)
    if merge is not True and not isinstance(base, str):
        return params
    given, _bad = monitor.parse_lines(str(params.get("sites") or ""))
    if _bad:
        return params  # validate объяснит, какая строка непонятна
    current = monitor.load_sites()
    given_by = {s.domain: s for s in given}
    if merge is True:
        removed: set[str] = set()
    else:
        before, _ = monitor.parse_lines(base)
        removed = {s.domain for s in before} - set(given_by)
    out = [given_by.pop(s.domain, s) for s in current if s.domain not in removed]
    out += list(given_by.values())
    params["sites"] = monitor.format_lines(out)
    return params


def start_task(kind_id: str, raw_params: Any, ctx: Any, *, resuming: bool = False, auto: bool = False,
               title: Optional[str] = None) -> dict[str, Any]:
    """Запустить задачу из белого списка. ``resuming`` — перезапуск после обновления (collect_resume): идущее
    обновление (задача «Обновить программу», из которой это и вызвано) не мешает. ``auto`` — запустил сам
    дашборд (автопродолжение после карантина), ``title`` — своё название в списке процессов."""
    kind = KINDS.get(str(kind_id or ""))
    if kind is None:
        raise ApiError(400, "такой задачи нет в списке")
    if kind.confirm and (not isinstance(raw_params, dict) or raw_params.get("_confirm") != kind.confirm):
        raise ApiError(400, f"подтвердите: введите «{kind.confirm}»")
    params = {k: v for k, v in raw_params.items() if k != "_confirm"} if isinstance(raw_params, dict) else raw_params
    if kind.id in ("monitor", "monitor_sites") and isinstance(params, dict):
        params = _merge_monitor_sites(params)
    request = json.loads(json.dumps(params, ensure_ascii=False, default=str)) if isinstance(params, dict) else {}
    try:
        values = validate(kind, params)
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None
    from ..captcha import quarantine as _q

    if kind.id == "stop_collector":
        _q.hold_auto("«Остановить сбор» в дашборде")
    elif kind.conflict in ("collector", "monitor") and not auto and not resuming:
        _q.release_auto()  # человек сам запустил сбор — автопродолжение снова работает
    with _start_lock:
        running = running_tasks()
        if resuming:
            running = [t for t in running if t.get("conflict") != "upgrade"]
        reason = conflict_reason(kind, running)
        if reason:
            raise ApiError(409, reason)
        os.makedirs(tasks_dir(), exist_ok=True)
        task_id = _new_id()
        base = os.path.join(tasks_dir(), task_id)
        links = values.get("urls")
        if links and values.get("category"):  # «Категория для всех» — ссылкам без своей метки (D-099)
            from ..site_categories import split_label, with_label

            links = values["urls"] = [line if split_label(line)[1] else with_label(line, int(values["category"]))
                                      for line in links]
        if links and len(links) > MAX_URLS_IN_ARGV:
            with open(base + ".urls.txt", "w", encoding="utf-8") as fh:
                fh.write("# ссылки задачи из «Управления»\n" + "\n".join(links) + "\n")
            values["_urls_file"] = base + ".urls.txt"
        skipped = values.pop("_skipped", [])
        shown = {k: v for k, v in values.items() if not k.startswith("_") and k != "urls" and v not in (None, False, [])}
        steps = command_steps(kind, values)
        state = {
            "id": task_id, "kind": kind.id, "title": (title or kind.title)[:200], "group": kind.group,
            "conflict": kind.conflict, "auto": bool(auto),
            "steps": steps, "cwd": PROJECT_ROOT, "status": "starting", "started_at": time.time(),
            "display": [" ".join(["python", *s[1:]])[:400] for s in steps],
            "stoppable": kind.stoppable, "soft_stop": kind.soft_stop, "long": kind.long,
            "ok_codes": list(kind.ok_codes), "warn_codes": list(kind.warn_codes),
            "params": shown, "urls_count": len(links or []), "skipped_urls": skipped[:50],
            "request": request,
        }
        env = _child_env(ctx, values, kind)
        unit = unit_name(task_id) if kind.conflict in DETACHED_CONFLICTS and systemd_run_available() else None
        if unit:
            state["unit"] = unit
        _write_json(base + ".json", state)
        try:
            log = open(base + ".log", "ab")
        except OSError as exc:
            raise ApiError(500, f"журнал задачи: {exc}") from None
        try:
            if unit and not _launch_unit(unit, task_id, env, kind.title, log):
                unit = None
                state.pop("unit", None)
                _write_json(base + ".json", state)
            if not unit:
                subprocess.Popen([sys.executable, RUNNER, os.path.abspath(tasks_dir()), task_id], cwd=PROJECT_ROOT,
                                 env=env, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        except OSError as exc:
            state.update(status="failed", finished_at=time.time(), exit_code=127, error=str(exc))
            _write_json(base + ".json", state)
            raise ApiError(500, f"не запустилось: {exc}") from None
        finally:
            log.close()
    from ..activity import log as activity_log

    activity_log("control_task", kind.id, " | ".join(state["display"])[:500], level="ok")
    _prune()
    _status_cache.clear()
    return task_state(task_id) or state


def retry_task(task_id: str, body: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """«Повторить задачу» (F14): та же задача с теми же параметрами — новой задачей (проверки — как у формы).

    Бесконечный парсинг: сайты прежнего запуска добавляются к текущему списку, а не заменяют его. Задача с
    подтверждением (обновление, очистка карантина) — снова нужно слово: ``{"confirm": "…"}``."""
    state = task_state(task_id)
    if state is None:
        raise ApiError(404, "нет такой задачи")
    if state["running"]:
        raise ApiError(409, "задача ещё идёт")
    raw = _read_json(_base(task_id) + ".json")
    kind = KINDS.get(str(raw.get("kind") or ""))
    request = raw.get("request")
    if kind is None or not isinstance(request, dict):
        raise ApiError(409, "у этой задачи не сохранены параметры запуска (запущена до обновления) — "
                            "запустите её формой")
    params = dict(request)
    if kind.id in ("monitor", "monitor_sites"):
        params["_merge"] = True
    if kind.confirm:
        params["_confirm"] = body.get("confirm")
    out = start_task(kind.id, params, ctx)
    from ..activity import log as activity_log

    activity_log("control_retry", kind.id, f"{task_id} → {out.get('id')}", level="info")
    return out


def task_input(task_id: str, text: Any) -> dict[str, Any]:
    """Ввод в идущую задачу из терминала «Управления» (Enter, y/n…): дописать в ``<id>.input``."""
    if not isinstance(text, str) or len(text) > 4096:
        raise ApiError(400, "text: строка до 4096 знаков")
    state = task_state(task_id)
    if state is None:
        raise ApiError(404, "нет такой задачи")
    if not state["running"]:
        raise ApiError(409, "задача уже закончилась")
    with open(_base(task_id) + ".input", "ab") as fh:
        fh.write(text.encode("utf-8"))
    return {"ok": True}


def stop_task(task_id: str, mode: str) -> dict[str, Any]:
    """soft — мягко (сбор: просьба остановиться после страницы, остальное — SIGTERM);
    now — SIGTERM текущему шагу; kill — SIGKILL всей группе процессов задачи."""
    if mode not in ("soft", "now", "kill"):
        raise ApiError(400, "mode: soft | now | kill")
    state = task_state(task_id)
    if state is None:
        raise ApiError(404, "нет такой задачи")
    if not state["running"]:
        raise ApiError(409, "задача уже закончилась")
    if not state.get("stoppable") and mode != "kill":
        raise ApiError(409, "эту задачу безопасно только дождаться (прервать — «Прервать», на свой риск)")
    base = _base(task_id)
    raw = _read_json(base + ".json")
    runner = int(raw.get("runner_pid") or 0)
    lock = _read_json(base + ".lock")
    if not runner or int(lock.get("pid") or 0) != runner or not _runner_alive(task_id):
        raise ApiError(409, "задача ещё запускается — повторите через секунду")
    _write_json(base + ".stop", {"mode": mode, "at": time.time()})
    if state.get("conflict") in ("collector", "monitor"):
        from ..captcha import quarantine as _q

        _q.hold_auto(f"остановлена задача «{state.get('title') or state.get('kind')}»")
    if mode == "soft" and state.get("soft_stop") == "collector":
        # мягко — SIGTERM своему сбору: он дособирает страницу и выйдет (D-079); общая просьба
        # «scraper stop» остановила бы и параллельные сборы (D-082)
        try:
            os.kill(runner, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    elif mode == "kill":
        _kill_task_tree(runner)
        if raw.get("unit"):
            _kill_unit(str(raw["unit"]))
        _finalize_after_kill(task_id)
        if state.get("soft_stop") == "collector":
            # «Прервать» сбор — и его фоновый анализ (отдельная сессия: killpg до него не доходит),
            # если другие сборы его не кормят; сделанное сохранено, досчитает проверка полноты
            from ..analysis_background import stop_background_analysis

            stop_background_analysis(reason="сбор прерван", log=lambda _m: None)
    else:
        try:
            os.kill(runner, signal.SIGTERM)  # посредник перешлёт текущему шагу
        except (ProcessLookupError, PermissionError, OSError):
            pass
    from ..activity import log as activity_log

    activity_log("control_stop", state.get("kind") or task_id, mode, level="warn")
    _status_cache.clear()
    return task_state(task_id) or state


def _kill_task_tree(runner: int) -> None:
    """«Прервать»: SIGKILL посреднику, шагу, воркерам — и их браузерам.

    Браузер Playwright — лидер своей группы процессов, ``killpg`` группы посредника его не
    достаёт (так оставались окна Chrome for Testing, D-079): дерево процессов обходится по
    ``ps`` и каждая группа браузера убивается отдельно. Сторож браузеров каждого процесса сбора
    (``parser.browser_guard``) — вторая линия: он убьёт браузер, даже если этот обход что-то
    пропустил.
    """
    from ..browser_guard import kill_tree

    try:
        kill_tree(runner)
    except Exception:  # noqa: BLE001 — ps недоступен: хотя бы группа посредника
        pass
    try:
        os.killpg(runner, signal.SIGKILL)  # своя сессия посредника: сам, шаг, воркеры
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _finalize_after_kill(task_id: str, wait: float = 3.0) -> None:
    """После «Прервать»: дождаться, пока ядро снимет замок посредника, и записать итог."""
    deadline = time.monotonic() + wait
    while _runner_alive(task_id) and time.monotonic() < deadline:
        time.sleep(0.05)
    state = _read_json(_base(task_id) + ".json")
    if state and not state.get("finished_at") and not _runner_alive(task_id):
        _finalize_dead_task(task_id, state, "killed")


_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")
# начатая, но не законченная в этом куске ANSI-последовательность («\x1b[1» на границе) — в следующий раз
_ANSI_TAIL = re.compile(rb"\x1b(\[[0-9;?]*[ -/]*|\][^\x07]{0,256})?$")


def _decode_chunk(data: bytes, at_end: bool) -> tuple[str, int]:
    """Байты журнала → текст; неполный UTF-8 и оборванная цветовая последовательность в конце куска
    отдаются в следующий раз (иначе в журнале оставался мусор вроде «1m»)."""
    if not at_end:
        tail = _ANSI_TAIL.search(data[-300:])
        if tail and tail.start() > 0:
            data = data[:len(data) - (len(data[-300:]) - tail.start())]
    for cut in range(0, 4):
        part = data[:len(data) - cut] if cut else data
        try:
            return _ANSI.sub("", part.decode("utf-8")), len(part)
        except UnicodeDecodeError:
            continue
    return _ANSI.sub("", data.decode("utf-8", "replace")), len(data)


def read_log_file(path: str, offset: Optional[int], *, tail: int = 64 * 1024) -> dict[str, Any]:
    """Кусок журнала с ``offset``; без offset — последние ``tail`` байт."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return {"text": "", "offset": 0, "size": 0, "exists": False}
    if offset is None or offset < 0 or offset > size:
        offset = max(0, size - tail)
    with open(path, "rb") as fh:
        fh.seek(offset)
        data = fh.read(LOG_CHUNK)
    text, used = _decode_chunk(data, offset + len(data) >= size)
    return {"text": text, "offset": offset + used, "size": size, "exists": True,
            "more": offset + used < size}


def read_task_log(task_id: str, offset: Optional[int]) -> dict[str, Any]:
    state = task_state(task_id)
    if state is None:
        raise ApiError(404, "нет такой задачи")
    out = read_log_file(_base(task_id) + ".log", offset if offset is not None else 0, tail=LOG_CHUNK)
    out["task"] = state
    return out


def stop_background_analysis() -> dict[str, Any]:
    """Фоновый анализ (его запустил сбор): SIGTERM — сделанное сохранено, продолжится следующим запуском."""
    from ..locks import locked_holder_pid

    pid = locked_holder_pid(_follow_lock_path())
    if not pid:
        raise ApiError(409, "фоновый анализ сейчас не идёт")
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError) as exc:
        raise ApiError(409, f"не остановить pid {pid}: {exc}") from None
    from ..activity import log as activity_log

    activity_log("control_stop", "analysis --follow", f"pid={pid}", level="warn")
    _status_cache.clear()
    return {"ok": True, "pid": pid}


# --- полнота расчёта (D-069) ----------------------------------------------------------------


def completeness_view() -> dict[str, Any]:
    """Последняя проверка полноты: пункты, отложенное, запуск, расписание (без новой проверки)."""
    try:
        from ..analysis.completeness_schedule import view
    except ImportError as exc:
        raise ApiError(409, f"анализ не установлен: {exc}") from None
    return view()


def completeness_check(body: dict[str, Any]) -> dict[str, Any]:
    """«Проверить сейчас» (и запустить досчёт по правилам); ``force`` — «Досчитать сейчас»."""
    try:
        from ..analysis.completeness_schedule import check, view
    except ImportError as exc:
        raise ApiError(409, f"анализ не установлен: {exc}") from None
    force = bool(body.get("force"))
    check(launch=True, force=force)
    from ..activity import log as activity_log

    activity_log("completeness_check", "dashboard", "force" if force else "check", level="info")
    _status_cache.clear()
    return view()


# --- окружение и новая версия кода (D-077) -------------------------------------------------


def env_view() -> dict[str, Any]:
    """Строка «Окружение: …» и «Новая версия: …» на «Сейчас» (без запуска синхронизации)."""
    from .. import envsync, upkeep

    data = envsync.view()
    keeper = upkeep.current()
    data["restart"] = keeper.status() if keeper is not None else None
    return data


def env_sync_now(body: dict[str, Any]) -> dict[str, Any]:
    """«Повторить»: синхронизация сразу — и до срока повтора после ошибки."""
    from .. import envsync
    from ..activity import log as activity_log

    on, why = envsync.enabled()
    if not on:
        raise ApiError(409, f"синхронизация окружения: {why}")
    result = envsync.ensure(force=True)
    activity_log("env_sync", "dashboard", result.get("state", ""), level="info")
    return env_view()


# --- сводка «что идёт» ---------------------------------------------------------------------


def _collecting_holder() -> Optional[dict[str, Any]]:
    """Первый из идущих сборов (их может быть несколько — D-082)."""
    from ..locks import collector_lock_paths

    for path in collector_lock_paths():
        holder = _lock_holder(path)
        if holder:
            return holder
    return None


def _lock_view(path: str) -> dict[str, Any]:
    holder = _lock_holder(path)
    if holder is None:
        return {"running": False}
    started = holder.get("started_at")
    return {"running": True, "pid": holder.get("pid"), "purpose": holder.get("purpose"),
            "since": time.strftime("%d.%m %H:%M", time.localtime(float(started))) if started else None,
            "argv": holder.get("argv")}


def status(ctx: Any, *, fresh: bool = False) -> dict[str, Any]:
    """Сбор, анализ, очередь, годные лица, наши задачи — для шапки всех страниц и «Сейчас»."""
    now = time.monotonic()
    cached = _status_cache.get("data")
    if cached is not None and not fresh and now - _status_cache.get("at", 0) < 3.0:
        data = dict(cached)
    else:
        data = _status_uncached(ctx)
        _status_cache.update(data=data, at=now)
        data = dict(data)
    data["tasks"] = running_tasks()
    return data


def _status_uncached(ctx: Any) -> dict[str, Any]:
    from .. import overview as ov
    from ..watch import stop_file_path, stop_requested

    db_path = getattr(ctx, "db_path", None) or config.db_path()
    data: dict[str, Any] = {"db_exists": os.path.isfile(db_path)}
    from ..locks import collecting_holders, collector_lock_paths

    running_paths = [h["path"] for h in collecting_holders()]
    collector = _lock_view(running_paths[0] if running_paths else collector_lock_paths()[0])
    collector["runs"] = len(running_paths)  # сборов одновременно (D-082)
    collector["stop_requested"] = bool(collector["running"] and os.path.isfile(stop_file_path())
                                       and stop_requested(0))
    data["collector"] = collector
    for key, fn in (("analysis", ov._analysis), ("models", ov._models)):
        try:
            data[key] = fn()
        except Exception as exc:  # noqa: BLE001 — часть сводки не мешает остальным
            data[key] = {"error": f"{type(exc).__name__}: {exc}"}
    if isinstance(data.get("analysis"), dict):
        for key in ("background", "foreground"):
            if isinstance(data["analysis"].get(key), dict) and data["analysis"][key].get("running"):
                data["analysis"][key] = {**data["analysis"][key], **_lock_view(
                    _follow_lock_path() if key == "background" else _analysis_lock_path())}
    if data["db_exists"]:
        db = None
        try:
            from ..db.connection import Database

            db = Database(db_path, read_only=True)
            data["queue"] = ov._queue(db)
            from ..db import ImageRepository, LinkRepository

            data["links"] = LinkRepository(db).stats()
            data["images"] = {"total": ImageRepository(db).count()}  # раньше — вся статистика ради числа
        except Exception as exc:  # noqa: BLE001 — база занята / старой схемы
            data["queue"] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            if db is not None:
                db.close()
    try:
        data["disk_free_mb"] = shutil.disk_usage(config.data_root() if os.path.isdir(config.data_root())
                                                 else ".").free // (1024 * 1024)
    except OSError:
        pass
    data["paths"] = _paths()
    return data


def _paths() -> dict[str, str]:
    out = {"data": os.path.abspath(config.data_root()), "database": os.path.abspath(config.database_dir()),
           "queue_file": os.path.abspath(config.queue_file_path()), "tasks": tasks_dir()}
    try:
        from ..analysis.config import export_dir, photos_dir, settings_path

        out.update(photos=os.path.abspath(photos_dir()), export=os.path.abspath(export_dir()),
                   analysis_settings=os.path.abspath(settings_path()))
    except Exception:  # noqa: BLE001
        pass
    from ..analysis_background import analysis_log_path
    from ..settings import settings_path as collector_settings

    out.update(analysis_log=analysis_log_path(), console_log=config.console_log_path(),
               settings=os.path.abspath(collector_settings()))
    return out


def external_log(which: str, offset: Optional[int]) -> dict[str, Any]:
    """Журналы процессов, которые запустили не мы: фоновый анализ и терминал сбора."""
    from ..analysis_background import analysis_log_path

    from ..envsync import log_path as env_log_path

    paths = {"analysis": analysis_log_path(), "console": config.console_log_path(), "env": env_log_path()}
    if which not in paths:
        raise ApiError(404, "журнал: analysis | console | env")
    return read_log_file(paths[which], offset)


# --- выгрузки и учёт доменов ---------------------------------------------------------------


def exports() -> dict[str, Any]:
    from .review_api import EXPORT_NAME

    try:
        from ..analysis.config import export_dir

        folder = export_dir()
    except Exception:  # noqa: BLE001
        return {"items": [], "dir": None}
    items = []
    try:
        for name in os.listdir(folder):
            if EXPORT_NAME.match(name):
                path = os.path.join(folder, name)
                stat = os.stat(path)
                items.append({"name": name, "bytes": stat.st_size, "mtime": stat.st_mtime,
                              "at": time.strftime("%d.%m.%Y %H:%M", time.localtime(stat.st_mtime)),
                              "kind": "pdf" if name.endswith(".pdf") else "zip",
                              "download": f"/export/{name}"})
    except OSError:
        pass
    items.sort(key=lambda x: x["mtime"], reverse=True)
    from .. import domains_file

    dpath = domains_file.domains_path()
    domains = None
    if os.path.isfile(dpath):
        got = domains_file.read(dpath)
        domains = [text for sheet in (got or []) for _, text in sheet]
    best = os.path.join(folder, "best")
    return {"items": items[:50], "dir": os.path.abspath(folder),
            "best_dir": os.path.abspath(best) if os.path.isdir(best) else None,
            "best_download": "/export/best.zip" if os.path.isdir(best) else None,
            "domains": {"path": dpath, "exists": domains is not None, "count": len(domains or []),
                        "list": domains or []}}


def domains_xlsx() -> Optional[tuple[str, bytes, str]]:
    from .. import domains_file

    path = domains_file.domains_path()
    try:
        with open(path, "rb") as fh:
            return ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", fh.read(), "domains.xlsx")
    except OSError:
        return None


def parse_list(body: dict[str, Any]) -> dict[str, Any]:
    """Загруженный файл со ссылками (.txt / .csv / .xlsx) → ссылки. Файл никуда не пишется."""
    name = str(body.get("name") or "")
    if "text" in body:
        text = body.get("text")
        if not isinstance(text, str):
            raise ApiError(400, "text — строка")
        lines = text.splitlines()
    else:
        try:
            data = base64.b64decode(str(body.get("data") or ""), validate=True)
        except ValueError:
            raise ApiError(400, "файл: не base64") from None
        if len(data) > UPLOAD_LIMIT:
            raise ApiError(413, "файл больше 8 МБ")
        if name.lower().endswith((".xlsx", ".xlsm")) or data[:2] == b"PK":
            lines = _xlsx_lines(data)
        else:
            for encoding in ("utf-8-sig", "cp1251"):
                try:
                    text = data.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ApiError(400, "файл не читается как текст (UTF-8 / Windows-1251)")
            lines = [cell for line in text.splitlines() for cell in re.split(r"[;,\t]", line)]
    if len(lines) > MAX_URLS * 5:
        raise ApiError(413, "слишком много строк")
    good, skipped = normalize_links(lines)
    return {"urls": good[:MAX_URLS], "skipped": skipped[:50], "skipped_count": len(skipped),
            "count": min(len(good), MAX_URLS)}


def _xlsx_lines(data: bytes) -> list[str]:
    import zipfile

    from .. import domains_file

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if sum(info.file_size for info in zf.infolist()) > 200 * 1024 * 1024:
                raise ApiError(413, "xlsx: распакованный больше 200 МБ")
    except zipfile.BadZipFile:
        raise ApiError(400, "xlsx не читается") from None
    sheets = domains_file.read(io.BytesIO(data))  # type: ignore[arg-type] — ZipFile понимает и поток
    if sheets is None:
        raise ApiError(400, "xlsx не читается")
    from ..site_categories import parse_label

    out: list[str] = []
    for sheet in sheets:
        rows: dict[str, list[str]] = {}
        for ref, text in sheet:
            m = re.fullmatch(r"[A-Z]+(\d+)", ref or "")
            if not m:  # ячейка без адреса — строкой как есть
                out.append(text)
                continue
            rows.setdefault(m.group(1), []).append(text)
        for cells in rows.values():
            # столбец категории в той же строке (номер, код или имя из таблицы категорий) — метка «#N»
            codes = [None if "/" in c or re.search(r"\w\.[a-z]{2,}", c) else parse_label(c) for c in cells]
            code = next((c for c in codes if c), None)
            for text, c in zip(cells, codes, strict=True):
                if c is None:
                    out.append(f"{text} #{code}" if code else text)
    return out


# --- настройки -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SettingField:
    key: str
    group: str
    kind: str  # bool | int | float | optfloat | choice | text | secret (не показывается)
    label: str
    help: str = ""
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: tuple[tuple[str, str], ...] = ()
    step: Optional[float] = None


_A = SettingField
ANALYSIS_FIELDS: tuple[SettingField, ...] = (
    _A("profile", "Модели", "choice", "Профиль моделей",
       "fast — по одной лёгкой модели на задачу (быстро, без torch); balanced — по две-три на ключевые; "
       "max — все модели (точнее, дольше). Новый профиль — для новых фото; пересчитать старые — анализ заново.",
       choices=(("fast", "fast"), ("balanced", "balanced"), ("max", "max"))),
    _A("face_crop_mode", "Кроп лица", "choice", "Вид кропа",
       "id — как фото на документы: голова целиком, 3:4; tight — только лицо с небольшим полем.",
       choices=(("id", "id — как на документы"), ("tight", "tight — только лицо"))),
    _A("face_crop_expand", "Кроп лица", "float", "Запас вокруг лица (id)",
       "Общая рамка всех детекторов увеличивается на эту долю: 0.4 = +40 % — голова целиком, как на "
       "паспорт; 0.15 — только лицо, лоб и волосы срезаются.", 0, 3, step=0.05),
    _A("face_crop_max_margin", "Кроп лица", "float", "Предел запаса (id)",
       "Край кадра — не дальше этой доли размера лица от самого лица, даже если один детектор обвёл лицо "
       "намного шире: 0.3 = 30 %; 0 — без предела.", 0, 3, step=0.05),
    _A("face_crop_aspect", "Кроп лица", "float", "Пропорции кадра (id)", "Ширина / высота: 0.75 = 3:4, 1 = квадрат.",
       0.3, 2, step=0.05),
    _A("face_crop_tight_margin", "Кроп лица", "float", "Поле вокруг головы (tight)", "Доля размера головы.",
       0, 2, step=0.05),
    _A("face_crop_level", "Кроп лица", "bool", "Выравнивать наклон к 0°",
       "Кроп поворачивается так, чтобы голова стояла прямо; часть кадра за краем фото — чёрная."),
    _A("face_crop_others", "Кроп лица", "choice", "Соседние лица в кадре",
       "Чтобы в кропе было видно только это лицо (своё не трогается никогда): blur — голова соседа "
       "размывается по Гауссу так, что детектор лиц её больше не находит, и ещё сильнее с запасом; "
       "trim — кадр подрезается со стороны соседа (чёрным), остаток головы закрывается серым; cover — "
       "голова соседа закрывается серым; off — не трогать. Кропы и превью пересоберутся сами.",
       choices=(("blur", "blur — размыть"), ("trim", "trim — подрезать"), ("cover", "cover — закрыть"),
                ("off", "off — не трогать"))),
    _A("face_bg_enabled", "Фон «как на паспорт»", "bool", "Делать версию с белым фоном",
       "Рядом с каждым кропом — вторая версия: человек пиксель в пиксель как на кропе (лицо не меняется никогда), "
       "фон целиком выбранного цвета, граница чёткая — без размытия. Исходный кроп остаётся: папки photos/faces и "
       "photos/faces_bg (PNG, без потерь), в выгрузке zip — faces/ и faces_bg/, в карточке лица — «до / после». "
       "Анализ и критерии — по исходникам."),
    _A("face_bg_mask", "Фон «как на паспорт»", "bool", "Хранить маску выреза",
       "Чёрно-белый PNG того же размера, что кроп: белое — человек, чёрное — фон. Папка photos/faces_mask, в выгрузке "
       "zip — faces_mask/. По маске вырез можно повторить или наложить другой фон."),
    _A("face_bg_engine", "Фон «как на паспорт»", "choice", "Чем отделять фон",
       "auto — сервис bgremove, если задан адрес ниже; иначе BiRefNet-portrait на этой машине, если скачан "
       "(python -m scraper models download birefnet_portrait); иначе MediaPipe + BiSeNet. BiRefNet точнее по волосам, "
       "но на процессоре ≈ 5–8 с на кроп; на видеокарте (сервис в Docker с GPU) — доли секунды.",
       choices=(("auto", "auto — лучшее доступное"), ("birefnet", "BiRefNet-portrait (сервис или эта машина)"),
                ("mediapipe", "MediaPipe + BiSeNet (быстро, грубее)"))),
    _A("face_bg_service", "Фон «как на паспорт»", "text", "Адрес сервиса bgremove",
       "Отдельный сервис отделения фона (Docker, code/bgremove): например http://127.0.0.1:8080 или адрес сервера "
       "с видеокартой. Пусто — без сервиса. Сервис отдаёт только маску; белый фон накладывается здесь, поэтому "
       "пиксели человека не меняются."),
    _A("face_bg_service_key", "Фон «как на паспорт»", "secret", "Ключ сервиса bgremove",
       "Один из ключей BGREMOVE_API_KEYS сервиса. Не показывается; пусто — оставить как есть. Можно вместо этого "
       "задать переменную окружения PHOTO_PARSER_BGREMOVE_KEY."),
    _A("face_bg_parsing", "Фон «как на паспорт»", "bool", "Второе мнение по волосам (BiSeNet)",
       "Только для MediaPipe: к маске добавляется разбор лица BiSeNet (обучен на лицах с волосами) — тёмные волосы "
       "на тёмном фоне MediaPipe теряет, BiSeNet — нет."),
    _A("face_bg_fill", "Фон «как на паспорт»", "bool", "Чёрные поля за краем фото — в фон",
       "Если лицо у края снимка или кадр повёрнут, часть кадра — чёрное поле; сегментация принимает его за тёмные "
       "волосы. Включено — такие поля всегда становятся фоном (по геометрии кадра, не по цвету)."),
    _A("face_bg_trim", "Фон «как на паспорт»", "bool", "Убирать лишнее вне силуэта",
       "Силуэт «голова + плечи» по точкам лица (с запасом на пышные волосы): что вне его (чужая голова в углу, рука "
       "соседа, предмет у края) — фон."),
    _A("face_bg_check", "Фон «как на паспорт»", "bool", "Проверять вырез на адекватность",
       "По точкам лица: есть ли голова над лбом, симметрична ли голова относительно оси лица, нет ли длинного "
       "прямого разреза по силуэту, согласны ли две модели. Итог — в таблице выгрузки и в PDF-отчёте."),
    _A("face_bg_suspicious", "Фон «как на паспорт»", "choice", "Сомнительный вырез",
       "Что делать, если проверка нашла проблему.",
       choices=(("keep", "сохранить и отметить"), ("skip", "не делать версию с фоном"))),
    _A("face_bg_color", "Фон «как на паспорт»", "choice", "Цвет фона",
       "Им залит весь фон.",
       choices=(("#FFFFFF", "белый"), ("#F5F5F5", "почти белый"), ("#EBEBEB", "светло-серый"),
                ("#E6EEF7", "светло-голубой"))),
    _A("face_isolate_models", "Модели", "bool", "Закрывать соседние лица перед моделями",
       "Модели смотрят на лицо с запасом; соседнее лицо рядом закрывается серым, чтобы поворот головы, "
       "возраст, пол и другие ответы были именно об этом лице. Ответы таких лиц пересчитываются сами."),
    _A("photos_folders", "Кроп лица", "bool", "Досчитывать папки фото после анализа",
       "data/photos: raw — все фото, faces — каждое лицо, annotated — с рамками. Пересобрать сразу — "
       "задача «Пересобрать папки фото»."),
    _A("pose_filter", "Поворот головы", "bool", "Фильтр «анфас»",
       "Лица с заметно повёрнутой головой не годятся (причина «голова повёрнута»)."),
    _A("pose_max_cone", "Поворот головы", "float", "Допустимый поворот, °",
       "Угол между направлением лица и камерой (влево-вправо и вверх-вниз вместе). 15° — по умолчанию; "
       "меньше — строже. Для уже разобранных фото строгость можно менять в «Найдено» без анализа.", 1, 90, step=1),
    _A("pose_max_roll", "Поворот головы", "optfloat", "Допустимый наклон набок, °",
       "Наклон головы в плоскости кадра; пусто — не проверять.", 0, 90, step=1),
    _A("pose_uncertain", "Поворот головы", "choice", "Если модели не уверены",
       "reject — отклонить без вопроса (проходит только подтверждённый анфас); ask — спросить в «Разметке».",
       choices=(("reject", "отклонить"), ("ask", "спросить в «Разметке»"))),
    _A("pose_unanimous", "Поворот головы", "bool", "Анфас — только если согласны все оценщики",
       "Годно, только если каждый из трёх оценщиков поворота видит анфас; иначе — «поворот неясен» (отказ). "
       "На открытых наборах ложных «анфас» вдвое меньше ценой ~10 % настоящих анфасов. Нет — решает "
       "большинство (как до D-062). Применяется при следующем анализе без пересчёта моделей."),
    _A("pose_unanimous_slack", "Поворот головы", "float", "Запас единогласия, °",
       "Насколько каждый оценщик может выйти за порог: 0 — строго; 1–2 — мягче (больше лиц, больше ошибок).",
       0, 15, step=0.5),
    _A("min_face_quality", "Качество", "optfloat", "Порог качества лица (0–100)",
       "Обученная оценка качества ниже порога — «низкое качество». Пусто — порог, выбранный на открытых "
       "наборах (задача «Порог качества лица»); 0 — не проверять.", 0, 100, step=1),
    _A("min_det_score", "Качество", "float", "Уверенность детектора",
       "Ниже — «неуверенное лицо». 0.7 по умолчанию.", 0, 1, step=0.05),
    _A("min_face_frame_px", "Качество", "int", "Высота кадра лица, px, не меньше",
       "Высота всей рамки с лицом на исходном фото — кадра, который уходит в папку лиц и в выгрузку "
       "(общая рамка детекторов с запасом, 3:4). Ниже — «мелкий кадр лица: N px по высоте, нужно от 400». "
       "400 — по умолчанию; 0 — не проверять. Разобранные лица пересчитаются сами.",
       0, 20000),
    _A("min_face_height_px", "Качество", "int", "Высота самого лица, px, не меньше",
       "Высота лица от линии роста волос до низа подбородка (наклон головы учтён). По умолчанию 0 — не отбор: "
       "отобрать по ней можно фильтром «Высота лица» в «Лицах». Больше 0 — лица ниже уходят в «мелкое лицо».",
       0, 20000),
    _A("blur_min_sharpness", "Качество", "float", "Минимальная резкость",
       "Ниже — «размыто» (12 отсекает размытие примерно от σ = 2).", 0, 500, step=1),
    _A("min_sharp_height_px", "Качество", "int", "Резкость лица, px, не меньше",
       "До какой высоты лицо можно уменьшить, чтобы оно стало резким: размытие меряется в пикселях самого фото "
       "(крупное, но не в фокусе лицо 800 px с размытием 8 px — это ≈ 200). Ниже — «размыто: резкое лишь как "
       "лицо N px». 0 — не проверять. Разобранные лица пересчитаются сами.", 0, 20000),
    _A("min_face_fraction", "Качество", "float", "Доля лица в кадре, не меньше",
       "Лицо меньше этой доли меньшей стороны кадра — фон или толпа; 0 — не проверять (по умолчанию).", 0, 1, step=0.01),
    _A("min_side", "Качество", "int", "Меньшая сторона картинки, px, не меньше", "Меньше — картинка не разбирается.",
       1, 20000),
    _A("cartoon_filter", "Качество", "bool", "Отсекать рисунки и мультфильмы", "Эвристика «плоских» цветов."),
    _A("face_dup_auto_remove", "Дубли", "bool", "Скрывать уверенные дубли сами",
       "Тот же снимок и все модели «тот же человек» — худший скрывается (откат одной кнопкой, файлы не "
       "удаляются). Нет — каждый дубль решаете вы на странице «Дубли и люди»."),
    _A("photo_dups_auto", "Дубли", "bool", "Склеивать полные дубли фото сами",
       "Тот же снимок в другом размере/формате/сжатии (проверка по пикселям): остаётся лучшая копия, файлы "
       "остальных — в карантин data/collector/deleted/, страницы и ручные метки — к лучшей (D-076). "
       "Нет — только python -m scraper dedup photos вручную."),
    _A("auto_delete_no_face", "Дубли", "bool", "Автоматически удалять фотографии без лиц",
       "После прохода анализа фото, где анализ закончен и лиц не нашёл (как «База фото» → «лиц нет»), "
       "уходят в карантин data/collector/deleted/<время>/ — файлы не стираются, список — manifest.json "
       "(вернуть: python -m scraper restore-deleted <папка>). Не трогаются фото ещё в анализе, "
       "кадры видео, фото с вашими лицами или метками и фото с отбракованными лицами (лица там есть). "
       "Во время сбора — откладывается до его конца. Нет — только кнопкой в «Базе фото»."),
    _A("phash_threshold", "Дубли", "int", "Почти-дубли картинок (dHash)",
       "Расстояние Хэмминга 64-битного хэша; больше — больше склеек; −1 — не искать.", -1, 64),
    _A("review_optional_auto", "Разметка", "bool", "Пол, возраст, демографию, «лицо ли это» решают модели",
       "Да — вопросы по этим темам необязательные: видны в «Разметить» только с «мелкими вопросами» и не входят "
       "в «ждут разметки»; на годность лица они не влияют. Нет — спорные случаи снова в очереди."),
    _A("auto_calibrate", "Дообучение", "bool", "Калибровать ансамбль по вашим меткам сам"),
    _A("auto_calibrate_every", "Дообучение", "int", "Калибровать каждые N новых меток", minimum=1, maximum=100000),
    _A("probe_auto", "Дообучение", "bool", "Дообучать зонды сами", "Когда накопятся новые ручные метки."),
    _A("probe_auto_min_new_labels", "Дообучение", "int", "Зонды: новых меток, не меньше", minimum=1,
       maximum=100000),
    _A("probe_auto_min_interval_minutes", "Дообучение", "float", "Зонды: не чаще, чем раз в, мин", minimum=1,
       maximum=10080),
    _A("video_frame_interval", "Видео", "float", "Кадр из видео каждые, с", minimum=0.1, maximum=60, step=0.1),
    _A("video_max_frames", "Видео", "int", "Кадров с лицами на видео, не больше", minimum=1, maximum=100000),
    _A("export_jpeg_quality", "Выгрузка", "int", "Качество JPEG в выгрузке", minimum=50, maximum=100),
    _A("cutout_min_share", "Выгрузка", "float", "«Фон удалён»: доля прозрачного от", minimum=0, maximum=1,
       step=0.01),
    _A("completeness_check_minutes", "Полнота расчёта", "int", "Проверять полноту раз в, мин",
       "При запуске и затем раз в столько минут программа сверяет, что у каждого фото посчитаны все "
       "параметры текущей версией моделей, кода и настроек. Недосчитанное (новые фото, сменилась модель, "
       "порог, кроп) — сама запускает фоновый анализ только по нему, если анализ и сбор сейчас не идут. "
       "0 — не проверять. В режиме анализа manual — только показывает (блок «Полнота расчёта» на «Сейчас»).",
       minimum=0, maximum=1440),
    _A("completeness_retry_hours", "Полнота расчёта", "float", "Не удалось досчитать — снова через, ч",
       "Если после прохода пункт не ушёл в ноль (модель недоступна, фото битое), он показывается как "
       "«не удаётся посчитать» с причиной и не запускает анализ снова раньше этого срока.",
       minimum=0.5, maximum=720, step=0.5),
    _A("batch_size", "Очередь анализа", "int", "Заданий за раз", minimum=1, maximum=1024),
    _A("max_attempts", "Очередь анализа", "int", "Попыток на задание", minimum=1, maximum=100),
)
ANALYSIS_BY_KEY = {f.key: f for f in ANALYSIS_FIELDS}

_COLLECTOR_GROUPS = {"volume": "Объём", "time": "Время", "browser": "Браузер", "captcha": "Капча",
                     "page": "Страница", "robust": "Надёжность", "blocklist": "Запреты"}
_COLLECTOR_CHOICES = {"video_mode": ("ignore", "frames"), "analysis_mode": ("background", "idle", "manual"),
                      "parallel_mode": ("tabs", "windows")}
_COLLECTOR_TEXT = {"profile_directory": r"[\w .()-]{1,64}",
                   "cdp": r"https?://(127\.0\.0\.1|localhost|\[::1\]):[0-9]{2,5}/?",
                   "user_data_dir": r"[^\x00-\x1f]{1,500}"}


def _backup(path: str, label: str) -> Optional[str]:
    """Копия файла настроек перед записью: ``<database>/settings_backups/<имя>-<время>``; 20 последних."""
    if not os.path.isfile(path):
        return None
    folder = os.path.join(config.database_dir(), "settings_backups")
    os.makedirs(folder, exist_ok=True)
    stem, ext = os.path.splitext(os.path.basename(path))
    target = os.path.join(folder, f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}{ext or '.bak'}")
    shutil.copy2(path, target)
    old = sorted(n for n in os.listdir(folder) if n.startswith(stem + "-"))
    for name in old[:-KEEP_SETTING_BACKUPS]:
        try:
            os.remove(os.path.join(folder, name))
        except OSError:
            pass
    return target


def _atomic_json(path: str, data: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def settings_view() -> dict[str, Any]:
    from ..analysis.config import AnalysisConfig, load_config, settings_path
    from ..block import blocklist_path, load_blocklist
    from ..settings import SETTING_SPECS, load_settings, settings_path as collector_path

    apath = settings_path()
    raw = _read_json(apath)
    warnings: list[str] = []
    effective = load_config(warn=warnings.append)
    defaults = AnalysisConfig()
    analysis = [{"key": f.key, "group": f.group, "kind": f.kind, "label": f.label, "help": f.help, "min": f.minimum,
                 "max": f.maximum, "step": f.step, "choices": [list(c) for c in f.choices],
                 "in_file": f.key in raw,
                 "value": ("" if f.kind == "secret" else _jsonable(getattr(effective, f.key))),
                 "is_set": bool(getattr(effective, f.key)) if f.kind == "secret" else None,
                 "default": _jsonable(getattr(defaults, f.key))} for f in ANALYSIS_FIELDS]
    other = sorted(k for k in raw if k not in ANALYSIS_BY_KEY)
    try:
        current = load_settings()
        collector_error = None
    except (OSError, ValueError) as exc:
        from ..settings import RunSettings

        current, collector_error = RunSettings(), f"{type(exc).__name__}: {exc}"
    collector = []
    for spec in SETTING_SPECS:
        if spec.kind in ("domain_list", "url_list", "pattern_list"):
            continue
        choices = _COLLECTOR_CHOICES.get(spec.key)
        if spec.kind == "channel":
            from ..settings import CHANNELS

            choices = CHANNELS
        collector.append({"key": spec.key, "group": _COLLECTOR_GROUPS.get(spec.group, spec.group),
                          "kind": spec.kind if not choices else "choice", "label": spec.key, "help": spec.help,
                          "min": spec.minimum, "default": spec.default,
                          "choices": [[c, c] for c in choices] if choices else [],
                          "value": getattr(current, spec.field)})
    blocklist = load_blocklist()
    return {
        "analysis": {"path": apath, "fields": analysis, "other_keys": other, "warnings": warnings},
        "collector": {"path": collector_path(), "fields": collector, "error": collector_error,
                      "blocklist": {"path": blocklist_path(), "domains": list(blocklist.domains),
                                    "urls": list(blocklist.urls), "patterns": list(blocklist.patterns)}},
        "backups": os.path.join(config.database_dir(), "settings_backups"),
    }


def _analysis_value(f: SettingField, value: Any) -> Any:
    from ..analysis.config import AnalysisConfig, _coerce

    if f.kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{f.label}: да или нет")
    elif f.kind in ("int", "float", "optfloat"):
        if f.kind == "optfloat" and value in (None, ""):
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"{f.label}: нужно число")
        try:
            number = float(str(value).replace(",", "."))
        except ValueError:
            raise ValueError(f"{f.label}: нужно число") from None
        if not math.isfinite(number):
            raise ValueError(f"{f.label}: нужно число")
        if f.kind == "int" and number != int(number):
            raise ValueError(f"{f.label}: нужно целое число")
        if f.minimum is not None and number < f.minimum:
            raise ValueError(f"{f.label}: не меньше {f.minimum:g}")
        if f.maximum is not None and number > f.maximum:
            raise ValueError(f"{f.label}: не больше {f.maximum:g}")
        value = int(number) if f.kind == "int" else number
    elif f.kind == "choice":
        if value not in {c[0] for c in f.choices}:
            raise ValueError(f"{f.label}: выберите из списка")
    elif f.kind in ("text", "secret"):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{f.label}: нужен текст")
        value = (value or "").strip()
    try:  # те же правила, что при чтении файла анализом (config.py)
        return _coerce(f.key, getattr(AnalysisConfig(), f.key), value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{f.label}: {exc}") from None


def save_analysis_settings(body: dict[str, Any]) -> dict[str, Any]:
    from ..analysis.config import settings_path

    changes, reset = body.get("set") or {}, body.get("reset") or []
    if not isinstance(changes, dict) or not isinstance(reset, list):
        raise ApiError(400, "ожидалось {set: {…}, reset: […]}")
    unknown = sorted((set(changes) | set(reset)) - set(ANALYSIS_BY_KEY))
    if unknown:
        raise ApiError(400, f"нельзя менять отсюда: {', '.join(map(str, unknown))}")
    try:
        clean = {k: _analysis_value(ANALYSIS_BY_KEY[k], v) for k, v in changes.items()}
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None
    path = settings_path()
    with _settings_lock:
        if os.path.isfile(path):
            data = _read_json(path)
            if not data:
                try:
                    with open(path, encoding="utf-8") as fh:
                        broken = fh.read().strip()
                except OSError:
                    broken = ""
                if broken and broken != "{}":
                    raise ApiError(409, f"{path} не читается как JSON — поправьте или удалите его руками")
        else:
            data = {}
        before = dict(data)
        data.update(clean)
        for key in reset:
            data.pop(key, None)
        if data == before:
            return {"saved": False, "path": path, "settings": settings_view()}
        backup = _backup(path, "analysis")
        _atomic_json(path, data)
    from ..activity import log as activity_log

    shown = {k: ("***" if ANALYSIS_BY_KEY[k].kind == "secret" else v) for k, v in clean.items()}  # ключи — не в журнал
    activity_log("settings_change", path, json.dumps({"set": shown, "reset": reset}, ensure_ascii=False)[:500],
                 level="ok")
    return {"saved": True, "path": path, "backup": backup, "settings": settings_view()}


def _collector_value(spec: Any, value: Any) -> Any:
    from ..settings import parse_setting_value

    if value is None:
        return None
    if isinstance(value, bool):
        value = "true" if value else "false"
    if not isinstance(value, (str, int, float)):
        raise ValueError(f"{spec.key}: значение")
    text = str(value).strip()
    if text.lower() in ("none", "null", "-", ""):
        return None
    if spec.key in _COLLECTOR_CHOICES and text not in _COLLECTOR_CHOICES[spec.key]:
        raise ValueError(f"{spec.key}: {', '.join(_COLLECTOR_CHOICES[spec.key])}")
    pattern = _COLLECTOR_TEXT.get(spec.key)
    special = spec.key == "user_data_dir" and (text.upper() == "AUTO" or text.lower() in ("off", "ephemeral"))
    if pattern and not special and not re.fullmatch(pattern, text):
        raise ValueError(f"{spec.key}: не подходит")
    return parse_setting_value(spec, text)


def save_collector_settings(body: dict[str, Any]) -> dict[str, Any]:
    from ..block import Blocklist, load_blocklist, save_blocklist
    from ..block.lists import apply_blocklist_assignment
    from ..settings import SPECS_BY_KEY, load_settings, settings_path

    changes, reset, lists = body.get("set") or {}, body.get("reset") or [], body.get("blocklist")
    if not isinstance(changes, dict) or not isinstance(reset, list) or (lists is not None and not isinstance(lists, dict)):
        raise ApiError(400, "ожидалось {set: {…}, reset: […], blocklist: {…}}")
    allowed = {k for k, s in SPECS_BY_KEY.items() if s.kind not in ("domain_list", "url_list", "pattern_list")}
    unknown = sorted((set(changes) | set(reset)) - allowed)
    if unknown:
        raise ApiError(400, f"нет такой настройки: {', '.join(map(str, unknown))}")
    try:
        clean = {k: _collector_value(SPECS_BY_KEY[k], v) for k, v in changes.items()}
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None
    new_lists = None
    if lists:
        new_lists = Blocklist()
        kinds = {"domains": "domain_list", "urls": "url_list", "patterns": "pattern_list"}
        for name, text in lists.items():
            if name not in kinds or not isinstance(text, str):
                raise ApiError(400, "blocklist: domains | urls | patterns — текст по строке")
            for number, line in enumerate(text.splitlines(), 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    apply_blocklist_assignment(new_lists, kinds[name], "+=", line)
                except ValueError as exc:
                    raise ApiError(400, f"запреты, {name}, строка {number}: {exc}") from None
        current = load_blocklist()
        for name in ("domains", "urls", "patterns"):
            if name not in lists:
                setattr(new_lists, name, list(getattr(current, name)))
    path = settings_path()
    backup = None
    with _settings_lock:
        try:
            settings = load_settings()
        except (OSError, ValueError):
            raise ApiError(409, f"{path} не читается как JSON — поправьте или удалите его руками") from None
        for key, value in clean.items():
            setattr(settings, SPECS_BY_KEY[key].field, value)
        for key in reset:
            setattr(settings, SPECS_BY_KEY[key].field, None)
        if clean or reset:
            backup = _backup(path, "collector")
            _atomic_json(path, settings.to_json())
        if new_lists is not None:
            from ..block import blocklist_path

            folder = blocklist_path()
            if os.path.isdir(folder):
                backups = os.path.join(config.database_dir(), "settings_backups")
                snap = os.path.join(backups, f"block-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}")
                shutil.copytree(folder, snap)
                old = sorted(n for n in os.listdir(backups) if n.startswith("block-")
                             and os.path.isdir(os.path.join(backups, n)))
                for name in old[:-KEEP_SETTING_BACKUPS]:  # снимки запретов — как копии настроек: 20 последних
                    shutil.rmtree(os.path.join(backups, name), ignore_errors=True)
            save_blocklist(new_lists)
    from ..activity import log as activity_log

    activity_log("settings_change", path, json.dumps({"set": {k: v for k, v in clean.items()}, "reset": reset,
                                                      "blocklist": bool(new_lists)}, ensure_ascii=False,
                                                     default=str)[:500], level="ok")
    return {"saved": bool(clean or reset or new_lists is not None), "path": path, "backup": backup,
            "settings": settings_view()}


# --- маршруты ------------------------------------------------------------------------------


def _one(query: dict[str, list[str]], key: str) -> Optional[str]:
    values = query.get(key)
    return values[0] if values and values[0] != "" else None


def _offset(query: dict[str, list[str]]) -> Optional[int]:
    raw = _one(query, "offset")
    try:
        return int(raw) if raw is not None else None
    except ValueError:
        return None


# --- внешние базы ссылок (D-089) ---------------------------------------------------------------------

EXTERNAL_UPLOAD_LIMIT = 200 * 1024 * 1024  # файл внешней базы, загруженный из браузера


def external_view() -> dict[str, Any]:
    from .. import external_links as ext

    return {"kinds": [{"id": k, "label": ext.KIND_LABELS[k]} for k in ext.KINDS], "sources": ext.status(),
            "path": ext.sources_path(), "index": ext.index_path(), "upload_dir": _external_dir()}


def _external_dir() -> str:
    return os.path.join(config.database_dir(), "external")


def _with_saved_password(src: dict[str, Any]) -> dict[str, Any]:
    """Форма не присылает сохранённый пароль обратно: пустое поле — прежний пароль."""
    from .. import external_links as ext

    if src.get("password") or not src.get("id"):
        return src
    old = {s["id"]: s for s in ext.load_sources()}.get(str(src["id"]))
    return {**src, "password": old["password"]} if old and old.get("password") and not src.get("clear_password") else src


def external_save(body: dict[str, Any]) -> dict[str, Any]:
    from .. import external_links as ext

    raw = body.get("sources")
    if not isinstance(raw, list):
        raise ApiError(400, "sources — список источников")
    try:
        ext.save_sources([_with_saved_password(s) for s in raw if isinstance(s, dict)])
        results = ext.sync()  # изменившиеся и новые — сразу; выключенные и удалённые уходят из индекса
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None
    return {**external_view(), "synced": results}


def external_check(body: dict[str, Any]) -> dict[str, Any]:
    from .. import external_links as ext

    try:
        src = ext.clean_source(_with_saved_password(body.get("source") or {}))
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None
    return ext.describe(src)


def external_sync(body: dict[str, Any]) -> dict[str, Any]:
    from .. import external_links as ext

    results = ext.sync(source_id=str(body.get("id") or "") or None, force=True)
    return {**external_view(), "synced": results}


def external_upload(body: dict[str, Any]) -> dict[str, Any]:
    """Файл внешней базы из браузера → ``<database>/external/<имя>`` (путь подставляется в источник)."""
    name = os.path.basename(str(body.get("name") or "")).strip()
    if not name or name.startswith("."):
        raise ApiError(400, "нужно имя файла")
    try:
        data = base64.b64decode(str(body.get("data") or ""), validate=True)
    except ValueError:
        raise ApiError(400, "файл: не base64") from None
    if len(data) > EXTERNAL_UPLOAD_LIMIT:
        raise ApiError(413, "файл больше 200 МБ — укажите путь к нему на диске")
    os.makedirs(_external_dir(), exist_ok=True)
    target = os.path.join(_external_dir(), name)
    tmp = f"{target}.part"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, target)
    return {"path": target, "bytes": len(data)}


def external_upload_stream(raw_name: str, stream: Any, length: int) -> dict[str, Any]:
    """То же, что ``external_upload``, но тело — сам файл (``application/octet-stream``), пишется кусками.

    Внешняя база до 200 МБ в JSON с base64 занимала в процессе дашборда до ~0,8 ГБ; так — 1 МБ."""
    name = os.path.basename(unquote(str(raw_name or ""))).strip()
    if not name or name.startswith(".") or any(ord(ch) < 32 for ch in name):
        raise ApiError(400, "нужно имя файла")
    if length > EXTERNAL_UPLOAD_LIMIT:
        raise ApiError(413, "файл больше 200 МБ — укажите путь к нему на диске")
    os.makedirs(_external_dir(), exist_ok=True)
    target = os.path.join(_external_dir(), name)
    tmp = f"{target}.part"
    got = 0
    try:
        with open(tmp, "wb") as fh:
            while got < length:
                chunk = stream.read(min(1 << 20, length - got))
                if not chunk:
                    break
                fh.write(chunk)
                got += len(chunk)
        if got < length:
            raise ApiError(400, f"файл пришёл не целиком ({got} из {length} байт)")
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return {"path": target, "bytes": got}


# --- критерии владельца: годные и удаление из базы (D-088) -----------------------------------------


def _analysis_db(ctx: Any, *, write: bool = False):
    from ..db.connection import Database

    path = getattr(ctx, "analysis_path", None)
    if not path or not os.path.isfile(path):
        return None
    return Database(path, read_only=not write)


def criteria_view(ctx: Any) -> dict[str, Any]:
    from ..analysis import criteria

    db = _analysis_db(ctx)
    try:
        return criteria.view(db, getattr(ctx, "db_path", None))
    finally:
        if db is not None:
            db.close()


def criteria_save(body: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Сохранить критерии и сразу пересчитать вердикты лиц (без нового анализа)."""
    from ..analysis import criteria
    from ..analysis.config import load_config

    try:
        criteria.save({"good": body.get("good") or {}, "drop": body.get("drop") or {}, "reset": bool(body.get("reset"))})
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None
    db = _analysis_db(ctx, write=True)
    result = None
    if db is not None:
        try:
            result = criteria.recompute(db, load_config(warn=lambda _m: None), collector_path=ctx.db_path, force=True)
        finally:
            db.close()
    from ..activity import log as activity_log

    activity_log("criteria_saved", "selection_criteria", json.dumps(result or {}, ensure_ascii=False)[:300], level="ok")
    return {**criteria_view(ctx), "recomputed": result}


def criteria_drop_now(ctx: Any) -> dict[str, Any]:
    from ..analysis import criteria

    db = _analysis_db(ctx, write=True)
    if db is None:
        raise ApiError(409, "анализ ещё не запускался — удалять нечего")
    try:
        if not criteria.load()["drop"]["enabled"]:
            raise ApiError(400, "«Удаление из базы» выключено — включите и сохраните")
        try:
            res = criteria.drop_now(db, ctx.db_path, data_dir=ctx.data_dir)
        except RuntimeError as exc:
            raise ApiError(409, str(exc)) from None
    finally:
        db.close()
    return {**criteria_view(ctx), "dropped": res}


# --- «Обновить» в шапке: мягко остановить всё, затем шаги update (D-100) ---------------------------

UPDATE_WAIT_SECONDS = 45 * 60  # дольше процессы не останавливаются — обновление не начинается
_update_lock = threading.Lock()
_update: dict[str, Any] = {"phase": "idle"}  # idle | stopping | upgrading | failed


def _busy_now() -> list[str]:
    """Что ещё идёт и мешает обновлению (задачи, сборы и анализ из терминала, бесконечный парсинг)."""
    from .. import monitor
    from ..locks import locked_holder_pid

    busy = [t["title"] for t in running_tasks() if t.get("kind") != "upgrade"]
    holder = _collecting_holder()
    if holder:
        busy.append(f"сбор (pid {holder.get('pid', '?')})")
    for name, path in (("фоновый анализ", _follow_lock_path()), ("анализ лиц", _analysis_lock_path()),
                       ("бесконечный парсинг", monitor.lock_path())):
        pid = locked_holder_pid(path)
        if pid:
            busy.append(f"{name} (pid {pid})")
    return list(dict.fromkeys(busy))


def _ask_everything_to_stop(ctx: Any, asked: set[str]) -> None:
    """Мягко: задачи — как кнопка «Остановить» (сбор дособирает начатые страницы, новые не берёт); сборы и
    анализ из терминала — как ``scraper stop`` / SIGTERM. Уже попрошенные — второй раз не просим."""
    from .. import monitor
    from ..locks import locked_holder_pid

    for t in running_tasks():
        if t["id"] in asked or t.get("kind") == "upgrade" or not t.get("stoppable", True):
            continue
        try:
            stop_task(t["id"], "soft")
            asked.add(t["id"])
        except ApiError:
            pass  # задача ещё запускается — попросим в следующий проход
    if _collecting_holder() and "collector" not in asked:
        try:
            start_task("stop_collector", {}, ctx)
            asked.add("collector")
        except ApiError:
            pass
    if "follow" not in asked and locked_holder_pid(_follow_lock_path()):
        stop_background_analysis()
        asked.add("follow")
    for key, path in (("monitor", monitor.lock_path()), ("analysis", _analysis_lock_path())):
        pid = locked_holder_pid(path)
        if pid and f"{key}:{pid}" not in asked:
            try:
                os.kill(pid, signal.SIGTERM)  # оба ловят SIGTERM: сделанное сохраняется
            except (ProcessLookupError, PermissionError, OSError):
                pass
            asked.add(f"{key}:{pid}")


def _update_worker(ctx: Any, wait_seconds: float, tick: float = 3.0) -> None:
    from ..activity import log as activity_log

    asked: set[str] = set()
    deadline = time.monotonic() + wait_seconds
    try:
        while True:
            _ask_everything_to_stop(ctx, asked)
            busy = _busy_now()
            with _update_lock:
                _update["waiting"] = busy
            if not busy:
                break
            if time.monotonic() > deadline:
                raise RuntimeError("не остановились за отведённое время: " + ", ".join(busy))
            time.sleep(tick)
        task = start_task("upgrade", {"_confirm": KINDS["upgrade"].confirm}, ctx)
        with _update_lock:
            _update.update(phase="upgrading", task_id=task["id"], waiting=[])
        activity_log("dashboard_update", "upgrade", f"task={task['id']}", level="ok")
    except Exception as exc:  # noqa: BLE001 — показать в шапке, а не уронить дашборд
        msg = exc.message if isinstance(exc, ApiError) else str(exc)
        with _update_lock:
            _update.update(phase="failed", error=msg)
        activity_log("dashboard_update", "upgrade", msg[:300], level="error")


def update_view() -> dict[str, Any]:
    with _update_lock:
        if _update.get("phase") in ("done", "failed") and time.time() - float(
                _update.get("finished_at") or _update.get("started_at") or 0) > 3 * 3600:
            _update.clear()
            _update["phase"] = "idle"  # итог старше трёх часов в шапке не висит
        view = dict(_update)
    task_id = view.get("task_id")
    if view.get("phase") in ("upgrading", "done", "failed") and task_id:
        state = task_state(task_id)
        if state is not None:
            view["task"] = {k: state.get(k) for k in ("id", "status", "running", "exit_code", "title")}
            if view["phase"] == "upgrading" and not state.get("running"):
                view["phase"] = "done" if state.get("status") in ("done", "warn") else "failed"
                with _update_lock:  # итог — в состояние: через 3 часа он сам уйдёт из шапки
                    if _update.get("task_id") == task_id and _update.get("phase") == "upgrading":
                        _update.update(phase=view["phase"], finished_at=time.time())
    return view


def update_start(body: dict[str, Any], ctx: Any, *, wait_seconds: Optional[float] = None) -> dict[str, Any]:
    """Кнопка «Обновить»: мягкая остановка всего, затем задача «Обновить программу» (шаги update)."""
    if body.get("confirm") is not True:
        raise ApiError(400, "подтвердите обновление")
    with _update_lock:
        if _update.get("phase") == "stopping":
            raise ApiError(409, "обновление уже готовится — процессы останавливаются")
        if any(t.get("kind") == "upgrade" for t in running_tasks()):
            raise ApiError(409, "обновление уже идёт — журнал в «Управлении»")
        _update.clear()
        _update.update(phase="stopping", started_at=time.time(), waiting=_busy_now())
    from ..activity import log as activity_log

    try:  # что шло — перезапустит само обновление в конце (collect_resume, F11)
        from ..collect_resume import save_running

        saved = save_running(config.data_root())
        with _update_lock:
            _update["resume"] = saved
    except Exception as exc:  # noqa: BLE001 — запись списка не мешает обновлению
        activity_log("dashboard_update", "save_running", f"{type(exc).__name__}: {exc}"[:300], level="warn")

    activity_log("dashboard_update", "stop_all", ", ".join(_update.get("waiting") or [])[:300], level="info")
    threading.Thread(target=_update_worker, args=(ctx, UPDATE_WAIT_SECONDS if wait_seconds is None else wait_seconds),
                     name="dashboard-update", daemon=True).start()
    return update_view()


# --- главная страница: «Добавить ссылки» — разовый или бесконечный парсинг (D-100) ---------------


def quick_links(body: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """``mode=once`` — задача «Собрать по ссылкам» с этими ссылками; ``mode=forever`` — сайты в список
    бесконечного парсинга (идущий подхватит на ходу, не идёт — запускается). Метки «#N» и ``category`` — как в
    форме сбора (D-099)."""
    from .. import monitor
    from ..locks import locked_holder_pid
    from ..site_categories import parse_label, split_label, with_label

    text = str(body.get("lines") or "")
    lines = [x.strip() for x in text.splitlines() if x.strip() and not x.strip().startswith("#")]
    if not lines:
        raise ApiError(400, "вставьте ссылки — по одной на строку")
    raw_cat = body.get("category")
    category = parse_label(raw_cat) if raw_cat not in (None, "") else None
    if raw_cat not in (None, "") and category is None:
        raise ApiError(400, f"нет такой категории: {raw_cat}")
    mode = str(body.get("mode") or "")
    if mode == "once":
        params: dict[str, Any] = {"urls": "\n".join(lines)}
        if category:
            params["category"] = str(category)
        task = start_task("collect", params, ctx)
        return {"mode": mode, "task": task, "count": len(lines)}
    if mode != "forever":
        raise ApiError(400, "mode: once | forever")
    marked = []
    for line in lines:
        url, code = split_label(line)
        marked.append(with_label(url, code or category))
    new, bad = monitor.parse_lines("\n".join(marked))
    if not new:
        raise ApiError(400, "ни одной понятной ссылки: " + "; ".join(bad[:3]))
    have = monitor.load_sites()
    fresh = {s.domain for s in new}
    sites = [s for s in have if s.domain not in fresh] + new
    monitor.save_sites(sites)
    monitor.record_categories(new)
    running = locked_holder_pid(monitor.lock_path()) or any(t.get("kind") == "monitor" for t in running_tasks())
    task = None
    if not running:
        # «_merge»: только добавить к списку — правка списка в другой вкладке за это время не теряется
        task = start_task("monitor", {"sites": monitor.format_lines(new), "_merge": True}, ctx)
    return {"mode": mode, "added": len(new), "total": len(sites), "bad": bad, "started": task is not None,
            "task": task}


# --- категории сайтов (D-099) ------------------------------------------------------------------


def _categories_db(ctx: Any, *, write: bool = True):
    """База сбора для вкладки; таблиц категорий нет (база до обновления) — ApiError 409.

    Просмотр — только на чтение (D-027: базу сбора пишет сбор; соединение на запись при закрытии могло
    делать checkpoint посреди записи сбора)."""
    from ..db.connection import Database
    from .. import site_categories as sc

    if not ctx.db_path or not os.path.isfile(ctx.db_path):
        raise ApiError(409, "базы сбора ещё нет — сначала соберите что-нибудь")
    db = Database(ctx.db_path, read_only=not write)
    if not sc._has_tables(db):
        db.close()
        raise ApiError(409, "база ещё не переведена на новую схему — запустите обновление или сбор")
    return db


def categories_view(ctx: Any, category: str = "", query: str = "") -> dict[str, Any]:
    from .. import site_categories as sc

    db = _categories_db(ctx, write=False)  # прежние списки вкладки (D-083) переносит запуск дашборда
    try:
        return {**sc.view(db, category=category or None, query=query), "doubt_below": sc.DOUBT_BELOW}
    finally:
        db.close()


def categories_set(body: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Ручная категория доменов: ``{"domains": [...], "category": N | null}`` (null — снять)."""
    from .. import site_categories as sc

    domains = body.get("domains")
    if isinstance(domains, str):
        domains = [domains]
    if not isinstance(domains, list) or not domains or len(domains) > 5000:
        raise ApiError(400, "нужен список доменов (до 5000)")
    code = body.get("category")
    code = None if code in (None, "", 0, "0") else sc.parse_label(code)
    if body.get("category") not in (None, "", 0, "0") and code is None:
        raise ApiError(400, f"нет такой категории: {body.get('category')}")
    db = _categories_db(ctx)
    try:
        with db.transaction():
            n = sum(bool(sc.set_site(db, str(d), code, "manual", reason="вручную во вкладке")) for d in domains)
    finally:
        db.close()
    return {"changed": n}


def categories_add(body: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Строки «адрес #N» (или адреса и общая ``category``) → метки ссылок и категории их доменов."""
    from .. import site_categories as sc

    default = sc.parse_label(body.get("category")) if body.get("category") not in (None, "") else None
    lines = [x.strip() for x in str(body.get("lines") or "").splitlines() if x.strip() and not x.strip().startswith("#")]
    if not lines:
        raise ApiError(400, "нет строк со ссылками")
    if len(lines) > 20_000:
        raise ApiError(400, "больше 20 000 строк — разбейте на части")
    labelled, missing = [], 0
    for line in lines:
        url, code = sc.split_label(line)
        code = code or default
        if code is None:
            missing += 1
            continue
        labelled.append((url, code))
    db = _categories_db(ctx)
    try:
        with db.transaction():
            n = sc.record_labels(db, labelled)
    finally:
        db.close()
    return {"labelled": n, "without_category": missing}


# --- карантин доменов после капчи (D-086) ----------------------------------------------------


def quarantine_view(ctx: Any) -> dict[str, Any]:
    from ..captcha import quarantine
    from ..settings import load_settings

    st = load_settings()
    return {"domains": quarantine.view(ctx.db_path), "ip_blocked": quarantine.ip_blocked_view(ctx.db_path),
            "minutes": st.captcha_quarantine_minutes or quarantine.DEFAULT_QUARANTINE_MINUTES,
            "auto": st.captcha_auto_resume is not False,
            "auto_held": quarantine.auto_held(),
            "wait_seconds": st.captcha_timeout if st.captcha_timeout is not None else 300}


def quarantine_ip_retry(domain: Any, ctx: Any) -> dict[str, Any]:
    """Сайт с меткой «запрещено подключение с IP сервера» — попробовать снова (D-120): ссылки в очередь сейчас."""
    from ..captcha import quarantine
    from ..db.connection import Database

    name = str(domain or "").strip().lower()
    if name not in {d["domain"] for d in quarantine.ip_blocked_view(ctx.db_path)}:
        raise ApiError(404, f"{name or 'домен'}: метки «запрещено с IP сервера» нет")
    db = Database(ctx.db_path)
    try:
        reopened = quarantine.ip_retry(db, name)
    finally:
        db.close()
    return {"domain": name, "reopened": reopened}


def quarantine_resume(domain: Any, ctx: Any, *, wait_captcha: bool = True) -> dict[str, Any]:
    """Снять карантин домена и продолжить его сбор с места остановки (новый браузер, весь сайт)."""
    out = quarantine_resume_many([domain], ctx, wait_captcha=wait_captcha)
    return {"domain": out["domains"][0], "start_urls": out["start_urls"], "task": out["task"]}


def quarantine_resume_many(domains: list[Any], ctx: Any, *, wait_captcha: bool = True,
                           only_given: bool = False, auto: bool = False) -> dict[str, Any]:
    """Снять карантин нескольких доменов и продолжить их сбор **одной** задачей (весь сайт).

    ``only_given`` — без прежней очереди (``run --only-given``): только эти сайты; так идёт автопродолжение —
    раньше оно запускало отдельный сбор с браузером на каждый домен и ещё дочищало всю очередь."""
    from ..captcha import quarantine
    from ..db.connection import Database

    names = [str(d or "").strip().lower() for d in domains]
    known = {d["domain"]: d for d in quarantine.view(ctx.db_path)}
    missing = [d for d in names if d not in known]
    if missing or not names:
        raise ApiError(404, "этого домена нет в карантине" + (f": {missing[0]}" if missing else ""))
    start: list[str] = []
    db = Database(ctx.db_path)
    try:
        for domain in dict.fromkeys(names):
            urls = quarantine.release(db, domain)
            start += urls[:quarantine.MAX_START_URLS] or [known[domain]["stopped_url"] or f"https://{domain}/"]
    finally:
        db.close()
    params: dict[str, Any] = {"urls": "\n".join(start), "whole_site": True, "wait_captcha": bool(wait_captcha)}
    if only_given:
        params["old_queue"] = False
    if not wait_captcha:
        # в фоне (автопродолжение, кнопка без «я у компьютера») — ни одного окна: браузер без окна, капча
        # не ждёт человека и не выводит окно вперёд — домен просто снова уходит в карантин
        params["window"] = "headless"
    shown = ", ".join(dict.fromkeys(names))
    task = start_task("collect", params, ctx, auto=auto,
                      title=("Автопродолжение после капчи: " if auto else "Продолжить после капчи: ") + shown)
    return {"domains": list(dict.fromkeys(names)), "start_urls": len(start), "task": task}


AUTO_RESUME_MAX = 2  # автопродолжений после карантина капчи одновременно (каждое — свой браузер)


class QuarantineResumer:
    """Раз в минуту: у кого карантин истёк — продолжить сбор домена (настройка captcha_auto_resume).

    Одновременно — не больше AUTO_RESUME_MAX своих сборов (счётчик живых задач). Свободных мест меньше, чем
    истёкших доменов, — домены делятся между свободными местами; мест нет — ждут (``waiting``) и уходят, когда
    место освободится. Домен, чей сбор ещё идёт, второй раз не запускается."""

    def __init__(self, ctx: Any, interval: float = 60.0):
        self.ctx, self.interval = ctx, interval
        self.launched: dict[str, str] = {}  # домен → задача, которую запустили сами
        self.waiting: list[str] = []  # истёкшие домены, которым не хватило места
        self._stop = threading.Event()

    def tick(self) -> list[str]:
        from ..captcha import quarantine
        from ..settings import load_settings

        if load_settings().captcha_auto_resume is False:
            self.waiting = []
            return []
        if quarantine.auto_held() is not None:
            # сбор остановили — новые сборы сам не запускаю, пока человек не запустит сбор снова
            self.waiting = [d["domain"] for d in quarantine.due(self.ctx.db_path)]
            return []
        running = {t.get("id") for t in running_tasks()}
        self.launched = {d: tid for d, tid in self.launched.items() if tid in running}
        live = set(self.launched.values())
        due = [d["domain"] for d in quarantine.due(self.ctx.db_path) if d["domain"] not in self.launched]
        slots = AUTO_RESUME_MAX - len(live)
        if not due or slots <= 0:
            self.waiting = due
            return []
        groups = [due[i::min(slots, len(due))] for i in range(min(slots, len(due)))]
        started: list[str] = []
        for group in groups:
            try:
                out = quarantine_resume_many(group, self.ctx, wait_captcha=False, only_given=True, auto=True)
            except ApiError as exc:
                from ..activity import log as activity_log

                activity_log("captcha_quarantine_auto", ", ".join(group)[:200], exc.message, level="warn")
                continue
            task_id = out["task"].get("id")
            for domain in out["domains"]:
                self.launched[domain] = task_id
            started += out["domains"]
        self.waiting = [d for d in due if d not in started]
        return started

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.tick()
            except Exception:  # noqa: BLE001 — сбой проверки не роняет дашборд
                pass

    def start(self) -> "QuarantineResumer":
        threading.Thread(target=self._loop, name="captcha-quarantine", daemon=True).start()
        return self


# --- карантин файлов и «пустые» шаблоны адресов (модули других частей — ленивым импортом) -----------


def quarantine_files_view() -> dict[str, Any]:
    """Объём карантина файлов (``parser.quarantine_files.summary``) — показать до «Очистить карантин»."""
    try:
        from .. import quarantine_files
    except ImportError as exc:
        raise ApiError(501, f"учёт карантина файлов недоступен в этой версии: {exc}") from None
    return {**quarantine_files.summary(config.data_root()), "min_days": 30}


def empty_patterns_view(ctx: Any, domain: str = "", limit: Optional[str] = None) -> dict[str, Any]:
    """Шаблоны адресов без фото (F2, ``repository.empty_patterns``): страницы этого вида уходят в конец очереди."""
    from ..db import repository

    fn = getattr(repository, "empty_patterns", None)
    if fn is None:
        raise ApiError(501, "учёт пустых шаблонов адресов недоступен в этой версии")
    try:
        count = max(1, min(int(limit or 100), 1000))
    except ValueError:
        raise ApiError(400, "limit — число") from None
    if not ctx.db_path or not os.path.isfile(ctx.db_path):
        return {"items": [], "domain": domain or None}
    from ..db.connection import Database

    db = Database(ctx.db_path, read_only=True)
    try:
        items = fn(db, domain=domain.strip().lower() or None, limit=count)
    finally:
        db.close()
    return {"items": items, "domain": domain or None}


def handle_get(path: str, query: dict[str, list[str]], ctx: Any) -> Optional[tuple[int, Any]]:
    if not path.startswith("/api/control/"):
        return None
    route = path[len("/api/control/"):]
    try:
        if route == "status":
            return 200, status(ctx, fresh=_one(query, "fresh") == "1")
        if route == "catalog":
            return 200, catalog()
        if route == "tasks":
            return 200, {"items": list_tasks(50), "dir": tasks_dir()}
        match = re.fullmatch(r"tasks/([0-9a-f-]+)(/log)?", route)
        if match:
            if match.group(2):
                return 200, read_task_log(match.group(1), _offset(query))
            state = task_state(match.group(1)) if TASK_ID.match(match.group(1)) else None
            return (200, state) if state else (404, {"error": "нет такой задачи"})
        if route == "external-log":
            return 200, external_log(_one(query, "which") or "", _offset(query))
        if route == "settings":
            return 200, settings_view()
        if route == "exports":
            return 200, exports()
        if route == "completeness":
            return 200, completeness_view()
        if route == "env":
            return 200, env_view()
        if route == "update":  # кнопка «Обновить» в шапке (D-100)
            return 200, update_view()
        if route == "categories":  # категории сайтов (D-099)
            return 200, categories_view(ctx, _one(query, "category") or "", _one(query, "q") or "")
        if route == "collect":  # карточка «Сбор» на вкладке «Сейчас» (D-124)
            from . import collect_view

            return 200, collect_view.view(ctx)
        if route == "quarantine":  # карантин доменов после капчи (D-086)
            return 200, quarantine_view(ctx)
        if route == "criteria":  # критерии годных и удаления из базы (D-088)
            return 200, criteria_view(ctx)
        if route == "external":  # внешние базы ссылок (D-089)
            return 200, external_view()
        if route == "quarantine-files":  # объём карантина файлов до очистки
            return 200, quarantine_files_view()
        if route == "empty-patterns":  # шаблоны адресов без фото (F2)
            return 200, empty_patterns_view(ctx, _one(query, "domain") or "", _one(query, "limit"))
    except ApiError as exc:
        return exc.status, {"error": exc.message}
    return 404, {"error": "not found"}


def handle_post(path: str, body: dict[str, Any], headers: Any, ctx: Any) -> Optional[tuple[int, Any]]:
    if not path.startswith("/api/control/"):
        return None
    if headers.get(WRITE_HEADER) != "1":
        return 403, {"error": f"нужен заголовок {WRITE_HEADER}: 1"}
    route = unquote(path[len("/api/control/"):])
    try:
        if route == "tasks":
            return 200, start_task(body.get("kind"), body.get("params") or {}, ctx)
        match = re.fullmatch(r"tasks/([0-9a-f-]+)/stop", route)
        if match:
            return 200, stop_task(match.group(1), str(body.get("mode") or "soft"))
        match = re.fullmatch(r"tasks/([0-9a-f-]+)/input", route)
        if match:
            return 200, task_input(match.group(1), body.get("text"))
        match = re.fullmatch(r"tasks/([0-9a-f-]+)/retry", route)
        if match:
            return 200, retry_task(match.group(1), body, ctx)
        if route == "background/stop":
            return 200, stop_background_analysis()
        if route == "parse-list":
            return 200, parse_list(body)
        if route == "settings/analysis":
            return 200, save_analysis_settings(body)
        if route == "settings/collector":
            return 200, save_collector_settings(body)
        if route == "completeness/check":
            return 200, completeness_check(body)
        if route == "env/sync":
            return 200, env_sync_now(body)
        if route == "external":
            return 200, external_save(body)
        if route == "external/check":
            return 200, external_check(body)
        if route == "external/sync":
            return 200, external_sync(body)
        if route == "external/upload":
            return 200, external_upload(body)
        if route == "criteria":
            return 200, criteria_save(body, ctx)
        if route == "criteria/drop":
            return 200, criteria_drop_now(ctx)
        if route in ("collect/tune", "collect/stop-all", "collect/auto"):  # карточка «Сбор» (D-124)
            from . import collect_view

            if route == "collect/tune":
                return 200, collect_view.tune(body, ctx)
            if route == "collect/auto":
                return 200, collect_view.auto_resume(body)
            return 200, collect_view.stop_all(body, ctx)
        if route == "quarantine/ip-retry":  # «запрещено подключение с IP сервера» — попробовать снова (D-120)
            return 200, quarantine_ip_retry(body.get("domain"), ctx)
        if route == "quarantine/resume":
            return 200, quarantine_resume(body.get("domain"), ctx, wait_captcha=body.get("wait_captcha") is not False)
        if route == "update":
            return 200, update_start(body, ctx)
        if route == "quick-links":
            return 200, quick_links(body, ctx)
        if route == "categories/set":
            return 200, categories_set(body, ctx)
        if route == "categories/add":
            return 200, categories_add(body, ctx)
    except ApiError as exc:
        return exc.status, {"error": exc.message}
    return 404, {"error": "not found"}
